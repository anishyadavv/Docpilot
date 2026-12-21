"""Bounded state-machine agent: classify_intent -> plan/execute -> verify -> answer."""

from __future__ import annotations

import json
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from packages.agents.mcp_server import DocPilotMCPServer
from packages.core.llm import ChatMessage, LLMProvider, MockLLMProvider, generate_structured
from packages.core.observability import TraceEvent, TraceStore
from packages.core.security import scan_prompt_injection, validate_tenant_id


class _IntentDecision(BaseModel):
    intent: Literal["rag", "agent"]
    reason: str = ""


class _NextAction(BaseModel):
    action: Literal["call_tool", "finish"]
    tool_name: (
        Literal[
            "document_search",
            "read_only_sql",
            "safe_calculator",
            "mock_ticket_api",
        ]
        | None
    ) = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    final_answer: str = ""


@dataclass
class AgentStep:
    step: int
    node: str
    tool: str | None = None
    tool_args: dict[str, Any] | None = None
    observation: str | None = None
    status: str = "ok"


@dataclass
class AgentResult:
    trace_id: str
    answer: str
    intent: str
    steps_taken: int
    trajectory: list[AgentStep]
    tools_used: list[str]
    cost_usd: float
    latency_ms: float


class DocPilotAgent:
    """Explicit state machine with max_steps, tool timeouts, and loop detection."""

    def __init__(
        self,
        *,
        llm: LLMProvider,
        mcp: DocPilotMCPServer,
        traces: TraceStore | None = None,
        max_steps: int = 6,
        tool_timeout_seconds: float = 5.0,
    ) -> None:
        self.llm = llm
        self.mcp = mcp
        self.traces = traces
        self.max_steps = max_steps
        self.tool_timeout_seconds = tool_timeout_seconds

    def run(
        self,
        *,
        tenant_id: str,
        question: str,
        max_steps: int | None = None,
    ) -> AgentResult:
        t0 = time.perf_counter()
        tenant_id = validate_tenant_id(tenant_id)
        trace_id = f"tr-{uuid.uuid4().hex[:12]}"
        step_budget = min(max_steps or self.max_steps, 12)
        trajectory: list[AgentStep] = []
        tools_used: list[str] = []
        total_cost = 0.0

        scan = scan_prompt_injection(question)
        if scan.flagged:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            trajectory.append(
                AgentStep(
                    step=1, node="guardrail", status="blocked", observation="Prompt injection"
                )
            )
            if self.traces is not None:
                self.traces.record(
                    TraceEvent(
                        trace_id=trace_id,
                        tenant_id=tenant_id,
                        endpoint="/v1/agent",
                        query=question,
                        model="guardrail",
                        route="agent:blocked",
                        cache_hit="none",
                        input_tokens=0,
                        output_tokens=0,
                        cost_usd=0.0,
                        latency_ms=latency_ms,
                        status="blocked",
                    )
                )
            return AgentResult(
                trace_id=trace_id,
                answer="Request blocked by security policy: potential prompt injection detected.",
                intent="blocked",
                steps_taken=1,
                trajectory=trajectory,
                tools_used=[],
                cost_usd=0.0,
                latency_ms=latency_ms,
            )

        intent, cls_cost = self._classify_intent(question)
        total_cost += cls_cost
        trajectory.append(AgentStep(step=1, node="classify_intent", observation=intent))

        observations: list[str] = []
        seen_calls: set[str] = set()
        final_answer = ""

        for _step_num in range(1, step_budget):
            action, act_cost = self._plan_next_action(question, observations)
            total_cost += act_cost

            if action.action == "finish" or not action.tool_name:
                final_answer = action.final_answer or self._synthesize_fallback(
                    question, observations
                )
                trajectory.append(
                    AgentStep(step=len(trajectory) + 1, node="verify_and_answer", status="ok")
                )
                break

            call_sig = f"{action.tool_name}:{json.dumps(action.tool_args, sort_keys=True)}"
            if call_sig in seen_calls:
                trajectory.append(
                    AgentStep(
                        step=len(trajectory) + 1,
                        node="loop_guard",
                        tool=action.tool_name,
                        tool_args=action.tool_args,
                        observation="Repeated identical tool call stopped.",
                        status="stopped",
                    )
                )
                final_answer = self._synthesize_fallback(question, observations)
                break
            seen_calls.add(call_sig)

            obs, status = self._execute_with_timeout(
                tenant_id=tenant_id,
                tool_name=action.tool_name,
                tool_args=action.tool_args,
            )
            tools_used.append(action.tool_name)
            observations.append(f"{action.tool_name} -> {obs}")
            trajectory.append(
                AgentStep(
                    step=len(trajectory) + 1,
                    node="execute_tool",
                    tool=action.tool_name,
                    tool_args=action.tool_args,
                    observation=obs[:400],
                    status=status,
                )
            )
        else:
            final_answer = self._synthesize_fallback(question, observations)
            trajectory.append(
                AgentStep(
                    step=len(trajectory) + 1,
                    node="max_steps_fallback",
                    observation="Reached max_steps limit",
                    status="fallback",
                )
            )

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        if self.traces is not None:
            self.traces.record(
                TraceEvent(
                    trace_id=trace_id,
                    tenant_id=tenant_id,
                    endpoint="/v1/agent",
                    query=question,
                    model="agent-router",
                    route=f"agent:{intent}",
                    cache_hit="none",
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=round(total_cost, 8),
                    latency_ms=latency_ms,
                    metadata={"tools_used": tools_used, "steps": len(trajectory)},
                )
            )
        return AgentResult(
            trace_id=trace_id,
            answer=final_answer,
            intent=intent,
            steps_taken=len(trajectory),
            trajectory=trajectory,
            tools_used=tools_used,
            cost_usd=round(total_cost, 8),
            latency_ms=latency_ms,
        )

    def _classify_intent(self, question: str) -> tuple[str, float]:
        if isinstance(self.llm, MockLLMProvider) and not self.llm._scripted:
            lower = question.lower()
            is_agent = any(
                w in lower
                for w in ("sql", "calculate", "ticket", "spend", "monthly_metrics", "create")
            )
            return ("agent" if is_agent else "rag"), 0.0
        try:
            decision, resp = generate_structured(
                self.llm,
                messages=[
                    ChatMessage(
                        role="system",
                        content=(
                            "Classify the request as 'rag' (docs Q&A) or 'agent' "
                            "(needs SQL, calculator, or ticket creation)."
                        ),
                    ),
                    ChatMessage(role="user", content=question),
                ],
                response_model=_IntentDecision,
                model_tier="fast",
                max_retries=1,
            )
            return decision.intent, resp.cost_usd
        except Exception:
            return "rag", 0.0

    def _plan_next_action(
        self, question: str, observations: list[str]
    ) -> tuple[_NextAction, float]:
        if isinstance(self.llm, MockLLMProvider) and not self.llm._scripted:
            return self._heuristic_plan(question, observations), 0.0

        tools_desc = json.dumps(self.mcp.list_tools(), indent=2)
        obs_text = "\n".join(observations) if observations else "None yet."
        try:
            parsed, resp = generate_structured(
                self.llm,
                messages=[
                    ChatMessage(
                        role="system",
                        content=(
                            "Choose action='call_tool' with tool_name and tool_args, or "
                            "action='finish' with final_answer.\n"
                            f"MCP Tools:\n{tools_desc}"
                        ),
                    ),
                    ChatMessage(
                        role="user",
                        content=f"Question: {question}\n\nObservations:\n{obs_text}",
                    ),
                ],
                response_model=_NextAction,
                model_tier="strong",
                max_retries=1,
            )
            return parsed, resp.cost_usd
        except Exception:
            return self._heuristic_plan(question, observations), 0.0

    def _heuristic_plan(self, question: str, observations: list[str]) -> _NextAction:
        """Deterministic offline planner for MockLLMProvider and fallback recovery."""
        if observations:
            return _NextAction(
                action="finish",
                final_answer=self._synthesize_fallback(question, observations),
            )
        lower = question.lower()
        if any(w in lower for w in ("create ticket", "open ticket", "file a ticket", "incident")):
            priority = "high" if any(k in lower for k in ("urgent", "critical", "p1")) else "medium"
            return _NextAction(
                action="call_tool",
                tool_name="mock_ticket_api",
                tool_args={
                    "title": question[:80],
                    "description": f"Auto-created from DocPilot: {question}",
                    "priority": priority,
                    "department": "engineering",
                },
            )
        if "calculate" in lower or (
            any(ch in question for ch in ("+", "*", "/", "-"))
            and any(c.isdigit() for c in question)
        ):
            m = re.search(r"[\d\.\s\+\-\*/\(\)%]+", question)
            return _NextAction(
                action="call_tool",
                tool_name="safe_calculator",
                tool_args={"expression": m.group(0).strip() if m else "0"},
            )
        if any(w in lower for w in ("sql", "spend", "monthly_metrics", "tickets_resolved")):
            return _NextAction(
                action="call_tool",
                tool_name="read_only_sql",
                tool_args={
                    "sql": (
                        "SELECT month, department, llm_spend_usd, tickets_resolved, p95_latency_ms "
                        "FROM monthly_metrics ORDER BY month DESC"
                    ),
                    "limit": 10,
                },
            )
        return _NextAction(
            action="call_tool",
            tool_name="document_search",
            tool_args={"query": question, "top_k": 3},
        )

    def _execute_with_timeout(
        self, *, tenant_id: str, tool_name: str, tool_args: dict[str, Any]
    ) -> tuple[str, str]:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.mcp.call_tool, tool_name, tool_args, tenant_id)
            try:
                result = future.result(timeout=self.tool_timeout_seconds)
                return json.dumps(result), "ok"
            except FutureTimeoutError:
                return f"Tool '{tool_name}' timed out after {self.tool_timeout_seconds}s", "timeout"
            except Exception as exc:
                return f"Tool '{tool_name}' error: {exc}", "error"

    @staticmethod
    def _synthesize_fallback(question: str, observations: list[str]) -> str:
        if not observations:
            return "Unable to answer without tool observations."
        return f"Completed '{question}' using tools:\n" + "\n".join(observations)
