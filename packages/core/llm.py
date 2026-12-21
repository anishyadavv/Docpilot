"""Provider-agnostic LLM & embedding layer with routing, retries, and JSON validation."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

T = TypeVar("T", bound=BaseModel)
ModelTier = Literal["fast", "strong"]

# Approximate per-1M-token USD pricing (input, output) for cost-per-request tracking
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "mock-fast": (0.05, 0.20),
    "mock-strong": (0.30, 1.50),
    "anthropic.claude-3-5-haiku-20241022-v1:0": (0.80, 4.00),
    "anthropic.claude-3-5-sonnet-20241022-v2:0": (3.00, 15.00),
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.25, 1.00))
    return round((input_tokens * in_price + output_tokens * out_price) / 1_000_000, 8)


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4)) if text else 0


def deterministic_embed(text: str, dims: int = 256) -> list[float]:
    """Offline unit-normalized hash embedding for unit tests and local baselines."""
    vec = [0.0] * dims
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dims
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


@dataclass
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass
class LLMResponse:
    text: str
    model: str
    model_tier: ModelTier
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    attempts: int = 1


class TransientLLMError(RuntimeError):
    """Retryable upstream error (HTTP 429 rate limit, 503, or timeout)."""


class LLMProvider(Protocol):
    """Contract shared by GeminiProvider, BedrockProvider, and MockLLMProvider."""

    def generate(
        self,
        messages: list[ChatMessage],
        model_tier: ModelTier = "fast",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse: ...

    def stream(
        self,
        messages: list[ChatMessage],
        model_tier: ModelTier = "strong",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> Iterator[str]: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def generate_structured(
    provider: LLMProvider,
    messages: list[ChatMessage],
    response_model: type[T],
    model_tier: ModelTier = "fast",
    max_retries: int = 2,
) -> tuple[T, LLMResponse]:
    """Force JSON matching a Pydantic schema; feed validation errors back on retry."""
    schema_json = json.dumps(response_model.model_json_schema(), indent=2)
    base_messages = list(messages) + [
        ChatMessage(
            role="system",
            content=(
                "Respond ONLY with valid JSON matching this JSON Schema. "
                f"No markdown fences.\n{schema_json}"
            ),
        )
    ]

    last_error = ""
    total_in, total_out, total_cost, total_ms = 0, 0, 0.0, 0.0

    for attempt in range(max_retries + 1):
        attempt_msgs = list(base_messages)
        if last_error:
            attempt_msgs.append(
                ChatMessage(
                    role="user",
                    content=f"Validation failed ({last_error}). Return ONLY valid JSON.",
                )
            )
        resp = provider.generate(attempt_msgs, model_tier=model_tier, temperature=0.0)
        total_in += resp.input_tokens
        total_out += resp.output_tokens
        total_cost += resp.cost_usd
        total_ms += resp.latency_ms

        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.text.strip()).strip()
        try:
            parsed = response_model.model_validate_json(cleaned)
            return parsed, LLMResponse(
                text=cleaned,
                model=resp.model,
                model_tier=model_tier,
                input_tokens=total_in,
                output_tokens=total_out,
                latency_ms=round(total_ms, 2),
                cost_usd=round(total_cost, 8),
                attempts=attempt + 1,
            )
        except (ValidationError, ValueError) as exc:
            last_error = str(exc).splitlines()[0][:200]

    raise ValueError(f"Invalid JSON for {response_model.__name__}: {last_error}")


class GeminiProvider:
    """Google Gemini adapter with model-tier routing and jittered backoff."""

    def __init__(
        self,
        api_key: str,
        fast_model: str = "gemini-3.5-flash-lite",
        strong_model: str = "gemini-3.5-flash-lite",
        embedding_model: str = "gemini-embedding-001",
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiProvider")
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._fast_model = fast_model
        self._strong_model = strong_model
        self._embedding_model = embedding_model

    def _split_messages(self, messages: list[ChatMessage]) -> tuple[str | None, str]:
        sys_parts = [m.content for m in messages if m.role == "system"]
        chat_parts = [f"{m.role.upper()}: {m.content}" for m in messages if m.role != "system"]
        return ("\n\n".join(sys_parts) if sys_parts else None), "\n\n".join(chat_parts)

    @retry(
        retry=retry_if_exception_type(TransientLLMError),
        wait=wait_random_exponential(multiplier=0.5, max=8.0),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def generate(
        self,
        messages: list[ChatMessage],
        model_tier: ModelTier = "fast",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        from google.genai import types

        model = self._fast_model if model_tier == "fast" else self._strong_model
        sys_inst, contents = self._split_messages(messages)
        t0 = time.perf_counter()
        try:
            resp = self._client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                    system_instruction=sys_inst,
                ),
            )
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("429", "503", "rate", "timeout", "unavailable")):
                raise TransientLLMError(str(exc)) from exc
            raise

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        text = resp.text or ""
        usage = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", None) or estimate_tokens(contents))
        out_tok = int(getattr(usage, "candidates_token_count", None) or estimate_tokens(text))
        return LLMResponse(
            text=text,
            model=model,
            model_tier=model_tier,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cost_usd=estimate_cost_usd(model, in_tok, out_tok),
        )

    def stream(
        self,
        messages: list[ChatMessage],
        model_tier: ModelTier = "strong",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> Iterator[str]:
        from google.genai import types

        model = self._fast_model if model_tier == "fast" else self._strong_model
        sys_inst, contents = self._split_messages(messages)
        for chunk in self._client.models.generate_content_stream(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
                system_instruction=sys_inst,
            ),
        ):
            if chunk.text:
                yield chunk.text

    @retry(
        retry=retry_if_exception_type(TransientLLMError),
        wait=wait_random_exponential(multiplier=0.5, max=8.0),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            resp = self._client.models.embed_content(model=self._embedding_model, contents=texts)
            return [list(e.values) for e in resp.embeddings]
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("429", "503", "rate", "timeout", "unavailable")):
                raise TransientLLMError(str(exc)) from exc
            raise


class MockLLMProvider:
    """Deterministic fake provider for fast, free, offline unit tests."""

    def __init__(self, scripted_responses: list[str] | None = None) -> None:
        self._scripted = list(scripted_responses or [])

    def generate(
        self,
        messages: list[ChatMessage],
        model_tier: ModelTier = "fast",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        prompt = "\n".join(m.content for m in messages)
        if self._scripted:
            text = self._scripted.pop(0)
        else:
            text = self._synthesize(prompt)
        model = f"mock-{model_tier}"
        in_tok, out_tok = estimate_tokens(prompt), estimate_tokens(text)
        return LLMResponse(
            text=text,
            model=model,
            model_tier=model_tier,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=4.0,
            cost_usd=estimate_cost_usd(model, in_tok, out_tok),
        )

    @staticmethod
    def _synthesize(prompt: str) -> str:
        ctx_m = re.search(r"CONTEXT:\s*(.*?)(?:\n\nQUESTION:|\nQUESTION:|\Z)", prompt, re.S)
        q_m = re.search(r"QUESTION:\s*(.*)", prompt, re.S)
        if not (ctx_m and q_m):
            return "Mock grounded response."

        parts = re.split(r"(?:^|\n\n)\[([^\]]+)\][^\n]*\n", ctx_m.group(1).strip())
        chunks = [(parts[i], parts[i + 1]) for i in range(1, len(parts) - 1, 2)]
        if not chunks:
            return "I don't know based on the uploaded documents."

        stops = {
            "the",
            "and",
            "for",
            "are",
            "was",
            "were",
            "what",
            "when",
            "how",
            "does",
            "with",
            "from",
            "that",
            "this",
            "per",
            "into",
            "which",
        }
        q_terms = {t for t in re.findall(r"[a-z0-9_-]{3,}", q_m.group(1).lower()) if t not in stops}

        scored_sents: list[tuple[int, str, str]] = []
        for cid, body in chunks:
            for sent in re.split(r"(?<=[.!?])\s+|\n+", body.strip()):
                s = sent.strip()
                if not s:
                    continue
                ov = len(q_terms & set(re.findall(r"[a-z0-9_-]{3,}", s.lower())))
                if ov > 0:
                    scored_sents.append((ov, cid, s))

        if not scored_sents:
            return "I don't know based on the uploaded documents."
        scored_sents.sort(key=lambda item: item[0], reverse=True)
        top_text = " ".join(f"{s} [{cid}]" for _ov, cid, s in scored_sents[:2])
        return f"Based on the retrieved documents: {top_text[:400]}"

    def stream(
        self,
        messages: list[ChatMessage],
        model_tier: ModelTier = "strong",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> Iterator[str]:
        resp = self.generate(messages, model_tier=model_tier, temperature=temperature)
        for word in resp.text.split(" "):
            yield word + " "

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [deterministic_embed(t) for t in texts]


class BedrockProvider:
    """AWS Bedrock adapter stub documenting production parity without AWS credentials."""

    def __init__(self, region: str, fast_model: str, strong_model: str) -> None:
        self.region = region
        self.fast_model = fast_model
        self.strong_model = strong_model

    def generate(
        self,
        messages: list[ChatMessage],
        model_tier: ModelTier = "fast",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        raise RuntimeError("BedrockProvider requires AWS credentials and boto3.")

    def stream(
        self,
        messages: list[ChatMessage],
        model_tier: ModelTier = "strong",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> Iterator[str]:
        raise RuntimeError("BedrockProvider requires AWS credentials and boto3.")

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("BedrockProvider requires AWS credentials and boto3.")
