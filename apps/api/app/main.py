"""DocPilot FastAPI application (Hybrid RAG, MCP Agent, Caching, Observability, UI)."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from apps.api.app.config import REPO_ROOT
from apps.api.app.dependencies import ServiceContainer, get_container, get_tenant_id
from packages.core.llm import MockLLMProvider
from packages.evals.runner import run_eval_suite
from packages.retrieval.hybrid import RetrievalConfig

SAMPLE_DOCS_DIR = REPO_ROOT / "data" / "sample_docs"
WEB_INDEX = REPO_ROOT / "apps" / "web" / "index.html"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    container = get_container()
    if SAMPLE_DOCS_DIR.exists() and not container.store.list_documents(
        container.settings.default_tenant_id
    ):
        for md_path in sorted(SAMPLE_DOCS_DIR.glob("*.md")):
            container.pipeline.ingest(
                tenant_id=container.settings.default_tenant_id,
                filename=md_path.name,
                content=md_path.read_bytes(),
                strategy="fixed",
            )
    yield


app = FastAPI(title="DocPilot API", version="0.4.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    session_id: str | None = Field(default=None, max_length=128)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["vector", "bm25", "hybrid"] = "hybrid"
    strategy: Literal["fixed", "semantic", "hierarchical"] | None = None
    use_reranker: bool = True
    use_query_rewrite: bool = False
    use_cache: bool = True


class AgentRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    max_steps: int = Field(default=6, ge=1, le=12)


@app.get("/health")
def health(container: ServiceContainer = Depends(get_container)) -> dict:
    return {
        "status": "ok",
        "provider": type(container.llm).__name__,
        "environment": container.settings.environment,
    }


@app.get("/", response_class=HTMLResponse)
def web_ui() -> HTMLResponse:
    if WEB_INDEX.exists():
        return HTMLResponse(WEB_INDEX.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>DocPilot API</h1><p>Open <a href='/docs'>/docs</a>.</p>")


@app.post("/v1/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    strategy: Literal["fixed", "semantic", "hierarchical"] = Form("fixed"),
    tenant_id: str = Depends(get_tenant_id),
    container: ServiceContainer = Depends(get_container),
) -> dict:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    res = container.pipeline.ingest(
        tenant_id=tenant_id,
        filename=file.filename or "document.txt",
        content=content,
        strategy=strategy,
    )
    if res.status == "dlq":
        raise HTTPException(status_code=422, detail=res.error or "Ingestion moved to DLQ")
    return res.__dict__


@app.get("/v1/documents")
def list_documents(
    tenant_id: str = Depends(get_tenant_id),
    container: ServiceContainer = Depends(get_container),
) -> dict:
    return {
        "tenant_id": tenant_id,
        "documents": container.store.list_documents(tenant_id),
        "jobs": container.queue.list_jobs(tenant_id),
        "dlq": container.queue.list_dlq(tenant_id),
    }


@app.delete("/v1/documents/{doc_id}")
def delete_document(
    doc_id: str,
    tenant_id: str = Depends(get_tenant_id),
    container: ServiceContainer = Depends(get_container),
) -> dict:
    if not container.store.delete_document(tenant_id, doc_id):
        raise HTTPException(status_code=404, detail="Document not found for tenant")
    return {"deleted": True, "doc_id": doc_id, "tenant_id": tenant_id}


@app.post("/v1/ask")
def ask_question(
    req: AskRequest,
    tenant_id: str = Depends(get_tenant_id),
    container: ServiceContainer = Depends(get_container),
) -> dict:
    cfg = RetrievalConfig(
        mode=req.mode,
        strategy=req.strategy,
        top_k=req.top_k,
        use_reranker=req.use_reranker,
        use_query_rewrite=req.use_query_rewrite,
    )
    ans = container.rag.answer(
        tenant_id=tenant_id,
        question=req.question,
        config=cfg,
        session_id=req.session_id,
        use_cache=req.use_cache,
    )
    return {
        "trace_id": ans.trace_id,
        "answer": ans.answer,
        "refused": ans.refused,
        "citations": [c.__dict__ for c in ans.citations],
        "effective_query": ans.effective_query,
        "model": ans.model,
        "cache_hit": ans.cache_hit,
        "input_tokens": ans.input_tokens,
        "output_tokens": ans.output_tokens,
        "cost_usd": ans.cost_usd,
        "latency_ms": ans.latency_ms,
        "metadata": ans.metadata,
    }


@app.post("/v1/ask/stream")
def stream_question(
    req: AskRequest,
    tenant_id: str = Depends(get_tenant_id),
    container: ServiceContainer = Depends(get_container),
) -> StreamingResponse:
    cfg = RetrievalConfig(
        mode=req.mode,
        strategy=req.strategy,
        top_k=req.top_k,
        use_reranker=req.use_reranker,
        use_query_rewrite=req.use_query_rewrite,
    )

    def _event_gen():
        for evt in container.rag.stream_answer(
            tenant_id=tenant_id,
            question=req.question,
            config=cfg,
        ):
            payload = json.dumps(evt["data"])
            yield f"event: {evt['event']}\ndata: {payload}\n\n"

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/v1/agent")
def run_agent(
    req: AgentRequest,
    tenant_id: str = Depends(get_tenant_id),
    container: ServiceContainer = Depends(get_container),
) -> dict:
    res = container.agent.run(
        tenant_id=tenant_id,
        question=req.question,
        max_steps=req.max_steps,
    )
    return {
        "trace_id": res.trace_id,
        "answer": res.answer,
        "intent": res.intent,
        "steps_taken": res.steps_taken,
        "trajectory": [s.__dict__ for s in res.trajectory],
        "tools_used": res.tools_used,
        "cost_usd": res.cost_usd,
        "latency_ms": res.latency_ms,
    }


@app.get("/v1/mcp/tools")
def list_mcp_tools(container: ServiceContainer = Depends(get_container)) -> dict:
    return {"tools": container.mcp.list_tools()}


@app.get("/v1/metrics")
def get_metrics(
    tenant_id: str = Depends(get_tenant_id),
    container: ServiceContainer = Depends(get_container),
) -> dict:
    return {
        "tenant_id": tenant_id,
        "summary": container.traces.summary(tenant_id),
        "recent_traces": container.traces.recent(tenant_id, limit=25),
    }


@app.post("/v1/evals/run")
def trigger_evals(
    use_live_llm: bool = False,
    container: ServiceContainer = Depends(get_container),
) -> dict:
    llm = container.llm if use_live_llm else MockLLMProvider()
    return run_eval_suite(llm=llm)
