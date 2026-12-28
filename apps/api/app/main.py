"""DocPilot FastAPI application (Hybrid RAG, Streaming, Caching, Evals, UI)."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from apps.api.app.config import REPO_ROOT
from apps.api.app.dependencies import ServiceContainer, get_container
from packages.core.llm import MockLLMProvider
from packages.evals.runner import run_eval_suite
from packages.retrieval.hybrid import RetrievalConfig

SAMPLE_DOCS_DIR = REPO_ROOT / "data" / "sample_docs"
WEB_INDEX = REPO_ROOT / "apps" / "web" / "index.html"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    container = get_container()
    if SAMPLE_DOCS_DIR.exists() and not container.store.list_documents():
        for md_path in sorted(SAMPLE_DOCS_DIR.glob("*.md")):
            container.pipeline.ingest(
                filename=md_path.name,
                content=md_path.read_bytes(),
                strategy="fixed",
            )
    yield


app = FastAPI(title="DocPilot RAG API", version="1.0.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    session_id: str | None = Field(default=None, max_length=128)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["vector", "bm25", "hybrid"] = "hybrid"
    strategy: Literal["fixed", "semantic", "hierarchical"] | None = None
    use_reranker: bool = True
    use_query_rewrite: bool = False
    use_cache: bool = True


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
    return HTMLResponse("<h1>DocPilot RAG API</h1><p>Open <a href='/docs'>/docs</a>.</p>")


@app.post("/v1/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    strategy: Literal["fixed", "semantic", "hierarchical"] = Form("fixed"),
    container: ServiceContainer = Depends(get_container),
) -> dict:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    try:
        res = container.pipeline.ingest(
            filename=file.filename or "document.txt",
            content=content,
            strategy=strategy,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return res.__dict__


@app.get("/v1/documents")
def list_documents(container: ServiceContainer = Depends(get_container)) -> dict:
    return {"documents": container.store.list_documents()}


@app.delete("/v1/documents/{doc_id}")
def delete_document(
    doc_id: str,
    container: ServiceContainer = Depends(get_container),
) -> dict:
    if not container.store.delete_document(doc_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": True, "doc_id": doc_id}


@app.post("/v1/ask")
def ask_question(
    req: AskRequest,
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
            question=req.question,
            config=cfg,
            use_cache=req.use_cache,
        ):
            yield f"event: {evt['event']}\ndata: {json.dumps(evt['data'])}\n\n"

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/v1/metrics")
def get_metrics(container: ServiceContainer = Depends(get_container)) -> dict:
    return {
        "summary": container.traces.summary(),
        "recent_traces": container.traces.recent(limit=25),
    }


@app.post("/v1/evals/run")
def trigger_evals(
    use_live_llm: bool = True,
    container: ServiceContainer = Depends(get_container),
) -> dict:
    llm = container.llm if use_live_llm else MockLLMProvider()
    return run_eval_suite(llm=llm)
