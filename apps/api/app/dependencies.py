"""FastAPI dependency injection wiring for local/mock/AWS providers."""

from __future__ import annotations

from functools import lru_cache

from fastapi import Header

from apps.api.app.config import Settings, get_settings
from packages.agents.graph import DocPilotAgent
from packages.agents.mcp_server import DocPilotMCPServer
from packages.agents.tools import ToolBox
from packages.core.cache import SemanticCache, TTLLRUCache
from packages.core.llm import BedrockProvider, GeminiProvider, LLMProvider, MockLLMProvider
from packages.core.observability import TraceStore
from packages.core.security import validate_tenant_id
from packages.ingestion.pipeline import IngestionPipeline
from packages.ingestion.queue import IngestionQueue
from packages.retrieval.hybrid import HybridRetriever
from packages.retrieval.rag import RAGAnswer, RAGService
from packages.retrieval.store import SQLiteVectorStore


class ServiceContainer:
    def __init__(self, settings: Settings, llm: LLMProvider | None = None) -> None:
        self.settings = settings
        if llm is not None:
            self.llm: LLMProvider = llm
        elif settings.llm_provider == "bedrock":
            self.llm = BedrockProvider(
                region=settings.aws_region,
                fast_model=settings.bedrock_fast_model_id,
                strong_model=settings.bedrock_strong_model_id,
            )
        elif settings.llm_provider == "gemini" and settings.gemini_api_key:
            self.llm = GeminiProvider(
                api_key=settings.gemini_api_key,
                fast_model=settings.gemini_model_id,
                strong_model=settings.gemini_strong_model_id,
            )
        else:
            self.llm = MockLLMProvider()

        self.store = SQLiteVectorStore(settings.db_path)
        self.queue = IngestionQueue(settings.db_path)
        self.traces = TraceStore(settings.db_path)
        self.pipeline = IngestionPipeline(store=self.store, llm=self.llm, queue=self.queue)
        self.retriever = HybridRetriever(store=self.store, llm=self.llm)
        self.rag = RAGService(
            retriever=self.retriever,
            llm=self.llm,
            min_score=settings.min_retrieval_score,
            traces=self.traces,
            exact_cache=TTLLRUCache[RAGAnswer](ttl_seconds=settings.cache_ttl_seconds),
            semantic_cache=SemanticCache[RAGAnswer](
                similarity_threshold=settings.semantic_cache_threshold,
                ttl_seconds=settings.cache_ttl_seconds,
            ),
        )
        self.toolbox = ToolBox(db_path=settings.db_path, retriever=self.retriever)
        self.mcp = DocPilotMCPServer(self.toolbox)
        self.agent = DocPilotAgent(
            llm=self.llm,
            mcp=self.mcp,
            traces=self.traces,
            max_steps=settings.max_agent_steps,
            tool_timeout_seconds=settings.tool_timeout_seconds,
        )


@lru_cache(maxsize=1)
def get_container() -> ServiceContainer:
    return ServiceContainer(get_settings())


def get_tenant_id(x_tenant_id: str | None = Header(default=None, alias="X-Tenant-Id")) -> str:
    return validate_tenant_id(x_tenant_id or "default")
