"""Single place that wires use cases to their adapters.

Ingestion (scripts/ingest.py), retrieval (scripts/retrieve.py,
scripts/retrieval_eval.py) and -- eventually -- the retrieval HTTP
endpoint all need the same embedder/engine/repository construction. Before
this module, each entrypoint rebuilt that wiring by hand, which is how
retrieval ends up pointed at a different embedding model or ChunkingConfig
than ingestion used, without anything flagging the drift until
RetrieveChunksUseCase.execute() raises NoChunksForConfigurationError.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.adapters.outbound.embeddings.openai_compatible import OpenAICompatibleEmbedder
from app.adapters.outbound.llm.anthropic_llm import AnthropicLLM
from app.adapters.outbound.persistence.repositories.retrieval_repository import (
    RetrievalRepository,
)
from app.adapters.outbound.persistence.repositories.store_repository import (
    StoreRepository,
)
from app.application.answer_question import (
    DEFAULT_MIN_SIMILARITY,
    AnswerQuestionUseCase,
)
from app.application.ingest_adr import IngestAdrUseCase
from app.application.retrieve import RetrieveChunksUseCase
from app.core.config import get_settings
from app.core.database import get_sqlalchemy_url
from app.domain.chunking import ChunkingConfig
from app.domain.ports import EmbeddingProviderPort, LLMPort


def build_embedder() -> EmbeddingProviderPort:
    return OpenAICompatibleEmbedder.from_settings(get_settings())


def build_llm() -> LLMPort:
    return AnthropicLLM.from_settings(get_settings())


def build_engine() -> Engine:
    return create_engine(get_sqlalchemy_url())


@contextmanager
def ingest_use_case(
    chunking: ChunkingConfig | None = None,
) -> Iterator[IngestAdrUseCase]:
    """Yields an IngestAdrUseCase wired to its own engine/session, disposing
    the engine on exit. Pass the same ChunkingConfig to retrieve_use_case,
    or retrieval finds nothing under it."""
    embedder = build_embedder()
    engine = build_engine()
    try:
        with Session(engine) as session:
            yield IngestAdrUseCase(
                repository=StoreRepository(session),
                embedder=embedder,
                chunking=chunking,
            )
    finally:
        engine.dispose()


@contextmanager
def retrieve_use_case(
    chunking: ChunkingConfig | None = None,
) -> Iterator[RetrieveChunksUseCase]:
    """Yields a RetrieveChunksUseCase wired to its own engine/session,
    disposing the engine on exit."""
    embedder = build_embedder()
    engine = build_engine()
    try:
        with Session(engine) as session:
            yield RetrieveChunksUseCase(
                embedder=embedder,
                repository=RetrievalRepository(session),
                chunking=chunking,
            )
    finally:
        engine.dispose()


@contextmanager
def answer_question_use_case(
    chunking: ChunkingConfig | None = None,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> Iterator[AnswerQuestionUseCase]:
    """Yields an AnswerQuestionUseCase wired to its own engine/session,
    disposing the engine on exit. Builds the same RetrieveChunksUseCase
    retrieve_use_case does, plus an LLMPort, instead of duplicating that
    wiring at each call site.

    min_similarity is exposed here (not just inside the use case) so it can
    be swept from a script the same way ChunkingConfig is, without editing
    app.application.answer_question -- see its docstring for where the
    DEFAULT_MIN_SIMILARITY=0.57 provisional value comes from."""
    embedder = build_embedder()
    engine = build_engine()
    try:
        with Session(engine) as session:
            retrieve = RetrieveChunksUseCase(
                embedder=embedder,
                repository=RetrievalRepository(session),
                chunking=chunking,
            )
            yield AnswerQuestionUseCase(
                retrieve=retrieve, llm=build_llm(), min_similarity=min_similarity
            )
    finally:
        engine.dispose()
