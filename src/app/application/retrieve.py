from app.domain.chunking import ChunkingConfig
from app.domain.entities import RetrievedChunk
from app.domain.ports import ChunkSearchPort, EmbeddingProviderPort


class NoChunksForConfigurationError(RuntimeError):
    """Raised when find_similar_chunks returns zero rows for the requested
    (model_name, chunking_strategy) pair, with top_k > 0.

    This is never a legitimate "no answer for this query" result: the
    similarity search returns up to top_k rows as long as any chunk exists
    under that exact configuration, however irrelevant. An empty list means
    no chunk was ever stored under this (model, chunking_strategy) combo --
    i.e. this ChunkingConfig (or embedding model) doesn't match what was
    used at ingestion time."""


class RetrieveChunksUseCase:
    def __init__(
        self,
        embedder: EmbeddingProviderPort,
        repository: ChunkSearchPort,
        chunking: ChunkingConfig | None = None,
    ) -> None:
        self._embedder = embedder
        self._repo = repository
        self._chunking = chunking or ChunkingConfig()

    @property
    def model_name(self) -> str:
        return self._embedder.model_name

    def execute(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Embebe la pregunta y recupera los chunks más similares."""
        query_embedding = self._embedder.embed_query(query)
        chunks = self._repo.find_similar_chunks(
            query_embedding,
            self._embedder.model_name,
            self._chunking.strategy_label,
            top_k=top_k,
        )
        if top_k > 0 and not chunks:
            raise NoChunksForConfigurationError(
                f"No chunks found for model_name={self._embedder.model_name!r} "
                f"chunking_strategy={self._chunking.strategy_label!r}. Check "
                "that ingestion ran with this same embedding model and "
                "ChunkingConfig (max_chars, contextual_header)."
            )
        return chunks
