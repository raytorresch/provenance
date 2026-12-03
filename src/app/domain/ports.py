from pathlib import Path
from typing import Protocol

from app.domain.entities import (
    FetchDocumentPayload,
    RetrievedChunk,
    SaveDocumentPayload,
    SaveOutcome,
)


class DocumentExtractorPort(Protocol):
    """Puerto de salida para extraer texto Markdown desde cualquier origen."""

    def extract_markdown(self, source: Path) -> str: ...


class EmbeddingProviderPort(Protocol):
    """Puerto de salida para generar vectores sin acoplarse a Gemini/OpenAI/Local."""

    @property
    def model_name(self) -> str: ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class ChunkSearchPort(Protocol):
    """Puerto de salida para recuperar, de entre los chunks ya persistidos,
    los top_k más similares a un embedding de consulta (coseno/producto
    interno u otra métrica a elección del adaptador), filtrados por el
    modelo de embedding y la estrategia de chunking usados al ingestarlos."""

    def find_similar_chunks(
        self,
        query_embedding: list[float],
        model_name: str,
        chunking_strategy: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]: ...


class SaveDocumentPort(Protocol):
    """Puerto de salida para persistencia"""

    def exists_by_keys(self, payload: FetchDocumentPayload) -> bool: ...

    def save_document_with_embeddings(
        self, payload: SaveDocumentPayload
    ) -> SaveOutcome: ...


class LLMPort(Protocol):
    """Puerto de salida para generar respuestas en lenguaje natural sin
    acoplarse a un proveedor concreto (Anthropic/OpenAI/local). El prompt ya
    llega construido (ver app.application.answer_prompt): este puerto solo
    envía system/user al modelo y devuelve el texto generado."""

    @property
    def model_name(self) -> str: ...

    def generate(self, system_prompt: str, user_prompt: str) -> str: ...
