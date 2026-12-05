from enum import StrEnum
from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EmbeddingProvider(StrEnum):
    OPENAI = "openai"
    GEMINI = "gemini"
    LMSTUDIO = "lmstudio"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=True,
        extra="ignore",
    )

    PROJECT_NAME: str = Field(default="Provenance")
    VERSION: str = Field(default="1.0.0")
    API_V1_STR: str = Field(default="/api/v1")

    ENVIRONMENT: str = Field(default="development")

    # Required: no default. Without a real DB URL the app must fail fast at
    # startup with a clear validation error, not limp along with None.
    VECTOR_DB_URL: str

    # EMBEDDING_PROVIDER is typed as the enum (not str) so an unknown value
    # fails Settings construction at startup, instead of only surfacing the
    # first time something calls build_client() with it.
    EMBEDDING_PROVIDER: EmbeddingProvider = Field(default=EmbeddingProvider.OPENAI)
    # No separate OPENAI_API_KEY field: it used to duplicate this one,
    # holding the same credential under a second name. OPENAI_API_KEY is
    # still accepted as the env var name, as a fallback alias, not as its
    # own stored field.
    EMBEDDING_API_KEY: str | None = Field(
        default=None,
        validation_alias=AliasChoices("EMBEDDING_API_KEY", "OPENAI_API_KEY"),
    )
    EMBEDDING_BASE_URL: str | None = Field(default=None)
    EMBEDDING_MODEL: str = Field(default="text-embedding-3-small")

    # LLM (respuesta generativa, ver app.adapters.outbound.llm.anthropic_llm).
    # Un único proveedor por ahora (Anthropic), a diferencia de embeddings:
    # sin EMBEDDING_PROVIDER-style enum hasta que haya un segundo adaptador
    # que lo justifique.
    ANTHROPIC_API_KEY: str | None = Field(default=None)
    # Verifica el identificador de modelo vigente en la documentación de
    # Anthropic antes de desplegar: este default puede quedar obsoleto.
    LLM_MODEL: str = Field(default="claude-haiku-5-5")
    # 4096, no 1024: con preguntas multi_adr (varios ADR a la vez) el
    # modelo puede gastar presupuesto en razonamiento antes del bloque de
    # texto final, y con 1024 eso cortaba la respuesta a media frase --
    # ver LLMTruncatedError en app.domain.ports. Punto de partida, no un
    # valor medido; revisar junto con DEFAULT_MIN_SIMILARITY si cambia el
    # modelo o el tamaño típico de respuesta.
    LLM_MAX_TOKENS: int = Field(default=4096)


@lru_cache
def get_settings() -> Settings:
    return Settings()
