"""Environment-driven application configuration using Pydantic Settings."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="JOBLENS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "JobLens Career Intelligence API"
    database_url: str = "sqlite:///./joblens.db"
    redis_url: str | None = None
    cache_ttl_seconds: int = 300
    cache_max_entries: int = 2048

    # Vector engine settings
    embedder: str = "lexical"  # "lexical" | "st"
    st_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    vector_dim: int = 384
    quantization: str = "fp32"  # "fp32" | "int8"
    hnsw_m: int = 16
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 64
    hnsw_use_heuristic: bool = True
    index_path: str = "joblens_index.jbln"
    hybrid_alpha: float = 0.65

    # Security & Rate limiting
    api_key: str | None = None
    rate_limit_rpm: int = 240
    cors_origins: str = "*"

    # Optional LLM tailoring integration (never invents experience)
    llm_api_key: str | None = None
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    def cors_origin_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


def get_settings() -> Settings:
    return Settings()
