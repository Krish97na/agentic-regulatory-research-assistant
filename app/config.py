"""Environment-based application settings."""
from __future__ import annotations

import os
from dotenv import load_dotenv
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _optional_float(name: str) -> float | None:
    value = os.getenv(name, "").strip()
    return float(value) if value else None


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'data' / 'research_assistant.db'}")
    llm_provider: str = os.getenv("LLM_PROVIDER", "demo").lower()
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-5")
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "none").lower()
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    app_api_key: str = os.getenv("APP_API_KEY", "")
    app_env: str = os.getenv("APP_ENV", "development")
    langfuse_public_key: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    langfuse_secret_key: str = os.getenv("LANGFUSE_SECRET_KEY", "")
    langfuse_base_url: str = os.getenv("LANGFUSE_BASE_URL", "")
    cost_input_usd_per_1m: float | None = _optional_float("COST_INPUT_USD_PER_1M")
    cost_output_usd_per_1m: float | None = _optional_float("COST_OUTPUT_USD_PER_1M")
    chunk_max_chars: int = int(os.getenv("CHUNK_MAX_CHARS", "1200"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))


settings = Settings()
