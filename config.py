"""Single source of truth for Urban Company discovery engine configuration."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Project root and directory layout
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"
GOLDEN_DIR = DATA_DIR / "golden"
EXTRACTIONS_DIR = DATA_DIR / "extractions"
EVALS_DIR = DATA_DIR / "evals"
OPPORTUNITIES_DIR = DATA_DIR / "opportunities"
APP_DIR = BASE_DIR / "app"
CACHE_DIR = BASE_DIR / "cache"
COVERAGE_LOG_PATH = BASE_DIR / "coverage_log.json"

# Load environment variables from .env if present (never hardcode API keys)
load_dotenv(BASE_DIR / ".env")

# Canonical service categories (all scripts must import this list)
CATEGORIES: list[str] = [
    "AC servicing",
    "deep cleaning",
    "plumbing",
    "electrical",
    "salon and beauty",
    "pest control",
    "other",
]

# Canonical public feedback sources
SOURCES: list[str] = [
    "play_store",
    "app_store",
    "trustpilot",
    "mouthshut",
    "reddit",
    "youtube",
    "shareholder_letters",
]

# Single dataset version stamped onto every record
DATASET_VERSION: str = "v1.0.0"

# Cap per source so no single source dominates the dataset
MAX_RECORDS_PER_SOURCE: int = 2000

# Fixed seed for reproducible sampling across all scripts
RANDOM_SEED: int = 42


def cache_key(record_id: str, prompt_version: str) -> str:
    """Return the deterministic cache key for an LLM call."""
    return f"{record_id}__{prompt_version}"

# LLM provider configuration
LLM_PROVIDER: str = "groq"
LLM_MODEL: str = "openai/gpt-oss-120b"
LLM_BASE_URL: str = "https://api.groq.com/openai/v1"
PROMPT_VERSION: str = "extract_v1"

PROVIDER_API_KEY_ENV: dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


def get_llm_api_key(provider: str | None = None) -> str:
    """Return the API key from the environment variable matching LLM_PROVIDER."""
    load_dotenv(BASE_DIR / ".env")
    resolved_provider = (LLM_PROVIDER if provider is None else provider).strip().lower()
    env_var = PROVIDER_API_KEY_ENV.get(resolved_provider)
    if not env_var:
        supported = ", ".join(sorted(PROVIDER_API_KEY_ENV))
        raise ValueError(
            f"Unsupported LLM_PROVIDER={resolved_provider!r}. Expected one of: {supported}."
        )
    api_key = os.getenv(env_var, "").strip()
    if not api_key:
        raise EnvironmentError(
            f"{env_var} is not set in .env or environment (required for LLM_PROVIDER={resolved_provider!r})."
        )
    return api_key