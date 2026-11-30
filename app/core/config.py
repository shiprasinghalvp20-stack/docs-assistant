"""Application settings, loaded from environment variables and the .env file.

Priority (highest wins):  real environment variables  >  .env file  >  defaults below.

Usage:
    from app.core.config import get_settings
    settings = get_settings()
    settings.chroma_dir          # Path("data/chroma")
    settings.llm_api_key()       # real key string - pass it to the LLM client, never print it
"""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # "GROQ_API_KEY=" (blank) counts as "not set"
        extra="ignore",         # unknown variables in .env don't crash the app
    )

    # --- LLM ---
    # Literal = only these exact values are allowed; anything else fails at startup.
    llm_provider: Literal["groq", "gemini"] = "groq"
    groq_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    # Free-tier Gemini models (checked Nov 2026). If the main model is overloaded (503)
    # or rate-limited (429), the fallback is tried. Set LLM_FALLBACK_MODEL=none to disable.
    llm_model: str = "gemini-3.6-flash"
    llm_fallback_model: str | None = "gemini-3.5-flash-lite"

    @field_validator("llm_fallback_model")
    @classmethod
    def _none_disables_fallback(cls, value: str | None) -> str | None:
        return None if value is None or value.strip().lower() in ("", "none") else value.strip()
    # Seconds per request attempt (also sent to Gemini as its server-side deadline).
    # Gemini 3 often needs 30-60 s when busy, so 30 s timed out too often.
    llm_timeout: float = Field(default=60.0, gt=0)
    # Passed to the Gemini client as its TOTAL number of attempts, including the first
    # request: 0 or 1 = one attempt, no retry; 2 = one retry; ... (see llm_worst_case_seconds).
    llm_max_retries: int = Field(default=1, ge=0, le=5)
    # Gemini 3 models "think" before answering, and thinking tokens count against
    # max_output_tokens. With 1024, ~870 thinking tokens left too little room and answers
    # were cut off mid-sentence (finish_reason=MAX_TOKENS). Keep generous headroom.
    llm_max_output_tokens: int = Field(default=4096, gt=0, le=65536)
    # "low" = less thinking: fewer tokens, faster answers; enough for extracting facts from
    # a few short excerpts. "high" = more thorough. "none" = use the model's own default.
    llm_thinking_level: Literal["low", "high"] | None = "low"

    @field_validator("llm_thinking_level", mode="before")
    @classmethod
    def _none_uses_model_default(cls, value):
        return None if isinstance(value, str) and value.strip().lower() in ("", "none", "default") else value

    # --- Storage ---
    upload_dir: Path = Path("data/uploads")
    chroma_dir: Path = Path("data/chroma")
    max_upload_mb: float = Field(default=20, gt=0, le=200)  # larger uploads get HTTP 413

    # --- Embeddings + vector store ---
    # Changing the model requires re-indexing: vectors from different models can't be mixed.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    collection_name: str = "docs"

    # --- Retrieval ---
    top_k: int = Field(default=4, gt=0, le=50)  # max chunks returned per question
    # Cosine similarity cut-off (-1..1). Calibrated for all-MiniLM-L6-v2 on the sample
    # handbook: on-topic best scores 0.31-0.51, off-topic <= 0.17. Re-measure if the model changes.
    min_score: float = Field(default=0.25, ge=-1.0, le=1.0)

    # --- Chunking (measured in characters) ---
    # 200/40 chosen by the step 9 evaluation (eval/README.md): 100% Hit@4 and off-topic
    # rejection with MIN_SCORE=0.25, and a wider score gap than 800/120.
    # Field(gt=0) / ge=0 = pydantic rejects zero or negative values at startup.
    chunk_size: int = Field(default=200, gt=0)
    chunk_overlap: int = Field(default=40, ge=0)

    @model_validator(mode="after")
    def _overlap_smaller_than_size(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.chunk_overlap}) must be smaller than "
                f"CHUNK_SIZE ({self.chunk_size})."
            )
        return self

    def llm_worst_case_seconds(self) -> float:
        """Longest one LLM answer can take: every attempt of every model times out.

        Per model: attempts x llm_timeout, plus google-genai's back-off pause before each
        retry (1 s, doubling, up to 60 s, with up to +100% jitter). The primary and the
        fallback model run one after the other. Anything calling POST /ask (e.g. the UI)
        must wait longer than this, or it gives up while the API is still working.
        """
        attempts = max(1, self.llm_max_retries)
        backoff = sum(min(60.0, 1.0 * 2**i) * 2 for i in range(attempts - 1))
        models = 2 if self.llm_fallback_model else 1
        return models * (attempts * self.llm_timeout + backoff)

    def llm_api_key(self) -> str:
        """Return the API key for the selected provider, or raise a clear error.

        Raises instead of returning None so a missing key is caught the moment
        the LLM is needed, with a message that says exactly what to fix.
        The error message never contains the key itself.
        """
        env_name, secret = {
            "groq": ("GROQ_API_KEY", self.groq_api_key),
            "gemini": ("GOOGLE_API_KEY", self.google_api_key),
        }[self.llm_provider]

        value = secret.get_secret_value().strip() if secret else ""
        if not value or value.startswith("your-"):
            raise ValueError(
                f"LLM_PROVIDER is '{self.llm_provider}' but {env_name} is not set. "
                f"Add it to your .env file (see .env.example)."
            )
        return value


@lru_cache
def get_settings() -> Settings:
    """Create Settings once and reuse it (reading .env on every call would be wasteful).

    In tests, call get_settings.cache_clear() if you change environment variables.
    """
    return Settings()
