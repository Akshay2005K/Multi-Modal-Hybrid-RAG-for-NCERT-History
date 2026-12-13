"""Environment-driven settings shared by the CLIs and Streamlit."""
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["none", "openai", "gemini", "ollama"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="NCERT_", extra="ignore")

    manifest_path: Path = Path("data/manifest.json")
    pdf_dir: Path = Path("data/raw_pdfs")
    image_dir: Path = Path("data/extracted_images")
    index_dir: Path = Path("data/index")
    parser: Literal["auto", "docling", "pymupdf"] = "auto"
    caption_provider: Provider = "none"
    answer_provider: Provider = "none"
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    gemini_api_key: SecretStr | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    openai_model: str = "gpt-4.1-mini"
    gemini_model: str = "gemini-3.5-flash-lite"
    ollama_model: str = "qwen2.5vl:7b"
    ollama_url: str = "http://127.0.0.1:11434"
    caption_model: str | None = None
    answer_model: str | None = None
    request_timeout: float = Field(90, gt=0)
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    collection: str = "ncert_history"
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    device: str | None = None
    batch_size: int = Field(24, ge=1)
    chunk_words: int = Field(220, ge=32, le=450)
    overlap_words: int = Field(35, ge=0)
    dense_k: int = Field(20, ge=1)
    sparse_k: int = Field(20, ge=1)
    rrf_k: int = Field(60, ge=1)
    rerank_k: int = Field(15, ge=1)
    top_k: int = Field(5, ge=1)

    @model_validator(mode="after")
    def validate_limits(self) -> "Settings":
        if self.overlap_words >= self.chunk_words or self.top_k > min(self.dense_k, self.rerank_k):
            raise ValueError("Require overlap_words < chunk_words and top_k <= dense_k and rerank_k")
        return self
