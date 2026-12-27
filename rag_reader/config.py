"""Validated RAG model, splitting, retrieval and provider settings."""

from __future__ import annotations

import os
from ai_components.provider import DEFAULT_BASE_URL, DEFAULT_MODEL
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


RerankerPrecision = Literal["fp32", "int8"]


class RAGSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    embedding_model: str = Field(default="BAAI/bge-m3", min_length=1)
    embedding_device: str | None = None
    embedding_batch_size: int = Field(default=32, ge=1)
    chunk_size: int = Field(default=1000, ge=1)
    chunk_overlap: int = Field(default=200, ge=0)
    retrieval_top_k: int = Field(default=5, ge=1)
    collection_name: str = Field(default="paper_chunks_m1", min_length=1)
    vector_backend: Literal["chroma", "milvus"] = "chroma"
    milvus_uri: str = "http://127.0.0.1:19530"
    milvus_token: str | None = None
    retrieval_mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    evidence_strategy: Literal["coverage", "balanced"] = "balanced"
    retrieval_candidate_k: int = Field(default=50, ge=1)
    retrieval_search_depth: int = Field(default=100, ge=1)
    single_paper_candidate_k: int = Field(default=10, ge=1)
    single_paper_search_depth: int = Field(default=20, ge=1)
    single_paper_supplement: bool = False
    reranker_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_precision: RerankerPrecision = "fp32"
    strict_support_enabled: bool = False
    pdf_parser_backend: Literal["pymupdf", "docling"] = "pymupdf"
    llm_model: str = Field(default=DEFAULT_MODEL, min_length=1)
    llm_base_url: str = Field(default=DEFAULT_BASE_URL, min_length=1)
    llm_timeout_seconds: float = Field(default=60.0, gt=0)

    @model_validator(mode="after")
    def valid_overlap(self) -> "RAGSettings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @model_validator(mode="before")
    @classmethod
    def inherit_explicit_retrieval_limits(cls, values: Any) -> Any:
        """Keep explicit shared overrides working for single-paper questions."""
        if not isinstance(values, dict):
            return values
        values = values.copy()
        if "retrieval_candidate_k" in values:
            values.setdefault("single_paper_candidate_k", values["retrieval_candidate_k"])
        if "retrieval_search_depth" in values:
            values.setdefault("single_paper_search_depth", values["retrieval_search_depth"])
        return values

    @classmethod
    def from_env(cls) -> "RAGSettings":
        mapping = {
            "embedding_model": "RAG_EMBEDDING_MODEL",
            "embedding_device": "RAG_EMBEDDING_DEVICE",
            "embedding_batch_size": "RAG_EMBEDDING_BATCH_SIZE",
            "chunk_size": "RAG_CHUNK_SIZE",
            "chunk_overlap": "RAG_CHUNK_OVERLAP",
            "retrieval_top_k": "RAG_TOP_K",
            "collection_name": "RAG_COLLECTION_NAME",
            "vector_backend": "RAG_VECTOR_BACKEND",
            "milvus_uri": "MILVUS_URI",
            "milvus_token": "MILVUS_TOKEN",
            "retrieval_mode": "RAG_RETRIEVAL_MODE",
            "evidence_strategy": "RAG_EVIDENCE_STRATEGY",
            "retrieval_candidate_k": "RAG_CANDIDATE_K",
            "retrieval_search_depth": "RAG_SEARCH_DEPTH",
            "single_paper_candidate_k": "RAG_SINGLE_PAPER_CANDIDATE_K",
            "single_paper_search_depth": "RAG_SINGLE_PAPER_SEARCH_DEPTH",
            "single_paper_supplement": "RAG_SINGLE_PAPER_SUPPLEMENT_ENABLED",
            "reranker_model": "RAG_RERANKER_MODEL",
            "pdf_parser_backend": "RAG_PDF_PARSER_BACKEND",
            "llm_model": "DEEPSEEK_MODEL",
            "llm_base_url": "DEEPSEEK_BASE_URL",
            "llm_timeout_seconds": "DEEPSEEK_TIMEOUT",
        }
        values: dict[str, Any] = {}
        for field, name in mapping.items():
            value = os.getenv(name)
            if value is not None and value.strip():
                values[field] = value.strip()
        if values.get("vector_backend") == "milvus" and "collection_name" not in values:
            values["collection_name"] = "paper_chunks_m3"
        enabled = os.getenv("RAG_RERANKER_ENABLED")
        if enabled is not None:
            values["reranker_enabled"] = enabled.strip().lower() in {"1", "true", "yes", "on"}
        strict = os.getenv("RAG_STRICT_SUPPORT_ENABLED")
        if strict is not None:
            values["strict_support_enabled"] = strict.strip().lower() in {"1", "true", "yes", "on"}
        return cls.model_validate(values)
