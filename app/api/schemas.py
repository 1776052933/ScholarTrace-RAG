"""Stable HTTP request and response contracts for the M2 application."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.config import AnswerMode, AnswerModelId, RESEARCH_MODEL_NAME_PATTERN, ResearchModelId


class ResearchOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    max_search_rounds: int = Field(default=1, ge=1, le=10)
    max_search_results: int | None = Field(default=None, ge=1, strict=True)
    use_query_llm: bool = True
    research_model_id: ResearchModelId | None = None
    research_model_name: str | None = Field(default=None, pattern=RESEARCH_MODEL_NAME_PATTERN)
    enable_citation_tracking: bool = True
    publication_date_from: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    publication_date_to: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")

    @field_validator("query")
    @classmethod
    def clean_query(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("query must not be empty")
        return value

    @model_validator(mode="after")
    def check_dependencies(self) -> "ResearchOptions":
        if self.research_model_name and self.research_model_id in {None, "local-qwen"}:
            raise ValueError("research_model_name requires a cloud research provider")
        start = date.fromisoformat(self.publication_date_from) if self.publication_date_from else None
        end = date.fromisoformat(self.publication_date_to) if self.publication_date_to else None
        today = date.today()
        if any(value and not 1900 <= value.year <= today.year for value in (start, end)):
            raise ValueError(f"年份须在 1900 至 {today.year} 之间")
        if start and start > (end or today):
            raise ValueError("起始日期不能晚于截止日期")
        return self


class PdfPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paper_id: str = Field(min_length=1, max_length=512)
    page: int = Field(ge=1)
    excerpt: str = Field(min_length=1, max_length=8000)


JobStatus = Literal["queued", "running", "cancelling", "completed", "partial_success", "failed", "cancelled", "interrupted"]


class JobSnapshot(BaseModel):
    job_id: str
    job_type: Literal["research", "ingestion"] = "research"
    query: str
    status: JobStatus
    stage: str | None = None
    progress: int = Field(ge=0, le=100)
    result: dict[str, Any] | None = None
    error: str | None = None
    retryable: bool = False
    logs: list[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime
    elapsed_seconds: float = 0.0


class JobListItem(BaseModel):
    job_id: str
    job_type: Literal["research", "ingestion"] = "research"
    query: str
    status: JobStatus
    stage: str | None = None
    progress: int = Field(ge=0, le=100)
    error: str | None = None
    retryable: bool = False
    created_at: datetime
    updated_at: datetime
    elapsed_seconds: float = 0.0


class SearchHistoryPage(BaseModel):
    items: list[JobListItem]
    total: int
    has_more: bool


class ResearchJobView(BaseModel):
    job: JobSnapshot
    options: ResearchOptions | None = None
    ingestion: JobSnapshot | None = None
    ingestions: list[JobSnapshot] = Field(default_factory=list)


class ReadingGuideRequest(BaseModel):
    paper_id: str = Field(min_length=1, max_length=255)
    model_id: AnswerModelId | None = None


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paper_id: str = Field(min_length=1, max_length=255)
    question: str = Field(min_length=1, max_length=2000)
    model_id: AnswerModelId | None = None


class AnswerModelOption(BaseModel):
    id: AnswerModelId
    label: str


class QuestionResponse(BaseModel):
    answer_id: str
    paper_id: str
    answer: dict[str, Any]


class IngestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    discovery_job_id: str = Field(min_length=32, max_length=32)
    paper_ids: list[str] = Field(min_length=1, max_length=20)
    download_engine: Literal["academic_oa", "auto", "arxiv", "openalex", "crossref", "scholar"] = "academic_oa"
    download_timeout: int = Field(default=30, ge=10, le=300)

    @field_validator("paper_ids")
    @classmethod
    def unique_ids(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values]
        if any(not value or len(value) > 255 for value in cleaned) or len(set(cleaned)) != len(cleaned):
            raise ValueError("paper_ids must be distinct non-empty IDs of at most 255 characters")
        return cleaned


class MultiPaperQuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paper_ids: list[str] = Field(min_length=2, max_length=5)
    question: str = Field(min_length=1, max_length=2000)
    model_id: AnswerModelId | None = None

    @field_validator("paper_ids")
    @classmethod
    def unique_ids(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values]
        if any(not value or len(value) > 255 for value in cleaned) or len(set(cleaned)) != len(cleaned):
            raise ValueError("paper_ids must be distinct non-empty IDs of at most 255 characters")
        return cleaned


class MultiPaperQuestionResponse(BaseModel):
    answer_id: str
    paper_ids: list[str]
    answer: dict[str, Any]


class PaperSummary(BaseModel):
    paper_id: str
    title: str
    authors: list[str]
    doi: str | None = None
    venue: str = ""
    year: int | None
    availability: str
    embedding_status: str
    source: str = "discovered"
    has_pdf: bool = False


class CollectionNameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=100)


class CollectionPaperRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    paper_id: str = Field(min_length=1, max_length=255)


class ConversationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paper_ids: list[str] = Field(min_length=1, max_length=5)
    title: str | None = Field(default=None, max_length=200)
    auto_title: bool = False

    @field_validator("paper_ids")
    @classmethod
    def unique_ids(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values]
        if any(not value or len(value) > 255 for value in cleaned) or len(set(cleaned)) != len(cleaned):
            raise ValueError("paper_ids must be distinct non-empty IDs of at most 255 characters")
        return cleaned


class ConversationRename(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=200)


class ConversationPaperActivity(BaseModel):
    paper_ids: list[str] = Field(min_length=1, max_length=500)


class ConversationMessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    answer_mode: AnswerMode = "standard"
    single_paper_supplement: bool | None = None
    model_id: AnswerModelId | None = None

    @field_validator("question")
    @classmethod
    def clean_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        return value


class ConversationSummary(BaseModel):
    conversation_id: str
    title: str
    paper_ids: list[str]
    turn_count: int
    active_turn_id: str | None
    created_at: datetime
    updated_at: datetime
    last_question_at: datetime | None = None


class ConversationTurn(BaseModel):
    turn_id: str
    turn_number: int
    status: Literal["generating", "completed", "failed", "cancelled", "interrupted"]
    question: str
    retrieval_question: str | None
    answer: dict[str, Any] | None
    context: dict[str, Any]
    error: str | None
    created_at: datetime


class ConversationDetail(ConversationSummary):
    has_older: bool
    turns: list[ConversationTurn]
