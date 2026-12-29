"""FastAPI entry point for the durable M2 research workflow."""
from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
from typing import Any, Callable, TypeVar

import anyio
import pymupdf as fitz
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from hashlib import sha256
from pydantic import BaseModel, ValidationError
from uuid import uuid4
from starlette.concurrency import run_in_threadpool
from starlette.responses import StreamingResponse
from sqlalchemy import func, select, text

from app.api.schemas import (
    IngestionRequest, JobListItem, JobSnapshot, MultiPaperQuestionRequest,
    MultiPaperQuestionResponse, PaperSummary, QuestionRequest, QuestionResponse,
    ResearchOptions, ConversationCreate, ConversationMessageRequest,
    ConversationSummary, ConversationDetail, ConversationRename, ConversationPaperActivity,
    CollectionNameRequest, CollectionPaperRequest,
    PdfPreviewRequest, AnswerModelOption, ReadingGuideRequest, ResearchJobView, SearchHistoryPage,
)
from app.config import AnswerModelUnavailableError, ModelSettings, ResearchModelId, configured_answer_models
from app.research.search.config import search_api_keys
from app.research.search.tools.acl_anthology import index_path as acl_anthology_index_path
from app.services.jobs import HistoryCleanupError, JobBusyError, ResearchJobRunner
from app.services.research_models import (
    ResearchModelCatalog, ResearchModelCheck, ResearchModelConfig, ResearchModelError,
    ResearchModelList, ResearchModelListRequest, ResearchModels,
)
from app.services.ingestions import IngestionConflictError, IngestionJobService
from app.services.questions import QuestionService, PaperIndexUnavailableError
from app.services.conversations import ConversationService, ConversationBusyError
from app.services.library import PaperLibraryService, LibraryConflictError
from rag_reader.errors import IndexCompatibilityError, RAGError, RAGRetrievalError
from rag_reader.config import RAGSettings
from rag_reader.extractor import PaperKnowledgeParseError
from rag_reader.llm_client import DeepSeekNetworkError, DeepSeekTimeoutError
from rag_reader.schema import PaperKnowledge
from rag_reader.store_factory import milvus_index_scope
from app.services.index_audit import IndexAudit, inspect_index
from app.papers.database import DatabaseManager
from app.storage.database_config import data_root as resolve_data_root, database_url as resolve_database_url
from app.papers.models import PaperModel, PaperFileModel
from app.papers.pdf_preview import render_cited_page
import app.storage.models  # noqa: F401 - register M2 ORM tables

logger = logging.getLogger(__name__)
_PrivateModelRequest = TypeVar("_PrivateModelRequest", bound=BaseModel)


async def _read_private_model_request(request: Request, schema: type[_PrivateModelRequest]) -> _PrivateModelRequest:
    # FastAPI's default validation errors can include the rejected body.
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        raise HTTPException(status_code=415, detail="模型配置需要 JSON 请求。")
    body = await request.body()
    if len(body) > 16_384:
        raise HTTPException(status_code=413, detail="模型配置过长。")
    try:
        return schema.model_validate_json(body)
    except ValidationError:
        raise HTTPException(status_code=422, detail="模型配置格式有误，请检查后重试。") from None


async def _maintain_research_models(registry: ResearchModels) -> None:
    while True:
        await anyio.sleep(3600)
        try:
            await anyio.to_thread.run_sync(registry.refresh_configured_model_lists, abandon_on_cancel=True)
        except Exception as exc:
            logger.warning("刷新检索模型目录失败：%s", type(exc).__name__)


def _database_name(database: DatabaseManager) -> str:
    name = database.engine.url.database or ""
    return Path(name).name if database.engine.url.get_backend_name() == "sqlite" else name


def create_app(
    *,
    database_url: str | None = None,
    data_root: str | Path | None = None,
    workflow_factory: Callable[[ResearchOptions], Any] | None = None,
    question_service: Any | None = None,
    ingestion_dispatcher: Callable[[str], None] | None = None,
) -> FastAPI:
    root = resolve_data_root(data_root)
    database = DatabaseManager(resolve_database_url(database_url, root=root))
    runner = ResearchJobRunner(database, root, workflow_factory=workflow_factory)
    ingestions = IngestionJobService(database, root, dispatch=ingestion_dispatcher)
    questions = question_service or QuestionService(database, root)
    conversations = ConversationService(database, questions)
    library = PaperLibraryService(database, root, ingestions)

    async def check_index():
        while True:
            try:
                app.state.index_audit = await anyio.to_thread.run_sync(
                    inspect_index, database, abandon_on_cancel=True)
            except Exception:
                logger.exception("Index diagnostic unavailable")
                app.state.index_audit = IndexAudit("暂时无法核对索引，历史对话仍可查看。")
            if not app.state.index_audit.warning:
                return
            logger.warning("%s", app.state.index_audit.warning)
            await anyio.sleep(60)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        root.mkdir(parents=True, exist_ok=True)
        try:
            with database.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            runner.store.mark_interrupted()
            logger.info("ScholarTrace database ready: backend=%s name=%s",
                        database.engine.url.get_backend_name(), _database_name(database))
        except Exception as exc:
            raise RuntimeError("M2 database is unavailable or not migrated; run `python -m alembic upgrade head`") from exc
        try:
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(_maintain_research_models, runner.research_models)
                tasks.start_soon(check_index)
                try:
                    yield
                finally:
                    tasks.cancel_scope.cancel()
        finally:
            database.dispose()

    app = FastAPI(title="ScholarTrace Research API", version="4.2.0", lifespan=lifespan)
    app.state.database = database
    app.state.index_audit = IndexAudit()
    app.state.runner = runner
    app.state.ingestions = ingestions
    app.state.questions = questions
    app.state.conversations = conversations
    app.state.library = library
    app.state.data_root = root

    @app.exception_handler(IndexCompatibilityError)
    async def index_conflict(request: Request, exc: IndexCompatibilityError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc), "code": exc.code})

    @app.exception_handler(RAGRetrievalError)
    async def index_unavailable(request: Request, exc: RAGRetrievalError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc), "code": exc.code})

    @app.get("/api/v1/health")
    def health() -> dict[str, bool | str]:
        with database.engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        keys = search_api_keys()
        return {
            "connected": True,
            "index_warning": app.state.index_audit.warning,
            "database": True,
            "database_backend": database.engine.url.get_backend_name(),
            "database_name": _database_name(database),
            "deepseek": bool(ModelSettings.from_env().api_key.get_secret_value()),
            "serpapi": bool(keys["serpapi"]),
            "openalex": bool(keys["openalex"]),
            "pubmed": bool(keys["pubmed"]),
            "acl_anthology": acl_anthology_index_path().is_file(),
            "semantic_scholar": bool(keys["semantic_scholar"]),
        }

    @app.post("/api/v1/jobs", response_model=JobSnapshot, status_code=202)
    def start_job(options: ResearchOptions) -> JobSnapshot:
        try:
            return runner.start(options)
        except JobBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ResearchModelError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except (OSError, RuntimeError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/v1/research-models", response_model=ResearchModelCatalog)
    def list_research_models() -> ResearchModelCatalog:
        try:
            return runner.research_models.catalog()
        except ResearchModelError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None

    @app.post("/api/v1/research-models/{model_id}/check", response_model=ResearchModelCheck)
    def check_research_model(model_id: ResearchModelId) -> ResearchModelCheck:
        return runner.research_models.check(model_id)

    @app.post("/api/v1/research-models/{model_id}/available-models", response_model=ResearchModelList)
    async def list_available_research_models(model_id: ResearchModelId, request: Request) -> ResearchModelList:
        options = await _read_private_model_request(request, ResearchModelListRequest)
        try:
            return await run_in_threadpool(runner.research_models.available_models, model_id, options)
        except ResearchModelError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.put("/api/v1/research-models/{model_id}", response_model=ResearchModelCheck)
    async def save_research_model(model_id: ResearchModelId, request: Request) -> ResearchModelCheck:
        config = await _read_private_model_request(request, ResearchModelConfig)
        try:
            return await run_in_threadpool(runner.research_models.save, model_id, config)
        except ResearchModelError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except OSError:
            raise HTTPException(status_code=503, detail="本机模型配置暂时无法保存。") from None

    @app.get("/api/v1/jobs", response_model=list[JobListItem])
    def list_jobs(limit: int = 20) -> list[JobListItem]:
        if not 1 <= limit <= 100:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 100")
        return runner.store.list_recent(limit)

    @app.get("/api/v1/search-history", response_model=SearchHistoryPage)
    def search_history(limit: int = Query(default=15, ge=1, le=100), offset: int = Query(default=0, ge=0)):
        return runner.store.search_history(limit, offset)

    @app.delete("/api/v1/search-history/{job_id}", status_code=204)
    def delete_search_history(job_id: str) -> Response:
        try:
            runner.store.delete_search_history(job_id, root / "search_graph.sqlite3")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="找不到这条搜索记录。") from exc
        except JobBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except HistoryCleanupError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return Response(status_code=204)

    @app.get("/api/v1/jobs/{job_id}/view", response_model=ResearchJobView)
    def research_view(job_id: str):
        try:
            return runner.store.research_view(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="找不到这条搜索记录。") from exc

    @app.get("/api/v1/jobs/{job_id}", response_model=JobSnapshot)
    def get_job(job_id: str) -> JobSnapshot:
        try:
            return runner.store.get(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc

    @app.post("/api/v1/jobs/{job_id}/cancel", response_model=JobSnapshot)
    def cancel_job(job_id: str) -> JobSnapshot:
        try:
            snapshot = runner.store.get(job_id)
            return ingestions.cancel(job_id) if snapshot.job_type == "ingestion" else runner.cancel(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc

    @app.post("/api/v1/ingestions", response_model=JobSnapshot, status_code=202)
    def start_ingestion(request: IngestionRequest) -> JobSnapshot:
        try:
            return ingestions.create(request)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="discovery job not found") from exc
        except IngestionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/v1/ingestions/{job_id}/retry", response_model=JobSnapshot, status_code=202)
    def retry_ingestion(job_id: str) -> JobSnapshot:
        try:
            return ingestions.retry(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="ingestion job not found") from exc
        except IngestionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/v1/papers", response_model=list[PaperSummary])
    def list_papers(limit: int = 100, offset: int = Query(default=0, ge=0),
                    recent_first: bool = False) -> list[PaperSummary]:
        if not 1 <= limit <= 500:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 500")
        settings = RAGSettings.from_env()
        scope = milvus_index_scope(settings) + ":" if settings.vector_backend == "milvus" else None
        with database.get_session() as session:
            statement = select(PaperModel)
            if recent_first:
                # Use the first PDF registration, so rebuilding an index doesn't reorder the library.
                registration = select(func.min(PaperFileModel.id)).where(
                    PaperFileModel.paper_id == PaperModel.paper_id, PaperFileModel.file_type == "pdf",
                ).scalar_subquery()
                statement = statement.order_by(registration.desc())
            else:
                statement = statement.order_by(PaperModel.rank_score.desc())
            rows = session.scalars(statement.order_by(PaperModel.paper_id).offset(offset).limit(limit)).all()
            files = session.scalars(select(PaperFileModel).where(
                PaperFileModel.file_type == "pdf", PaperFileModel.paper_id.in_([row.paper_id for row in rows]),
            )).all()
            pdf_ids = {item.paper_id for item in files
                       if item.status.casefold() in {"available", "uploaded", "downloaded", "completed", "success"}
                       and Path(item.file_path).is_file()}
            return [PaperSummary(
                paper_id=row.paper_id,
                title=row.title,
                authors=row.authors or [],
                doi=row.doi,
                venue=row.venue or "",
                year=row.year,
                availability=row.availability,
                source="uploaded" if row.paper_id.startswith("upload:") else "discovered",
                has_pdf=row.paper_id in pdf_ids,
                embedding_status=(
                    "REINDEX_REQUIRED"
                    if scope and row.embedding_status.casefold() == "completed"
                    and (not (row.index_signature or "").startswith(scope)
                         or row.paper_id in app.state.index_audit.unavailable)
                    else row.embedding_status
                ),
            ) for row in rows]

    @app.post("/api/v1/papers/upload", status_code=202)
    async def upload_paper(file: UploadFile = File(...), title: str | None = Form(default=None),
                           collection_id: str | None = Form(default=None),
                           recovery_job_id: str | None = Form(default=None),
                           paper_id: str | None = Form(default=None)) -> dict[str, Any]:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(422, "请选择 PDF 文件。")
        chosen_title = (title or Path(file.filename).stem).strip()
        if not 1 <= len(chosen_title) <= 500:
            raise HTTPException(422, "论文标题长度须为 1–500 个字符。")
        upload_dir = root / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        temporary = upload_dir / f".{uuid4().hex}.part.pdf"
        digest = sha256()
        total = 0
        try:
            with temporary.open("xb") as output:
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > 50 * 1024 * 1024:
                        raise HTTPException(413, "PDF 不能超过 50 MB。")
                    digest.update(chunk)
                    output.write(chunk)
            if total < 8:
                raise HTTPException(422, "PDF 文件为空或损坏。")
            with temporary.open("rb") as input_file:
                if input_file.read(5) != b"%PDF-":
                    raise HTTPException(422, "文件内容不是 PDF。")
            import fitz
            try:
                with fitz.open(temporary) as document:
                    if document.is_encrypted or document.page_count < 1:
                        raise ValueError("encrypted or empty PDF")
            except Exception as exc:
                raise HTTPException(422, "PDF 无法读取、已加密或没有页面。") from exc
            try:
                paper_id, job_id = library.register_upload(temporary, digest.hexdigest(),
                                                            chosen_title, collection_id,
                                                            paper_id.strip() if paper_id else None,
                                                            recovery_job_id=recovery_job_id)
            except KeyError as exc:
                raise HTTPException(404, "论文集合不存在。") from exc
            except LibraryConflictError as exc:
                raise HTTPException(409, str(exc)) from exc
            return {"paper_id": paper_id, "ingestion_job_id": job_id,
                    "status": "queued" if job_id else "already_indexed"}
        finally:
            temporary.unlink(missing_ok=True)
            await file.close()

    @app.get("/api/v1/papers/{paper_id}/pdf")
    def get_paper_pdf(paper_id: str) -> FileResponse:
        try:
            return FileResponse(library.pdf_path(paper_id), media_type="application/pdf",
                                filename="paper.pdf", content_disposition_type="inline")
        except KeyError as exc:
            raise HTTPException(404, "论文不存在。") from exc
        except FileNotFoundError as exc:
            raise HTTPException(404, "本地 PDF 不可用。") from exc

    @app.get("/api/v1/pdf")
    def get_pdf_by_id(paper_id: str = Query(min_length=1, max_length=512)) -> FileResponse:
        # A DOI may contain '/', which cannot safely occupy one path segment.
        return get_paper_pdf(paper_id)

    @app.post("/api/v1/pdf/preview")
    def preview_paper_pdf(body: PdfPreviewRequest) -> Response:
        try:
            image, matches = render_cited_page(library.pdf_path(body.paper_id), body.page, body.excerpt)
        except KeyError as exc:
            raise HTTPException(404, "论文不存在。") from exc
        except FileNotFoundError as exc:
            raise HTTPException(404, "本地 PDF 不可用。") from exc
        except (ValueError, fitz.FileDataError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return Response(image, media_type="image/png", headers={
            "X-Highlight-Count": str(matches),
            "Cache-Control": "no-store",
        })

    @app.post("/api/v1/papers/{paper_id:path}/reindex", status_code=202)
    def reindex_paper(paper_id: str) -> dict[str, str]:
        try:
            return {"ingestion_job_id": library.reindex(paper_id)}
        except KeyError as exc:
            raise HTTPException(404, "论文不存在。") from exc
        except LibraryConflictError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.delete("/api/v1/papers/{paper_id}", status_code=204)
    def delete_paper(paper_id: str) -> Response:
        try:
            library.delete_uploaded(paper_id)
            return Response(status_code=204)
        except KeyError as exc:
            raise HTTPException(404, "论文不存在。") from exc
        except LibraryConflictError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/v1/collections")
    def list_collections() -> list[dict[str, Any]]:
        return library.collections()

    @app.post("/api/v1/collections", status_code=201)
    def create_collection(body: CollectionNameRequest) -> dict[str, Any]:
        return library.create_collection(body.name)

    @app.get("/api/v1/collections/{collection_id}")
    def get_collection(collection_id: str) -> dict[str, Any]:
        try:
            return library.get_collection(collection_id)
        except KeyError as exc:
            raise HTTPException(404, "论文集合不存在。") from exc

    @app.patch("/api/v1/collections/{collection_id}")
    def rename_collection(collection_id: str, body: CollectionNameRequest) -> dict[str, Any]:
        try:
            return library.rename_collection(collection_id, body.name)
        except KeyError as exc:
            raise HTTPException(404, "论文集合不存在。") from exc

    @app.delete("/api/v1/collections/{collection_id}", status_code=204)
    def delete_collection(collection_id: str) -> Response:
        try:
            library.delete_collection(collection_id)
            return Response(status_code=204)
        except KeyError as exc:
            raise HTTPException(404, "论文集合不存在。") from exc

    @app.post("/api/v1/collections/{collection_id}/papers")
    def add_collection_paper(collection_id: str, body: CollectionPaperRequest) -> dict[str, Any]:
        try:
            return library.add_paper(collection_id, body.paper_id)
        except KeyError as exc:
            raise HTTPException(404, "论文集合或论文不存在。") from exc

    @app.delete("/api/v1/collections/{collection_id}/papers/{paper_id:path}")
    def remove_collection_paper(collection_id: str, paper_id: str) -> dict[str, Any]:
        try:
            return library.remove_paper(collection_id, paper_id)
        except KeyError as exc:
            raise HTTPException(404, "论文集合不存在。") from exc

    @app.get("/api/v1/answer-models", response_model=list[AnswerModelOption])
    def list_answer_models() -> list[AnswerModelOption]:
        try:
            return [AnswerModelOption(id=profile.id, label=profile.label)
                    for profile in configured_answer_models().values()]
        except AnswerModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/v1/reading-guide", response_model=PaperKnowledge | None)
    def stored_reading_guide(paper_id: str = Query(min_length=1, max_length=255)) -> PaperKnowledge | None:
        return questions.stored_reading_guide(paper_id)

    @app.post("/api/v1/reading-guide", response_model=PaperKnowledge)
    def reading_guide(body: ReadingGuideRequest) -> PaperKnowledge:
        try:
            return questions.reading_guide(body.paper_id, model_id=body.model_id)
        except AnswerModelUnavailableError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="找不到这篇论文。") from exc
        except PaperIndexUnavailableError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except DeepSeekNetworkError as exc:
            raise HTTPException(502, "无法连接导读模型。如果选择了本机千问，请启动千问服务后重试。") from exc
        except DeepSeekTimeoutError as exc:
            raise HTTPException(504, "生成论文导读超时，请重试或更换导读模型。") from exc
        except PaperKnowledgeParseError as exc:
            raise HTTPException(502, "模型返回的导读内容无法解析，请重试或更换导读模型。") from exc
        except RAGError as exc:
            raise HTTPException(status_code=502, detail="生成论文导读失败，请检查回答模型服务。") from exc

    @app.post("/api/v1/questions", response_model=QuestionResponse)
    def ask_question(request: QuestionRequest) -> QuestionResponse:
        try:
            options = {"model_id": request.model_id} if request.model_id else {}
            answer_id, answer = questions.ask(request.paper_id, request.question, **options)
        except AnswerModelUnavailableError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="paper not found") from exc
        except PaperIndexUnavailableError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except RAGError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return QuestionResponse(answer_id=answer_id, paper_id=request.paper_id, answer=answer)

    @app.post("/api/v1/questions/multi", response_model=MultiPaperQuestionResponse)
    def ask_multiple_questions(request: MultiPaperQuestionRequest) -> MultiPaperQuestionResponse:
        try:
            options = {"model_id": request.model_id} if request.model_id else {}
            answer_id, answer = questions.ask_many(request.paper_ids, request.question, **options)
        except AnswerModelUnavailableError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"paper not found: {exc}") from exc
        except PaperIndexUnavailableError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return MultiPaperQuestionResponse(answer_id=answer_id, paper_ids=request.paper_ids, answer=answer)

    @app.get("/api/v1/answers/{answer_id}/evidence", response_model=list[dict[str, Any]])
    def get_evidence(answer_id: str) -> list[dict[str, Any]]:
        try:
            return questions.evidence(answer_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="answer not found") from exc

    @app.get("/api/v1/answers/{answer_id}/export")
    def export_answer(answer_id: str) -> Response:
        try:
            report = questions.export(answer_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="answer not found") from exc
        return Response(content=report, media_type="text/markdown; charset=utf-8")

    @app.post("/api/v1/conversations", status_code=201, response_model=ConversationSummary)
    def create_conversation(body: ConversationCreate) -> dict[str, Any]:
        try:
            return conversations.create(body.paper_ids, body.title, auto_title=body.auto_title)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="paper not found") from exc
        except PaperIndexUnavailableError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/v1/conversations", response_model=list[ConversationSummary])
    def list_conversations(paper_id: list[str] | None = Query(default=None),
                           limit: int = Query(default=20, ge=1, le=100), offset: int = Query(default=0, ge=0)):
        return conversations.recent(paper_id, limit, offset=offset)

    @app.post("/api/v1/conversations/paper-activity", response_model=dict[str, str])
    def conversation_paper_activity(body: ConversationPaperActivity) -> dict[str, str]:
        return conversations.paper_activity(body.paper_ids)

    @app.get("/api/v1/conversations/{conversation_id}", response_model=ConversationDetail)
    def get_conversation(conversation_id: str, limit: int = Query(default=50, ge=1, le=100),
                         before: int | None = Query(default=None, ge=1)):
        try:
            return conversations.get(conversation_id, limit=limit, before=before)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="conversation not found") from exc

    @app.patch("/api/v1/conversations/{conversation_id}", response_model=ConversationSummary)
    def rename_conversation(conversation_id: str, body: ConversationRename) -> dict[str, Any]:
        try:
            return conversations.rename(conversation_id, body.title)
        except KeyError as exc:
            raise HTTPException(404, "对话不存在。") from exc

    @app.delete("/api/v1/conversations/{conversation_id}", status_code=204)
    def delete_conversation(conversation_id: str) -> Response:
        try:
            conversations.delete(conversation_id)
        except KeyError as exc:
            raise HTTPException(404, "对话不存在。") from exc
        except ConversationBusyError as exc:
            raise HTTPException(409, str(exc)) from exc
        return Response(status_code=204)

    @app.post("/api/v1/conversations/{conversation_id}/messages/stream", response_class=StreamingResponse, responses={
        200: {"description": "meta/status/delta/done/error SSE events; only done confirms persistence",
              "content": {"text/event-stream": {"schema": {"type": "string"}}}},
        409: {"description": "Conversation busy or paper index unavailable"},
        422: {"description": "Invalid message or unavailable answer model"},
    })
    async def stream_conversation(conversation_id: str, body: ConversationMessageRequest,
                                  request: Request):
        try:
            turn = await run_in_threadpool(conversations.begin, conversation_id, body.question,
                                           answer_mode=body.answer_mode, model_id=body.model_id,
                                           single_paper_supplement=body.single_paper_supplement)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="conversation or paper not found") from exc
        except (ConversationBusyError, PaperIndexUnavailableError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except AnswerModelUnavailableError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        iterator = conversations.stream(turn)

        async def events():
            finished = False
            try:
                while True:
                    event = await run_in_threadpool(_next_event, iterator)
                    if event is None or await request.is_disconnected():
                        break
                    if event["event"] == "done":
                        finished = True
                    yield _sse(event)
            except Exception as exc:
                logging.getLogger(__name__).exception("Conversation stream failed: %s", turn.turn_id)
                message = str(exc) if isinstance(exc, (RAGError, ConversationBusyError,
                                                       AnswerModelUnavailableError)) else "生成失败，请重试。"
                yield _sse({"event": "error", "data": {
                    "turn_id": turn.turn_id, "message": message, "retryable": True,
                }})
            finally:
                # Starlette cancels response tasks on disconnect. Shield cleanup so an abandoned
                # response cannot leave the conversation locked or enter successful history.
                with anyio.CancelScope(shield=True):
                    await run_in_threadpool(iterator.close)
                    if not finished:
                        await run_in_threadpool(conversations.fail, turn, "cancelled", "连接已断开，本轮未完成。")

        return StreamingResponse(events(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
        })

    return app


def _next_event(iterator):
    return next(iterator, None)


def _sse(event):
    return f"event: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"


app = create_app()
