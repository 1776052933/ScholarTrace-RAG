"""Durable M2 job execution around the existing domain workflow."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
import logging
import re
import sqlite3
from pathlib import Path
from threading import Event, Lock, Thread, get_ident
from typing import Any, Callable
from uuid import uuid4

from pydantic import ValidationError
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.api.schemas import JobListItem, JobSnapshot, ResearchJobView, ResearchOptions, SearchHistoryPage
from app.config import ModelSettings
from app.services.research_models import ResearchModels, SelectedResearchModel
from app.storage.models import ResearchJobModel, utc_now
from observability.tracing import flush_traces, trace_span
from app.papers.database import DatabaseManager


_STAGE_PROGRESS = {
    "query_understanding": 8,
    "query_decomposition": 18,
    "search_agent": 32,
    "citation_tracking": 47,
    "ranking_agent": 85,
}
_ACTIVE = {"queued", "running", "cancelling"}
_SECRET_PATTERN = re.compile(r"(?i)(\b(?:api[_-]?key|token|secret)\s*[=:]\s*)[^\s,;]+|\bsk-[A-Za-z0-9_-]{12,}\b")

# Leave large result and log documents out of the list query.
_JOB_SUMMARIES = select(
    ResearchJobModel.job_id, ResearchJobModel.job_type, ResearchJobModel.query,
    ResearchJobModel.status, ResearchJobModel.stage, ResearchJobModel.progress,
    ResearchJobModel.error, ResearchJobModel.retryable, ResearchJobModel.created_at,
    ResearchJobModel.updated_at, ResearchJobModel.started_at, ResearchJobModel.finished_at,
)
_JOB_ORDER = (ResearchJobModel.created_at.desc(), ResearchJobModel.job_id.desc())


def _safe_message(value: str, secret: str = "") -> str:
    text = str(value).replace(secret, "[REDACTED]") if secret else str(value)
    return _SECRET_PATTERN.sub(lambda match: (match.group(1) or "") + "[REDACTED]", text)


def _limit_ranked_papers(result: dict[str, Any], limit: int) -> dict[str, Any]:
    """Limit final candidates while retaining the discovery-stage counts and data."""
    stages = result.get("stages") or {}
    ranking_stage = stages.get("ranking_agent") or {}
    ranking = ranking_stage.get("result") or {}
    papers = ranking.get("papers") or []
    if len(papers) <= limit:
        return result

    kept = papers[:limit]
    omitted_ids = {paper["paper_id"] for paper in papers[limit:]}
    limited = {**ranking, "papers": kept, "total": len(kept)}
    if "scores" in ranking:
        limited["scores"] = {key: value for key, value in ranking["scores"].items() if key not in omitted_ids}
    if "graph_points" in ranking:
        limited["graph_points"] = [point for point in ranking["graph_points"] if point["paper_id"] not in omitted_ids]
    if "graph_edges" in ranking:
        limited["graph_edges"] = [
            edge for edge in ranking["graph_edges"]
            if not omitted_ids.intersection((edge["source_id"], edge["target_id"]))
        ]
    return {**result, "stages": {**stages, "ranking_agent": {**ranking_stage, "result": limited}}}


class JobBusyError(RuntimeError):
    """The single-process M2 executor is already running a research job."""


class HistoryCleanupError(RuntimeError):
    """The per-search checkpoint could not be removed."""


def lock_job(session: Session, job_id: str) -> ResearchJobModel | None:
    # SQLite needs a write transaction before reading state for an update.
    if session.get_bind().dialect.name == "sqlite":
        session.connection().exec_driver_sql("BEGIN IMMEDIATE")
    return session.get(ResearchJobModel, job_id, with_for_update=True)


def _related_ingestions(job_id: str):
    return select(ResearchJobModel).where(
        ResearchJobModel.job_type == "ingestion",
        ResearchJobModel.options["discovery_job_id"].as_string() == job_id,
    )


class JobStore:
    def __init__(self, database: DatabaseManager) -> None:
        self.database = database

    def create(self, options: ResearchOptions) -> JobSnapshot:
        job_id = uuid4().hex
        with self.database.get_session() as session:
            row = ResearchJobModel(
                job_id=job_id,
                query=options.query,
                options=options.model_dump(mode="json"),
                job_type="research",
                status="queued",
                progress=0,
                logs=[],
                retryable=False,
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            return self._snapshot(row)

    def get(self, job_id: str) -> JobSnapshot:
        with self.database.get_session() as session:
            row = session.get(ResearchJobModel, job_id)
            if row is None:
                raise KeyError(job_id)
            return self._snapshot(row)

    def research_view(self, job_id: str) -> ResearchJobView:
        with self.database.get_session() as session:
            row = session.get(ResearchJobModel, job_id)
            if row is None or row.job_type != "research" or row.options.get("source") == "local_library":
                raise KeyError(job_id)
            try:
                # Archived searches may contain settings for the retired automatic ingestion mode.
                options = ResearchOptions.model_validate({
                    field: value for field, value in row.options.items()
                    if field in ResearchOptions.model_fields
                })
            except ValidationError:
                options = None  # Older results stay readable even if their input schema changed.
            related = session.scalars(_related_ingestions(job_id).order_by(*_JOB_ORDER))
            ingestions = [self._snapshot(ingestion) for ingestion in related]
            return ResearchJobView(
                job=self._snapshot(row), options=options,
                ingestion=ingestions[0] if ingestions else None, ingestions=ingestions,
            )

    def delete_search_history(self, job_id: str, checkpoint_path: Path) -> None:
        with self.database.get_session() as session:
            row = lock_job(session, job_id)
            if row is None or row.job_type != "research" or row.options.get("source") == "local_library":
                raise KeyError(job_id)
            if row.status in _ACTIVE:
                raise JobBusyError("检索仍在进行，请等任务结束后再删除。")
            search = ((row.result or {}).get("stages") or {}).get("search_agent") or {}
            search_result = search.get("result")
            if not isinstance(search_result, Mapping):
                raise KeyError(job_id)

            ingestions = session.scalars(_related_ingestions(job_id).with_for_update()).all()
            if any(job.status in _ACTIVE for job in ingestions):
                raise JobBusyError("这条记录还有入库任务正在处理，请等任务结束或取消入库后再删除。")

            thread_id = search_result.get("graph_thread_id")
            if isinstance(thread_id, str) and thread_id and checkpoint_path.is_file():
                from langgraph.checkpoint.sqlite import SqliteSaver

                try:
                    with SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
                        saver.delete_thread(thread_id)
                except sqlite3.Error as exc:
                    raise HistoryCleanupError("暂时无法清理这次检索的中间状态，请稍后重试。") from exc
            for job in ingestions:
                session.delete(job)
            session.delete(row)
            session.commit()

    def list_recent(self, limit: int = 20) -> list[JobListItem]:
        with self.database.get_session() as session:
            rows = session.execute(_JOB_SUMMARIES.order_by(*_JOB_ORDER).limit(limit)).all()
            return [self._list_item(row) for row in rows]

    def search_history(self, limit: int, offset: int) -> SearchHistoryPage:
        filters = (
            ResearchJobModel.job_type == "research",
            ResearchJobModel.status.in_(("completed", "partial_success", "failed")),
            # A saved search can be revisited even when its automatic download later failed.
            ResearchJobModel.result["stages"]["search_agent"]["result"].as_string().is_not(None),
        )
        # MySQL walks the timestamp index to avoid sorting large archived JSON rows.
        matching = select(ResearchJobModel.job_id).where(*filters).with_hint(
            ResearchJobModel.__table__, "FORCE INDEX (ix_research_jobs_created_at)", dialect_name="mysql",
        ).order_by(*_JOB_ORDER).offset(offset).limit(limit)
        with self.database.get_session() as session:
            total = session.scalar(select(func.count()).select_from(ResearchJobModel).where(*filters)) or 0
            ids = session.scalars(matching).all() if offset < total else []
            rows = session.execute(_JOB_SUMMARIES.where(ResearchJobModel.job_id.in_(ids))) if ids else []
            by_id = {row.job_id: row for row in rows}
            return SearchHistoryPage(
                items=[self._list_item(by_id[job_id]) for job_id in ids if job_id in by_id],
                total=total, has_more=offset + limit < total,
            )

    @staticmethod
    def _list_item(row: Any) -> JobListItem:
        return JobListItem(
            job_id=row.job_id,
            job_type=row.job_type,
            query=row.query,
            status=row.status,
            stage=row.stage,
            progress=row.progress,
            error=row.error,
            retryable=row.retryable,
            created_at=row.created_at,
            updated_at=row.updated_at,
            elapsed_seconds=max(0.0, ((row.finished_at or utc_now()) - (row.started_at or row.created_at)).total_seconds()),
        )

    def update(self, job_id: str, **changes: Any) -> JobSnapshot:
        with self.database.get_session() as session:
            row = session.get(ResearchJobModel, job_id)
            if row is None:
                raise KeyError(job_id)
            for name, value in changes.items():
                setattr(row, name, value)
            row.updated_at = utc_now()
            session.commit()
            session.refresh(row)
            return self._snapshot(row)

    def request_cancel(self, job_id: str) -> JobSnapshot:
        with self.database.get_session() as session:
            row = session.get(ResearchJobModel, job_id)
            if row is None:
                raise KeyError(job_id)
            if row.status in {"queued", "running"}:
                row.status = "cancelling"
                row.updated_at = utc_now()
                session.commit()
                session.refresh(row)
            return self._snapshot(row)

    def append_log(self, job_id: str, line: str) -> None:
        line = _safe_message(line)
        with self.database.get_session() as session:
            row = session.get(ResearchJobModel, job_id)
            if row is None or row.status not in _ACTIVE:
                return
            row.logs = [*(row.logs or []), line][-100:]
            for stage, percent in _STAGE_PROGRESS.items():
                if f"开始阶段：{stage}" in line:
                    row.stage = stage
                    row.progress = max(row.progress, percent)
                elif f"完成阶段：{stage}" in line:
                    row.stage = stage
                    row.progress = max(row.progress, min(percent + 8, 97))
            row.updated_at = utc_now()
            session.commit()

    def mark_interrupted(self) -> int:
        with self.database.get_session() as session:
            result = session.execute(
                update(ResearchJobModel)
                .where(ResearchJobModel.status.in_(tuple(_ACTIVE)), ResearchJobModel.job_type == "research")
                .values(status="interrupted", error="API 服务重启，运行中的任务已中断。", retryable=True, finished_at=utc_now(), updated_at=utc_now())
            )
            session.commit()
            return int(result.rowcount or 0)

    @staticmethod
    def _snapshot(row: ResearchJobModel) -> JobSnapshot:
        end = row.finished_at or utc_now()
        start = row.started_at or row.created_at
        return JobSnapshot(
            job_id=row.job_id,
            job_type=row.job_type,
            query=row.query,
            status=row.status,
            stage=row.stage,
            progress=row.progress,
            result=row.result,
            error=row.error,
            retryable=row.retryable,
            logs=row.logs or [],
            created_at=row.created_at,
            updated_at=row.updated_at,
            elapsed_seconds=max(0.0, (end - start).total_seconds()),
        )


class _StageLogHandler(logging.Handler):
    def __init__(self, store: JobStore, job_id: str, thread_id: int, secret: str = "") -> None:
        super().__init__(level=logging.INFO)
        self.store = store
        self.job_id = job_id
        self.thread_id = thread_id
        self.secret = secret

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread != self.thread_id:
            return
        try:
            self.store.append_log(self.job_id, _safe_message(record.getMessage(), self.secret))
        except Exception:
            self.handleError(record)


class ResearchJobRunner:
    """Single-process executor; the database is the source of truth for job state."""

    def __init__(
        self,
        database: DatabaseManager,
        data_root: Path,
        *,
        workflow_factory: Callable[[ResearchOptions], Any] | None = None,
    ) -> None:
        self.database = database
        self.store = JobStore(database)
        self.data_root = Path(data_root)
        self.workflow_factory = workflow_factory
        self.research_models = ResearchModels(self.data_root)
        self._events: dict[str, Event] = {}
        self._threads: dict[str, Thread] = {}
        self._lock = Lock()

    def _default_workflow(self, options: ResearchOptions, selected: SelectedResearchModel) -> Any:
        from app.services.workflow import AutoPaperWorkflow
        return AutoPaperWorkflow(
            use_query_llm=options.use_query_llm,
            max_search_rounds=options.max_search_rounds,
            checkpoint_path=self.data_root / "search_graph.sqlite3",
            enable_citation_tracking=options.enable_citation_tracking,
            model_settings=ModelSettings.from_env(),
            search_model_settings=selected.settings,
        )

    def start(self, options: ResearchOptions) -> JobSnapshot:
        with self._lock:
            if any(thread.is_alive() for thread in self._threads.values()):
                raise JobBusyError("已有研究任务正在运行，请等待完成或取消后重试。")
            selected = (
                self.research_models.select(options.research_model_id, model_name=options.research_model_name)
                if self.workflow_factory is None else None
            )
            snapshot = self.store.create(options)
            event = Event()
            thread = Thread(target=self._execute, args=(snapshot.job_id, options, event, selected), daemon=True, name=f"research-{snapshot.job_id[:8]}")
            self._events[snapshot.job_id] = event
            self._threads[snapshot.job_id] = thread
            try:
                thread.start()
            except RuntimeError as exc:
                self._events.pop(snapshot.job_id, None)
                self._threads.pop(snapshot.job_id, None)
                self.store.update(snapshot.job_id, status="failed", error=_safe_message(str(exc)), retryable=True, finished_at=utc_now())
                raise
        return self.store.get(snapshot.job_id)

    def cancel(self, job_id: str) -> JobSnapshot:
        snapshot = self.store.get(job_id)
        if snapshot.status not in _ACTIVE:
            return snapshot
        with self._lock:
            event = self._events.get(job_id)
        if event is None:
            return self.store.update(job_id, status="interrupted", error="任务执行器已失联。", retryable=True, finished_at=utc_now())
        event.set()
        return self.store.request_cancel(job_id)

    def join(self, job_id: str, timeout: float | None = None) -> None:
        with self._lock:
            thread = self._threads.get(job_id)
        if thread is not None:
            thread.join(timeout)

    def _execute(self, job_id: str, options: ResearchOptions, event: Event, selected: SelectedResearchModel | None) -> None:
        from app.services.workflow import WorkflowCancelled

        logger = logging.getLogger("auto_paper")
        logger.disabled = False
        logger.setLevel(logging.INFO)
        secret = selected.settings.api_key.get_secret_value() if selected else ""
        handler = _StageLogHandler(self.store, job_id, get_ident(), secret)
        logger.addHandler(handler)
        try:
            self.store.update(job_id, status="running", started_at=utc_now())
            if event.is_set():
                raise WorkflowCancelled("用户已取消本次检索。")
            self.data_root.mkdir(parents=True, exist_ok=True)
            with trace_span("research.job", input={"job_id": job_id}) as span:
                if selected is not None:
                    logger.info("本次检索模型：%s", selected.label)
                    workflow = self._default_workflow(options, selected)
                else:
                    workflow = self.workflow_factory(options)
                result = workflow.run(
                    options.query,
                    publication_date_from=options.publication_date_from,
                    publication_date_to=options.publication_date_to,
                    should_cancel=event.is_set,
                )
                span.update(output={"job_id": job_id,
                                    "stage_count": len(result.get("stages") or {})})
            if event.is_set():
                raise WorkflowCancelled("用户已取消本次检索。")
            if options.max_search_results is not None:
                result = _limit_ranked_papers(result, options.max_search_results)
            result = {**result, "status": "completed"}
            if selected is not None:
                result["research_model"] = {
                    "id": options.research_model_id,
                    "model": selected.settings.model,
                    "label": selected.label, "kind": selected.kind,
                }
            self.store.update(
                job_id, status="completed", stage="completed", progress=100, result=result,
                error=None, retryable=False, finished_at=utc_now(),
            )
        except WorkflowCancelled:
            self.store.update(job_id, status="cancelled", stage="cancelled", error=None, retryable=True, finished_at=utc_now())
        except Exception as exc:
            detail = _safe_message(f"{type(exc).__name__}: {exc}", secret)
            logger.error("研究任务失败：%s", detail)
            self.store.update(job_id, status="failed", stage="failed", error=detail, retryable=True, finished_at=utc_now())
        finally:
            flush_traces()
            logger.removeHandler(handler)
            with self._lock:
                self._events.pop(job_id, None)
                self._threads.pop(job_id, None)
