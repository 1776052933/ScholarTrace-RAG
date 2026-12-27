"""Durable selected-paper ingestion executed by a Celery worker.

MySQL owns the job and per-paper state. Redis only transports a job ID, so a
redelivered message cannot create duplicate work or lose a completed paper.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
from datetime import datetime, timedelta
from hashlib import sha256
import json
import logging
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any, Callable

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from app.api.schemas import IngestionRequest, JobSnapshot
from app.services.jobs import JobStore, _safe_message, lock_job
from app.services.questions import QuestionService
from app.services.research_models import ResearchModelError, SelectedResearchModel
from app.storage.models import ResearchJobModel, utc_now
from app.papers.database import DatabaseManager
from app.papers.models import PaperModel
from rag_reader.errors import IndexCompatibilityError, RAGRetrievalError


logger = logging.getLogger(__name__)
MAX_PAPER_ATTEMPTS = 3
INGESTION_PROGRESS = {"download": 0.15, "waiting_parse": 0.35, "waiting_index": 0.65, "parse": 0.45, "ingest": 0.45, "index": 0.8, "guide": 0.93}


class IngestionConflictError(ValueError):
    """The selected papers do not belong to a completed discovery job."""


class LostIngestionLease(RuntimeError):
    """Another worker now owns this redelivered job."""


class IngestionJobService:
    def __init__(
        self,
        database: DatabaseManager,
        data_root: Path,
        *,
        dispatch: Callable[[str], None] | None = None,
        literature_factory: Callable[[], Any] | None = None,
        reader_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.database = database
        self.data_root = Path(data_root)
        self.store = JobStore(database)
        self.dispatch = dispatch or self._dispatch_celery
        self.literature_factory = literature_factory or self._literature_service
        self.reader_factory = reader_factory or self._rag_reader
        self._lease_started_at = None
        self._progress_lock = Lock()

    @staticmethod
    def _dispatch_celery(job_id: str) -> None:
        from app.tasks import run_ingestion
        run_ingestion.apply_async(args=[job_id], task_id=f"ingest-{job_id}")

    def _literature_service(self) -> Any:
        from app.papers.service import LiteratureService
        return LiteratureService(self.database, create_tables=False)

    def _rag_reader(self) -> Any:
        from rag_reader.config import RAGSettings
        from rag_reader.pipeline import RAGReader
        from rag_reader.store_factory import create_vector_store
        settings = RAGSettings.from_env()
        store = create_vector_store(settings, chroma_directory=str(self.data_root / "chroma"))
        return RAGReader(vector_store=store, settings=settings)

    @staticmethod
    def preflight_index() -> None:
        from rag_reader.config import RAGSettings
        from rag_reader.store_factory import create_vector_store

        settings = RAGSettings.from_env()
        if settings.vector_backend != "milvus":
            return
        try:
            create_vector_store(settings).preflight_ingestion(model_name=settings.embedding_model)
        except IndexCompatibilityError:
            raise
        except Exception as exc:
            raise RAGRetrievalError("暂时无法检查 Milvus 索引，请确认 Milvus 已启动后重试。") from exc

    @staticmethod
    def _candidates(source: ResearchJobModel) -> dict[str, dict[str, Any]]:
        if (source.job_type != "research" or source.status not in {"completed", "partial_success", "failed"}
                or not isinstance(source.result, dict)):
            raise IngestionConflictError("请先完成候选论文检索任务。")
        ranking = (source.result.get("stages") or {}).get("ranking_agent") or {}
        papers = (ranking.get("result") or {}).get("papers") or []
        return {str(item["paper_id"]): item for item in papers
                if isinstance(item, dict) and item.get("paper_id")}

    def create(self, request: IngestionRequest, *, index_checked: bool = False,
               uploaded_digest: str | None = None) -> JobSnapshot:
        with self.database.get_session() as session:
            source = lock_job(session, request.discovery_job_id)
            if source is None:
                raise KeyError(request.discovery_job_id)
            candidates = self._candidates(source)
            if any(paper_id not in candidates for paper_id in request.paper_ids):
                raise IngestionConflictError("选择的论文不属于该检索任务的候选集。")
            rank = {paper_id: index for index, paper_id in enumerate(candidates)}
            selected = sorted(request.paper_ids, key=rank.__getitem__)
            identity = json.dumps({
                **({"uploaded_digest": uploaded_digest} if uploaded_digest else {}),
                "discovery_job_id": source.job_id,
                "paper_ids": sorted(selected),
                "download_engine": request.download_engine,
                "download_timeout": request.download_timeout,
            }, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            job_id = sha256(identity.encode("utf-8")).hexdigest()[:32]
            existing = session.get(ResearchJobModel, job_id)
            if not index_checked and (existing is None or existing.status == "queued"):
                self.preflight_index()
            if existing is None:
                row = ResearchJobModel(
                    job_id=job_id, job_type="ingestion", query=source.query,
                    options={"discovery_job_id": source.job_id, "paper_ids": selected,
                             "download_engine": request.download_engine,
                             "download_timeout": request.download_timeout},
                    status="queued", stage="queued", progress=0, logs=[], retryable=True,
                    result={"papers": [
                        {"paper_id": paper_id, "title": str(candidates[paper_id].get("title") or paper_id),
                         "status": "queued", "attempts": 0, "error": None, "chunk_count": 0}
                        for paper_id in selected]},
                )
                session.add(row)
                try:
                    session.commit()
                except IntegrityError:
                    session.rollback()
            # The deterministic key makes repeated selection requests idempotent.
        snapshot = self.store.get(job_id)
        if snapshot.status == "queued":
            self._try_dispatch(job_id)
        return self.store.get(job_id)

    def _try_dispatch(self, job_id: str) -> None:
        try:
            self.dispatch(job_id)
        except Exception as exc:
            logger.warning("Ingestion dispatch unavailable for %s: %s", job_id, type(exc).__name__)
            self.store.update(job_id, error="队列暂不可用；任务已保存，恢复后会自动补发。", retryable=True)

    def retry(self, job_id: str) -> JobSnapshot:
        with self.database.get_session() as session:
            row = lock_job(session, job_id)
            if row is None or row.job_type != "ingestion":
                raise KeyError(job_id)
            if row.status == "queued":
                self.preflight_index()
                dispatch = True
            elif row.status in {"failed", "partial_success", "interrupted", "cancelled"} and row.retryable:
                result = deepcopy(row.result or {})
                changed = False
                for item in result.get("papers") or []:
                    if item["status"] != "completed" and item.get("attempts", 0) < MAX_PAPER_ATTEMPTS:
                        item.update(status="queued", stage="queued", error=None)
                        for key in ("ingestion_started_at", "ingestion_finished_at", "elapsed_seconds"):
                            item.pop(key, None)
                        changed = True
                if not changed:
                    raise IngestionConflictError("没有可重试的论文。")
                self.preflight_index()
                row.result = result
                row.status = "queued"
                row.stage = "queued"
                row.progress = 0
                row.error = None
                row.finished_at = None
                row.updated_at = utc_now()
                session.commit()
                dispatch = True
            else:
                raise IngestionConflictError("任务尚未失败，或已达到重试次数。")
        if dispatch:
            self._try_dispatch(job_id)
        return self.store.get(job_id)

    def cancel(self, job_id: str) -> JobSnapshot:
        with self.database.get_session() as session:
            row = lock_job(session, job_id)
            if row is None or row.job_type != "ingestion":
                raise KeyError(job_id)
            if row.status == "queued":
                row.status, row.stage, row.finished_at = "cancelled", "cancelled", utc_now()
            elif row.status == "running":
                row.status = "cancelling"
            row.updated_at = utc_now()
            session.commit()
        return self.store.get(job_id)

    def _update(self, job_id: str, mutate: Callable[[ResearchJobModel, dict[str, Any]], None]) -> JobSnapshot:
        with self._progress_lock, self.database.get_session() as session:
            row = lock_job(session, job_id)
            if row is None:
                raise KeyError(job_id)
            if self._lease_started_at is not None and (
                row.started_at != self._lease_started_at or row.status not in {"running", "cancelling"}
            ):
                raise LostIngestionLease(job_id)
            result = deepcopy(row.result or {})
            mutate(row, result)
            row.result = result
            row.updated_at = utc_now()
            session.commit()
        return self.store.get(job_id)

    def _heartbeat(self, job_id: str, stop: Event) -> None:
        while not stop.wait(10):
            try:
                with self.database.get_session() as session:
                    session.execute(update(ResearchJobModel).where(
                        ResearchJobModel.job_id == job_id,
                        ResearchJobModel.started_at == self._lease_started_at,
                        ResearchJobModel.status.in_(("running", "cancelling")),
                    ).values(updated_at=utc_now()))
                    session.commit()
            except Exception:
                logger.exception("Ingestion heartbeat failed for %s", job_id)

    def execute(self, job_id: str) -> JobSnapshot:
        # MySQL DATETIME columns do not retain fractional seconds by default.
        # Use the stored precision for the worker lease and heartbeat predicate.
        claimed_at = utc_now().replace(microsecond=0)
        with self.database.get_session() as session:
            claimed = session.execute(update(ResearchJobModel).where(
                ResearchJobModel.job_id == job_id,
                ResearchJobModel.job_type == "ingestion",
                ResearchJobModel.status == "queued",
            ).values(status="running", stage="starting", started_at=claimed_at, updated_at=claimed_at))
            session.commit()
            if claimed.rowcount != 1:
                return self.store.get(job_id)
        self._lease_started_at = claimed_at
        stop = Event()
        heartbeat = Thread(target=self._heartbeat, args=(job_id, stop), daemon=True)
        heartbeat.start()
        try:
            options = self._options(job_id)
            source, scores, force_reindex = self._source_candidates(options["discovery_job_id"])
            snapshot = self.store.get(job_id)
            paper_states = {item["paper_id"]: item for item in (snapshot.result or {})["papers"]}
            pending_ids = [paper_id for paper_id in options["paper_ids"]
                           if paper_states[paper_id]["status"] != "completed"
                           and paper_states[paper_id].get("attempts", 0) < MAX_PAPER_ATTEMPTS]
            if snapshot.status == "cancelling" or not pending_ids:
                return self._finish(job_id)
            guides = QuestionService(self.database, self.data_root)
            profile, guide_error = None, None
            try:
                profile = guides.research_guide_profile(options["discovery_job_id"])
            except ResearchModelError as exc:
                guide_error = str(exc)
            reader = self.reader_factory()
            if not force_reindex:
                reusable = self._indexed_papers(reader, pending_ids)
                if reusable:
                    for paper_id in pending_ids:
                        if paper_id in reusable:
                            self._complete_paper(job_id, paper_id, guides, profile, guide_error,
                                                 stage="completed", reused=True)
                        if self.store.get(job_id).status == "cancelling":
                            return self._finish(job_id)
                    pending_ids = [paper_id for paper_id in pending_ids if paper_id not in reusable]
                    if not pending_ids or self.store.get(job_id).status == "cancelling":
                        return self._finish(job_id)
            preflight = getattr(reader, "preflight_ingestion", None)
            if callable(preflight):
                preflight()
            self._process_papers(job_id, pending_ids, source, scores, options, reader,
                                 guides, profile, guide_error)
            return self._finish(job_id)
        except LostIngestionLease:
            return self.store.get(job_id)
        except Exception as exc:
            logger.exception("Ingestion job failed: %s", job_id)
            return self._update(job_id, lambda row, result: self._fail_job(row, result, exc))
        finally:
            stop.set()
            heartbeat.join(timeout=2)

    def _process_papers(self, job_id, pending_ids, source, scores, options, reader,
                        guides, profile, guide_error):
        """Bound in-flight documents while overlapping network, parsing and one index writer."""
        from app.papers.service import LiteratureService

        papers_dir = self.data_root / "papers"
        text_dir = papers_dir / "text"
        text_dir.mkdir(parents=True, exist_ok=True)
        split = callable(getattr(reader, "prepare_paper", None)) and callable(
            getattr(reader, "ingest_prepared", None))
        cancelled = Event()

        def mark(pid, stage, error=None):
            self._update(job_id, lambda row, result: self._set_paper(
                row, result, pid, status="failed" if error else "running",
                stage=stage, attempts_delta=int(stage == "download" and not error), error=error))

        def download(pid):
            # Each network worker owns its sessions and its own result buffer.
            service = self.literature_factory()
            if isinstance(service, LiteratureService):
                service.download_cancel = cancelled
                service.locators = {pid: source[pid]}
            resources = service.prepare_for_reader(
                {"papers": [source[pid]]}, scores=scores, target_count=1,
                output_dir=str(papers_dir), engine=options["download_engine"],
                timeout=options["download_timeout"], retry_failed=True)
            resource = next((r for r in resources if r.paper.paper_id == pid), None)
            if not resource:
                message = next((item.get("error") for item in service.last_download_results
                                if item.get("paper_id") == pid), None)
                raise RuntimeError(message or "未获得可用 PDF")
            return service, resource

        def parse(pid, pair):
            if cancelled.is_set():
                return None
            service, resource = pair
            mark(pid, "parse")
            return service, resource, {pid: reader.prepare_paper(resource)}

        def index(pid, prepared):
            if cancelled.is_set():
                return
            service, resource, by_id = prepared
            stage = "index" if split else "ingest"
            mark(pid, stage)
            outcome = service.ingest_into_reader([resource], reader, text_output_dir=str(text_dir),
                                                 prepared_by_id=by_id)
            first = next((item for item in outcome if item.get("paper_id") == pid), None)
            if not first or not first.get("success"):
                raise RuntimeError(str((first or {}).get("error") or "解析或向量入库失败"))
            self._complete_paper(job_id, pid, guides, profile, guide_error,
                                 stage=stage, chunk_count=int(first.get("chunk_count") or 0))

        remaining = iter(pending_ids)
        active = {}
        with (ThreadPoolExecutor(3, thread_name_prefix="download") as network,
              ThreadPoolExecutor(1, thread_name_prefix="parse") as parser,
              ThreadPoolExecutor(1, thread_name_prefix="index") as writer):
            try:
                while True:
                    snapshot = self.store.get(job_id)
                    if snapshot.status != "running":
                        break
                    while len(active) < 3 and (pid := next(remaining, None)) is not None:
                        mark(pid, "download")
                        active[network.submit(download, pid)] = (pid, "download")
                    if not active:
                        break
                    ready, _ = wait(active, timeout=0.4, return_when=FIRST_COMPLETED)
                    if not ready or self.store.get(job_id).status != "running":
                        continue
                    for future in [f for f in active if f in ready]:
                        pid, stage = active.pop(future)
                        try:
                            result = future.result()
                            if stage == "download" and split:
                                mark(pid, "waiting_parse")
                                active[parser.submit(parse, pid, result)] = (pid, "parse")
                            elif stage != "index":
                                if split:
                                    mark(pid, "waiting_index")
                                prepared = result if split else (*result, None)
                                active[writer.submit(index, pid, prepared)] = (pid, "index")
                        except LostIngestionLease:
                            raise
                        except Exception as exc:
                            logger.exception("Ingestion failed: job=%s paper=%s stage=%s", job_id, pid, stage)
                            prefix = "下载失败：" if stage == "download" else "入库失败："
                            mark(pid, stage, _safe_message(prefix + str(exc)))
            finally:
                cancelled.set()
                for future in active:
                    future.cancel()

    def _complete_paper(self, job_id: str, paper_id: str, guides: QuestionService,
                        profile: SelectedResearchModel | None, guide_error: str | None, *,
                        stage: str, reused: bool = False, chunk_count: int | None = None) -> None:
        guide_status = "failed" if guide_error else "skipped"
        if profile and self.store.get(job_id).status != "cancelling":
            def mark_guide(row: ResearchJobModel, result: dict[str, Any]) -> None:
                item = self._set_paper(row, result, paper_id, status="running", stage="guide", chunk_count=chunk_count)
                item["guide_status"] = "running"

            self._update(job_id, mark_guide)
            try:
                guides.save_ingestion_guide(paper_id, profile)
                guide_status = "completed"
            except Exception as exc:
                logger.warning("Reading guide failed: job=%s paper=%s type=%s", job_id, paper_id, type(exc).__name__)
                guide_status = "failed"
                guide_error = "导读生成失败，请检查本次检索模型服务。"

        def finish_paper(row: ResearchJobModel, result: dict[str, Any]) -> None:
            item = self._set_paper(row, result, paper_id, status="completed", stage=stage, chunk_count=chunk_count)
            item.update(reused=reused, guide_status=guide_status, guide_error=guide_error)

        self._update(job_id, finish_paper)

    def _options(self, job_id: str) -> dict[str, Any]:
        with self.database.get_session() as session:
            row = session.get(ResearchJobModel, job_id)
            if row is None:
                raise KeyError(job_id)
            return dict(row.options)

    def _source_candidates(self, source_id: str) -> tuple[dict[str, dict[str, Any]], dict[str, Any], bool]:
        with self.database.get_session() as session:
            row = session.get(ResearchJobModel, source_id)
            if row is None:
                raise KeyError(source_id)
            candidates = self._candidates(row)
            ranking = (row.result["stages"].get("ranking_agent") or {}).get("result") or {}
            return candidates, ranking.get("scores") or {}, (row.options or {}).get("source") == "local_library"

    def _indexed_papers(self, reader: Any, paper_ids: list[str]) -> set[str]:
        store = getattr(reader, "vector_store", None)
        has_paper = getattr(store, "has_paper", None)
        if not callable(has_paper):
            return set()
        scope = getattr(store, "index_scope", None)
        with self.database.get_session() as session:
            papers = session.scalars(select(PaperModel).where(PaperModel.paper_id.in_(paper_ids)))
            candidates = [
                paper.paper_id for paper in papers
                if paper.embedding_status.casefold() == "completed"
                and (not scope or (paper.index_signature or "").startswith(scope + ":"))
            ]
        return {paper_id for paper_id in candidates if has_paper(paper_id)}

    @staticmethod
    def _set_paper(row: ResearchJobModel, result: dict[str, Any], paper_id: str, *,
                   status: str, stage: str, attempts_delta: int = 0,
                   error: str | None = None, chunk_count: int | None = None) -> dict[str, Any]:
        item = next(entry for entry in result["papers"] if entry["paper_id"] == paper_id)
        if attempts_delta or (status == "running" and not item.get("ingestion_started_at")):
            item["ingestion_started_at"] = utc_now().isoformat()
            item.pop("ingestion_finished_at", None)
            item.pop("elapsed_seconds", None)
        item["status"] = status
        item["stage"] = stage
        item["attempts"] += attempts_delta
        item["error"] = error
        if chunk_count is not None:
            item["chunk_count"] = chunk_count
        if status in {"completed", "failed"}:
            IngestionJobService._finish_paper_time(item)
        work = [entry for entry in result["papers"] if not entry.get("reused")]
        completed = sum(entry["status"] in {"completed", "failed"} for entry in work)
        active = [entry["stage"] for entry in work if entry["status"] == "running"]
        row.stage = max(active, key=lambda name: INGESTION_PROGRESS.get(name, 0), default=stage)
        in_progress = sum(INGESTION_PROGRESS.get(name, 0) for name in active)
        row.progress = min(99, int(100 * (completed + in_progress) / max(1, len(work))))
        return item

    @staticmethod
    def _finish_paper_time(item: dict[str, Any]) -> None:
        if started := item.get("ingestion_started_at"):
            finished = utc_now()
            item["ingestion_finished_at"] = finished.isoformat()
            item["elapsed_seconds"] = max(0, (finished - datetime.fromisoformat(started)).total_seconds())

    @staticmethod
    def _fail_job(row: ResearchJobModel, result: dict[str, Any], exc: Exception) -> None:
        row.status = "failed"
        row.stage = "failed"
        row.error = _safe_message(f"{type(exc).__name__}: {exc}")
        row.retryable = True
        row.finished_at = utc_now()
        for item in result.get("papers") or []:
            if item["status"] in {"running", "queued"}:
                item.update(status="failed", error=row.error)
                IngestionJobService._finish_paper_time(item)

    def _finish(self, job_id: str) -> JobSnapshot:
        def finish(row: ResearchJobModel, result: dict[str, Any]) -> None:
            papers = result["papers"]
            if row.status == "cancelling":
                row.status = row.stage = "cancelled"
                for item in papers:
                    if item["status"] == "running":
                        self._finish_paper_time(item)
                        item["status"] = "queued"
            else:
                done = sum(item["status"] == "completed" for item in papers)
                row.status = "completed" if done == len(papers) else "partial_success" if done else "failed"
                row.stage = row.status
            row.progress = 100
            row.retryable = any(item["status"] != "completed" and item["attempts"] < MAX_PAPER_ATTEMPTS
                                for item in papers)
            row.error = None if row.status == "completed" else "部分论文未入库，请查看逐篇状态。"
            row.finished_at = utc_now()
        return self._update(job_id, finish)

    def reconcile(self, *, stale_after_seconds: int = 120) -> list[str]:
        """Requeue lost workers and redispatch durable queued jobs."""
        cutoff = utc_now() - timedelta(seconds=stale_after_seconds)
        pending = []
        with self.database.get_session() as session:
            rows = session.scalars(select(ResearchJobModel).where(
                ResearchJobModel.job_type == "ingestion",
                ResearchJobModel.status.in_(("queued", "running", "cancelling")),
            ).limit(100)).all()
            for row in rows:
                if row.status in {"running", "cancelling"} and row.updated_at < cutoff:
                    if row.status == "cancelling":
                        row.status = row.stage = "cancelled"
                        row.finished_at = utc_now()
                        continue
                    result = deepcopy(row.result or {})
                    for item in result.get("papers") or []:
                        if item["status"] == "running":
                            item.update(status="queued", error="工作进程中断，等待恢复。")
                    row.result = result
                    row.status, row.stage = "queued", "queued"
                    row.error = "工作进程中断，正在恢复。"
                    row.updated_at = utc_now()
                if row.status == "queued":
                    pending.append(row.job_id)
            session.commit()
        for job_id in pending:
            self._try_dispatch(job_id)
        return pending
