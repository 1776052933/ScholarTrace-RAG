"""Regression cases for PDF fallback, pipeline overlap and evidence limits."""
import json
import subprocess
import sys
from threading import Event, Timer
from time import monotonic

from fastapi.testclient import TestClient
import pytest
import requests

from app.api.main import create_app
from app.papers.bounded_download import download_one
from app.papers.models import PaperModel
from paper_downloader.src.core.downloader import PaperDownloader
from paper_downloader.src.downloaders.http_downloader import HTTPDownloader
from paper_downloader.src.interface import download_pdf
from paper_downloader.src.models.paper import Paper
from rag_reader.answer_contracts import _fit_evidence
from rag_reader.errors import RAGGenerationError
from rag_reader.provenance import comparison_candidates
from rag_reader.schema import DocumentChunk
from tests.test_m4_async import FakeLiterature, migrated_database, seed_discovery
from tests.test_paper_library_api import _pdf


@pytest.mark.parametrize("cancel", [True, False])
def test_hung_download_is_terminated_and_reaped(cancel, tmp_path, monkeypatch):
    popen = subprocess.Popen
    children = []

    def hang(*args, **kwargs):
        children.append(popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs))
        return children[-1]

    monkeypatch.setattr(subprocess, "Popen", hang)
    stop = Event()
    if cancel:
        Timer(0.2, stop.set).start()
    start = monotonic()
    result = download_one({"paper_id": "p"}, output_dir=tmp_path, engine="academic_oa",
                          timeout=30, cancelled=stop, budget=90 if cancel else 0.3)
    assert monotonic() - start < 4
    assert ("取消" if cancel else "超过") in result["error"]
    assert children[0].poll() is not None
    assert not list(tmp_path.iterdir())


def test_certificate_failure_skips_duplicate_across_lookup_engines(tmp_path, monkeypatch):
    title = "Unambiguous example title for retrieval"
    url = "https://example.test/file.pdf"
    calls = []

    def fail(self, url, **_):
        calls.append(url)
        raise requests.exceptions.SSLError("SSL certificate verification failed")

    monkeypatch.setattr(HTTPDownloader, "download", fail)
    monkeypatch.setattr(PaperDownloader, "search", lambda *a, **k: [Paper(title=title, pdf_url=url)])
    result = download_pdf({"title": title, "pdf_url": url}, output_dir=str(tmp_path), engine="academic_oa")
    assert not result["success"] and calls == [url]
    assert "SSL" in result["error"]


def test_indexing_can_finish_while_first_pdf_is_still_waiting(tmp_path):
    app = create_app(database_url=migrated_database(tmp_path), data_root=tmp_path / "assets",
                     ingestion_dispatcher=lambda _: None)
    second_indexed = Event()

    class SlowFirst(FakeLiterature):
        def prepare_for_reader(self, ranking, **kwargs):
            if ranking["papers"][0]["paper_id"] == "paper-1":
                assert second_indexed.wait(5)
            self.fail_download.clear()
            return super().prepare_for_reader(ranking, **kwargs)

        def ingest_into_reader(self, resources, reader, **kwargs):
            if resources[0].paper.paper_id == "paper-2":
                second_indexed.set()
            return super().ingest_into_reader(resources, reader, **kwargs)

    app.state.ingestions.literature_factory = SlowFirst
    app.state.ingestions.reader_factory = object
    with TestClient(app) as client:
        seed_discovery(app)
        job = client.post("/api/v1/ingestions", json={
            "discovery_job_id": "a" * 32, "paper_ids": ["paper-1", "paper-2"],
        }).json()
        done = app.state.ingestions.execute(job["job_id"])
        assert second_indexed.is_set() and done.status == "completed"
        assert [p["paper_id"] for p in done.result["papers"]] == ["paper-1", "paper-2"]


def test_failed_paper_upload_stays_with_original_discovery(tmp_path):
    app = create_app(database_url=migrated_database(tmp_path), data_root=tmp_path / "assets",
                     ingestion_dispatcher=lambda _: None)
    app.state.ingestions.literature_factory = FakeLiterature
    app.state.ingestions.reader_factory = object
    with TestClient(app) as client:
        seed_discovery(app)
        with app.state.database.get_session() as session:
            session.add(PaperModel(paper_id="paper-2", title="The actual PDF title and some useful research text"))
            session.commit()
        job = client.post("/api/v1/ingestions", json={
            "discovery_job_id": "a" * 32, "paper_ids": ["paper-2"],
        }).json()
        failed = app.state.ingestions.execute(job["job_id"])
        assert failed.status == "failed"
        params = {"paper_id": "paper-2", "recovery_job_id": "invalid"}
        files = {"file": ("paper.pdf", _pdf())}
        assert client.post("/api/v1/papers/upload", data=params, files=files).status_code == 409
        params["recovery_job_id"] = job["job_id"]
        result = client.post("/api/v1/papers/upload", data=params, files=files)
        assert result.status_code == 202, result.text
        linked = result.json()["ingestion_job_id"]
        assert linked != job["job_id"]
        view = app.state.ingestions.store.research_view("a" * 32)
        assert {j.job_id for j in view.ingestions} == {linked, job["job_id"]}


@pytest.mark.parametrize("count", [2, 3, 4, 5])
def test_tight_budget_retains_one_passage_per_paper(count):
    ids = [str(n) for n in range(count)]
    chunks = [DocumentChunk(chunk_id=f"{pid}-{i}", paper_id=pid, text="evidence " * 600)
              for pid in ids for i in range(3)]
    messages, used = _fit_evidence("test", {"paper_ids": ids}, [], chunks, 2500)
    assert len(json.dumps(messages, ensure_ascii=False)) <= 2500
    assert [c.chunk_id for c in used] == [f"{pid}-0" for pid in ids]
    assert all(len(c.text) >= 80 for c in used)
    with pytest.raises(RAGGenerationError):
        _fit_evidence("test", {"paper_ids": ids}, [], chunks, 200)
    _, full = _fit_evidence("test", {"paper_ids": ids}, [], chunks, 200000)
    assert full == chunks


def test_prior_work_cannot_displace_own_contribution():
    rows = [
        {"text": "We propose a method in the cited study.", "metadata": {"section": "2 Related Work"}},
        {"text": "Baselines. Our model is compared with these other systems."},
        {"text": "We introduce a new corpus of human annotations.", "metadata": {"section": "Abstract"}},
        {"text": "The examples are annotated independently by three reviewers."},
    ]
    assert comparison_candidates("两篇论文各自的贡献是什么？", rows, 2) == rows[2:]
    assert comparison_candidates("分别概括相关工作中的方法。", rows, 2) == rows[:2]
    assert comparison_candidates("When were the samples collected?", rows, 2) == rows[:2]
