"""Local PDF, collection persistence, and document lifecycle acceptance."""
from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select
import fitz

from app.api.main import create_app
from app.storage.models import ResearchJobModel
from app.papers.models import PaperFileModel, PaperModel
from app.papers.service import LiteratureService


def _pdf() -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "The actual PDF title and some useful research text")
    output = document.tobytes()
    document.close()
    return output


def _app(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    url = f"sqlite:///{(tmp_path / 'app.sqlite3').as_posix()}"
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "head")
    app = create_app(database_url=url, data_root=tmp_path / "data", ingestion_dispatcher=lambda _: None)
    return app, url


def test_library_paging_metadata_and_doi_actions(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch)
    pid = "doi:10.18653/v1/2024.acl-long.585"
    with app.state.database.get_session() as session:
        session.add_all([PaperModel(paper_id=pid, title="First", doi=pid[4:], venue="ACL"),
                         PaperModel(paper_id="unindexed", title="Second")])
        session.commit()
    with TestClient(app) as client:
        first, second = [client.get("/api/v1/papers", params={
            "limit": 1, "offset": n, "recent_first": True,
        }).json()[0] for n in (0, 1)]
        assert {first["paper_id"], second["paper_id"]} == {pid, "unindexed"}
        assert first["doi"] == pid[4:] and first["venue"] == "ACL"
        cid = client.post("/api/v1/collections", json={"name": "ACL"}).json()["collection_id"]
        members = f"/api/v1/collections/{cid}/papers"
        assert client.post(members, json={"paper_id": pid}).json()["paper_ids"] == [pid]
        assert client.delete(f"{members}/{pid}").json()["paper_ids"] == []
        assert client.post(f"/api/v1/papers/{pid}/reindex").status_code == 409  # no PDF
        assert client.get("/api/v1/papers?offset=-1").status_code == 422


def test_upload_collection_index_and_delete(tmp_path, monkeypatch):
    app, url = _app(tmp_path, monkeypatch)
    data = _pdf()
    with TestClient(app) as client:
        bad = client.post("/api/v1/papers/upload", files={"file": ("bad.pdf", b"not a pdf")})
        assert bad.status_code == 422
        collection = client.post("/api/v1/collections", json={"name": "Reading list"})
        assert collection.status_code == 201, collection.text
        collection_id = collection.json()["collection_id"]
        uploaded = client.post("/api/v1/papers/upload", files={"file": ("custom.pdf", data)},
                               data={"title": "A custom label", "collection_id": collection_id})
        assert uploaded.status_code == 202, uploaded.text
        paper_id = uploaded.json()["paper_id"]
        job_id = uploaded.json()["ingestion_job_id"]
        assert paper_id.startswith("upload:") and job_id
        assert client.get("/api/v1/papers").json()[0]["has_pdf"] is True
        assert client.get(f"/api/v1/papers/{paper_id}/pdf").content == data
        preview = client.post("/api/v1/pdf/preview", json={
            "paper_id": paper_id, "page": 1,
            "excerpt": "The actual PDF title and some useful research text",
        })
        assert preview.status_code == 200, preview.text
        assert preview.headers["content-type"] == "image/png"
        assert int(preview.headers["x-highlight-count"]) >= 1
        assert preview.content.startswith(b"\x89PNG\r\n\x1a\n")
        unmatched = client.post("/api/v1/pdf/preview", json={
            "paper_id": paper_id, "page": 1, "excerpt": "Text absent from this PDF page",
        })
        assert unmatched.status_code == 200
        assert unmatched.headers["x-highlight-count"] == "0"
        assert client.post("/api/v1/pdf/preview", json={
            "paper_id": paper_id, "page": 2, "excerpt": "The actual PDF title",
        }).status_code == 422
        assert client.get(f"/api/v1/collections/{collection_id}").json()["paper_ids"] == [paper_id]
        same = client.post("/api/v1/papers/upload", files={"file": ("again.pdf", data)},
                           data={"title": "Different label"})
        assert same.status_code == 202 and same.json()["ingestion_job_id"] == job_id
        assert client.delete(f"/api/v1/papers/{paper_id}").status_code == 409
        # The uploaded PDF must be accepted even when its human label differs from the PDF title.
        resources = LiteratureService(app.state.database, create_tables=False).prepare_for_reader(
            {"papers": [{"paper_id": paper_id, "title": "A custom label"}]}, target_count=1,
            output_dir=str(tmp_path / "data" / "papers"),
        )
        assert len(resources) == 1 and Path(resources[0].file_path).read_bytes() == data
        assert client.patch(f"/api/v1/collections/{collection_id}", json={"name": "Revised"}).json()["name"] == "Revised"

    restarted = create_app(database_url=url, data_root=tmp_path / "data", ingestion_dispatcher=lambda _: None)
    with TestClient(restarted) as client:
        assert client.get(f"/api/v1/collections/{collection_id}").json()["paper_ids"] == [paper_id]
        assert client.delete(f"/api/v1/collections/{collection_id}/papers/{paper_id}").json()["paper_ids"] == []
        assert client.post(f"/api/v1/collections/{collection_id}/papers", json={"paper_id": paper_id}).json()["paper_ids"] == [paper_id]
        with restarted.state.database.get_session() as session:
            session.get(ResearchJobModel, job_id).status = "completed"
            session.commit()
        deleted = []
        class Store:
            def delete(self, *, paper_id):
                deleted.append(paper_id)
        monkeypatch.setattr("rag_reader.store_factory.create_vector_store", lambda *args, **kwargs: Store())
        assert client.delete(f"/api/v1/papers/{paper_id}").status_code == 204
        assert deleted == [paper_id]
        assert client.get(f"/api/v1/collections/{collection_id}").json()["paper_ids"] == []
        assert client.get(f"/api/v1/papers/{paper_id}/pdf").status_code == 404
        assert client.post("/api/v1/pdf/preview", json={
            "paper_id": paper_id, "page": 1, "excerpt": "The actual PDF title",
        }).status_code == 404
        with restarted.state.database.get_session() as session:
            assert session.scalar(select(PaperModel).where(PaperModel.paper_id == paper_id)) is None
        assert client.delete(f"/api/v1/collections/{collection_id}").status_code == 204


def test_pdf_page_preview_accepts_doi_paper_id_with_slash(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch)
    paper_id = "doi:10.1234/example"
    pdf_path = tmp_path / "example.pdf"
    data = _pdf()
    pdf_path.write_bytes(data)
    with app.state.database.get_session() as session:
        session.add(PaperModel(paper_id=paper_id, title="Example", authors=[]))
        session.add(PaperFileModel(paper_id=paper_id, file_path=str(pdf_path),
                                   status="AVAILABLE", file_type="pdf"))
        session.commit()
    with TestClient(app) as client:
        full = client.get("/api/v1/pdf", params={"paper_id": paper_id})
        assert full.status_code == 200 and full.content == data
        preview = client.post("/api/v1/pdf/preview", json={
            "paper_id": paper_id, "page": 1, "excerpt": "The actual PDF title",
        })
        assert preview.status_code == 200
        assert int(preview.headers["x-highlight-count"]) >= 1


def test_upload_rejects_unknown_collection_without_leaking_pdf(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        response = client.post("/api/v1/papers/upload", files={"file": ("test.pdf", _pdf())},
                               data={"collection_id": "missing"})
        assert response.status_code == 404
        assert client.get("/api/v1/papers").json() == []
    assert list((tmp_path / "data" / "uploads").glob("*.pdf")) == []


def test_incompatible_index_rejects_the_upload_before_saving_or_queueing(tmp_path, monkeypatch):
    from rag_reader.errors import IndexCompatibilityError

    monkeypatch.setenv("RAG_VECTOR_BACKEND", "milvus")
    app, _ = _app(tmp_path, monkeypatch)

    class Incompatible:
        def preflight_ingestion(self, **kwargs):
            raise IndexCompatibilityError("索引解析配置不同，请设置新的 RAG_COLLECTION_NAME。")

    monkeypatch.setattr("rag_reader.store_factory.create_vector_store", lambda *_args, **_kwargs: Incompatible())
    with TestClient(app) as client:
        result = client.post("/api/v1/papers/upload", files={"file": ("sample.pdf", _pdf())})
        assert result.status_code == 409
        assert result.json()["code"] == "index_incompatible"
        assert client.get("/api/v1/papers").json() == []
        assert client.get("/api/v1/jobs").json() == []
    assert not list((tmp_path / "data" / "uploads").iterdir())


def test_reading_guide_uses_the_saved_text_and_the_local_model_profile(tmp_path, monkeypatch):
    from app.config import get_answer_model
    from app.services.research_models import SelectedResearchModel
    from rag_reader.llm_client import DeepSeekNetworkError
    from rag_reader.schema import PaperKnowledge

    monkeypatch.setenv("RAG_VECTOR_BACKEND", "chroma")
    monkeypatch.setenv("LOCAL_QWEN_API_KEY", "test-local-key")
    monkeypatch.setenv("LOCAL_QWEN_BASE_URL", "http://127.0.0.1:18510/v1")
    monkeypatch.setenv("SINGLE_PAPER_DEEPSEEK_API_KEY", "test-cloud-key")
    app, _ = _app(tmp_path, monkeypatch)
    source = tmp_path / "parsed.txt"
    source.write_text("We evaluate the proposed model on a benchmark dataset.", encoding="utf-8")
    calls = []
    profiles = []

    class Extractor:
        def __init__(self, llm, *, max_input_chars, max_output_tokens):
            profiles.append((llm.model, max_input_chars, max_output_tokens))

        def extract(self, document):
            calls.append(document.content)
            return PaperKnowledge(title=document.title, dataset="Benchmark dataset")

    monkeypatch.setattr("app.services.questions.PaperKnowledgeExtractor", Extractor)
    with TestClient(app) as client:
        with app.state.database.get_session() as session:
            session.add(PaperModel(paper_id="p-paper", title="A paper", authors=[]))
            session.flush()
            session.add(PaperFileModel(paper_id="p-paper", file_path=str(source), status="PARSED", file_type="text"))
            session.commit()
        assert client.get("/api/v1/papers").status_code == 200
        assert calls == []
        guide = client.post("/api/v1/reading-guide", json={"paper_id": "p-paper"})
        assert guide.status_code == 200
        assert guide.json()["dataset"] == "Benchmark dataset"
        assert calls == [source.read_text(encoding="utf-8")]
        guide = client.post("/api/v1/reading-guide", json={"paper_id": "p-paper", "model_id": "deepseek"})
        assert guide.status_code == 200
        assert profiles == [("qwen3-4b-local", 16000, 1024), ("deepseek-v4-pro", 60000, 3000)]
        assert client.get("/api/v1/reading-guide", params={"paper_id": "p-paper"}).json() is None
        local = SelectedResearchModel(get_answer_model("qwen"), "Qwen", "local")
        first_guide = app.state.questions.save_ingestion_guide("p-paper", local)
        assert app.state.questions.save_ingestion_guide("p-paper", local) == first_guide
        assert profiles.count(("qwen3-4b-local", 16000, 1024)) == 2
        saved = client.get("/api/v1/reading-guide", params={"paper_id": "p-paper"})
        assert saved.status_code == 200 and saved.json()["dataset"] == "Benchmark dataset"

        def unavailable(*_):
            raise DeepSeekNetworkError("model offline")

        monkeypatch.setattr(Extractor, "extract", unavailable)
        failure = client.post("/api/v1/reading-guide", json={"paper_id": "p-paper", "model_id": "qwen"})
        assert failure.status_code == 502
        assert "启动千问" in failure.json()["detail"]


def test_upload_can_attach_pdf_to_discovered_paper(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch)
    paper_id = "arxiv:local-missing-pdf"
    with app.state.database.get_session() as session:
        session.add(PaperModel(paper_id=paper_id, title="Previously discovered study",
                               authors=["Researcher"], abstract="", venue="",
                               citation_count=0, rank_score=0.0,
                               availability="METADATA_ONLY", embedding_status="PENDING"))
        session.commit()
    with TestClient(app) as client:
        upload = client.post("/api/v1/papers/upload", files={"file": ("other-title.pdf", _pdf())},
                             data={"paper_id": paper_id, "title": "Ignored upload title"})
        assert upload.status_code == 202, upload.text
        assert upload.json()["paper_id"] == paper_id
        library = client.get("/api/v1/papers").json()
        assert len(library) == 1 and library[0]["has_pdf"] is True
        assert library[0]["source"] == "discovered"
        resources = LiteratureService(app.state.database, create_tables=False).prepare_for_reader(
            {"papers": [{"paper_id": paper_id, "title": "Previously discovered study"}]}, target_count=1,
            output_dir=str(tmp_path / "data" / "papers"),
        )
        assert len(resources) == 1
        assert client.post("/api/v1/papers/upload", files={"file": ("repeat.pdf", _pdf())},
                           data={"paper_id": paper_id}).status_code == 409
        assert client.delete(f"/api/v1/papers/{paper_id}").status_code == 409
