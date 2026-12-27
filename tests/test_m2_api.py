"""M2 API acceptance: durable jobs, restart recovery, contracts and paper evidence."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api.main import create_app
from app.services.workflow import WorkflowCancelled
from app.storage.models import ConversationModel, ResearchJobModel
from app.papers.models import PaperModel


class ImmediateWorkflow:
    def run(self, query, *, should_cancel, **kwargs):
        assert set(kwargs) == {"publication_date_from", "publication_date_to"}
        assert not should_cancel()
        logging.getLogger("auto_paper").info("开始阶段：search_agent")
        return {"status": "completed", "query": query, "stages": {}}


class CancellableWorkflow:
    def run(self, query, *, should_cancel, **kwargs):
        import time
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if should_cancel():
                raise WorkflowCancelled("cancelled")
            time.sleep(0.01)
        raise AssertionError("cancel signal was not delivered")


class FakeQuestions:
    def ask(self, paper_id, question):
        return "answer-1", {"paper_id": paper_id, "question": question, "answer": "6 layers", "citations": [{"paper_id": paper_id, "page": 3, "excerpt": "N = 6"}]}

    def evidence(self, answer_id):
        if answer_id != "answer-1":
            raise KeyError(answer_id)
        return [{"paper_id": "arxiv:123", "page": 3, "excerpt": "N = 6"}]


def migrated_database(tmp_path: Path, monkeypatch) -> str:
    url = f"sqlite:///{(tmp_path / 'api.sqlite3').as_posix()}"
    monkeypatch.delenv("DATABASE_URL", raising=False)
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "head")
    return url


def test_api_job_survives_restart_and_reconciles_orphan(tmp_path, monkeypatch):
    url = migrated_database(tmp_path, monkeypatch)
    app = create_app(database_url=url, data_root=tmp_path / "assets", workflow_factory=lambda _: ImmediateWorkflow())
    with TestClient(app) as client:
        assert client.get("/api/v1/health").json()["database"] is True
        assert client.get("/openapi.json").status_code == 200
        response = client.post("/api/v1/jobs", json={
            "query": "Example research",
        })
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        app.state.runner.join(job_id, timeout=5)
        done = client.get(f"/api/v1/jobs/{job_id}").json()
        assert done["status"] == "completed"
        assert done["result"]["query"] == "Example research"
        assert any("search_agent" in log for log in done["logs"])
        listed = client.get("/api/v1/jobs").json()
        assert listed[0]["job_id"] == job_id
        assert "result" not in listed[0] and "logs" not in listed[0]
        with app.state.database.get_session() as session:
            session.add(ResearchJobModel(job_id="orphan", query="old", options={}, status="running", progress=30, logs=[], retryable=False))
            session.commit()

    restarted = create_app(database_url=url, data_root=tmp_path / "assets", workflow_factory=lambda _: ImmediateWorkflow())
    with TestClient(restarted) as client:
        assert client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "completed"
        orphan = client.get("/api/v1/jobs/orphan").json()
        assert orphan["status"] == "interrupted"
        assert orphan["retryable"] is True
        assert client.get("/api/v1/jobs/missing").status_code == 404
        assert len(client.get("/api/v1/jobs").json()) == 2


def test_api_cooperative_cancel_and_question_contract(tmp_path, monkeypatch):
    url = migrated_database(tmp_path, monkeypatch)
    app = create_app(database_url=url, data_root=tmp_path / "assets", workflow_factory=lambda _: CancellableWorkflow(), question_service=FakeQuestions())
    with TestClient(app) as client:
        invalid = client.post("/api/v1/jobs", json={"query": "  "})
        assert invalid.status_code == 422
        created = client.post("/api/v1/jobs", json={
            "query": "cancel me",
        })
        job_id = created.json()["job_id"]
        assert client.post("/api/v1/jobs", json={
            "query": "second job",
        }).status_code == 409
        assert client.post(f"/api/v1/jobs/{job_id}/cancel").status_code == 200
        app.state.runner.join(job_id, timeout=5)
        assert client.get(f"/api/v1/jobs/{job_id}").json()["status"] == "cancelled"
        with app.state.database.get_session() as session:
            session.add(PaperModel(paper_id="arxiv:123", title="Example paper", authors=[]))
            session.commit()
        papers = client.get("/api/v1/papers").json()
        assert papers[0]["paper_id"] == "arxiv:123"
        answer = client.post("/api/v1/questions", json={"paper_id": "arxiv:123", "question": "Layers?"})
        assert answer.status_code == 200
        assert answer.json()["answer"]["answer"] == "6 layers"
        evidence = client.get("/api/v1/answers/answer-1/evidence")
        assert evidence.json()[0]["page"] == 3


def test_search_result_limit_applies_to_ranked_candidates_and_history(tmp_path, monkeypatch):
    url = migrated_database(tmp_path, monkeypatch)
    ranked = [{"paper_id": f"p{index}", "title": f"Paper {index}"} for index in range(34)]
    ids = [paper["paper_id"] for paper in ranked]
    scores = {paper_id: {"final_score": 1 - index / 100} for index, paper_id in enumerate(ids)}
    points = [{"paper_id": paper_id} for paper_id in ids]
    edges = [{"source_id": "__research_target__", "target_id": paper_id} for paper_id in ids]
    edges.append({"source_id": ids[-1], "target_id": ids[0]})

    class RankedWorkflow:
        def run(self, query, **kwargs):
            return {"query": query, "stages": {
                "search_agent": {"result": {"papers": ranked[::-1], "total": len(ranked)}},
                "ranking_agent": {"result": {"papers": ranked, "total": len(ranked), "scores": scores,
                                             "graph_points": points, "graph_edges": edges}},
            }}

    app = create_app(database_url=url, data_root=tmp_path / "assets", workflow_factory=lambda _: RankedWorkflow())
    with TestClient(app) as client:
        for value in (0, -1, 1.5, True):
            assert client.post("/api/v1/jobs", json={"query": "Search", "max_search_results": value}).status_code == 422
        for cap, expected in ((30, 30), (50, 34), (None, 34)):
            payload = {"query": "Search"}
            if cap is not None:
                payload["max_search_results"] = cap
            created = client.post("/api/v1/jobs", json=payload)
            assert created.status_code == 202, created.text
            job_id = created.json()["job_id"]
            app.state.runner.join(job_id, timeout=5)
            saved = client.get(f"/api/v1/jobs/{job_id}/view").json()
            assert saved["options"]["max_search_results"] == cap
            stages = saved["job"]["result"]["stages"]
            assert stages["search_agent"]["result"]["total"] == 34
            result = stages["ranking_agent"]["result"]
            assert result["papers"] == ranked[:expected] and result["total"] == expected
            assert list(result["scores"]) == ids[:expected]
            assert result["graph_points"] == points[:expected]
            assert result["graph_edges"] == (edges if expected == len(ranked) else edges[:expected])


def test_search_history_pages_through_saved_searches_and_restores_linked_ingestion(tmp_path, monkeypatch):
    url = migrated_database(tmp_path, monkeypatch)
    app = create_app(database_url=url, data_root=tmp_path / "assets")
    first_job = f"{0:032x}"
    linked_job = "f" * 32
    earlier_batch = "b" * 32
    result = {"query": "query 0", "stages": {"search_agent": {"result": {"papers": [{"paper_id": "p1"}]}}}}
    with TestClient(app) as client:
        with app.state.database.get_session() as session:
            for index in range(23):
                session.add(ResearchJobModel(
                    job_id=f"{index:032x}", query=f"query {index}", status="completed",
                    options={"query": f"query {index}", "download_papers": False, "enable_rag": False,
                             "summarize": False, "extract_knowledge": False, "publication_date_to": "2020-12-31"},
                    result=result,
                ))
            session.add_all([
                ResearchJobModel(job_id="e" * 32, query="network error", status="failed", options={}, result=None),
                ResearchJobModel(job_id="d" * 32, query="local PDF", status="completed",
                                 options={"source": "local_library"}, result={"stages": {"ranking_agent": {}}}),
                ResearchJobModel(job_id=earlier_batch, query="query 0", status="completed", job_type="ingestion",
                                 options={"discovery_job_id": first_job},
                                 result={"papers": [{"paper_id": "p2", "status": "completed"}]}),
                ResearchJobModel(job_id=linked_job, query="query 0", status="completed", job_type="ingestion",
                                 options={"discovery_job_id": first_job}, result={"papers": [{"paper_id": "p1"}]}),
                ResearchJobModel(job_id="c" * 32, query="download error", status="failed", options={}, result=result),
            ])
            session.commit()
        first = client.get("/api/v1/search-history?limit=10").json()
        second = client.get("/api/v1/search-history?limit=10&offset=10").json()
        third = client.get("/api/v1/search-history?limit=10&offset=20").json()
        assert first["total"] == second["total"] == third["total"] == 24
        assert first["has_more"] and second["has_more"] and not third["has_more"]
        hits = [row["job_id"] for row in first["items"] + second["items"] + third["items"]]
        assert len(hits) == 24
        assert set(hits) == {f"{index:032x}" for index in range(23)} | {"c" * 32}
        restored = client.get(f"/api/v1/jobs/{first_job}/view").json()
        assert restored["job"]["result"] == result
        assert restored["options"]["publication_date_to"] == "2020-12-31"
        assert "download_papers" not in restored["options"]
        assert restored["ingestion"]["job_id"] == linked_job
        assert [batch["job_id"] for batch in restored["ingestions"]] == [linked_job, earlier_batch]
        assert client.get(f"/api/v1/jobs/{linked_job}/view").status_code == 404

def test_search_history_delete_removes_only_the_selected_run(tmp_path, monkeypatch):
    url = migrated_database(tmp_path, monkeypatch)
    app = create_app(database_url=url, data_root=tmp_path / "assets")
    source_id, duplicate_id, batch_id, shared_pdf = "a" * 32, "b" * 32, "c" * 32, "shared-paper"
    saved_result = {"stages": {"search_agent": {"result": {"papers": [{"paper_id": shared_pdf}]}}}}
    with TestClient(app) as client:
        with app.state.database.get_session() as session:
            session.add_all([
                ResearchJobModel(job_id=source_id, query="Same query", options={}, status="completed",
                                 result=saved_result, logs=["run details"]),
                ResearchJobModel(job_id=duplicate_id, query="Same query", options={}, status="completed",
                                 result=saved_result),
                ResearchJobModel(job_id=batch_id, query="Same query", job_type="ingestion", status="running",
                                 options={"discovery_job_id": source_id}),
                PaperModel(paper_id=shared_pdf, title="Shared", embedding_status="COMPLETED"),
                ConversationModel(conversation_id="d" * 32, title="Reading", paper_ids=[shared_pdf], scope_key="shared"),
            ])
            session.commit()
        path = f"/api/v1/search-history/{source_id}"
        assert client.delete(path).status_code == 409
        assert client.get("/api/v1/search-history").json()["total"] == 2
        with app.state.database.get_session() as session:
            session.get(ResearchJobModel, batch_id).status = "completed"
            session.commit()

        assert client.delete(path).status_code == 204
        assert client.delete(path).status_code == 404
        remaining = client.get("/api/v1/search-history").json()
        assert remaining["total"] == 1 and remaining["items"][0]["job_id"] == duplicate_id
        assert client.get(f"/api/v1/jobs/{source_id}/view").status_code == 404
        assert client.get(f"/api/v1/jobs/{batch_id}").status_code == 404
        with app.state.database.get_session() as session:
            assert session.get(PaperModel, shared_pdf).embedding_status == "COMPLETED"
            assert session.get(ConversationModel, "d" * 32) is not None


def test_search_history_delete_cleans_only_its_langgraph_checkpoint(tmp_path, monkeypatch):
    checkpoint = pytest.importorskip("langgraph.checkpoint.sqlite")
    from langgraph.graph import START, StateGraph

    url = migrated_database(tmp_path, monkeypatch)
    root = tmp_path / "assets"
    app = create_app(database_url=url, data_root=root)
    run_id, other_id = "a" * 32, "b" * 32
    checkpoint_path = root / "search_graph.sqlite3"
    with TestClient(app) as client:
        with checkpoint.SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
            builder = StateGraph(dict)
            builder.add_node("finish", lambda state: state)
            builder.add_edge(START, "finish")
            graph = builder.compile(checkpointer=saver)
            for thread_id in (run_id, other_id):
                graph.invoke({"query": "Same query"}, {"configurable": {"thread_id": thread_id}})
        with app.state.database.get_session() as session:
            session.add(ResearchJobModel(job_id="c" * 32, query="Same query", options={}, status="completed",
                                         result={"stages": {"search_agent": {"result": {"graph_thread_id": run_id}}}}))
            session.commit()
        assert client.delete(f"/api/v1/search-history/{'c' * 32}").status_code == 204
        with checkpoint.SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
            assert saver.get({"configurable": {"thread_id": run_id}}) is None
            assert saver.get({"configurable": {"thread_id": other_id}}) is not None


def test_research_only_returns_candidates_until_papers_are_selected(tmp_path, monkeypatch):
    class SearchWorkflow:
        def run(self, query, *, publication_date_from, publication_date_to, should_cancel):
            assert not should_cancel()
            return {"query": query, "stages": {
                "search_agent": {"result": {"papers": [{"paper_id": "candidate"}]}},
                "ranking_agent": {"result": {"papers": [{"paper_id": "candidate", "title": "Candidate"}]}},
            }}

    url = migrated_database(tmp_path, monkeypatch)
    dispatched = []
    app = create_app(database_url=url, data_root=tmp_path / "assets",
                     workflow_factory=lambda _: SearchWorkflow(), ingestion_dispatcher=dispatched.append)
    with TestClient(app) as client:
        assert client.post("/api/v1/jobs", json={"query": "test", "download_papers": True}).status_code == 422
        assert client.post("/api/v1/jobs", json={
            "query": "test", "publication_date_from": "2024-01-01", "publication_date_to": "2023-12-31",
        }).status_code == 422
        assert client.post("/api/v1/jobs", json={
            "query": "test", "publication_date_from": "2023-02-29",
        }).status_code == 422
        response = client.post("/api/v1/jobs", json={"query": "test"})
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        app.state.runner.join(job_id, timeout=5)
        snapshot = client.get(f"/api/v1/jobs/{job_id}").json()
        assert snapshot["status"] == "completed"
        assert set(snapshot["result"]["stages"]) == {"search_agent", "ranking_agent"}
        assert dispatched == []
        assert client.get("/api/v1/papers").json() == []
        selected = client.post("/api/v1/ingestions", json={"discovery_job_id": job_id, "paper_ids": ["candidate"]})
        assert selected.status_code == 202
        assert dispatched == [selected.json()["job_id"]]
