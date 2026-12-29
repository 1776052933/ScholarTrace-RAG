"""Conversation persistence, grounded follow-ups and real incremental stream contracts."""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api.main import create_app
from app.services.conversations import ConversationBusyError, ConversationSettings
from app.services.questions import QuestionService
from app.storage.models import ConversationModel, ConversationTurnModel, utc_now
from app.papers.models import PaperModel
from rag_reader.llm_client import DeepSeekClient, DeepSeekNetworkError, DeepSeekResponseError, DeepSeekTimeoutError
from rag_reader.qa import PaperQA, RAGAnswerParseError, _fit_evidence
from rag_reader.schema import DocumentChunk
from rag_reader.streaming import AnswerTextDecoder


class Retriever:
    def __init__(self):
        self.queries = []

    def retrieve(self, paper_id, query, *, top_k):
        self.queries.append((paper_id, query))
        return [DocumentChunk(chunk_id=f"{paper_id}-{i}", paper_id=paper_id,
                              text=f"{paper_id} uses six attention layers. Original evidence {i}.",
                              page=i, metadata={"title": paper_id}) for i in (1, 2)]

    def retrieve_multiple(self, ids, query, *, top_k):
        return [c for paper_id in ids for c in self.retrieve(paper_id, query, top_k=top_k)][:top_k]


class Model:
    model = "local-test-model"

    def __init__(self):
        self.inputs = []
        self.rewrites = []
        self.closed = 0
        self.fail = False

    def chat(self, messages, **kwargs):
        self.rewrites.append(messages)
        return json.dumps({"question": "What datasets does the attention paper use?"})

    def stream_chat(self, messages, **kwargs):
        self.inputs.append(messages)
        payload = json.loads(messages[-1]["content"])
        data = json.dumps({"answer": "它使用六层。\nEvidence stays grounded 🧪.",
                           "sources": [payload["chunks"][0]["chunk_id"], "fabricated-id"],
                           "confidence": 0.9})
        try:
            for index in range(0, len(data), 5):
                if self.fail and index > 35:
                    raise RuntimeError("simulated provider disconnect")
                yield data[index:index + 5]
        finally:
            self.closed += 1


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("RAG_VECTOR_BACKEND", "chroma")
    monkeypatch.setenv("CHAT_HISTORY_MAX_TURNS", "1")
    url = f"sqlite:///{(tmp_path / 'chat.sqlite3').as_posix()}"
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "head")
    app = create_app(database_url=url, data_root=tmp_path)
    with app.state.database.get_session() as session:
        session.add_all([PaperModel(paper_id=p, title=p, authors=[], embedding_status="COMPLETED")
                         for p in ("attention", "second")])
        session.commit()
    model, retriever = Model(), Retriever()
    app.state.questions.reader_for = lambda ids: NS(qa=PaperQA(retriever, model))
    return app, model, retriever, url, tmp_path


def parse_sse(text):
    events = []
    for frame in text.split("\n\n"):
        if not frame.strip():
            continue
        lines = frame.splitlines()
        event = next(line[7:] for line in lines if line.startswith("event: "))
        data = json.loads("\n".join(line[6:] for line in lines if line.startswith("data: ")))
        events.append({"event": event, "data": data})
    return events


def ask(client, conversation_id, question):
    response = client.post(f"/api/v1/conversations/{conversation_id}/messages/stream",
                           json={"question": question})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    return parse_sse(response.text)


def test_title_generation_uses_the_selected_chat_endpoint(monkeypatch):
    from app.services import conversations

    monkeypatch.setenv("LOCAL_QWEN_API_KEY", "fixture-key")
    monkeypatch.setenv("LOCAL_QWEN_BASE_URL", "http://127.0.0.1:18510/v1")

    class TitleClient:
        def __init__(self, *, api_key, base_url, timeout, max_retries):
            assert (api_key, base_url, max_retries) == ("fixture-key", "http://127.0.0.1:18510/v1", 0)
            assert timeout <= 8.0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

    def respond(_client, model, messages, _timeout, **kwargs):
        assert model == "qwen3-4b-local"
        assert messages[-1]["content"] == "请问论文比较了哪些基线？"
        return NS(choices=[NS(message=NS(content='{"title":"实验基线对比"}'))])

    monkeypatch.setattr(conversations, "OpenAI", TitleClient)
    monkeypatch.setattr(conversations, "chat_response", respond)
    assert conversations._generate_title("请问论文比较了哪些基线？", "qwen") == "实验基线对比"


def test_project_threads_follow_question_activity_and_delete_their_exports(setup, monkeypatch):
    app, model, retriever, _, _ = setup
    monkeypatch.setenv("LOCAL_QWEN_API_KEY", "fixture-key")
    monkeypatch.setattr(app.state.questions, "reader_for", lambda ids, **_: NS(qa=PaperQA(retriever, model)))
    title_calls = []

    def title_for(question, model_id):
        title_calls.append((question, model_id))
        return "Attention layers"

    monkeypatch.setattr("app.services.conversations._generate_title", title_for)
    with TestClient(app) as client:
        first = client.post("/api/v1/conversations", json={"paper_ids": ["attention"], "auto_title": True}).json()
        assert first["title"] == "新对话"
        first_id = first["conversation_id"]
        response = client.post(f"/api/v1/conversations/{first_id}/messages/stream",
                               json={"question": "How many layers?", "model_id": "qwen"})
        first_answer = parse_sse(response.text)[-1]
        assert first_answer["event"] == "done"
        assert title_calls == [("How many layers?", "qwen")]
        assert client.get(f"/api/v1/conversations/{first_id}").json()["title"] == "Attention layers"

        second_id = client.post("/api/v1/conversations", json={"paper_ids": ["attention"]}).json()["conversation_id"]
        second_answer = ask(client, second_id, "What does it use?")[-1]["data"]["answer_id"]
        ask(client, first_id, "What about its evidence?")
        renamed = client.patch(f"/api/v1/conversations/{second_id}", json={"title": "  Baselines  "}).json()
        assert renamed["title"] == "Baselines"
        threads = client.get("/api/v1/conversations", params={"paper_id": "attention"}).json()
        assert [thread["conversation_id"] for thread in threads] == [first_id, second_id]
        activity = client.post("/api/v1/conversations/paper-activity", json={"paper_ids": ["attention", "second"]}).json()
        assert activity == {"attention": threads[0]["last_question_at"]}

        active = app.state.conversations.begin(second_id, "Another question")
        assert client.delete(f"/api/v1/conversations/{second_id}").status_code == 409
        app.state.conversations.fail(active, "cancelled", "test cancellation")
        assert client.delete(f"/api/v1/conversations/{second_id}").status_code == 204
        assert client.get(f"/api/v1/conversations/{second_id}").status_code == 404
        assert client.get(f"/api/v1/answers/{second_answer}/export").status_code == 404
        assert client.get(f"/api/v1/answers/{first_answer['data']['answer_id']}/export").status_code == 200
        assert title_calls == [("How many layers?", "qwen")]


def test_fast_single_and_multi_paper_turns_select_int8_and_are_persisted(setup):
    app, model, retriever, _, _ = setup
    requested = []

    def reader_for(ids, *, reranker_precision="fp32"):
        requested.append((ids, reranker_precision))
        return NS(qa=PaperQA(retriever, model))

    app.state.questions.reader_for = reader_for
    with TestClient(app) as client:
        single = client.post("/api/v1/conversations", json={"paper_ids": ["attention"]}).json()["conversation_id"]
        path = f"/api/v1/conversations/{single}/messages/stream"
        response = client.post(path, json={"question": "What is the architecture?", "answer_mode": "fast"})
        assert response.status_code == 200
        events = parse_sse(response.text)
        assert events[-1]["event"] == "done"
        assert events[0]["data"]["context"]["answer_mode"] == "fast"
        assert events[-1]["data"]["context"]["answer_mode"] == "fast"
        assert ask(client, single, "What else?")[-1]["data"]["context"]["answer_mode"] == "standard"
        history = client.get(f"/api/v1/conversations/{single}").json()["turns"]
        assert [turn["context"]["answer_mode"] for turn in history] == ["fast", "standard"]
        assert requested == [(["attention"], "int8"), (["attention"], "fp32")]
        multi = client.post("/api/v1/conversations",
                            json={"paper_ids": ["attention", "second"]}).json()["conversation_id"]
        response = client.post(f"/api/v1/conversations/{multi}/messages/stream",
                               json={"question": "Compare", "answer_mode": "fast"})
        assert response.status_code == 200
        assert parse_sse(response.text)[-1]["event"] == "done"
        assert requested[-1] == (["attention", "second"], "int8")
        history = client.get(f"/api/v1/conversations/{multi}").json()["turns"]
        assert [turn["context"]["answer_mode"] for turn in history] == ["fast"]


def test_supplement_override_is_per_message_and_only_for_one_paper(setup):
    app, model, retriever, _, _ = setup
    requested = []

    def reader_for(ids, **options):
        requested.append(options)
        return NS(qa=PaperQA(retriever, model))

    app.state.questions.reader_for = reader_for
    with TestClient(app) as client:
        for ids in (["attention"], ["attention", "second"]):
            cid = client.post("/api/v1/conversations", json={"paper_ids": ids}).json()["conversation_id"]
            for enabled in (True, False):
                body = {"question": "How many layers?", "answer_mode": "fast", "single_paper_supplement": enabled}
                events = parse_sse(client.post(f"/api/v1/conversations/{cid}/messages/stream", json=body).text)
                assert events[-1]["event"] == "done"
                expected = enabled if len(ids) == 1 else None
                assert events[-1]["data"]["context"].get("single_paper_supplement") is expected
                assert requested[-1].get("single_paper_supplement") is expected
                assert requested[-1]["reranker_precision"] == "int8"


def test_default_single_paper_uses_direct_deepseek_stream(setup, monkeypatch):
    app, model, retriever, _, _ = setup
    monkeypatch.setenv("SINGLE_PAPER_DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("RAG_STRICT_SUPPORT_ENABLED", "false")
    service = app.state.questions
    service.reader_for = QuestionService.reader_for.__get__(service)
    monkeypatch.setattr("app.services.questions.create_vector_store", lambda *args, **kwargs: object())
    clients = []
    retrieval_options = []

    def model_client(**kwargs):
        clients.append(kwargs)
        return model

    def paper_retriever(**kwargs):
        retrieval_options.append(kwargs)
        return retriever

    monkeypatch.setattr("app.services.questions.DeepSeekClient", model_client)
    monkeypatch.setattr("rag_reader.pipeline.PaperRetriever", paper_retriever)
    with TestClient(app) as client:
        cid = client.post("/api/v1/conversations", json={"paper_ids": ["attention"]}).json()["conversation_id"]
        response = client.post(f"/api/v1/conversations/{cid}/messages/stream",
                               json={"question": "How many layers?", "answer_mode": "fast"})
    assert response.status_code == 200
    events = parse_sse(response.text)
    answer = events[-1]["data"]["answer"]
    assert events[-1]["event"] == "done" and answer["citations"][0]["page"] == 1
    assert len([e for e in events if e["event"] == "delta"]) > 1
    stages = {e["data"]["stage"] for e in events if e["event"] == "status"}
    assert not stages.intersection({"supplementing", "verifying", "grounded"})
    assert len(clients) == len(model.inputs) == 1
    assert clients[0]["model"] == "deepseek-v4-pro"
    assert clients[0]["thinking"] is False and clients[0]["json_output"] is True
    assert retrieval_options[0]["single_paper_limits"] == (20, 10)
    assert retrieval_options[0]["reranker"].precision == "int8"


def test_configured_answer_model_is_selectable_and_recorded(setup, monkeypatch):
    app, model, retriever, _, _ = setup
    monkeypatch.setenv("SINGLE_PAPER_DEEPSEEK_API_KEY", "cloud-test-key")
    monkeypatch.setenv("LOCAL_QWEN_API_KEY", "local-test-key")
    monkeypatch.setenv("LOCAL_QWEN_BASE_URL", "http://127.0.0.1:18510/v1")
    monkeypatch.setenv("RAG_ANSWER_MODELS_JSON", json.dumps([{
        "id": "research-model", "label": "Custom", "model": "example", "base_url": "https://models.example/v1",
        "api_key": "custom-test-key",
    }]))
    service = app.state.questions
    service.reader_for = QuestionService.reader_for.__get__(service)
    monkeypatch.setattr("app.services.questions.create_vector_store", lambda *args, **kwargs: object())
    monkeypatch.setattr("rag_reader.pipeline.PaperRetriever", lambda **kwargs: retriever)
    clients = []

    def model_client(**kwargs):
        clients.append(kwargs)
        return model

    monkeypatch.setattr("app.services.questions.DeepSeekClient", model_client)
    with TestClient(app) as client:
        options = client.get("/api/v1/answer-models").json()
        assert options == [{"id": "deepseek", "label": "DeepSeek V4 Pro"},
                           {"id": "qwen", "label": "Qwen3-4B（本机）"},
                           {"id": "research-model", "label": "Custom"}]
        cid = client.post("/api/v1/conversations", json={"paper_ids": ["attention"]}).json()["conversation_id"]
        url = f"/api/v1/conversations/{cid}/messages/stream"
        assert client.post(url, json={"question": "Which model?", "model_id": "unknown"}).status_code == 422
        assert client.get(f"/api/v1/conversations/{cid}").json()["turn_count"] == 0
        local = client.post(url, json={"question": "Which model?", "model_id": "qwen"})
        assert parse_sse(local.text)[-1]["data"]["context"]["model_id"] == "qwen"
        cloud = client.post(url, json={"question": "What else?", "model_id": "deepseek"})
        assert parse_sse(cloud.text)[-1]["data"]["context"]["model_id"] == "deepseek"
        turns = client.get(f"/api/v1/conversations/{cid}").json()["turns"]
        assert [turn["context"]["model_id"] for turn in turns] == ["qwen", "deepseek"]
    assert clients[0]["model"] == "qwen3-4b-local" and clients[0]["api_key"] == "local-test-key"
    assert clients[1]["model"] == "deepseek-v4-pro" and clients[1]["api_key"] == "cloud-test-key"


def test_history_followup_retrieval_citations_and_restart(setup):
    app, model, retriever, url, root = setup
    with TestClient(app) as client:
        created = client.post("/api/v1/conversations", json={"paper_ids": ["attention", "second"]})
        assert created.status_code == 201
        cid = created.json()["conversation_id"]
        first = ask(client, cid, "What is the architecture?")
        assert first[-1]["event"] == "done"
        assert len([e for e in first if e["event"] == "delta"]) > 2
        assert "".join(e["data"]["text"] for e in first if e["event"] == "delta") == first[-1]["data"]["answer"]["answer"]
        assert first[-1]["data"]["answer"]["sources"] == ["attention-1"]
        aid = first[-1]["data"]["answer_id"]
        assert client.get(f"/api/v1/answers/{aid}/evidence").json()[0]["page"] == 1
        assert "Original evidence" in client.get(f"/api/v1/answers/{aid}/export").text
        second = ask(client, cid, "它用了哪些数据集？")
        assert second[-1]["data"]["context"]["history_turns"] == 1
        assert any(query == "What datasets does the attention paper use?" for _, query in retriever.queries)
        assert model.inputs[-1][1]["role"] == "user"
        assert model.inputs[-1][2]["role"] == "assistant"
        assert model.rewrites[-1][1]["content"] == "What is the architecture?"
        ask(client, cid, "还有哪些限制？")
        assert model.rewrites[-1][1]["content"] == "它用了哪些数据集？"
        isolated = client.post("/api/v1/conversations", json={"paper_ids": ["attention"]}).json()["conversation_id"]
        events = ask(client, isolated, "Independent question")
        assert events[-1]["data"]["context"]["history_turns"] == 0
        assert len(model.inputs[-1]) == 2
        listed = client.get("/api/v1/conversations", params=[("paper_id", "second"), ("paper_id", "attention")]).json()
        assert [item["conversation_id"] for item in listed] == [cid]
    restarted = create_app(database_url=url, data_root=root)
    with TestClient(restarted) as client:
        snapshot = client.get(f"/api/v1/conversations/{cid}").json()
        assert [turn["status"] for turn in snapshot["turns"]] == ["completed"] * 3
        page = client.get(f"/api/v1/conversations/{cid}?limit=1").json()
        assert page["has_older"] and page["turns"][0]["turn_number"] == 3
        assert client.get(f"/api/v1/conversations/{cid}?before=3").json()["turns"][-1]["turn_number"] == 2


def test_failed_and_cancelled_turns_never_become_history(setup):
    app, model, _, _, _ = setup
    service = app.state.conversations
    cid = service.create(["attention"])["conversation_id"]
    model.fail = True
    with TestClient(app) as client:
        events = ask(client, cid, "Will fail")
        assert events[-1]["event"] == "error"
        assert not any(event["event"] == "done" for event in events)
        snapshot = client.get(f"/api/v1/conversations/{cid}").json()
        assert snapshot["active_turn_id"] is None
        assert snapshot["turns"][0]["status"] == "failed"
        assert snapshot["turns"][0]["answer"] is None
    model.fail = False
    turn = service.begin(cid, "Close during answer")
    iterator = service.stream(turn)
    while next(iterator)["event"] != "delta":
        pass
    iterator.close()
    assert model.closed == 2
    assert service.get(cid)["turns"][-1]["status"] == "cancelled"
    following = service.begin(cid, "Try again")
    assert following.history == []
    list(service.stream(following))
    assert service.get(cid)["turns"][-1]["status"] == "completed"


@pytest.mark.parametrize(("model_id", "provider_error", "expected"), [
    ("qwen", DeepSeekNetworkError, "请确认千问服务已启动"),
    ("deepseek", DeepSeekTimeoutError, "DeepSeek V4 Pro 响应超时"),
])
def test_stream_connection_error_names_selected_model_and_is_saved(setup, monkeypatch, model_id, provider_error, expected):
    app, model, retriever, _, _ = setup
    monkeypatch.setenv("LOCAL_QWEN_API_KEY", "local-test-key")
    monkeypatch.setenv("SINGLE_PAPER_DEEPSEEK_API_KEY", "cloud-test-key")

    def fail_stream(*args, **kwargs):
        raise provider_error("raw provider diagnostic")

    monkeypatch.setattr(model, "stream_chat", fail_stream)
    app.state.questions.reader_for = lambda ids, **options: NS(qa=PaperQA(retriever, model))
    with TestClient(app) as client:
        cid = client.post("/api/v1/conversations", json={"paper_ids": ["attention"]}).json()["conversation_id"]
        response = client.post(f"/api/v1/conversations/{cid}/messages/stream",
                               json={"question": "What datasets were used?", "model_id": model_id})
        snapshot = client.get(f"/api/v1/conversations/{cid}").json()

    event = parse_sse(response.text)[-1]
    assert event["event"] == "error"
    assert expected in event["data"]["message"]
    assert "raw provider diagnostic" not in event["data"]["message"]
    assert snapshot["active_turn_id"] is None
    turn, = snapshot["turns"]
    assert turn["status"] == "failed" and turn["answer"] is None
    assert turn["context"]["model_id"] == model_id
    assert turn["error"] == event["data"]["message"]


def test_concurrent_turn_and_expired_lease_are_safe(setup):
    app, _, _, _, _ = setup
    service = app.state.conversations
    cid = service.create(["attention"])["conversation_id"]
    first = service.begin(cid, "First")
    with pytest.raises(ConversationBusyError):
        service.begin(cid, "Concurrent")
    with TestClient(app) as client:
        assert client.post(f"/api/v1/conversations/{cid}/messages/stream", json={"question": "Concurrent"}).status_code == 409
    with app.state.database.get_session() as session:
        session.get(ConversationModel, cid).active_since = utc_now() - timedelta(hours=1)
        session.commit()
    second = service.begin(cid, "Recovered")
    assert service.get(cid)["turns"][0]["status"] == "interrupted"
    with pytest.raises(ConversationBusyError):
        service._complete(first, "old", {"answer": "old"})
    service.fail(first, "cancelled", "old disconnected")
    assert service.get(cid)["active_turn_id"] == second.turn_id
    list(service.stream(second))


def test_api_validates_scope_and_question_before_streaming(setup):
    app, *_ = setup
    with TestClient(app) as client:
        assert client.post("/api/v1/conversations", json={"paper_ids": ["attention", "attention"]}).status_code == 422
        assert client.post("/api/v1/conversations", json={"paper_ids": ["missing"]}).status_code == 404
        assert client.get("/api/v1/conversations/missing").status_code == 404
        cid = client.post("/api/v1/conversations", json={"paper_ids": ["attention"]}).json()["conversation_id"]
        assert client.post(f"/api/v1/conversations/{cid}/messages/stream", json={"question": "  "}).status_code == 422
        assert client.post(f"/api/v1/conversations/{cid}/messages/stream", json={"question": "x", "history": []}).status_code == 422


def test_history_and_entire_prompt_have_explicit_budgets(setup):
    app, model, *_ = setup
    service = app.state.conversations
    service.settings = ConversationSettings(history_max_chars=100, prompt_max_chars=4000)
    cid = service.create(["attention"])["conversation_id"]
    first = service.begin(cid, "x" * 200)
    list(service.stream(first))
    second = service.begin(cid, "follow up")
    assert second.history == []
    list(service.stream(second))
    assert len(json.dumps(model.inputs[-1], ensure_ascii=False)) <= 4000
    chunk = DocumentChunk(chunk_id="a", paper_id="a", text="word\n" * 4000)
    messages, used = _fit_evidence("system", {"chunks": []}, [], [chunk], 4000)
    assert len(json.dumps(messages, ensure_ascii=False)) <= 4000
    assert 0 < len(used[0].text) < len(chunk.text)


@pytest.mark.parametrize("text", [
    '中文 "quoted"\\path\nnext 🧪',
    "a closing brace } and an answer key: \"answer\": \"fake\"",
])
def test_json_answer_decoder_handles_every_escape_boundary(text):
    content = json.dumps({"question": 'question with "answer": "fake"', "answer": text,
                          "sources": [], "confidence": 0.5}, ensure_ascii=True)
    decoder = AnswerTextDecoder()
    assert "".join(decoder.feed(char) for char in content) == text


def test_provider_stream_yields_before_completion_and_closes():
    steps = []

    class Stream:
        def __iter__(self):
            steps.append("first")
            yield NS(choices=[NS(delta=NS(content="hello"), finish_reason=None)], usage=None)
            steps.append("second")
            yield NS(choices=[NS(delta=NS(content=" world"), finish_reason="stop")], usage=None)
            yield NS(choices=[], usage={"prompt_tokens": 7, "completion_tokens": 2})

        def close(self):
            steps.append("closed")

    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return Stream()
    client = DeepSeekClient(api_key="local-fixture", _client=NS(chat=NS(completions=NS(create=create))))
    iterator = client.stream_chat([{"role": "user", "content": "hello"}])
    assert next(iterator) == "hello" and steps == ["first"]
    assert "".join(iterator) == " world"
    assert calls[0]["stream"] is True
    assert client.get_token_usage()["last"]["total_tokens"] == 9
    assert steps[-1] == "closed"


def test_truncated_provider_output_is_not_a_successful_stream():
    class Stream:
        def __iter__(self):
            yield NS(choices=[NS(delta=NS(content="partial"), finish_reason="length")], usage=None)
        def close(self):
            pass
    client = DeepSeekClient(api_key="local-fixture", _client=NS(chat=NS(completions=NS(create=lambda **kw: Stream()))))
    with pytest.raises(DeepSeekResponseError, match="length"):
        list(client.stream_chat([{"role": "user", "content": "hello"}]))


def test_sse_reaches_http_client_before_generation_finishes(setup, monkeypatch):
    """A real socket avoids TestClient's buffering and proves incremental API → UI delivery."""
    import socket
    import threading
    import time
    import uvicorn
    from Auto_Paper_UI.api_client import stream_conversation

    app, model, *_ = setup
    release = threading.Event()
    reached_tail = threading.Event()
    original = model.stream_chat

    def gated(messages, **kwargs):
        stream = original(messages, **kwargs)
        count = 0
        try:
            for delta in stream:
                yield delta
                count += 1
                if count == 6:
                    reached_tail.set()
                    if not release.wait(10):
                        raise RuntimeError("test did not receive initial deltas")
        finally:
            stream.close()

    model.stream_chat = gated
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="on"))
    thread = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.started
        monkeypatch.setenv("AUTO_PAPER_API_URL", f"http://127.0.0.1:{port}")
        cid = app.state.conversations.create(["attention"])["conversation_id"]
        iterator = stream_conversation(cid, "A streaming question")
        initial = []
        while not initial or initial[-1]["event"] != "delta":
            initial.append(next(iterator))
        assert not release.is_set()
        assert app.state.conversations.get(cid)["turns"][0]["status"] == "generating"
        release.set()
        remaining = list(iterator)
        assert remaining[-1]["event"] == "done"
        assert app.state.conversations.get(cid)["turns"][0]["status"] == "completed"
        release.clear()
        cid2 = app.state.conversations.create(["attention"])["conversation_id"]
        interrupted = stream_conversation(cid2, "Disconnect before completion")
        while next(interrupted)["event"] != "delta":
            pass
        interrupted.close()
        release.set()
        deadline = time.monotonic() + 5
        snapshot = app.state.conversations.get(cid2)
        while snapshot["active_turn_id"] and time.monotonic() < deadline:
            time.sleep(0.02)
            snapshot = app.state.conversations.get(cid2)
        assert snapshot["active_turn_id"] is None
        assert snapshot["turns"][0]["status"] == "cancelled"
        assert snapshot["turns"][0]["answer"] is None
    finally:
        release.set()
        server.should_exit = True
        thread.join(10)
        sock.close()
    assert not thread.is_alive()
