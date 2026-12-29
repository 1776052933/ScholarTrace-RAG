"""M4 Streamlit interaction checks without network or model calls."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from threading import Event
from time import monotonic, sleep

from PIL import Image
from streamlit.testing.v1 import AppTest

from tests.ui.test_ui_app import _result


APP_PATH = Path(__file__).resolve().parents[2] / "Auto_Paper_UI" / "ui_app.py"


def _offline_api(monkeypatch, *, connected: bool = True, **source_status):
    from Auto_Paper_UI import ui_app  # noqa: F401 - add UI directory to import path
    import api_client

    monkeypatch.setattr(api_client, "api_status", lambda: {
        "connected": connected, "database": connected,
        "deepseek": False, "serpapi": False, "openalex": False,
        **source_status,
    })
    monkeypatch.setattr(api_client, "search_history", lambda **_: {"items": [], "has_more": False, "total": 0})
    monkeypatch.setattr(api_client, "paper_library", lambda: [])
    monkeypatch.setattr(api_client, "recent_conversations", lambda *args, **kwargs: [])
    monkeypatch.setattr(api_client, "paper_collections", lambda: [])
    monkeypatch.setattr(api_client, "answer_models", lambda: [{"id": "qwen", "label": "Qwen3-4B（本机）"}])
    monkeypatch.setattr(api_client, "stored_reading_guide", lambda _paper_id: None)
    monkeypatch.setattr(api_client, "conversation_paper_activity", lambda _ids: {})
    monkeypatch.setattr(api_client, "research_models", lambda: {"default_label": None, "models": [
        {"id": "deepseek", "provider": "DeepSeek", "kind": "api", "label": "DeepSeek 测试项",
         "configured": True, "model": "deepseek-v4-pro", "enabled_models": ["deepseek-v4-pro", "deepseek-flash"]},
        {"id": "local-qwen", "provider": "本地模型", "kind": "local", "label": "本地千问测试项",
         "configured": True, "model": None, "enabled_models": []},
    ]})
    monkeypatch.setattr(api_client, "available_research_models", lambda *_, **__: {
        "models": ["deepseek-v4-pro", "deepseek-flash"], "updated_at": "2026-12-23T08:00:00Z",
    })
    return api_client


def test_sidebar_shows_search_sources_in_equal_columns_without_service_status(monkeypatch):
    _offline_api(monkeypatch, pubmed=True, acl_anthology=True, semantic_scholar=False,
                 serpapi=True, openalex=True, database_backend="mysql", deepseek=True)
    app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    sidebar = {item.value for item in app.sidebar.markdown}
    assert {
        "通用检索：Google Scholar、OpenAlex、arXiv",
        "定向检索：PubMed（医学）、ACL Anthology（会刊）",
    } <= sidebar
    assert [column.proto.weight for column in app.sidebar.get("column")] == [0.5, 0.5, 0.5, 0.5]
    assert "API 已连接 · MySQL 可用 · 模型已配置" not in sidebar
    assert any(item.value == "Semantic Scholar 待启用" for item in app.sidebar.get("caption"))
    assert not app.exception


def test_selecting_research_model_sends_only_public_model_id(monkeypatch):
    api = _offline_api(monkeypatch)
    requests = []

    def send_request(method, path, *, payload):
        requests.append((method, path, payload))
        return {"job_id": "research-model-fixture"}

    monkeypatch.setattr(api, "_request", send_request)
    monkeypatch.setattr(api, "poll_workflow", lambda _job_id: {"status": "running", "progress": 25})
    app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    app.sidebar.text_area(key="research_query").set_value("Retrieval failures in QASPER")
    model_selector = app.sidebar.selectbox(key="research_model")
    assert model_selector.options == ["deepseek-v4-pro（API 调用）", "deepseek-flash（API 调用）", "本地千问测试项"]
    model_selector.set_value("deepseek:deepseek-flash")
    next(button for button in app.sidebar.button if button.label == "开始检索").click().run(timeout=20)
    assert not app.exception
    assert len(requests) == 1
    method, path, payload = requests[0]
    assert (method, path) == ("POST", "/api/v1/jobs")
    assert payload["research_model_id"] == "deepseek"
    assert payload["research_model_name"] == "deepseek-flash"
    assert not {"download_papers", "max_papers"} & payload.keys()
    assert {"api_key", "model_path"}.isdisjoint(payload)


def test_new_vendor_key_loads_searchable_model_choices_and_saves_selection(monkeypatch):
    api = _offline_api(monkeypatch)
    gemini = {"id": "gemini", "provider": "Google Gemini", "kind": "api", "label": "Gemini 测试项",
              "configured": False, "model": "gemini-default", "enabled_models": []}
    monkeypatch.setattr(api, "research_models", lambda: {"default_label": None, "models": [gemini]})
    requests, saves = [], []

    def list_models(vendor, *, api_key, refresh):
        requests.append((vendor, api_key, refresh))
        return {"models": ["gemini-option-a", "gemini-option-b"], "updated_at": "2026-12-23T08:00:00Z"}

    def save(vendor, fields):
        saves.append((vendor, fields))
        gemini.update(configured=True, model=fields["model"])
        gemini["enabled_models"].append(fields["model"])
        return {"ok": True, "message": "已保存", "saved": True}

    monkeypatch.setattr(api, "available_research_models", list_models)
    monkeypatch.setattr(api, "save_research_model", save)
    app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    assert not app.exception and not requests
    app.sidebar.text_input(key="research_api_key_gemini").set_value("fixture-key").run(timeout=20)
    app.sidebar.button(key="refresh_research_models_gemini").click().run(timeout=20)
    chooser = app.sidebar.selectbox(key="research_cloud_model_gemini")
    assert chooser.options == ["gemini-option-a", "gemini-option-b"]
    chooser.set_value("gemini-option-b").run(timeout=20)
    app.sidebar.button(key="save_research_model_gemini").click().run(timeout=20)
    assert not app.exception
    assert requests[0] == ("gemini", "fixture-key", True)
    assert saves == [("gemini", {"api_key": "fixture-key", "model": "gemini-option-b"})]
    assert app.sidebar.text_input(key="research_api_key_gemini").value == ""
    assert app.sidebar.selectbox(key="research_model").value == "gemini:gemini-option-b"
    app.sidebar.selectbox(key="research_cloud_model_gemini").set_value("gemini-option-a").run(timeout=20)
    app.sidebar.button(key="save_research_model_gemini").click().run(timeout=20)
    assert not app.exception
    assert app.sidebar.selectbox(key="research_model").options == ["gemini-option-a（API 调用）", "gemini-option-b（API 调用）"]
    assert saves[-1] == ("gemini", {"model": "gemini-option-a"})


def test_candidate_selection_submits_selected_paper_ids(monkeypatch):
    ui_app = _offline_api(monkeypatch)
    import conversation_panel

    submissions = []
    ingestions = {"status": "queued", "result": {"papers": []}, "progress": 0}
    monkeypatch.setattr(ui_app, "start_selected_ingestion", lambda job_id, paper_ids: (
        submissions.append((job_id, paper_ids)) or {"job_id": "ingestion-1", **ingestions}
    ))
    monkeypatch.setattr(ui_app, "poll_workflow", lambda _job_id: ingestions.copy())
    monkeypatch.setattr(conversation_panel, "recent_conversations", lambda ids, **_: [])
    monkeypatch.setattr(conversation_panel, "answer_models", lambda: [{"id": "local", "label": "本机模型"}])

    app = AppTest.from_file(str(APP_PATH))
    app.run(timeout=20)
    result = _result()
    result["stages"]["literature_database"].update(
        download_enabled=False, download_results=[], ingestion_results=[]
    )
    result["stages"]["ranking_agent"]["result"]["papers"].extend([
        {"paper_id": "paper-2", "title": "Earlier batch paper"},
        {"paper_id": "paper-3", "title": "Failed paper"},
    ])
    app.session_state["result"] = result
    app.session_state["last_workflow_job_id"] = "discovery-1"
    app.run(timeout=20)
    assert not app.exception
    selection_panel = next(panel for panel in app.expander if panel.label == "选择论文入库")
    assert all(button.label != "选中前 3 篇" for button in app.button)
    assert [metric.label for metric in app.metric[:4]] == ["检索结果数", "候选论文数", "入库论文数", "总耗时"]
    assert app.metric[2].value == "0 篇"
    assert any(message.value == "本次暂无已入库论文。" for message in app.info)
    page = app.number_input(key="ingested_page_discovery-1")
    assert page.label == "页码" and page.value == 1 and page.disabled
    assert not any(area.label == "论文问题" for area in app.text_area)
    assert any(item.value == "已选0篇，本次最多可选20篇，入库后即可问答" for item in app.get("caption"))
    selector = next(widget for widget in selection_panel.multiselect if widget.label == "已选论文")
    assert selector.options == ["1. Example paper", "2. Earlier batch paper", "3. Failed paper"]
    assert selector.value == []
    assert next(button for button in app.button if button.label == "下载并入库").disabled
    selector.set_value(["paper-1"]).run(timeout=20)
    assert any(item.value == "已选1篇，本次最多可选20篇，入库后即可问答" for item in app.get("caption"))
    next(button for button in app.button if button.label == "下载并入库").click()
    app.run(timeout=20)
    assert not app.exception
    assert submissions == [("discovery-1", ["paper-1"])]
    assert app.session_state["last_ingestion_job_id"] == "ingestion-1"

    ingestions.update(status="completed", progress=100, result={"papers": [
        {"paper_id": "paper-1", "title": "Example paper", "status": "completed", "elapsed_seconds": 3.2},
    ]})
    app.run(timeout=20)
    assert not app.exception
    assert app.metric[2].value == "1 篇"
    progress = next(frame.value for frame in app.dataframe if "片段数" in frame.value.columns and "尝试次数" in frame.value.columns)
    assert progress.columns.tolist()[-3:] == ["片段数", "耗时", "说明"]
    assert progress["耗时"].tolist() == ["3.2 秒"]
    indexed_tab = next(tab for tab in app.tabs if tab.label == "入库论文")
    assert any('class="ap-paper-card"' in item.proto.body and "Example paper" in item.proto.body
               for item in indexed_tab.get("html"))
    app.button(key="read_ingested").click().run(timeout=20)
    assert app.session_state["reader_scope"] == ["paper-1"]
    question = next(area for area in app.text_area if area.label == "论文问题")
    calls = []
    monkeypatch.setattr(conversation_panel, "create_conversation", lambda paper_ids, *, auto_title: (
        calls.append((paper_ids, auto_title)) or {"conversation_id": "fixture-conversation"}
    ))

    monkeypatch.setattr(conversation_panel, "get_conversation", lambda _id: {"turns": []})

    def stream(conversation_id, question, **options):
        calls.append((conversation_id, question))
        yield {"event": "done", "data": {"answer_id": "fixture-answer", "answer": {"answer": "Evidence"}}}

    monkeypatch.setattr(conversation_panel, "stream_conversation", stream)
    question.set_value("What is its method?")
    next(button for button in app.button if button.label == "发送问题").click().run(timeout=20)
    assert not app.exception
    assert calls == [(["paper-1"], True), ("fixture-conversation", "What is its method?")]

    source_id = "d" * 32
    latest = {"job_id": "ingestion-1", **ingestions}
    earlier = {"job_id": "ingestion-2", "status": "partial_success", "result": {"papers": [
        {"paper_id": "paper-1", "status": "completed"},
        {"paper_id": "paper-2", "status": "completed"},
        {"paper_id": "paper-3", "status": "failed"},
    ]}}
    monkeypatch.setattr(ui_app, "research_view", lambda _job_id: {
        "job": {"job_id": source_id, "query": "Archived search", "result": result, "status": "completed"},
        "options": None, "ingestion": latest, "ingestions": [latest, earlier],
    })
    restored = AppTest.from_file(str(APP_PATH))
    restored.query_params["job"] = source_id
    restored.run(timeout=20)
    assert not restored.exception
    assert restored.metric[2].value == "2 篇"
    restored.button(key="nav_reader").click().run(timeout=20)
    assert [button.label for button in restored.button if (button.key or "").startswith("reader_project_name_")] == [
        "Example paper", "Earlier batch paper",
    ]


def test_ingested_papers_have_independent_pagination(monkeypatch):
    _offline_api(monkeypatch, connected=False)
    result = _result()
    result["stages"]["ranking_agent"]["result"]["papers"].extend(
        {"paper_id": f"paper-{rank}", "title": f"Paper {rank}"} for rank in range(2, 12)
    )
    ingestions = result["stages"]["literature_database"]["ingestion_results"]
    ingestions.extend({"paper_id": f"paper-{rank}", "success": True} for rank in range(2, 12))

    app = AppTest.from_file(str(APP_PATH))
    app.session_state["last_workflow_job_id"] = "paged-search"
    app.session_state["result"] = result
    app.run(timeout=20)

    page = app.number_input(key="ingested_page_paged-search")
    assert page.value == 1 and not page.disabled
    page.set_value(2).run(timeout=20)

    assert not app.exception
    assert app.number_input(key="candidate_page_paged-search").value == 1
    indexed = next(tab for tab in app.tabs if tab.label == "入库论文")
    cards = [item.proto.body for item in indexed.get("html") if 'class="ap-paper-card"' in item.proto.body]
    assert len(cards) == 1 and "11. Paper 11" in cards[0]
    app.button(key="nav_reader").click().run(timeout=20)
    assert sum((button.key or "").startswith("reader_project_name_") for button in app.button) == 11
    app.button(key="nav_search").click().run(timeout=20)

    ingestions.pop()
    app.session_state["result"] = result
    app.run(timeout=20)
    page = app.number_input(key="ingested_page_paged-search")
    assert not app.exception
    assert page.value == 1 and page.disabled


def test_smart_reader_groups_threads_and_guide_by_paper(monkeypatch):
    api_client = _offline_api(monkeypatch)
    import conversation_panel

    result = _result()
    result["stages"]["ranking_agent"]["result"]["papers"].append({"paper_id": "paper-2", "title": "Other paper"})
    result["stages"]["literature_database"]["ingestion_results"].append({"paper_id": "paper-2", "success": True})
    sessions = {"paper-1": ["Research question", "Which baseline?"], "paper-2": ["How was it tested?"]}
    monkeypatch.setattr(conversation_panel, "recent_conversations", lambda ids, **_: [
        {"conversation_id": f"{ids[0]}-{index}", "title": title, "updated_at": "2026-12-25T12:00:00"}
        for index, title in enumerate(sessions[ids[0]])
    ])
    monkeypatch.setattr(conversation_panel, "get_conversation", lambda _: {"turns": []})
    monkeypatch.setattr(api_client, "answer_models", lambda: [
        {"id": "qwen", "label": "本机千问"}, {"id": "deepseek", "label": "DeepSeek"},
    ])
    monkeypatch.setattr(api_client, "stored_reading_guide", lambda paper_id: {"method": f"Saved guide for {paper_id}"})

    app = AppTest.from_file(str(APP_PATH))
    app.session_state["last_workflow_job_id"] = "reader-test"
    app.session_state["result"] = result
    app.run(timeout=20)
    app.button(key="nav_reader").click().run(timeout=20)
    assert {"Research question", "Which baseline?"} <= {button.label for button in app.button}
    next(button for button in app.button if button.label == "Example paper").click().run(timeout=20)
    assert not any(button.label == "Research question" for button in app.button)
    next(button for button in app.button if button.label == "Example paper").click().run(timeout=20)
    assert any(button.label == "Research question" for button in app.button)
    next(button for button in app.button if button.label == "Other paper").click().run(timeout=20)
    assert "How was it tested?" in [button.label for button in app.button]
    assert "Which baseline?" not in [button.label for button in app.button]
    next(button for button in app.button if button.label == "新建对话" and (button.key or "").endswith(
        conversation_panel.conversation_prefix(["paper-2"], "paper"),
    )).click().run(timeout=20)
    assert any(item.value == "新对话" for item in app.get("caption"))
    assert not app.exception
    assert any("Saved guide for paper-2" in str(item.value) for item in app.markdown)
    assert not any(button.label == "生成论文导读" for button in app.button)

    monkeypatch.setattr(api_client, "conversation_paper_activity", lambda _ids: {"paper-2": "2026-12-25T12:10:00"})
    app.run(timeout=20)
    assert [button.label for button in app.button if (button.key or "").startswith("reader_project_name_")] == [
        "Other paper", "Example paper",
    ]


def test_smart_reader_keeps_stream_alive_when_switching_threads(monkeypatch):
    _offline_api(monkeypatch)
    import conversation_panel

    sessions = [
        {"conversation_id": "first", "title": "First thread"},
        {"conversation_id": "second", "title": "Second thread"},
    ]
    turns = {"first": [], "second": []}
    calls = []
    preview_calls = []
    streaming, resume = Event(), Event()

    def get_conversation(conversation_id):
        records = [turn.copy() for turn in turns[conversation_id]]
        active = next((turn["turn_id"] for turn in records if turn["status"] == "generating"), None)
        return {"turns": records, "active_turn_id": active}

    def stream(conversation_id, question, **options):
        calls.append(conversation_id)
        turn = {"turn_id": "answer-1", "turn_number": 1, "question": question, "status": "generating"}
        turns[conversation_id].append(turn)
        yield {"event": "meta", "data": {"turn_id": turn["turn_id"]}}
        yield {"event": "delta", "data": {"text": "First part of the answer"}}
        streaming.set()
        assert resume.wait(15)
        turn.update(
            status="completed", context={"model_label": "Test Qwen label"},
            answer={"answer": "First part of the answer, with final evidence.", "evidence_status": "supported",
                    "citations": [{"paper_id": "paper", "page": 2, "excerpt": "Test evidence."}]},
        )
        yield {"event": "done", "data": {"answer_id": turn["turn_id"], "answer": turn["answer"]}}

    monkeypatch.setattr(conversation_panel, "recent_conversations", lambda ids, **_: sessions)
    monkeypatch.setattr(conversation_panel, "get_conversation", get_conversation)
    monkeypatch.setattr(conversation_panel, "stream_conversation", stream)

    def preview_page(paper_id, page, excerpt):
        preview_calls.append((paper_id, page, excerpt))
        image = BytesIO()
        Image.new("RGB", (3, 3), "white").save(image, format="PNG")
        return image.getvalue(), 1

    monkeypatch.setattr(conversation_panel, "paper_page_preview", preview_page)
    app = AppTest.from_string("""
import streamlit as st
from conversation_panel import render_conversation
st.session_state["api_connected"] = True
render_conversation(["paper"], key="paper", question_label="论文问题", submit_label="回答",
                    navigation=st.container(), paper_title="Paper", model_options=[{"id":"qwen","label":"Qwen"}])
""").run(timeout=20)

    def click(label):
        next(button for button in app.button if button.label == label).click().run(timeout=20)
        assert not app.exception

    click("First thread")
    app.text_area[0].set_value("What datasets are used?")
    try:
        click("回答")
        assert streaming.wait(3)
        click("Second thread")
        assert all("First part" not in item.value for item in app.markdown)
        assert calls == ["first"]
        click("First thread")
        assert turns["first"][0]["status"] == "generating"
        assert sum(item.value == "What datasets are used?" for item in app.markdown) == 1
        assert any("First part of the answer" in item.value for item in app.markdown)
        click("暂停回答")
        assert any("已暂停显示" in item.value for item in app.caption)
        reply = app.session_state["reader_live_replies"]["first"]
    finally:
        resume.set()
    deadline = monotonic() + 3
    while reply.snapshot().total is None and monotonic() < deadline:
        sleep(0.01)
    click("Second thread")
    click("First thread")
    app.run(timeout=20)
    assert not app.exception
    assert any("First part of the answer" in item.value for item in app.markdown)
    assert not any("with final evidence." in item.value for item in app.markdown)
    click("继续回答")
    assert calls == ["first"]
    assert any("with final evidence." in item.value for item in app.markdown)
    assert all(item.value not in {"Test Qwen label", "关键结论已附核对过的原文引句。"} for item in app.caption)
    assert all(button.label != "准备导出本次问答" for button in app.button)
    evidence = next(panel for panel in app.expander if panel.label == "证据片段（1）")
    assert not evidence.proto.expanded and preview_calls == []
    assert all("查看并高亮 PDF" not in button.label for button in app.button)
    assert calls == ["first"]
    assert not next(button for button in app.button if button.label == "回答").disabled

    prefix = conversation_panel.conversation_prefix(["paper"], "paper")
    app.session_state[f"evidence_{prefix}_answer-1"] = True
    app.run(timeout=20)
    assert not app.exception
    assert preview_calls == [("paper", 2, "Test evidence.")]
    assert any(panel.proto.expanded for panel in app.expander if panel.label == "证据片段（1）")


def test_manual_ingestion_reuses_ready_papers_and_reports_active_stage(monkeypatch):
    ui_app = _offline_api(monkeypatch)
    source_id = "d" * 32
    result = _result()
    result["stages"]["literature_database"].update(
        download_enabled=False, download_results=[], ingestion_results=[]
    )
    result["stages"]["ranking_agent"]["result"]["papers"].append(
        {"paper_id": "paper-2", "title": "New paper"}
    )
    ready = {"job_id": "previous", "status": "completed", "progress": 100, "result": {"papers": [
        {"paper_id": "paper-1", "title": "Example paper", "status": "completed"},
    ]}}
    active = {"job_id": "current", "status": "running", "stage": "download", "progress": 15,
              "result": {"papers": [{"paper_id": "paper-2", "title": "New paper", "status": "running"}]}}
    submissions = []
    monkeypatch.setattr(ui_app, "research_view", lambda _job_id: {
        "job": {"job_id": source_id, "query": "Archived search", "result": result, "status": "completed"},
        "options": None, "ingestion": ready, "ingestions": [ready],
    })
    monkeypatch.setattr(ui_app, "start_selected_ingestion", lambda job_id, paper_ids: (
        submissions.append((job_id, paper_ids)) or active.copy()
    ))
    monkeypatch.setattr(ui_app, "poll_workflow", lambda _job_id: active.copy())

    app = AppTest.from_file(str(APP_PATH))
    app.query_params["job"] = source_id
    app.run(timeout=20)
    selector = app.multiselect(key=f"select_papers_{source_id}")
    assert selector.label == "已选论文"
    assert selector.value == ["paper-1"]
    assert not any(button.label == "下载并入库" for button in app.button)
    assert any("所选 1 篇均已入库" in message.value for message in app.markdown)
    assert app.button(key="read_ingested").label == "前往智能阅读"
    assert submissions == []

    selector.set_value(["paper-1", "paper-2"]).run(timeout=20)
    assert any(message.value == "已入库 1 篇，将直接复用。本次只处理剩余 1 篇。" for message in app.info)
    next(button for button in app.button if button.label == "下载并入库").click().run(timeout=20)
    assert not app.exception
    assert submissions == [(source_id, ["paper-2"])]
    assert any(item.value == "### 论文入库进度" for item in app.markdown)
    assert app.dataframe[0].value["论文"].tolist() == ["New paper"]
    assert app.get("progress")[0].proto.text == "下载 PDF"
    assert any('data-state="running" aria-label="下载 PDF，运行中"' in item.proto.body for item in app.get("html"))
    active.update(stage="parse", progress=45)
    app.run(timeout=20)
    assert app.get("progress")[0].proto.text == "解析 PDF 并切分文本"
    assert any('data-state="done" aria-label="下载 PDF，已完成"' in item.proto.body for item in app.get("html"))
    active.update(stage="index", progress=80)
    app.run(timeout=20)
    assert app.get("progress")[0].proto.text == "生成向量并建立索引"
    assert any('data-state="running" aria-label="生成向量并建立索引，运行中"' in item.proto.body
               for item in app.get("html"))
    assert all("处理在后台" not in item.value and "任务 current" not in item.value for item in app.get("caption"))


def test_search_sidebar_and_active_progress_list_only_search_stages(monkeypatch):
    client = _offline_api(monkeypatch)
    requests = []
    job_id = "a" * 32
    snapshot = {"status": "running", "job_id": job_id, "stage": "search_agent", "progress": 32,
                "logs": ["完成阶段：query_understanding", "完成阶段：query_decomposition"]}
    monkeypatch.setattr(client, "start_workflow", lambda options: requests.append(options) or job_id)
    monkeypatch.setattr(client, "poll_workflow", lambda _: snapshot.copy())
    app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    assert not any(item.label == "高级设置" for item in app.sidebar.expander)
    rounds = app.sidebar.number_input(key="research_rounds")
    assert rounds.label == "检索轮次" and rounds.value == 1
    limit = app.sidebar.number_input(key="research_max_results")
    assert limit.label == "最大检索数量" and limit.value is None
    inputs = [widget.key for widget in app.sidebar.number_input]
    assert inputs.index(limit.key) == inputs.index(rounds.key) - 1
    limit.set_value(30)
    assert next(widget for widget in app.sidebar.toggle if widget.label == "引文追踪").value
    assert not any(widget.label == "处理方式" for widget in app.sidebar.radio)
    assert not any(widget.label == "自动入库篇数" for widget in app.sidebar.number_input)
    app.sidebar.toggle(key="research_citations").set_value(False)
    app.sidebar.number_input(key="research_year_from").set_value(2021)
    app.sidebar.number_input(key="research_year").set_value(2022)
    next(widget for widget in app.text_area if widget.label == "研究主题").set_value("Paper discovery")
    next(button for button in app.button if button.label == "开始检索").click().run(timeout=20)
    assert not app.exception
    options = requests[0]
    assert options.publication_date_to == "2022-12-31"
    assert options.publication_date_from == "2021-01-01"
    assert options.max_search_results == 30
    assert options.use_query_llm and not options.enable_citation_tracking
    assert not hasattr(options, "download_papers")
    checklist = next(element.proto.body for element in app.get("html") if '<ol class="ap-workflow-steps">' in element.proto.body)
    assert 'data-state="done" aria-label="查询理解，已完成"' in checklist
    assert 'data-state="running" aria-label="论文检索，运行中"' in checklist
    assert 'data-state="pending" aria-label="论文精排，待执行"' in checklist
    assert "引文追踪" not in checklist and "入库" not in checklist
    assert app.sidebar.button(key="research_submit").label == "取消检索"
    assert app.sidebar.button(key="research_submit").proto.type == "primary"
    running = AppTest.from_file(str(APP_PATH))
    running.query_params["job"] = job_id
    running.session_state["active_workflow_job_id"] = job_id
    running.session_state["opened_research_job"] = job_id
    running.run(timeout=20)
    running.sidebar.button(key="research_home").click().run(timeout=20)
    assert not running.exception
    assert running.session_state["active_workflow_job_id"] == job_id
    assert "job" not in running.query_params
    assert not running.get("status")
    snapshot.update(status="completed", stage="completed", progress=100, result=_result())
    running.run(timeout=20)
    assert "active_workflow_job_id" not in running.session_state
    assert "result" not in running.session_state
    assert running.sidebar.button(key="research_submit").label == "开始检索"
    finished = AppTest.from_file(str(APP_PATH))
    finished.session_state["active_workflow_job_id"] = job_id
    finished.run(timeout=20)
    assert any(message.value == "检索完成，可以选择论文入库。" for message in finished.success)


def test_search_sidebar_rejects_a_reversed_year_range(monkeypatch):
    _offline_api(monkeypatch)
    app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    start = app.sidebar.number_input(key="research_year_from")
    end = app.sidebar.number_input(key="research_year")
    assert start.value is None and end.value is None
    start.set_value(2024)
    end.set_value(2023)
    app.run(timeout=20)
    assert app.sidebar.button(key="research_submit").disabled
    assert any(message.value == "起始年份不能晚于截止年份。" for message in app.sidebar.error)
    app.sidebar.number_input(key="research_year").set_value(2024).run(timeout=20)
    assert not app.sidebar.button(key="research_submit").disabled


def test_history_paginates_and_restores_saved_search_on_click_and_reload(monkeypatch):
    client = _offline_api(monkeypatch)
    result = _result()
    result["query"] = "Archived discovery of academic retrieval methods that use citations to verify generated answers"
    older = {"job_id": "b" * 32, "status": "completed", "query": result["query"],
             "created_at": "2026-10-01T08:00:00"}
    newer = {**older, "job_id": "a" * 32, "query": "Newer search"}
    calls = []
    views = []

    def history(*, limit, offset):
        calls.append(offset)
        return {"items": [older] if offset else [newer], "has_more": offset == 0, "total": 11}

    def view(job_id):
        views.append(job_id)
        return {
            "job": {**older, "result": result, "logs": ["saved log"]},
            "options": {"download_papers": True, "max_papers": 4, "max_search_rounds": 2, "max_search_results": 30,
                        "publication_date_from": "2018-01-01",
                        "publication_date_to": "2020-12-31", "enable_citation_tracking": False},
            "ingestion": None,
        }

    monkeypatch.setattr(client, "search_history", history)
    monkeypatch.setattr(client, "research_view", view)
    monkeypatch.setattr(client, "start_workflow", lambda _: (_ for _ in ()).throw(AssertionError("submitted a search")))
    app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    assert any("历史任务" in item.value for item in app.markdown)
    assert not any("历史任务" in item.value for item in app.sidebar.markdown)
    next(button for button in app.button if button.label == "下一页").click().run(timeout=20)
    assert calls[-1] == 10
    assert any("共 11 条 · 第 2/2 页" in caption.value for caption in app.get("caption"))
    app.button(key=f"history_{older['job_id']}").click().run(timeout=20)
    assert not app.exception
    assert app.button(key=f"history_{older['job_id']}").label == result["query"]
    assert any(caption.value.startswith("2026-10-01 ") and caption.value.endswith(" · 正在查看") for caption in app.get("caption"))
    assert app.session_state["result"] == result
    assert app.session_state["logs"] == ["saved log"]
    assert next(widget for widget in app.text_area if widget.label == "研究主题").value == result["query"]
    assert app.sidebar.number_input(key="research_rounds").value == 2
    assert app.sidebar.number_input(key="research_max_results").value == 30
    assert app.sidebar.number_input(key="research_year_from").value == 2018
    assert not next(widget for widget in app.toggle if widget.label == "引文追踪").value

    restored = AppTest.from_file(str(APP_PATH))
    restored.query_params["job"] = older["job_id"]
    restored.run(timeout=20)
    assert not restored.exception
    assert restored.session_state["result"] == result
    assert views == [older["job_id"], older["job_id"]]

    monkeypatch.setattr(client, "research_view", lambda _job_id: {
        "job": {**newer, "result": result, "logs": []}, "options": None, "ingestion": None,
    })
    restored.query_params["job"] = newer["job_id"]
    restored.run(timeout=20)
    assert not restored.exception
    assert restored.session_state["result"] == result
    assert restored.sidebar.number_input(key="research_year").value is None
    assert restored.sidebar.number_input(key="research_max_results").value is None
    assert any("旧版只保存了结果" in caption.value for caption in restored.get("caption"))

    app.sidebar.button(key="research_home").click().run(timeout=20)
    assert not app.exception
    assert "job" not in app.query_params
    assert "result" not in app.session_state
    assert next(widget for widget in app.sidebar.text_area if widget.label == "研究主题").value == ""
    assert app.sidebar.number_input(key="research_year_from").value is None
    assert app.sidebar.number_input(key="research_year").value is None
    assert app.sidebar.number_input(key="research_max_results").value is None
    assert app.sidebar.number_input(key="research_rounds").value == 1
    assert app.sidebar.toggle(key="research_citations").value
    assert not any(tab.label == "候选论文" for tab in app.tabs)
    assert app.session_state["search_history_page"] == 1
    assert app.button(key=f"history_{older['job_id']}").label == result["query"]
    assert not any("正在查看" in caption.value for caption in app.caption)


def test_history_delete_requires_confirmation_and_closes_the_deleted_result(monkeypatch):
    client = _offline_api(monkeypatch)
    job_id = "b" * 32
    saved = {"job_id": job_id, "status": "completed", "query": "Saved history",
             "created_at": "2026-10-01T08:00:00"}
    calls = []
    monkeypatch.setattr(client, "search_history", lambda **_: {
        "items": [] if calls else [saved], "total": int(not calls), "has_more": False,
    })
    monkeypatch.setattr(client, "research_view", lambda _: {"job": {**saved, "result": _result()}, "options": None})
    monkeypatch.setattr(client, "delete_search_history", calls.append)

    app = AppTest.from_file(str(APP_PATH))
    app.query_params["job"] = job_id
    app.run(timeout=20)
    remove = f"history_delete_{job_id}"
    app.button(key=remove).click().run(timeout=20)
    assert not app.exception
    assert calls == []
    app.button(key="history_delete_cancel").click().run(timeout=20)
    assert calls == [] and app.session_state["opened_research_job"] == job_id
    app.button(key=remove).click().run(timeout=20)
    app.button(key="history_delete_confirm").click().run(timeout=20)
    assert not app.exception
    assert calls == [job_id]
    assert "job" not in app.query_params
    assert "result" not in app.session_state
    assert any(item.value == "还没有已保存的搜索结果。" for item in app.get("caption"))


def test_library_multi_paper_answer_and_resume(monkeypatch):
    ui_app = _offline_api(monkeypatch)
    monkeypatch.setattr(ui_app, "paper_library", lambda: [
        {"paper_id": "paper-1", "title": "First", "embedding_status": "COMPLETED"},
        {"paper_id": "paper-2", "title": "Second", "embedding_status": "COMPLETED"},
    ])
    calls = []
    import conversation_panel
    sessions, turns = [], []
    answer = {"question": "Compare", "answer": "Both papers agree.", "confidence": 0.9,
              "citations": [{"paper_id": "paper-1", "title": "First", "page": 2, "excerpt": "Evidence"}]}
    monkeypatch.setattr(conversation_panel, "recent_conversations", lambda ids, **kwargs: sessions)

    monkeypatch.setattr(ui_app, "recent_conversations", lambda ids, **kwargs: sessions)

    def create(ids, *, auto_title):
        assert auto_title
        sessions.append({"conversation_id": "conversation-1", "title": "First / Second",
                         "updated_at": "2026-10-19T12:00", "last_question_at": "2026-10-19T12:00", "paper_ids": ids})
        return sessions[0]

    def stream(cid, question, *, answer_mode, model_id):
        calls.append((cid, question, answer_mode, model_id))
        yield {"event": "delta", "data": {"text": "Both papers "}}
        yield {"event": "delta", "data": {"text": "agree."}}
        turn_id = f"answer-{len(turns) + 1}"
        turns.append({"turn_id": turn_id, "turn_number": len(turns) + 1, "status": "completed",
                      "question": question, "answer": {**answer, "question": question}})
        yield {"event": "done", "data": {"answer_id": "answer-1", "answer": answer}}

    monkeypatch.setattr(conversation_panel, "create_conversation", create)
    monkeypatch.setattr(conversation_panel, "stream_conversation", stream)
    monkeypatch.setattr(conversation_panel, "get_conversation", lambda cid: {"turns": turns})
    app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    app.button(key="nav_library").click().run(timeout=20)
    app.checkbox(key="lib_check_page").check().run(timeout=20)
    app.button(key="library_read").click().run(timeout=20)
    assert not app.exception
    assert app.session_state["reader_scope"] == ["paper-1", "paper-2"]
    next(widget for widget in app.selectbox if widget.label == "查看导读").set_value("paper-2").run(timeout=20)
    assert app.session_state["reader_scope"] == ["paper-1", "paper-2"]
    prefix = conversation_panel.conversation_prefix(["paper-2", "paper-1"], "paper")
    assert app.button(key="reader_project_add_" + prefix).label == "新建对话"
    assert app.selectbox(key=prefix + "_answer_model").value == "qwen"
    for question, mode in (("Compare", "standard"), ("What about its limits?", "fast")):
        app.selectbox(key=prefix + "_answer_mode").set_value(mode)
        next(widget for widget in app.text_area if widget.label == "论文问题").set_value(question)
        next(button for button in app.button if button.label == "发送问题").click().run(timeout=20)
        assert not app.exception
        assert calls[-1] == ("conversation-1", question, mode, "qwen")
        assert any("Both papers agree." in str(item.value) for item in app.markdown)
    assert len(turns) == 2 and len(sessions) == 1
    app.button(key="reader_project_name_" + prefix).click().run(timeout=20)
    assert not app.session_state["reader_expanded"]
    app.button(key="reader_project_name_" + prefix).click().run(timeout=20)
    assert app.session_state["reader_expanded"]
    app.button(key="reader_project_add_" + prefix).click().run(timeout=20)
    assert app.session_state[prefix + "_thread"] == ""
    assert len(sessions) == 1
    restored = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    restored.button(key="resume_conversation-1").click().run(timeout=20)
    assert not restored.exception
    assert any("What about its limits?" in str(item.value) for item in restored.markdown)
    assert not any(button.label == "准备导出本次问答" for button in restored.button)


def test_read_only_history_when_index_changes(monkeypatch):
    client = _offline_api(monkeypatch, index_warning="请核对索引配置")
    import conversation_panel
    sessions = [dict(conversation_id="old", title="Earlier", paper_ids=["p"],
                     updated_at="2026-10-01T10:00", last_question_at="2026-10-01T10:00")]
    monkeypatch.setattr(client, "paper_library", lambda: [
        dict(paper_id="p", title="Paper", embedding_status="REINDEX_REQUIRED")])
    for module in (client, conversation_panel):
        monkeypatch.setattr(module, "recent_conversations", lambda *args, **kwargs: sessions)
    monkeypatch.setattr(conversation_panel, "get_conversation", lambda cid: {"turns": [
        dict(turn_id="t", turn_number=1, status="completed", question="Earlier question",
             answer=dict(answer="Earlier answer", confidence=1, citations=[]))]})
    app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    app.button(key="resume_old").click().run(timeout=20)
    assert not app.exception
    assert any("Earlier answer" in str(m.value) for m in app.markdown)
    assert any("仍可查看历史" in m.value for m in app.info)
    assert not any(b.label == "发送问题" for b in app.button)


def test_single_paper_fast_mode_and_model_are_sent_to_api(monkeypatch):
    _offline_api(monkeypatch)
    import conversation_panel

    modes = []
    monkeypatch.setattr(conversation_panel, "recent_conversations", lambda ids: [])
    monkeypatch.setattr(conversation_panel, "create_conversation", lambda ids: {"conversation_id": "conversation-1"})
    monkeypatch.setattr(conversation_panel, "answer_models", lambda: [
        {"id": "deepseek", "label": "DeepSeek V4 Pro"}, {"id": "qwen", "label": "Qwen3-4B（本机）"},
    ])

    def stream(cid, question, *, answer_mode, model_id, single_paper_supplement):
        modes.append((answer_mode, model_id, single_paper_supplement))
        yield {"event": "done", "data": {"answer_id": "answer-1", "answer": {"answer": "Result"}}}

    monkeypatch.setattr(conversation_panel, "stream_conversation", stream)
    app = AppTest.from_string("""
import streamlit as st
from conversation_panel import render_conversation
st.session_state["api_connected"] = True
render_conversation(["paper-1"], key="paper", question_label="论文问题", submit_label="回答")
""").run(timeout=20)
    chooser = next(widget for widget in app.selectbox if widget.label == "回答速度")
    assert chooser.value == "standard"
    chooser.set_value("fast")
    toggle = next(widget for widget in app.toggle if widget.label == "补检")
    assert not toggle.value
    toggle.set_value(True)
    models = next(widget for widget in app.selectbox if widget.label == "回答模型")
    assert models.value == "deepseek"
    models.set_value("qwen")
    next(widget for widget in app.text_area if widget.label == "论文问题").set_value("What did they find?")
    next(button for button in app.button if button.label == "回答").click()
    app.run(timeout=20)
    assert not app.exception
    assert modes == [("fast", "qwen", True)]


def test_single_paper_answer_shows_available_citations_without_self_reported_confidence():
    from Auto_Paper_UI import ui_app  # noqa: F401 - add UI directory to import path

    app = AppTest.from_string("""
from conversation_panel import render_answer
render_answer({"answer": "One result", "confidence": 0.9, "citations": [
    {"paper_id": "p", "section": "Results", "excerpt": "The original result"}
]}, show_evidence_status=True)
render_answer({"answer": "Another result", "confidence": 0.9, "citations": [
    {"paper_id": "p", "section": "Related Work ::: Corpora", "excerpt": "An earlier paper used a corpus."}
]}, show_evidence_status=True)
render_answer({"answer": "Cannot determine", "confidence": 0.5}, show_evidence_status=True)
""").run(timeout=20)
    assert not app.exception
    captions = [item.value for item in app.caption]
    assert "已附原文引用，可展开核对。" in captions
    assert "引用均来自相关工作章节，请核对结论归属于哪篇论文。" in captions
    assert "本轮未附原文引用。" in captions
    assert all("回答置信度" not in caption for caption in captions)
