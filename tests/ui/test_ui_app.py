import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[2] / "Auto_Paper_UI" / "ui_app.py"


def test_pdf_page_link_uses_browser_reachable_api_and_encoded_paper_id(monkeypatch):
    from Auto_Paper_UI.api_client import paper_pdf_url

    monkeypatch.setenv("AUTO_PAPER_API_URL", "http://api:8000")
    monkeypatch.setenv("SCHOLARTRACE_API_PORT", "18020")
    monkeypatch.delenv("AUTO_PAPER_PUBLIC_API_URL", raising=False)
    assert paper_pdf_url("doi:10.1234/example", 7) == (
        "http://127.0.0.1:18020/api/v1/pdf?paper_id=doi%3A10.1234%2Fexample#page=7"
    )
    monkeypatch.setenv("AUTO_PAPER_PUBLIC_API_URL", "https://papers.example.test")
    assert paper_pdf_url("arxiv:1234.5678", 7).startswith("https://papers.example.test/")


def _result():
    paper = {
        "paper_id": "paper-1",
        "title": "Example paper",
        "abstract": "Example abstract",
        "authors": ["Researcher"],
        "year": 2025,
        "citation_count": 3,
        "url": "https://example.test/paper-1",
    }
    return {
        "status": "completed",
        "query": "example research topic",
        "elapsed_seconds": 12.0,
        "stages": {
            "search_agent": {
                "elapsed_seconds": 2.0,
                "result": {"papers": [paper]},
            },
            "ranking_agent": {
                "elapsed_seconds": 3.0,
                "result": {
                    "papers": [paper],
                    "total": 1,
                    "scores": {
                        "paper-1": {
                            "semantic_score": 0.9,
                            "method_score": 0.8,
                            "task_score": 0.9,
                            "time_score": 0.9,
                            "quality_score": 0.7,
                            "llm_score": 0.9,
                            "final_score": 0.86,
                            "relevance_level": "highly_relevant",
                        },
                    },
                    "graph_points": [{
                        "paper_id": "paper-1",
                        "title": "Example paper",
                        "rank": 1,
                        "x": 0.1,
                        "y": 0.1,
                        "z": 0.1,
                        "distance": 0.17,
                        "final_score": 0.86,
                        "relevance_level": "highly_relevant",
                        "llm_evaluated": True,
                        "citation_depth": 0,
                        "relation_keys": ["title:examplepaper"],
                    }],
                    "graph_edges": [{
                        "source_id": "__research_target__",
                        "target_id": "paper-1",
                        "direction": "search",
                        "depth": 0,
                    }],
                    "llm_evaluated_count": 1,
                    "highly_relevant_count": 1,
                    "adaptive_threshold": 0.86,
                },
            },
            "literature_database": {
                "elapsed_seconds": 4.0,
                "selected_paper_count": 1,
                "download_enabled": True,
                "rag_ingest_enabled": True,
                "download_success_count": 1,
                "download_results": [{
                    "paper_id": "paper-1",
                    "title": "Example paper",
                    "success": True,
                    "file_path": "papers/example.pdf",
                    "engine_used": "arxiv",
                    "skipped": False,
                    "error": None,
                }],
                "ingestion_results": [{
                    "paper_id": "paper-1",
                    "success": True,
                    "chunk_count": 12,
                    "text_path": "papers/text/example.txt",
                    "status": "FULL_AVAILABLE",
                    "error": None,
                }],
            },
            "rag_reader": {
                "processed_paper_count": 1,
                "outputs": {"paper-1": {}},
            },
        },
    }


def test_completed_run_has_readable_details_and_interactive_question_form(monkeypatch):
    from Auto_Paper_UI import ui_app  # noqa: F401
    import api_client

    monkeypatch.setattr(api_client, "api_status", lambda: {
        "connected": False, "database": False, "deepseek": False, "serpapi": False, "openalex": False,
    })
    app = AppTest.from_file(str(APP_PATH))
    app.run(timeout=20)
    assert not app.exception

    result = _result()
    result["stages"]["ranking_agent"]["result"]["papers"].append(
        {"paper_id": "paper-2", "title": "Candidate only"}
    )
    app.session_state["result"] = result
    app.session_state["output_path"] = "result.json"
    app.session_state["logs"] = ["示例运行日志"]
    app.run(timeout=20)

    assert not app.exception
    assert len(app.dataframe) == 3
    assert [(metric.label, metric.value) for metric in app.metric[:3]] == [
        ("检索结果数", "1 篇"), ("候选论文数", "2 篇"), ("入库论文数", "1 篇"),
    ]
    timing = next(item.proto.body for item in app.get("html") if 'id="ap-elapsed-breakdown"' in item.proto.body)
    assert "各阶段耗时" in timing and "论文检索" in timing and "论文精排" in timing
    assert "width:100.00%" in timing
    assert all(expander.label != "运行明细" for expander in app.expander)
    candidates = next(tab for tab in app.tabs if tab.label == "候选论文")
    indexed = next(tab for tab in app.tabs if tab.label == "入库论文")
    cards = [item.proto.body for item in candidates.get("html") if 'class="ap-paper-card"' in item.proto.body]
    assert any("2. Candidate only" in body for body in cards)
    assert any('href="https://example.test/paper-1"' in body and "综合得分 86.0 · 高度相关 · 引用数 3" in body
               for body in cards)
    assert all("原始精排" not in body for body in cards)
    indexed_cards = [item.proto.body for item in indexed.get("html") if 'class="ap-paper-card"' in item.proto.body]
    assert indexed_cards == [card for card in cards if "Example paper" in card]
    assert all(tab.label != "运行概览" for tab in app.tabs)
    assert not any(area.label == "论文问题" for area in app.text_area)
    assert app.button(key="nav_reader").label == "智能阅读"
    assert not any(area.label == "问题" for area in app.text_area)
    assert any(button.label == "开始检索" for button in app.button)
    assert any(toggle.label == "引文追踪" and toggle.value for toggle in app.toggle)
    assert any(
        number.label == "截止年份"
        for number in app.number_input
    )
    assert not any(selectbox.label == "日志级别" for selectbox in app.selectbox)
    assert not any(tab.label == "运行日志" for tab in app.tabs)
    assert not any(tab.label == "论文关系图" for tab in app.tabs)
    download_buttons = app.get("download_button")
    assert any(
        button.label == "下载候选论文 Markdown 报告"
        for button in download_buttons
    )
    assert any(
        button.label == "下载候选论文 CSV 文件"
        for button in download_buttons
    )
    assert not any(button.label == "下载完整 JSON" for button in download_buttons)
    assert not any(button.label == "下载运行日志" for button in download_buttons)
    preview_tabs = {tab.label: tab for tab in app.tabs if tab.label.startswith("预览")}
    assert set(preview_tabs) == {"预览 Markdown", "预览 CSV"}
    report = "\n".join(item.value for item in preview_tabs["预览 Markdown"].markdown)
    assert "Candidate only" in report
    assert "**作者：**" in report and "\n### 摘要\n" in report
    assert all(label not in report for label in ("原始精排", "**来源：**", "原始摘要"))
    grid = preview_tabs["预览 CSV"].dataframe[0]
    preview = grid.value
    columns = json.loads(grid.proto.columns)
    assert list(grid.proto.column_order)[:5] == ["排名", "标题", "年份", "综合得分", "相关等级"]
    assert set(grid.proto.column_order) == set(preview.columns)
    assert all(columns[field]["alignment"] == "left" for field in preview.columns)
    assert columns["标题"]["width"] > columns["排名"]["width"]
    assert preview["标题"].tolist() == ["Example paper", "Candidate only"]
    assert preview["综合得分"].iloc[0] == 86.0
    assert preview["相关等级"].tolist() == ["高度相关", "未分级"]
    assert {"摘要", "主要来源", "全部来源", "命中查询", "是否进入模型精排"}.isdisjoint(preview.columns)


def test_answer_panel_opens_evidence_as_a_pdf_page(monkeypatch):
    from Auto_Paper_UI import ui_app  # noqa: F401 - add the UI directory to the import path
    import api_client
    import conversation_panel
    import pymupdf as fitz
    from streamlit.runtime.state.common import user_key_from_element_id

    monkeypatch.setattr(api_client, "api_status", lambda: {"connected": False, "database": False})
    document = fitz.open()
    image_page = document.new_page()
    image_page.insert_text((72, 72), "Highlighted source")
    image = image_page.get_pixmap().tobytes("png")
    document.close()
    previews = []

    def preview(paper_id, page, excerpt):
        previews.append((paper_id, page, excerpt))
        return image, 1

    monkeypatch.setattr(conversation_panel, "paper_page_preview", preview)
    result = _result()
    result["stages"]["rag_reader"]["outputs"]["paper-1"] = {
        "answer": {
            "question": "What changed?",
            "answer": "Attention replaced recurrence.",
            "confidence": 0.8,
            "sources": ["paper-1-chunk-2"],
            "citations": [{
                "paper_id": "paper-1",
                "chunk_id": "paper-1-chunk-2",
                "title": "Transformer source",
                "page": 2,
                "section": "Methods",
                "excerpt": "Attention replaces recurrent layers.",
            }],
        },
    }
    app = AppTest.from_file(str(APP_PATH))
    app.run(timeout=20)
    app.session_state["result"] = result
    app.run(timeout=20)

    app.button(key="nav_reader").click().run(timeout=20)
    assert not app.exception
    evidence = next(panel for panel in app.expander if panel.label == "证据片段（1）")
    assert not evidence.proto.expanded and not previews
    app.session_state[user_key_from_element_id(evidence.proto.id)] = True
    app.run(timeout=20)

    assert not app.exception
    assert previews == [("paper-1", 2, "Attention replaces recurrent layers.")]
    evidence = next(panel for panel in app.expander if panel.label == "证据片段（1）")
    assert evidence.proto.expanded and len(evidence.get("image")) == 1
    assert not evidence.markdown and not evidence.button


def test_partial_or_failed_job_keeps_result_and_shows_warning(monkeypatch):
    from Auto_Paper_UI import ui_app

    state = {}
    monkeypatch.setattr(ui_app.st, "session_state", state)
    for status, level in (("partial_success", "warning"), ("failed", "error")):
        state.clear()
        snapshot = {
            "status": status,
            "result": {"status": status, "stages": {"literature_database": {
                "ingestion_results": [{"paper_id": "paper-1", "success": False, "error": "index error"}],
            }}},
            "error": "入库失败 1 篇，请查看论文处理明细。",
            "logs": ["论文处理失败"],
        }
        ui_app._record_finished_workflow(snapshot)
        assert state["result"] == snapshot["result"]
        assert state["workflow_notice"]["level"] == level
        assert "入库失败 1 篇" in state["workflow_notice"]["message"]
        assert state["logs"] == snapshot["logs"]


def test_exported_report_names_partial_status_and_failed_paper():
    from Auto_Paper_UI.reporting import markdown_report

    result = _result()
    result["status"] = "partial_success"
    result["stages"]["literature_database"]["ingestion_results"][0].update(
        success=False, error="index error"
    )
    report = markdown_report(result)
    assert "运行状态：部分完成" in report
    assert "入库失败：paper-1；原因：index error" in report
