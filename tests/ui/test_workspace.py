"""Interactions across the three ScholarTrace workspace pages."""
from streamlit.testing.v1 import AppTest

from tests.ui.test_m4_ui import APP_PATH, _offline_api


def _papers():
    return [{"paper_id": f"doi:10.0/{n}", "doi": f"10.0/{n}", "title": f"Article {n}",
             "authors": [f"Author {n}"], "embedding_status": "COMPLETED" if n < 6 else "FAILED",
             "has_pdf": True, "source": "discovered"} for n in range(7)]


def test_home_resumes_latest_per_scope_and_preserves_sidebar(monkeypatch):
    api = _offline_api(monkeypatch)
    import conversation_panel
    papers = _papers()
    sessions = [{"conversation_id": str(n), "paper_ids": [papers[n // 2]["paper_id"]],
                 "title": f"Topic {n}", "last_question_at": f"2026-12-0{5-n}T15:00:00"}
                for n in range(4)]
    monkeypatch.setattr(api, "paper_library", lambda: papers)
    monkeypatch.setattr(api, "recent_conversations", lambda *_, **kw: sessions)
    monkeypatch.setattr(conversation_panel, "recent_conversations", lambda ids, **kw: [
        s for s in sessions if s["paper_ids"] == ids])
    monkeypatch.setattr(conversation_panel, "get_conversation", lambda cid: {"turns": []})
    app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    assert [b.key for b in app.button if (b.key or "").startswith("resume_")] == ["resume_0", "resume_2"]
    app.sidebar.text_area[0].set_value("Keep this query")
    app.button(key="resume_2").click().run(timeout=20)
    assert not app.exception
    assert app.session_state["reader_scope"] == ["doi:10.0/1"]
    prefix = conversation_panel.conversation_prefix(["doi:10.0/1"], "paper")
    assert app.session_state[prefix + "_thread"] == "2"
    app.button(key="nav_library").click().run(timeout=20)
    app.button(key="nav_reader").click().run(timeout=20)
    assert app.sidebar.text_area[0].value == "Keep this query"
    assert app.session_state[prefix + "_thread"] == "2"
    app.button(key="research_home").click().run(timeout=20)
    assert not app.exception
    assert app.button(key="home_upload").label == "上传论文"


def test_library_selection_pagination_and_filters(monkeypatch):
    api = _offline_api(monkeypatch)
    monkeypatch.setattr(api, "paper_library", _papers)
    app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    app.button(key="home_library").click().run(timeout=20)
    assert not app.exception
    app.checkbox(key="lib_check_page").check().run(timeout=20)
    assert len(app.session_state["library_ids"]) == 5
    app.button(key="lib_next").click().run(timeout=20)
    app.checkbox(key="lib_check_page").check().run(timeout=20)
    assert app.button(key="library_read").disabled
    app.text_input(key="library_query").set_value("AUTHOR 6").run(timeout=20)
    assert app.session_state["library_ids"] == []
    app.checkbox(key="lib_check_page").check().run(timeout=20)
    assert app.session_state["library_ids"] == ["doi:10.0/6"]
    assert app.button(key="library_read").disabled
    app.text_input(key="library_query").set_value("10.0/2").run(timeout=20)
    app.checkbox(key="lib_check_page").check().run(timeout=20)
    assert app.session_state["library_ids"] == ["doi:10.0/2"]
    app.button(key="nav_search").click().run(timeout=20)
    app.button(key="nav_library").click().run(timeout=20)
    assert not app.exception
    assert app.text_input(key="library_query").value == "10.0/2"
    assert not app.button(key="library_read").disabled


def test_upload_entry_and_collection_members(monkeypatch):
    api = _offline_api(monkeypatch)
    papers = _papers()[:2]
    monkeypatch.setattr(api, "paper_library", lambda: papers)
    group = {"collection_id": "test", "name": "Group", "paper_ids": []}
    monkeypatch.setattr(api, "paper_collections", lambda: [group])
    monkeypatch.setattr(api, "add_collection_paper", lambda cid, pid: group["paper_ids"].append(pid))
    app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    app.button(key="home_upload").click().run(timeout=20)
    assert not app.exception and len(app.get("file_uploader")) == 1
    app.button(key="home_library").click().run(timeout=20)
    app.checkbox(key="lib_check_page").check().run(timeout=20)
    app.button(key="library_add").click().run(timeout=20)
    next(b for b in app.button if b.label == "加入 2 篇论文").click().run(timeout=20)
    assert not app.exception
    assert group["paper_ids"] == ["doi:10.0/0", "doi:10.0/1"]


def test_unavailable_scope_never_substitutes_another_paper(monkeypatch):
    api = _offline_api(monkeypatch)
    papers = _papers()[:2]
    monkeypatch.setattr(api, "paper_library", lambda: papers)
    app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    app.session_state["reader_scope"] = [papers[1]["paper_id"]]
    papers[1]["embedding_status"] = "FAILED"
    app.button(key="nav_reader").click().run(timeout=20)
    assert not app.exception
    assert app.session_state["reader_scope"] == [papers[1]["paper_id"]]
    assert any("当前不可用" in msg.value for msg in app.warning)
    assert not app.text_area or all(area.key == "research_query" for area in app.text_area)


def test_only_uploads_can_be_deleted_and_cancel_is_safe(monkeypatch):
    api = _offline_api(monkeypatch)
    papers = _papers()[:1]
    deleted = []
    monkeypatch.setattr(api, "paper_library", lambda: papers)
    monkeypatch.setattr(api, "delete_uploaded_paper", deleted.append)
    app = AppTest.from_file(str(APP_PATH)).run(timeout=20)
    app.button(key="home_library").click().run(timeout=20)
    app.checkbox(key="lib_check_page").check().run(timeout=20)
    assert app.button(key="library_delete").disabled
    papers[0]["source"] = "uploaded"
    app.run(timeout=20)
    assert not app.button(key="library_delete").disabled
    app.button(key="library_delete").click().run(timeout=20)
    next(b for b in app.button if b.label == "取消").click().run(timeout=20)
    assert not app.exception and not deleted
    assert "library_dialog" not in app.session_state
