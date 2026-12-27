"""Paper library, upload and collection controls for the ScholarTrace workspace."""
from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st

import api_client as api
from conversation_panel import conversation_prefix


def navigate(page: str) -> None:
    st.session_state.workspace_page = page
    _close_dialog()


def start_reading(ids: list[str], conversation_id: str | None = None) -> None:
    ids = list(dict.fromkeys(ids))
    if not 1 <= len(ids) <= 5:
        raise ValueError("请选择 1–5 篇论文。")
    state = st.session_state
    state.reader_scope = ids
    state.reader_expanded = True
    prefix = conversation_prefix(ids, "paper")
    state[prefix + "_thread"] = conversation_id or ""
    state[prefix + "_thread_offset"] = 0
    state[prefix + "_draft"] = not conversation_id
    if not conversation_id:
        state[prefix + "_clear_question"] = True
    navigate("reader")


def _close_dialog():
    st.session_state.pop("library_dialog", None)


def _notice(message):
    _close_dialog()
    st.session_state.library_notice = message
    st.rerun()


def _select_collection(collections, label, *, optional=False, key=None):
    names = {c["collection_id"]: c["name"] for c in collections}
    if optional:
        names = {"": "暂不加入集合", **names}
    return st.selectbox(label, list(names), format_func=names.get, key=key)


@st.dialog("上传论文", width="large")
def upload_dialog():
    try:
        collections = api.paper_collections()
        attachable = {p["paper_id"]: p["title"] for p in api.paper_library()
                      if p.get("source") != "uploaded" and not p.get("has_pdf")}
    except api.WorkflowRunError as exc:
        st.error(str(exc))
        return
    files = st.file_uploader("选择 PDF 文件，可多选，每份最大 50 MB", type=["pdf"], accept_multiple_files=True)
    title, attach = "", None
    if len(files) == 1:
        title = st.text_input("论文标题（可选）", placeholder=Path(files[0].name).stem)
        if attachable:
            attach = st.selectbox("关联已有检索论文（可选）", ["", *attachable],
                                  format_func=lambda pid: attachable.get(pid, "作为新论文上传"))
    destination = _select_collection(collections, "加入集合（可选）", optional=True)
    if not st.button("上传并入库", type="primary", disabled=not files, width="stretch"):
        return
    jobs = st.session_state.setdefault("library_jobs", {})
    errors = []
    progress = st.progress(0)
    for i, file in enumerate(files):
        try:
            if file.size > 50 * 1024 * 1024:
                raise api.WorkflowRunError("文件超过 50 MB。")
            result = api.upload_pdf(file.name, file.getvalue(), title.strip() or Path(file.name).stem,
                                    destination or None, attach or None)
            if job := result.get("ingestion_job_id"):
                jobs[job] = file.name
        except api.WorkflowRunError as exc:
            errors.append(f"{file.name} · {exc}")
        progress.progress((i + 1) / len(files))
    if len(errors) == len(files):
        for error in errors:
            st.error(error)
        return
    st.session_state.library_errors = errors
    _reset_filters()
    navigate("library")
    _notice(f"已接收 {len(files) - len(errors)} 份 PDF，已入库的文件会直接复用。")


@st.fragment(run_every=2)
def _job_status():
    jobs = st.session_state.get("library_jobs", {})
    for job, name in list(jobs.items()):
        try:
            snapshot = api.poll_workflow(job)
            status = snapshot["status"]
            if status in {"queued", "running", "cancelling"}:
                st.progress(int(snapshot.get("progress") or 0), text=f"{name} · 正在入库")
                continue
            if status == "completed":
                jobs.pop(job)
                _notice(f"{name} 已入库。")
            details = (snapshot.get("result") or {}).get("papers") or []
            error = next((p["error"] for p in details if p.get("error")), snapshot.get("error") or "入库未完成")
            st.warning(f"{name} · {error}")
            if snapshot.get("retryable") and st.button("重试入库", key=f"lib_retry_{job}"):
                api.retry_selected_ingestion(job)
                st.rerun()
            if st.button("关闭提示", key=f"lib_dismiss_{job}"):
                jobs.pop(job)
                st.rerun()
        except api.WorkflowRunError as exc:
            st.warning(str(exc))
            if st.button("停止跟踪", key=f"lib_ignore_{job}"):
                jobs.pop(job)
                st.rerun()


@st.dialog("管理集合", on_dismiss=_close_dialog)
def manage_collections(collections):
    try:
        with st.form("new_collection"):
            name = st.text_input("新集合名称", max_chars=100)
            if st.form_submit_button("创建集合", type="primary"):
                if name.strip():
                    api.create_collection(name.strip())
                    _notice("集合已创建。")
                st.warning("请输入集合名称。")
        if collections:
            current = _select_collection(collections, "已有集合", key="edit_collection")
            item = next(c for c in collections if c["collection_id"] == current)
            name = st.text_input("修改名称", value=item["name"], key=f"rename_{current}", max_chars=100)
            if st.button("保存名称", disabled=not name.strip()):
                api.rename_collection(current, name.strip())
                _notice("集合已重命名。")
            confirm = st.checkbox("确认删除该集合，保留其中的论文", key=f"confirm_remove_{current}")
            if st.button("删除集合", disabled=not confirm):
                api.delete_collection(current)
                _notice("集合已删除，论文已保留。")
    except api.WorkflowRunError as exc:
        st.error(str(exc))


@st.dialog("加入集合", on_dismiss=_close_dialog)
def add_to_collection(ids, collections):
    if collections:
        current = _select_collection(collections, "选择集合", key="collection_target")
    else:
        current = None
    name = st.text_input("或新建集合" if current else "新集合名称", max_chars=100)
    if st.button(f"加入 {len(ids)} 篇论文", type="primary", disabled=not (current or name.strip())):
        try:
            if name.strip():
                current = api.create_collection(name.strip())["collection_id"]
            for pid in ids:
                api.add_collection_paper(current, pid)
        except api.WorkflowRunError as exc:
            st.error(str(exc))
            return
        _notice("已加入集合。")


@st.dialog("删除论文", on_dismiss=_close_dialog)
def delete_papers(papers):
    uploads = [p for p in papers if p.get("source") == "uploaded"]
    if len(uploads) != len(papers):
        st.info("检索入库的论文会保留在论文库中。可进入对应集合，选择“移出集合”。")
    if not uploads:
        return
    for p in uploads:
        st.text(p["title"])
    st.warning("确认后将永久删除上述本地上传的论文、文件和索引。有对话记录或正在入库的论文将保留。")
    cancel, confirm = st.columns(2)
    if cancel.button("取消", width="stretch"):
        _close_dialog()
        st.rerun()
    if confirm.button("确认删除", type="primary", width="stretch"):
        errors = []
        for p in uploads:
            try:
                api.delete_uploaded_paper(p["paper_id"])
            except api.WorkflowRunError as exc:
                errors.append(f"{p['title']} · {exc}")
        st.session_state.library_errors = errors
        _close_dialog()
        if len(errors) < len(uploads):
            _notice(f"已删除 {len(uploads) - len(errors)} 篇论文。")
        st.rerun()


def _reset_filters():
    for key in ("library_query", "library_collection_filter", "library_source", "library_sort"):
        st.session_state.pop(key, None)
    _reset_selection()


def _reset_selection():
    st.session_state.library_page = 1
    st.session_state.library_ids = []


def _select(pids, key):
    chosen = dict.fromkeys(st.session_state.get("library_ids", []))
    for pid in pids:
        if st.session_state[key]:
            chosen[pid] = None
        else:
            chosen.pop(pid, None)
    st.session_state.library_ids = list(chosen)


def filter_papers(papers, query, members, source, order, activity):
    needle = query.strip().casefold()
    selected = []
    for item in papers:
        if members is not None and item["paper_id"] not in members:
            continue
        if source != "全部来源" and (source == "本地上传") != (item.get("source") == "uploaded"):
            continue
        fields = [item["title"], item["paper_id"], item.get("doi"), *(item.get("authors") or [])]
        if not needle or needle in " ".join(str(v) for v in fields if v).casefold():
            selected.append(item)
    if order == "最近阅读":
        selected.sort(key=lambda p: activity.get(p["paper_id"], ""), reverse=True)
    elif order == "发表年份":
        selected.sort(key=lambda p: p.get("year") or 0, reverse=True)
    return selected


def _paper_row(p, chosen, current):
    pid = p["paper_id"]
    key = conversation_prefix([pid], "lib")
    checked = pid in chosen
    status = p.get("embedding_status")
    ready = status == "COMPLETED"
    label = {"COMPLETED": "已就绪", "FAILED": "入库失败", "REINDEX_REQUIRED": "需重建索引",
             "PENDING": "待入库", "PROCESSING": "处理中"}.get(status, "未就绪")
    if not p.get("has_pdf") and not ready:
        label = "缺少 PDF"
    with st.container(key=f"library_row_{key}"):
        check, info, actions = st.columns([.6, 8, 2.4], gap="small", vertical_alignment="center")
        st.session_state[key] = checked
        check.checkbox(f"选择 {p['title']}", key=key, label_visibility="collapsed",
                       on_change=_select, args=([pid], key))
        authors = p.get("authors") or []
        author = ", ".join(authors[:3]) + (" 等" if len(authors) > 3 else "")
        category = "本地上传" if p.get("source") == "uploaded" else "检索入库"
        desc = " · ".join(str(v) for v in (author, p.get("year"), p.get("venue") or category) if v)
        info.html(f'<div class="ap-lib-title">{escape(p["title"])}</div>'
                  f'<div class="ap-lib-meta">{escape(desc)} '
                  f'<span class="ap-lib-status" data-ready="{int(ready)}">{label}</span></div>')
        with actions, st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
            if p.get("has_pdf"):
                st.link_button("查看 PDF", api.paper_pdf_url(pid, 1), key=f"lib_pdf_{key}", type="tertiary")
            with st.popover("更多操作", icon=":material/more_horiz:", type="tertiary", key=f"lib_menu_{key}"):
                if ready:
                    st.button("阅读这篇论文", key=f"read_{key}", on_click=start_reading, args=([pid],))
                if current and st.button("移出集合", key=f"detach_{key}"):
                    api.remove_collection_paper(current, pid)
                    _notice("已移出集合，论文仍在库中。")
                if p.get("has_pdf") and st.button("重新解析并建立索引", key=f"reindex_{key}"):
                    job = api.reindex_paper(pid)["ingestion_job_id"]
                    st.session_state.setdefault("library_jobs", {})[job] = p["title"]
                    st.rerun()
                if not p.get("has_pdf"):
                    st.caption("通过“上传 PDF”可关联已有论文。")
                if p.get("source") == "uploaded" and st.button("删除论文", key=f"delete_{key}"):
                    st.session_state.library_dialog = ("delete", [pid])


def render_library(papers, activity):
    collections = api.paper_collections()
    title, upload = st.columns([3, 1], vertical_alignment="center")
    title.markdown("### 我的论文库")
    if upload.button("上传 PDF", icon=":material/add:", type="primary", width="stretch"):
        upload_dialog()
    if message := st.session_state.pop("library_notice", None):
        st.success(message)
    for message in st.session_state.pop("library_errors", []):
        st.warning(message)
    if st.session_state.get("library_jobs"):
        _job_status()
    search, manage = st.columns([3, 1], vertical_alignment="center")
    query = search.text_input("搜索论文", placeholder="搜索标题、作者或 DOI", key="library_query",
                              icon=":material/search:", label_visibility="collapsed", on_change=_reset_selection)
    if manage.button("管理集合", width="stretch"):
        st.session_state.library_dialog = ("manage", [])
    groups = {c["collection_id"]: c for c in collections}
    group, origin, sort = st.columns([2, 2, 2])
    if st.session_state.get("library_collection_filter") not in groups:
        st.session_state.pop("library_collection_filter", None)
    current = group.selectbox("论文集合", ["", *groups], key="library_collection_filter",
                              format_func=lambda v: groups[v]["name"] if v else "全部集合",
                              label_visibility="collapsed", on_change=_reset_selection)
    source = origin.selectbox("论文来源", ["全部来源", "本地上传", "检索入库"], key="library_source",
                              label_visibility="collapsed", on_change=_reset_selection)
    order = sort.selectbox("排序", ["最近入库", "最近阅读", "发表年份"], key="library_sort",
                           label_visibility="collapsed", on_change=_reset_selection)
    members = set(groups[current]["paper_ids"]) if current else None
    visible = filter_papers(papers, query, members, source, order, activity)
    by_id = {p["paper_id"]: p for p in visible}
    chosen = [i for i in st.session_state.get("library_ids", []) if i in by_id]
    st.session_state.library_ids = chosen
    total = max(1, (len(visible) + 4) // 5)
    page = min(total, st.session_state.get("library_page", 1))
    rows = visible[(page - 1) * 5:page * 5]
    if not rows:
        if st.session_state.get("library_dialog") == ("manage", []):
            manage_collections(collections)
        st.info("没有符合条件的论文。" if papers else "论文库还是空的。可上传 PDF 或从检索结果中选择论文入库。")
        return
    ids = [p["paper_id"] for p in rows]
    problem = ""
    if len(chosen) > 5:
        problem = "跨论文问答每次最多选择 5 篇。"
    elif any(by_id[pid]["embedding_status"] != "COMPLETED" for pid in chosen):
        problem = "请仅选择已就绪的论文进行问答。"
    with st.container(key="library_actions", horizontal=True, vertical_alignment="center"):
        st.session_state.lib_check_page = set(ids).issubset(chosen)
        st.checkbox("全选本页", key="lib_check_page", on_change=_select, args=(ids, "lib_check_page"))
        st.markdown(f"已选 **{len(chosen)}** 篇")
        st.space("small")
        st.button("开始问答", type="primary", disabled=not chosen or bool(problem),
                  on_click=start_reading, args=(chosen,), key="library_read")
        if st.button("加入集合", disabled=not chosen, key="library_add"):
            st.session_state.library_dialog = ("add", chosen)
        has_upload = any(by_id[pid].get("source") == "uploaded" for pid in chosen)
        if st.button("删除", icon=":material/delete_outline:", key="library_delete", disabled=not has_upload,
                     help="仅可删除本地上传的论文。检索入库的论文可从集合中移出。"):
            st.session_state.library_dialog = ("delete", chosen)
    if problem:
        st.caption(problem)
    with st.container(key="library_rows", gap=None):
        for paper in rows:
            _paper_row(paper, chosen, current)
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="center"):
        st.button("上一页", key="lib_prev", disabled=page == 1,
                  on_click=st.session_state.__setitem__, args=("library_page", page - 1))
        st.caption(f"第 {page} / {total} 页 · 共 {len(visible)} 篇")
        st.button("下一页", key="lib_next", disabled=page == total,
                  on_click=st.session_state.__setitem__, args=("library_page", page + 1))
    action, ids = st.session_state.get("library_dialog", (None, []))
    if action == "manage":
        manage_collections(collections)
    elif action == "add":
        add_to_collection(ids, collections)
    elif action == "delete":
        delete_papers([by_id[pid] for pid in ids if pid in by_id])
