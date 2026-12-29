"""Shared single- and multi-paper conversation view; all history lives in the API."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import logging
from threading import Lock, Thread
from time import perf_counter

import streamlit as st

from api_client import (
    WorkflowRunError, answer_models, create_conversation, delete_conversation, export_answer, get_conversation,
    paper_page_preview, paper_pdf_url, recent_conversations, rename_conversation, stream_conversation,
)


logger = logging.getLogger(__name__)
STREAM_STAGES = {
    "rewriting": "正在结合历史理解追问…",
    "retrieving": "正在检索论文原文…",
    "supplementing": "正在补查缺失信息…",
    "grounded": "证据检查已完成。",
    "generating": "正在生成回答…",
    "verifying": "正在核对回答与论文证据…",
    "abstained": "证据未通过核验，已拒答。",
}


@dataclass(frozen=True)
class _ReplyProgress:
    turn_id: str | None = None
    stage: str = ""
    text: str = ""
    first: float | None = None
    total: float | None = None
    error: str | None = None


class _ReaderReply:
    """Keep consuming the API stream independently of Streamlit script reruns."""

    def __init__(self, question):
        self.question = question
        self._lock = Lock()
        self._progress = _ReplyProgress()
        self._paused_view = None

    def snapshot(self):
        with self._lock:
            return self._progress

    def display(self):
        # Keep draining the stream so pausing a conversation never disconnects it.
        with self._lock:
            if self._paused_view is not None:
                return replace(self._paused_view, turn_id=self._progress.turn_id), True
            return self._progress, False

    def set_paused(self, paused):
        with self._lock:
            if not paused:
                self._paused_view = None
            elif self._progress.total is None and self._paused_view is None:
                self._paused_view = self._progress

    def _update(self, **changes):
        with self._lock:
            self._progress = replace(self._progress, **changes)

    def start(self, conversation_id, *, answer_mode, model_id, supplement=None):
        Thread(target=self._consume, args=(conversation_id, answer_mode, model_id, supplement), daemon=True).start()

    def _consume(self, conversation_id, answer_mode, model_id, supplement):
        started = perf_counter()
        options = {"model_id": model_id} if model_id else {}
        if supplement is not None:
            options["single_paper_supplement"] = supplement
        done = False
        try:
            for event in stream_conversation(conversation_id, self.question, answer_mode=answer_mode, **options):
                kind, data = event["event"], event["data"]
                if kind == "meta":
                    self._update(turn_id=data["turn_id"])
                elif kind == "status":
                    self._update(stage=data.get("stage", ""))
                elif kind == "delta":
                    progress = self.snapshot()
                    text = progress.text + data["text"]
                    first = progress.first
                    if first is None and text.strip():
                        first = perf_counter() - started
                    self._update(text=text, first=first)
                elif kind == "done":
                    self._update(turn_id=data["answer_id"])
                    done = True
            if not done:
                raise WorkflowRunError("回答连接提前结束，请刷新会话后重试。")
        except WorkflowRunError as exc:
            self._update(turn_id=exc.turn_id or self.snapshot().turn_id,
                         error=str(exc), total=perf_counter() - started, text="")
        except Exception:
            logger.exception("Reader conversation stream failed: %s", conversation_id)
            self._update(error="回答生成失败，请重试。", total=perf_counter() - started, text="")
        else:
            self._update(total=perf_counter() - started, text="")


@st.fragment(run_every=0.4)
def _render_live_reply(reply):
    progress, paused = reply.display()
    if progress.total is not None:
        st.rerun()
    _render_progress(reply.question, progress, paused)


def _render_progress(question, progress, paused):
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        label = STREAM_STAGES.get(progress.stage, "正在准备回答…")
        if progress.first is not None and progress.stage in ("", "generating"):
            label = f"正在生成回答… 首字 {progress.first:.1f} 秒"
        st.caption("已暂停显示 · 点击继续查看回答" if paused else label)
        if progress.text:
            st.markdown(progress.text + ("" if paused else " ▌"))


def _render_pdf_evidence(citations, *, key):
    pages = dict.fromkeys(
        (str(citation["paper_id"]), citation["page"], str(citation["excerpt"]).strip())
        for citation in citations
        if citation.get("paper_id") and isinstance(citation.get("page"), int) and citation["page"] >= 1
        and str(citation.get("excerpt") or "").strip()
    )
    if not pages:
        return
    with st.expander(f"证据片段（{len(pages)}）", key=key, on_change="rerun") as evidence:
        if evidence.open:
            for paper_id, page, excerpt in pages:
                try:
                    image, _ = paper_page_preview(paper_id, page, excerpt)
                except WorkflowRunError as exc:
                    st.warning(str(exc))
                else:
                    st.image(image, width="stretch")


def render_answer(answer, *, answer_id=None, key="answer", show_evidence_status=False, compact=False):
    st.markdown(str(answer.get("answer") or ""))
    citations = [item for item in answer.get("citations") or [] if isinstance(item, dict)]
    if compact:
        if citations:
            answer_key = answer_id or hashlib.sha256(
                json.dumps(answer, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()[:16]
            _render_pdf_evidence(citations, key=f"evidence_{key}_{answer_key}")
        return
    evidence_label = {"supported": "关键结论已附核对过的原文引句。",
                      "partial": "证据支持部分回答。",
                      "insufficient": "当前证据不足以回答。"}
    if show_evidence_status and answer.get("evidence_status") in evidence_label:
        st.caption(evidence_label[answer["evidence_status"]])
    elif show_evidence_status:
        if citations:
            sections = [str(citation.get("section") or "").strip().casefold().split(" ::: ", 1)[0]
                        for citation in citations]
            if all(section in {"related work", "related works", "相关工作", "相关研究"} for section in sections):
                st.caption("引用均来自相关工作章节，请核对结论归属于哪篇论文。")
            else:
                st.caption("已附原文引用，可展开核对。")
        elif answer.get("sources"):
            st.caption("本轮仅附证据编号。")
        else:
            st.caption("本轮未附原文引用。")
    elif answer.get("confidence") is not None:
        st.caption(f"回答置信度：{answer['confidence']}")
    if citations:
        answer_key = answer_id or hashlib.sha256(
            json.dumps(answer, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]
        with st.expander(f"证据片段（{len(citations)}）"):
            for index, citation in enumerate(citations, 1):
                claim = citation.get("claim_index")
                label = f"结论 {claim} · 引文 {index}" if isinstance(claim, int) and claim >= 1 else str(index)
                st.markdown(f"**{label}. {citation.get('title') or citation.get('paper_id') or '论文证据'}**")
                location = [str(citation.get("paper_id") or "")]
                if citation.get("page") is not None:
                    location.append(f"第 {citation['page']} 页")
                location.extend(str(citation.get(field) or "") for field in ("section", "chunk_id"))
                st.caption(" · ".join(value for value in location if value))
                st.write(str(citation.get("excerpt") or ""))
                paper_id, page = citation.get("paper_id"), citation.get("page")
                if paper_id and isinstance(page, int) and page >= 1:
                    preview_key = f"pdf_preview_{key}_{answer_key}_{index}"
                    if st.button(f"查看并高亮 PDF 第 {page} 页", key=preview_key):
                        try:
                            image, matches = paper_page_preview(
                                str(paper_id), page, str(citation.get("excerpt") or "")
                            )
                            st.session_state["active_pdf_preview"] = {
                                "key": preview_key, "image": image, "matches": matches,
                            }
                        except WorkflowRunError as exc:
                            st.warning(str(exc))
                    if st.session_state.get("active_pdf_preview", {}).get("key") == preview_key:
                        preview = st.session_state["active_pdf_preview"]
                        st.image(preview["image"], caption=f"原始 PDF 第 {page} 页")
                        if preview["matches"]:
                            st.caption("黄色标记是从本条引用中定位到的原文；请结合整页核对。")
                        else:
                            st.warning("已打开原始 PDF 页，但解析片段无法可靠地匹配页面文字，未添加高亮。")
                    st.link_button("在原始 PDF 中打开本页", paper_pdf_url(str(paper_id), page))
    elif answer.get("sources"):
        with st.expander(f"证据片段（{len(answer['sources'])}）"):
            for source in answer["sources"]:
                st.code(str(source), language="text")
    if answer_id and st.button("准备导出本次问答", key=f"export_{key}_{answer_id}"):
        try:
            report = export_answer(answer_id)
            st.download_button("导出本次问答", report.encode("utf-8"),
                               file_name="scholartrace_answer.md", mime="text/markdown",
                               key=f"download_{key}_{answer_id}")
        except WorkflowRunError as exc:
            st.warning(str(exc))


def conversation_prefix(paper_ids, key):
    scope = hashlib.sha256(json.dumps(sorted(paper_ids)).encode()).hexdigest()[:16]
    return f"conversation_{key}_{scope}"


def _render_project_threads(navigation, sessions, prefix, paper_title, *, offset, page_size):
    state_key = prefix + "_thread"
    active = st.session_state.get(state_key, "")
    offset_key = prefix + "_thread_offset"
    with navigation:
        if not active and st.session_state.get(prefix + "_draft"):
            st.caption("新对话")
        for session in sessions[:page_size]:
            conversation_id = session["conversation_id"]
            title = session.get("title") or "论文对话"
            timestamp = (session.get("last_question_at") or session.get("created_at") or "")[:16].replace("T", " ")
            label = f"对话 · {timestamp[5:]}" if title == paper_title and timestamp else title
            with st.container(key=f"reader_thread_row_{conversation_id}"):
                thread, actions = st.columns([1, .23], gap=None, vertical_alignment="center")
                thread.button(label, key=f"{prefix}_thread_{conversation_id}", width="stretch",
                              help=f"{title} · {timestamp}".strip(" ·"),
                              type="primary" if active == conversation_id else "tertiary",
                              on_click=st.session_state.__setitem__, args=(state_key, conversation_id))
                with actions, st.popover("对话操作", icon=":material/more_horiz:", type="tertiary",
                                         key=f"reader_thread_menu_{conversation_id}"):
                    for action, text, icon in (("rename", "重命名", "edit"), ("delete", "删除", "delete")):
                        st.button(text, icon=f":material/{icon}:", key=f"reader_thread_{action}_{conversation_id}",
                                  type="tertiary", width="stretch",
                                  on_click=st.session_state.__setitem__,
                                  args=("reader_thread_action", (action, conversation_id, title, prefix)))
        if offset:
            st.button("较新的对话", key=prefix + "_newer_threads", type="tertiary",
                      on_click=st.session_state.__setitem__, args=(offset_key, offset - page_size))
        if len(sessions) > page_size:
            st.button("更早的对话", key=prefix + "_older_threads", type="tertiary",
                      on_click=st.session_state.__setitem__, args=(offset_key, offset + page_size))


@st.dialog("重命名对话", dismissible=False)
def _rename_dialog(conversation_id, title):
    with st.container(key="reader_thread_dialog"), st.form("reader_rename_conversation"):
        name = st.text_input("对话名称", value=title, max_chars=200)
        left, right = st.columns(2)
        with left:
            cancel = st.form_submit_button("取消", width="stretch")
        with right:
            confirmed = st.form_submit_button("保存", width="stretch", type="primary")
    if confirmed:
        if not name.strip():
            st.warning("请输入对话名称。")
            return
        try:
            rename_conversation(conversation_id, name.strip())
        except WorkflowRunError as exc:
            st.error(str(exc))
            return
    if confirmed or cancel:
        st.session_state.pop("reader_thread_action", None)
        st.rerun()


@st.dialog("删除对话", dismissible=False)
def _delete_dialog(conversation_id, title, prefix):
    with st.container(key="reader_thread_dialog"):
        st.text(title)
        st.warning("删除后，这个对话的问答和引用记录将无法恢复。")
        left, right = st.columns(2)
    cancel = left.button("取消", key="reader_conversation_keep", width="stretch")
    confirmed = right.button("确认删除", key="reader_conversation_delete", type="primary", width="stretch")
    if confirmed:
        replies = st.session_state.get("reader_live_replies", {})
        reply = replies.get(conversation_id)
        if reply and reply.snapshot().total is None:
            st.warning("这条对话正在生成回答，请等它完成后再删除。")
            return
        try:
            delete_conversation(conversation_id)
        except WorkflowRunError as exc:
            st.error(str(exc))
            return
        replies.pop(conversation_id, None)
        if st.session_state.get(prefix + "_thread") == conversation_id:
            st.session_state[prefix + "_thread"] = ""
            for suffix in ("_timing", "_error", "_draft"):
                st.session_state.pop(prefix + suffix, None)
            st.session_state[prefix + "_clear_question"] = True
        if st.session_state.get(prefix + "_older", {}).get("conversation_id") == conversation_id:
            st.session_state.pop(prefix + "_older", None)
        if st.session_state.get("active_pdf_preview", {}).get("key", "").startswith(f"pdf_preview_{prefix}_"):
            st.session_state.pop("active_pdf_preview", None)
        st.session_state[prefix + "_thread_offset"] = 0
    if confirmed or cancel:
        st.session_state.pop("reader_thread_action", None)
        st.rerun()


def render_thread_dialog(action, conversation_id, title, prefix):
    if action == "rename":
        _rename_dialog(conversation_id, title)
    else:
        _delete_dialog(conversation_id, title, prefix)


def render_conversation(paper_ids, *, key, question_label, submit_label,
                        navigation=None, paper_title=None, model_options=None, expanded_key=None, read_only=False):
    prefix = conversation_prefix(paper_ids, key)
    project_chat = paper_title is not None
    widget_key = prefix + "_selected"
    question_key = prefix + "_question"
    replies = st.session_state.setdefault("reader_live_replies", {}) if project_chat else {}
    connected = bool(st.session_state.get("api_connected"))
    page_size = 20
    offset_key = prefix + "_thread_offset"
    offset = st.session_state.get(offset_key, 0)
    sessions = []
    if connected and (not project_chat or navigation is not None):
        try:
            paging = {"limit": page_size + 1, "offset": offset} if project_chat else {}
            sessions = recent_conversations(paper_ids, **paging)
        except WorkflowRunError as exc:
            st.warning(f"无法读取会话记录：{exc}")
            return
    if project_chat:
        conversation_id = st.session_state.get(prefix + "_thread", "")
        if navigation is not None:
            _render_project_threads(navigation, sessions, prefix, paper_title, offset=offset, page_size=page_size)
    else:
        pending = st.session_state.pop(prefix + "_pending", None)
        if st.button("新建会话", key=prefix + "_new", disabled=not connected):
            pending = ""
            st.session_state.pop(prefix + "_older", None)
        if pending is not None:
            st.session_state[widget_key] = pending
        by_id = {item["conversation_id"]: item for item in sessions}
        options = [""] + list(by_id)
        if st.session_state.get(widget_key) not in options:
            st.session_state.pop(widget_key, None)
        conversation_id = st.selectbox(
            "会话记录", options, key=widget_key,
            index=None if widget_key in st.session_state else (1 if sessions else 0),
            format_func=lambda value: (
                f"{by_id[value]['title'][:55]} · {by_id[value]['updated_at'][:16]} · {value[:6]}" if value else "新会话"
            ), disabled=not connected,
        )
        st.caption("会话保留当前所选论文，可连续追问。更换论文范围会切换会话；刷新后可从会话记录继续。")
    reply = replies.get(conversation_id)
    progress, paused = reply.display() if reply else (None, False)
    if progress and progress.total is not None:
        replies.pop(conversation_id)
        if progress.error:
            st.session_state[prefix + "_error"] = {"message": progress.error, "turn_id": progress.turn_id}
            if not st.session_state.get(question_key):
                st.session_state[question_key] = reply.question
        elif progress.first is not None:
            st.session_state[prefix + "_timing"] = {
                "turn_id": progress.turn_id, "first": progress.first, "total": progress.total,
            }
        reply = None
    snapshot = None
    if conversation_id:
        try:
            snapshot = get_conversation(conversation_id)
        except WorkflowRunError as exc:
            st.error(str(exc))
            if not project_chat:
                return
            conversation_id = ""
            st.session_state[prefix + "_thread"] = ""
    turns = (snapshot or {}).get("turns") or []
    older_page = st.session_state.get(prefix + "_older") or {}
    # Older pages belong to one conversation; switching the selector cannot leak them into another.
    if older_page.get("conversation_id") != conversation_id:
        older_page = {}
        st.session_state.pop(prefix + "_older", None)
    older = older_page.get("turns") or []
    transcript = st.container(height=400, border=False, autoscroll=True, key=f"{prefix}_transcript") \
        if project_chat else st.container()
    with transcript:
        if snapshot and older_page.get("has_older", snapshot.get("has_older")):
            if st.button("加载更早的消息", key=prefix + "_load_older"):
                try:
                    before = min(t["turn_number"] for t in older + turns)
                    page = get_conversation(conversation_id, before=before)
                except WorkflowRunError as exc:
                    st.warning(str(exc))
                else:
                    older = page["turns"] + older
                    st.session_state[prefix + "_older"] = {
                        "conversation_id": conversation_id, "turns": older, "has_older": page["has_older"],
                    }
        if snapshot and snapshot.get("active_turn_id") and not reply:
            st.button("刷新会话", key=prefix + "_refresh")
        if project_chat and not (older or turns or reply):
            message = "输入问题，开始阅读这篇论文。" if len(paper_ids) == 1 else "输入问题，对比所选论文的方法、数据或结论。"
            st.html(f'<div class="ap-reader-empty">{message}</div>')
        live_turn_id = (progress.turn_id or (snapshot or {}).get("active_turn_id")) if reply else None
        for turn in older + turns:
            if turn["turn_id"] == live_turn_id:
                continue
            with st.chat_message("user"):
                st.write(turn["question"])
            with st.chat_message("assistant"):
                if turn["status"] == "completed":
                    if not project_chat and (label := (turn.get("context") or {}).get("model_label")):
                        st.caption(label)
                    render_answer(turn["answer"], answer_id=turn["turn_id"], key=prefix,
                                  show_evidence_status=len(paper_ids) == 1, compact=project_chat)
                    timing = st.session_state.get(prefix + "_timing", {})
                    if timing.get("turn_id") == turn["turn_id"]:
                        st.caption(f"首字 {timing['first']:.1f} 秒 · 完成 {timing['total']:.1f} 秒")
                elif turn["status"] == "generating":
                    st.info("这条回答仍在生成。可稍后刷新会话查看结果。")
                else:
                    st.warning(turn.get("error") or "本轮未完成，可重新提问。")
        if reply and paused:
            _render_progress(reply.question, progress, paused)
        elif reply:
            _render_live_reply(reply)
    error = st.session_state.pop(prefix + "_error", None)
    if error and not any(turn["turn_id"] == error["turn_id"] and turn.get("error") == error["message"]
                         for turn in older + turns):
        st.error(error["message"])
    model_id = None
    if read_only:
        st.info("当前论文索引不可用，仍可查看历史对话。请核对索引配置后再提问。")
        return
    ready_to_ask = connected and reply is None and not (snapshot or {}).get("active_turn_id")
    if connected and model_options is None:
        try:
            model_options = answer_models()
        except WorkflowRunError as exc:
            st.warning(str(exc))
    choices = {item["id"]: item["label"] for item in model_options or []}
    single_paper = len(paper_ids) == 1
    if connected and (project_chat or single_paper) and not choices:
        st.warning("请先在 API 服务端配置回答模型。")
        ready_to_ask = False
    answer_mode = "standard"
    label_visibility = "collapsed" if project_chat else "visible"
    if st.session_state.pop(prefix + "_clear_question", False):
        st.session_state[question_key] = ""
    with st.form(prefix + "_form"):
        placeholder = "继续追问…" if turns else ("例如：作者用什么数据验证了方法？" if single_paper else "例如：这几篇论文的方法有什么区别？")
        question = st.text_area(question_label, placeholder=placeholder,
                                height=80 if project_chat else 88, max_chars=2000, key=question_key,
                                label_visibility=label_visibility)
        if project_chat:
            toolbar = st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small")
            model_column = speed_column = send = toolbar
        elif choices or single_paper:
            settings, send = st.columns([3, 1], vertical_alignment="bottom")
            with settings:
                if choices and single_paper:
                    model_column, speed_column = st.columns(2)
                else:
                    model_column = speed_column = st.container()
        else:
            send = st.container()
        supplement = None
        if single_paper:
            supplement = speed_column.toggle(
                "补检", key=prefix + "_supplement", disabled=not connected, width="content",
                help="按需补检。遇到列表、对比或关键线索不足时，最多再检索一次并补充 3 段原文。",
            )
        if choices:
            selectable = list(choices) if project_chat or single_paper else [None, *choices]
            model_key = prefix + "_answer_model"
            if st.session_state.get(model_key) not in selectable:
                st.session_state.pop(model_key, None)
            model_id = model_column.selectbox(
                "回答模型", selectable, key=model_key, label_visibility=label_visibility,
                width=168 if project_chat else "stretch",
                format_func=lambda item: choices[item] if item else "系统默认",
            )
        if project_chat or single_paper:
            answer_mode = speed_column.selectbox(
                "回答速度", ("standard", "fast"), key=prefix + "_answer_mode", label_visibility=label_visibility,
                width=148 if project_chat else "stretch",
                format_func={"standard": "标准（FP32）", "fast": "快速（INT8）"}.get,
                disabled=not connected,
            )
        with send:
            if project_chat:
                st.html('<div class="ap-reader-voice"><span class="ap-reader-voice-status" role="status"></span>'
                        '<button type="button" class="ap-reader-mic" aria-label="语音输入" '
                        'aria-pressed="false" title="语音输入（由浏览器识别）"><span aria-hidden="true">mic</span></button></div>',
                        width="content")
            if reply:
                st.form_submit_button(
                    "继续回答" if paused else "暂停回答", type="primary",
                    icon=":material/play_arrow:" if paused else ":material/pause:",
                    help="继续显示回答" if paused else "暂停显示，模型会在后台继续生成",
                    on_click=reply.set_paused, args=(not paused,),
                )
                return
            submitted = st.form_submit_button(submit_label, type="primary", disabled=not ready_to_ask,
                                              icon=":material/arrow_upward:" if project_chat else None)
    if not submitted:
        return
    if not question.strip():
        st.warning("请输入问题。")
        return
    started = perf_counter()
    first_text = None
    try:
        if not conversation_id:
            fields = {"auto_title": True} if project_chat else {}
            conversation_id = create_conversation(paper_ids, **fields)["conversation_id"]
            if project_chat and expanded_key is not None:
                st.session_state[expanded_key] = True
                st.session_state.pop(prefix + "_draft", None)
        if project_chat:
            reply = _ReaderReply(question.strip())
            replies[conversation_id] = reply
            st.session_state[prefix + "_thread"] = conversation_id
            st.session_state[offset_key] = 0
            reply.start(conversation_id, answer_mode=answer_mode, model_id=model_id, supplement=supplement)
            st.session_state[prefix + "_clear_question"] = True
            st.rerun()
        with transcript, st.chat_message("user"):
            st.write(question)
        with transcript, st.chat_message("assistant"):
            progress = st.empty()
            text = st.empty()
            accumulated = ""
            options = {"model_id": model_id} if model_id else {}
            if supplement is not None:
                options["single_paper_supplement"] = supplement
            for event in stream_conversation(conversation_id, question.strip(), answer_mode=answer_mode, **options):
                if event["event"] == "status":
                    progress.caption(STREAM_STAGES.get(event["data"].get("stage"), "正在处理…"))
                elif event["event"] == "delta":
                    accumulated += event["data"]["text"]
                    text.markdown(accumulated + " ▌")
                    if first_text is None and accumulated.strip():
                        first_text = perf_counter() - started
                        progress.caption(f"正在生成回答… 首字 {first_text:.1f} 秒")
                elif event["event"] == "done":
                    text.markdown(event["data"]["answer"]["answer"])
                    progress.empty()
                    if first_text is not None:
                        st.session_state[prefix + "_timing"] = {
                            "turn_id": event["data"]["answer_id"], "first": first_text,
                            "total": perf_counter() - started,
                        }
    except WorkflowRunError as exc:
        st.session_state[prefix + "_error"] = {"message": str(exc), "turn_id": exc.turn_id}
    else:
        st.session_state[prefix + "_clear_question"] = True
    if conversation_id and not project_chat:
        st.session_state[prefix + "_pending"] = conversation_id
    st.rerun()
