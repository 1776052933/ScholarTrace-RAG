"""Streamlit user interface for ScholarTrace RAG."""

from __future__ import annotations

from csv import DictReader
from html import escape
from inspect import signature
from io import StringIO
import os
import re
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any, Iterable
from urllib.parse import quote, urlsplit

import streamlit as st


UI_ROOT = Path(__file__).resolve().parent
if str(UI_ROOT) not in sys.path:
    sys.path.insert(0, str(UI_ROOT))

from api_client import (
    RunOptions,
    WorkflowRunError,
    answer_models,
    api_status,
    available_research_models,
    cancel_workflow,
    check_research_model,
    conversation_paper_activity,
    delete_search_history,
    paper_library,
    poll_workflow,
    research_view,
    search_history,
    stored_reading_guide,
    research_models,
    retry_selected_ingestion,
    save_research_model,
    start_selected_ingestion,
    start_workflow,
    upload_pdf,
    recent_conversations,
)
from library_panel import navigate, render_library, start_reading, upload_dialog
from reporting import (
    KNOWLEDGE_LABELS,
    SUMMARY_LABELS,
    format_duration,
    markdown_report,
    paper_score_display,
    papers_csv_bytes,
    ranked_papers,
    rag_outputs,
    selected_papers,
    stage_times,
)
from conversation_panel import conversation_prefix, render_answer, render_conversation, render_thread_dialog


st.set_page_config(
    page_title="ScholarTrace RAG",
    page_icon=":material/science:",
    layout="wide",
    initial_sidebar_state="expanded",
)


STAGE_LABELS = {
    "query_understanding": "查询理解",
    "query_decomposition": "问题拆解",
    "search_agent": "论文检索",
    "citation_tracking": "引文追踪",
    "ranking_agent": "论文精排",
    "literature_database": "下载与入库",
    "rag_reader": "RAG 智能阅读",
}

JOB_STATUS_LABELS = {
    "queued": "排队中",
    "running": "运行中",
    "cancelling": "取消中",
    "completed": "已完成",
    "partial_success": "部分完成",
    "failed": "失败",
    "cancelled": "已取消",
    "interrupted": "已中断",
}

RESEARCH_STAGES = ("query_understanding", "query_decomposition", "search_agent", "citation_tracking", "ranking_agent")

ACTIVE_JOB_STATUSES = {"queued", "running", "cancelling"}
INGESTION_STAGE_LABELS = {
    "queued": "等待入库",
    "starting": "检查已有索引",
    "download": "下载 PDF",
    "waiting_parse": "等待解析",
    "waiting_index": "等待建立索引",
    "parse": "解析 PDF 并切分文本",
    "index": "生成向量并建立索引",
    "guide": "生成论文导读",
    "ingest": "解析并建立索引",
}
HISTORY_PAGE_SIZE = 10


def apply_styles() -> None:
    styles = """
        <style>
        :root {
            --ap-ink: #16202a;
            --ap-muted: #65717d;
            --ap-line: #dfe4e8;
            --ap-teal: #087f78;
            --ap-coral: #d85b45;
            --ap-yellow: #f2c14e;
            --ap-surface: #f7f9fa;
            --ap-workspace-text-size: 1rem;
        }
        .stApp { background: #ffffff; color: var(--ap-ink); }
        [data-testid="stSidebar"] {
            --ap-sidebar-header-height: 3.25rem;
            --ap-sidebar-heading-size: 1.375rem;
            --ap-sidebar-font-size: 1.0625rem;
            background: var(--ap-surface);
            border-right: 1px solid var(--ap-line);
        }
        [data-testid="stSidebar"] > [data-testid="stSidebarContent"] { padding-top: 1.25rem; }
        [data-testid="stSidebarUserContent"] {
            padding-top: 0 !important;
            margin-top: calc(-1 * var(--ap-sidebar-header-height));
            container-type: inline-size;
        }
        [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] { row-gap: 1.75rem; }
        [data-testid="stSidebarUserContent"] :is(
            [data-testid="stWidgetLabel"] p, [data-testid="stRadio"] p, [data-testid="stToggle"] p,
            [data-testid="stButton"] button p, [data-testid="stPopoverButton"] p, input, textarea
        ) { font-size: var(--ap-sidebar-font-size); }
        [data-testid="stSidebarUserContent"] [data-testid="InputInstructions"] { display: none; }
        [data-testid="stSidebarHeader"] {
            position: relative;
            align-items: center;
            height: var(--ap-sidebar-header-height);
            min-height: var(--ap-sidebar-header-height);
            margin-bottom: 0;
            z-index: 1000;
            pointer-events: none;
        }
        [data-testid="stSidebarHeader"] button,
        [data-testid="stSidebarCollapseButton"] {
            position: relative;
            z-index: 1001;
            pointer-events: auto !important;
        }
        [data-testid="stSidebarCollapseButton"] button {
            display: grid;
            place-items: center;
            width: 2.25rem;
            height: 2.25rem;
            margin: 0;
        }
        [data-testid="stSidebarCollapseButton"] button > :is(svg, span) {
            width: var(--ap-sidebar-heading-size);
            height: var(--ap-sidebar-heading-size);
            font-size: var(--ap-sidebar-heading-size);
            line-height: 1;
        }
        .ap-research-heading {
            display: flex;
            align-items: center;
            height: var(--ap-sidebar-header-height);
            padding: 0;
            margin: 0;
            font-size: var(--ap-sidebar-heading-size);
            font-weight: 700;
            line-height: 1;
        }
        .st-key-research_home button {
            position: relative;
            width: 2.25rem;
            height: 2.25rem;
            min-height: 2.25rem;
            padding: 0;
            border-radius: .5rem;
            color: var(--ap-muted);
        }
        .st-key-research_home button:hover { color: var(--ap-teal); background: #e4f2ef; }
        .st-key-research_home button p {
            position: absolute;
            width: 1px;
            height: 1px;
            overflow: hidden;
            clip-path: inset(50%);
        }
        .st-key-research_home button [data-testid="stIconMaterial"] {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            font-size: 1.25rem;
            line-height: 1;
        }
        [data-testid="stHeader"][data-brand-visible] { background: transparent; }
        .ap-workspace-brand { display: flex; align-items: flex-start; gap: 1rem; }
        .ap-mark {
            --ap-mark-size: var(--ap-brand-size, 5.875rem);
            width: var(--ap-mark-size); height: var(--ap-mark-size); flex: 0 0 var(--ap-mark-size);
            display: grid; place-items: center;
            color: white; background: var(--ap-teal); border-radius: .875rem;
            font-size: clamp(1.75rem, calc(var(--ap-mark-size) * .4), 2.5rem); font-weight: 750;
        }
        .ap-brand-copy {
            display: flex; flex-direction: column;
            gap: .875rem; min-width: 0;
        }
        .ap-title {
            font-size: clamp(1.75rem, 2.7vw, 2.625rem); line-height: 1.1; font-weight: 760;
            overflow-wrap: anywhere; translate: 0 var(--ap-title-shift, 0px);
        }
        .ap-subtitle { color: var(--ap-muted); font-size: 1.125rem; line-height: 1.25; }
        .ap-kicker { color: var(--ap-coral); font-size: .78rem; font-weight: 700; text-transform: uppercase; }
        .ap-section-title { font-size: 1.05rem; font-weight: 720; line-height: 1.35; }
        :is(.st-key-paper_guide_sections_reader, .st-key-paper_guide_sections_library) { row-gap: .45rem; }
        :is(.st-key-paper_guide_sections_reader, .st-key-paper_guide_sections_library)
        [data-testid="stElementContainer"] + [data-testid="stElementContainer"]:has(.ap-section-title) {
            border-top: 1px solid var(--ap-line);
            margin-top: .45rem;
            padding-top: .75rem;
        }
        .ap-paper-card h4 {
            padding: 0;
            margin: 0 0 .55rem;
            font-size: 1.5rem;
            font-weight: 600;
            line-height: 1.2;
            overflow-wrap: anywhere;
        }
        .ap-paper-card h4 a { color: var(--ap-teal); text-decoration: none; }
        .ap-paper-card h4 a:hover, .ap-paper-card h4 a:focus-visible { text-decoration: underline; }
        .ap-paper-meta {
            color: var(--ap-muted); font-size: var(--ap-workspace-text-size); margin: 0 0 .3rem;
        }
        .ap-paper-score { font-weight: 650; color: #076f69; }
        .ap-paper-source { white-space: nowrap; text-overflow: ellipsis; overflow: hidden; }
        .ap-paper-card details summary { cursor: pointer; color: var(--ap-teal); font-size: .92rem; }
        .ap-paper-card:has(details[open]) .ap-summary-short { display: none; }
        .ap-paper-card details[open] .ap-open, .ap-paper-card details:not([open]) .ap-close { display: none; }
        .ap-paper-card .ap-abstract { line-height: 1.5; overflow-wrap: anywhere; }
        .st-key-research_content :is(.st-key-library_query [data-testid="stTextInputRootElement"],
           :is(.st-key-library_collection_filter,.st-key-library_source,.st-key-library_sort) [role="group"]:has(input)) {
            border: 1px solid #cbd5dc; background: white; border-radius: .45rem;
        }
        .st-key-research_content :is(.st-key-library_query [data-testid="InputInstructions"]) { display: none; }
        :is([data-testid="stDialog"],.st-key-library_actions,.st-key-workspace_welcome) button[kind="primary"]:disabled {
            color: white; background: #608783; border-color: #608783;
        }
        .st-key-choose_reader_papers button { color: var(--ap-teal); border-color: #8fbab7; font-weight: 650; }
        .st-key-reader_projects [class*="st-key-reader_project_name_"] button > div { justify-content: start; }
        .st-key-reader_projects [class*="st-key-reader_project_name_"] button p {
            display: -webkit-box !important; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
        }
        .st-key-reader_chat_panel [data-testid="stChatMessageAvatarAssistant"] { background-color: var(--ap-teal); }
        .st-key-reader_chat_panel [data-testid="stChatMessageAvatarUser"] { background-color: #467277; }
        .st-key-workspace_nav {
            border: 1px solid #e0e9ed;
            border-bottom: 1px solid #cad6dd;
            border-radius: .65rem .65rem 0 0;
            background: white;
            margin-bottom: .5rem;
        }
        .st-key-workspace_nav [data-testid="stHorizontalBlock"] { flex-wrap: nowrap; }
        .st-key-workspace_nav [data-testid="stColumn"] { min-width: 0; flex: 1; }
        .st-key-workspace_nav .stButton button {
            color: #334457; border-radius: .6rem .6rem 0 0;
            padding: .6rem .25rem; min-height: 3.5rem;
            border: 0; border-bottom: 3px solid transparent;
        }
        .st-key-workspace_nav .stButton button p { font-size: clamp(.9rem, 2.4cqi, 1.35rem) !important; font-weight: 650; }
        .st-key-workspace_nav button [data-testid="stIconMaterial"] { font-size: 1.6rem; margin-right: .3rem; }
        .st-key-workspace_nav .stButton button[kind="primary"] {
            background: #e4f6f3; color: #076f69; border-bottom-color: var(--ap-teal);
        }
        .st-key-workspace_nav button[kind="tertiary"]:hover { background: #f3f8f8; color: var(--ap-teal); }
        .st-key-workspace_welcome {
            border: 1px dashed #b7ccce; border-radius: .75rem; min-height: 18rem;
            background: linear-gradient(110deg, #f7fbfc, #effaf8); padding: 2rem 1rem;
        }
        .ap-welcome { color: var(--ap-muted); font-size: 1.125rem; text-align: center; margin-bottom: .5rem; }
        .ap-welcome-icon { font: 3.5rem/1 "Material Symbols Rounded"; font-feature-settings: "liga"; color: var(--ap-teal); }
        .ap-welcome strong { display: block; color: var(--ap-ink); font-size: clamp(1.35rem, 4cqi, 2rem); margin: .75rem 0 .35rem; }
        .st-key-workspace_welcome button { min-height: 3rem; padding-inline: clamp(.5rem, 4cqi, 2.5rem); }
        .st-key-workspace_welcome button p { font-weight: 650; }
        .st-key-workspace_welcome button[kind="secondary"] { color: #135851; border-color: #72b4ae; }
        .st-key-recent_heading, .st-key-ready_to_read { justify-content: space-between; }
        .st-key-recent_heading button, .st-key-library_rows a { color: var(--ap-teal); }
        [class*="st-key-recent_row_"] {
            border: 1px solid var(--ap-line); border-radius: .65rem; padding: .75rem 1rem;
        }
        [class*="st-key-recent_row_"]:hover { background: #f5fbfa; border-color: #9dd1c9; }
        [class*="st-key-recent_row_"] button { justify-content: start; min-height: auto; padding: 0; text-align: left; }
        [class*="st-key-recent_row_"] button > div { width: 100%; justify-content: flex-start; }
        [class*="st-key-recent_row_"] [data-testid="stColumn"]:last-child button { color: var(--ap-muted); }
        [class*="st-key-recent_row_"] [data-testid="stColumn"]:last-child button > div { justify-content: flex-end; text-align: right; }
        [class*="st-key-recent_row_"] [data-testid="stColumn"]:last-child button p { font-size: .94rem; font-weight: 400; }
        [class*="st-key-recent_row_"] button p { font-weight: 650; }
        [class*="st-key-recent_row_"] [data-testid="stVerticalBlock"] { row-gap: .1rem; }
        .ap-recent-subtitle { padding-left: 1.5rem; color: var(--ap-muted); font-size: .94rem; line-height: 1.45; overflow-wrap: anywhere; }
        [class*="st-key-recent_row_"] [data-testid="stIconMaterial"] { color: var(--ap-teal); background: #e2f6f3; border-radius: 6px; padding: .25rem; }
        .st-key-library_actions, .st-key-ready_to_read {
            background: #e9f8f5; padding: .625rem .875rem; border-radius: .6rem; color: #105b53;
        }
        .st-key-library_actions [data-testid="stElementContainer"]:has([data-testid="stSpace"]) { flex: 1; }
        [class*="st-key-library_row_"] { padding: 1rem .875rem; border-bottom: 1px solid var(--ap-line); }
        [class*="st-key-library_row_"]:hover { background: #f8fafb; }
        [class*="st-key-library_row_"]:has(input:checked) { background: #edf9f7; }
        .ap-lib-title { font-size: 1.08rem; line-height: 1.35; font-weight: 650; overflow-wrap: anywhere; }
        .ap-lib-meta { color: var(--ap-muted); font-size: .94rem; margin-top: .35rem; overflow-wrap: anywhere; }
        .ap-lib-status { display: inline-block; padding: .05rem .5rem; margin-left: .3rem; border-radius: 6px; color: #915816; background: #fff4d8; font-size: .875rem; }
        .ap-lib-status[data-ready="1"] { color: #087043; background: #dcf6e7; }
        [class*="st-key-lib_menu_"] button {
            position: relative; padding: 0; width: 2.25rem; min-width: 2.25rem;
            height: 2.25rem; min-height: 2.25rem; color: #475e70; border: 0;
        }
        [class*="st-key-lib_menu_"] button:hover { background: #e7eff4; }
        :is([class*="st-key-lib_menu_"], [class*="st-key-reader_thread_menu_"])
        [data-testid="stPopoverButton"] > div > div[aria-hidden="true"],
        [class*="st-key-lib_menu_"] button [data-testid="stPopoverIcon"] { display: none; }
        [class*="st-key-lib_menu_"] button [data-testid="stIconMaterial"] {
            position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); font-size: 1.25rem;
        }
        [class*="st-key-lib_menu_"] button p {
            position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%);
        }
        @container (max-width: 32rem) {
            .st-key-workspace_nav button [data-testid="stIconMaterial"] { display: none; }
            .st-key-workspace_welcome button { padding-inline: .375rem; }
        }
        .ap-api-ok { color: var(--ap-teal); font-weight: 650; }
        .ap-api-missing { color: var(--ap-coral); font-weight: 650; }
        .ap-api-status {
            display: grid;
            grid-template-columns: 5.25rem minmax(0, 1fr);
            column-gap: .45rem;
            row-gap: .2rem;
            align-items: baseline;
            margin-bottom: .65rem;
        }
        .ap-api-label { color: var(--ap-ink); }
        [data-testid="stSidebar"] [data-testid="stTextInput"] [data-testid="stWidgetLabel"] > div {
            width: 100%;
        }
        [data-testid="stSidebar"] [data-testid="stTextInput"] [data-testid="stTooltipIcon"] {
            margin-left: auto;
            margin-right: .7rem;
        }
        [data-testid="stSidebar"] :is(
            [data-testid="stTextAreaRootElement"],
            [data-testid="stTextInputRootElement"],
            [data-testid="stNumberInputContainer"],
            [data-testid="stSelectbox"] [role="group"]:has(> input[role="combobox"]),
            [data-baseweb="textarea"], [data-baseweb="input"], [data-baseweb="select"] > div
        ),
        [class*="st-key-select_papers_"] :is(
            [role="group"]:has(> [data-testid="stMultiSelectTagsContainer"]), [data-baseweb="select"] > div
        ),
        :is([class*="st-key-candidate_page_"], [class*="st-key-ingested_page_"])
        :is([data-testid="stNumberInputContainer"], [data-baseweb="input"]) {
            border: 1px solid var(--ap-teal);
            border-radius: 8px;
            &:focus-within { box-shadow: 0 0 0 2px rgb(8 127 120 / 18%); }
            &:has(:is(input, textarea):disabled) { border-color: #a8bfbd; }
        }
        [data-testid="stSidebar"] [data-testid="stPopoverButton"] {
            border-color: #a8bfbd;
            border-radius: 8px;
            padding-inline: .5rem;
        }
        .st-key-research_filters { container-type: inline-size; }
        .st-key-research_filters :is([data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"]) {
            width: 1.625rem;
            flex-shrink: 0;
        }
        @container (max-width: 18rem) {
            [data-testid="stSidebar"] [data-testid="stPopoverButton"] { min-height: 3.5rem; }
            [data-testid="stSidebar"] [data-testid="stPopoverButton"] p {
                white-space: normal;
                overflow-wrap: anywhere;
                line-height: 1.1;
            }
        }
        @container (max-width: 224px) {
            .st-key-research_filters [data-testid="stHorizontalBlock"] { flex-direction: column; }
            .st-key-research_filters [data-testid="stColumn"] { flex: none; width: 100%; }
            [data-testid="stSidebar"] [data-testid="stPopoverButton"] {
                min-height: 4.125rem;
                padding: .2rem .375rem;
            }
        }
        div[data-testid="stMetric"] { background: var(--ap-surface); border: 1px solid var(--ap-line); padding: 12px 14px; border-radius: 7px; }
        .st-key-result_elapsed {
            position: relative;
            row-gap: 0;
        }
        .st-key-result_elapsed [data-testid="stElementContainer"]:has(.ap-elapsed-details) {
            position: static;
            height: 0;
        }
        .ap-elapsed-focus { position: absolute; inset: 0; border-radius: 7px; pointer-events: none; }
        .ap-elapsed-focus:focus-visible { outline: 2px solid var(--ap-teal); outline-offset: 2px; }
        .ap-elapsed-details {
            display: none;
            position: absolute;
            inset-block-start: calc(100% + .45rem);
            inset-inline-end: 0;
            z-index: 4;
            width: min(27rem, 100cqi);
            padding: 1rem 1.1rem;
            border: 1px solid var(--ap-line);
            border-radius: 9px;
            background: white;
            color: var(--ap-ink);
            box-shadow: 0 10px 26px rgb(22 32 42 / 16%);
            pointer-events: none;
        }
        .st-key-result_elapsed:has([data-testid="stMetric"]:hover) .ap-elapsed-details,
        .ap-elapsed-focus:focus-visible + .ap-elapsed-details { display: block; }
        .ap-elapsed-title { font-weight: 700; margin-bottom: .75rem; }
        .ap-elapsed-stage + .ap-elapsed-stage { margin-top: .7rem; }
        .ap-elapsed-row { display: flex; justify-content: space-between; gap: 1rem; }
        .ap-elapsed-value { white-space: nowrap; font-variant-numeric: tabular-nums; }
        .ap-elapsed-bar {
            height: 6px; margin-top: .35rem; background: var(--ap-surface);
            border-radius: 4px; overflow: hidden;
        }
        .ap-elapsed-bar span { display: block; height: 100%; border-radius: inherit; background: var(--ap-teal); }
        @media (max-width: 640px) {
            .ap-elapsed-details { inset-inline: 0; width: 100%; }
        }
        div[data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--ap-line); border-radius: 8px; }
        .stButton > button, .stDownloadButton > button, .stLinkButton > a { border-radius: 6px; }
        .stButton > button[kind="primary"] { background: var(--ap-teal); border-color: var(--ap-teal); }
        .st-key-download_selected_papers button[kind="primary"],
        .st-key-download_selected_papers button[kind="primary"] p { color: #fff; }
        .st-key-download_selected_papers button[kind="primary"]:disabled,
        .st-key-download_selected_papers button[kind="primary"]:disabled:hover {
            background: #537774;
            border-color: #537774;
            cursor: not-allowed;
        }
        .st-key-candidate_ingestion details:not(details details) > summary {
            --ap-workspace-text-size: 1.75rem;
            position: relative;
            padding: .875rem 4rem .875rem 1rem;
            background: transparent;
        }
        .st-key-candidate_ingestion details:not(details details) > summary:hover { background: transparent; }
        .st-key-candidate_ingestion details:not(details details) > [data-testid="stExpanderDetails"] { border-top: 0; }
        .st-key-candidate_ingestion details:not(details details) > summary [data-testid="stMarkdownContainer"] p {
            margin: 0;
            font-weight: 600;
            line-height: 1.2;
        }
        .st-key-candidate_ingestion details:not(details details) > summary > span > span {
            position: absolute;
            top: 50%;
            inset-inline-end: 1.3125rem;
            display: grid;
            place-items: center;
            width: 2.25rem;
            height: 2.25rem;
            transform: translateY(-50%);
            border-radius: .5rem;
            color: rgb(22 32 42 / 60%);
        }
        .st-key-candidate_ingestion details:not(details details) > summary > span > span:hover,
        .st-key-candidate_ingestion details:not(details details) > summary:focus-visible > span > span {
            background: rgb(150 176 202 / 15%);
        }
        .st-key-candidate_ingestion details:not(details details) > summary [data-testid="stIconMaterial"] {
            position: relative;
            width: 1.375rem;
            height: 1.375rem;
            font-size: 0;
        }
        .st-key-candidate_ingestion details:not(details details) > summary [data-testid="stIconMaterial"]::before {
            content: "keyboard_double_arrow_left" / "";
            position: absolute;
            inset: 0;
            font-size: 1.375rem;
            line-height: 1;
            transform: rotate(-90deg);
        }
        .st-key-candidate_ingestion details:not(details details)[open] > summary [data-testid="stIconMaterial"]::before {
            transform: rotate(90deg);
        }
        [data-testid="stSidebar"] .st-key-research_submit button:enabled {
            background: var(--ap-teal);
            border-color: var(--ap-teal);
            color: white;
        }
        [data-testid="stSidebar"] .st-key-research_submit button:enabled:hover {
            background: #066e68;
            border-color: #066e68;
        }
        .stTabs [data-baseweb="tab-list"] { gap: 18px; border-bottom: 1px solid var(--ap-line); }
        .stTabs [data-baseweb="tab"] { padding-left: 0; padding-right: 0; }
        .st-key-research_result_tabs { --ap-result-tabs-top: 7.5rem; }
        .st-key-research_content > [data-testid="stLayoutWrapper"]:has(> .st-key-workspace_nav) {
            position: sticky; top: 3.5rem; z-index: 3; background: white;
        }
        .st-key-research_content [data-testid="stMetricValue"] { color: var(--ap-teal); font-weight: 700; }
        .st-key-research_result_tabs [role="tablist"]:not([role="tabpanel"] *) {
            position: sticky;
            top: var(--ap-result-tabs-top);
            z-index: 2;
            background: #fff;
            border: 1px solid var(--ap-line);
            border-radius: .5rem;
            padding: .25rem;
            gap: .25rem;
        }
        .st-key-research_result_tabs [role="tablist"][data-pinned] {
            box-shadow: 0 -10rem 0 10rem #fff;
            clip-path: inset(calc(-1 * var(--ap-result-tabs-top)) 0 0);
        }
        .st-key-research_result_tabs [role="tablist"]:not([role="tabpanel"] *) > [role="tab"] {
            min-height: 2.375rem;
            padding: .35rem .8rem;
            border-radius: .35rem;
        }
        .st-key-research_result_tabs [role="tablist"]:not([role="tabpanel"] *) > [aria-selected="true"] {
            background: #e4f2ef;
            color: #075d56;
        }
        .st-key-reader_projects { max-height: 16rem; overflow-y: auto; background: var(--ap-surface); }
        @container (width > 36rem) {
            .st-key-reader_workspace [data-testid="stColumn"]:has(.st-key-reader_projects) {
                position: relative;
            }
            .st-key-reader_workspace [data-testid="stLayoutWrapper"]:has(> .st-key-reader_projects) {
                position: absolute;
                inset: 0;
            }
            .st-key-reader_projects { height: 100%; max-height: none; }
            .st-key-reader_chat_panel > [data-testid="stLayoutWrapper"]:has(> [class*="_transcript"]) {
                flex: 0 0 var(--ap-reader-transcript-height, 400px);
                height: var(--ap-reader-transcript-height, 400px);
            }
        }
        .st-key-reader_chat_panel [data-testid="stChatMessage"]:has(> [data-testid="stChatMessageAvatarUser"]) {
            flex-direction: row-reverse;
            width: fit-content;
            max-width: 88%;
            margin-inline-start: auto;
            background: #e4f2ef;
        }
        .st-key-reader_chat_panel [data-testid="stChatMessageContent"] {
            min-width: 0;
            overflow-wrap: anywhere;
        }
        .st-key-reader_chat_panel [data-testid="stExpander"] [data-testid="stFullScreenFrame"]
        button[aria-label="Fullscreen"] {
            display: none;
        }
        .st-key-reader_projects [data-testid="stButton"] button {
            justify-content: flex-start;
            text-align: start;
            min-width: 0;
            padding: .375rem .5rem;
        }
        .st-key-reader_projects [data-testid="stButton"] button p { overflow-wrap: anywhere; }
        .st-key-reader_projects :is([class*="st-key-reader_project_row_"], [class*="st-key-reader_thread_row_"]) {
            min-width: 0;
            border-radius: .5rem;
            padding-inline-end: .2rem;
        }
        .st-key-reader_projects [class*="st-key-reader_project_row_"] {
            border: 1px solid #d6dfe3;
            background: #fff;
        }
        .st-key-reader_projects [class*="st-key-reader_project_row_"] [data-testid="stColumn"]:first-child {
            flex: 1 1 0;
            min-width: 0;
        }
        .st-key-reader_projects [class*="st-key-reader_project_row_"] [data-testid="stColumn"]:last-child {
            flex: 0 0 1.875rem;
            width: 1.875rem;
        }
        .st-key-reader_projects [class*="st-key-reader_project_name_"] button .stMarkdownEllipsis {
            white-space: normal;
            overflow: visible;
            text-overflow: clip;
        }
        .st-key-reader_projects [class*="st-key-reader_project_name_"] button .stMarkdownEllipsis p {
            display: block;
            white-space: normal;
        }
        .st-key-reader_projects :is([class*="st-key-reader_project_row_"], [class*="st-key-reader_thread_row_"]):has(button[kind="primary"]) {
            border-color: #b8dcd5;
            background: #e4f2ef;
        }
        .st-key-reader_projects [data-testid="stButton"] button[kind="primary"] {
            color: #075d56;
            background: transparent;
            border-color: transparent;
        }
        .st-key-reader_projects :is([class*="st-key-reader_project_add_"], [class*="st-key-reader_thread_menu_"]) button {
            position: relative;
            justify-content: center;
            width: 1.875rem;
            min-width: 1.875rem;
            height: 1.875rem;
            min-height: 1.875rem;
            padding: 0;
            border-radius: .375rem;
            color: var(--ap-muted);
        }
        .st-key-reader_projects :is([class*="st-key-reader_project_add_"], [class*="st-key-reader_thread_menu_"]) button:hover {
            background: rgb(150 176 202 / 15%);
        }
        .st-key-reader_projects :is([class*="st-key-reader_project_add_"], [class*="st-key-reader_thread_menu_"]) button p {
            position: absolute;
            width: 1px;
            height: 1px;
            overflow: hidden;
            clip-path: inset(50%);
        }
        .st-key-reader_projects :is([class*="st-key-reader_project_add_"], [class*="st-key-reader_thread_menu_"]) button [data-testid="stIconMaterial"] {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
        }
        .st-key-reader_projects [class*="st-key-reader_thread_menu_"] button [data-testid="stPopoverIcon"] { display: none; }
        @media (hover: hover) {
            .st-key-reader_projects :is([class*="st-key-reader_project_add_"], [class*="st-key-reader_thread_menu_"]) {
                opacity: 0;
                pointer-events: none;
            }
            .st-key-reader_projects :is([class*="st-key-reader_project_row_"], [class*="st-key-reader_thread_row_"])
            :is([class*="st-key-reader_project_add_"], [class*="st-key-reader_thread_menu_"]):focus-within,
            .st-key-reader_projects :is([class*="st-key-reader_project_row_"], [class*="st-key-reader_thread_row_"]):is(:hover, :focus-within)
            :is([class*="st-key-reader_project_add_"], [class*="st-key-reader_thread_menu_"]),
            .st-key-reader_projects [class*="st-key-reader_thread_menu_"]:has(button[aria-expanded="true"]) {
                opacity: 1;
                pointer-events: auto;
            }
        }
        .st-key-reader_project_threads {
            margin-inline-start: .65rem;
            padding-inline-start: .5rem;
            border-inline-start: 1px solid #aecdc7;
            row-gap: .25rem;
        }
        .st-key-reader_project_threads [class*="st-key-reader_thread_row_"] [data-testid="stButton"] button { border: 0; }
        .st-key-reader_project_threads [class*="st-key-reader_thread_row_"] [data-testid="stButton"] button > div {
            justify-content: flex-start;
        }
        .st-key-reader_project_threads [data-testid="stButton"] button p { font-size: .875rem; }
        [data-testid="stPopoverBody"]:has([class*="st-key-reader_thread_rename_"]) {
            width: 9rem;
            min-width: 0;
            padding: .375rem;
        }
        [data-testid="stPopoverBody"]:has([class*="st-key-reader_thread_rename_"]) [data-testid="stVerticalBlock"] {
            gap: .125rem;
        }
        [data-testid="stPopoverBody"]:has([class*="st-key-reader_thread_rename_"]) button {
            justify-content: flex-start;
            min-height: 2.25rem;
            padding: .375rem 1rem;
            border-radius: .45rem;
        }
        [data-testid="stPopoverBody"]:has([class*="st-key-reader_thread_rename_"]) button > div {
            width: 100%;
            justify-content: flex-start;
        }
        [data-testid="stPopoverBody"] [class*="st-key-reader_thread_delete_"] button { color: #b43b42; }
        [data-testid="stPopoverBody"] [class*="st-key-reader_thread_delete_"] button:hover { background: #fff1f1; }
        .ap-reader-title { font-size: 1.25rem; font-weight: 660; line-height: 1.3; overflow-wrap: anywhere; }
        .ap-reader-empty { color: var(--ap-muted); padding: 2rem 1rem; text-align: center; }
        .st-key-reader_workspace [data-testid="stForm"] {
            border-color: var(--ap-line);
            border-radius: 1rem;
            background: var(--ap-surface);
            padding: .625rem .75rem;
        }
        .st-key-reader_workspace [data-testid="stForm"]:focus-within {
            border-color: var(--ap-teal);
        }
        .st-key-reader_workspace [data-testid="stForm"] [data-testid="stTextAreaRootElement"],
        .st-key-reader_workspace [data-testid="stForm"] [data-testid="stTextAreaRootElement"]:focus-within {
            border: 0;
            box-shadow: none;
            background: transparent;
        }
        .st-key-reader_workspace [data-testid="stForm"] textarea { resize: none; background: transparent; }
        .st-key-reader_workspace [data-testid="stForm"] [data-testid="InputInstructions"] { display: none; }
        .st-key-reader_workspace [data-testid="stForm"] [data-testid="stSelectbox"]
        [role="group"]:has(> input[role="combobox"]) {
            background: #fff;
            border: 1px solid #a8bfbd;
            border-radius: .5rem;
        }
        .st-key-reader_workspace [data-testid="stForm"] [data-testid="stSelectbox"]
        [role="group"]:focus-within { border-color: var(--ap-teal); }
        .ap-reader-voice { position: relative; }
        .ap-reader-mic {
            display: grid;
            place-items: center;
            box-sizing: border-box;
            width: 2.375rem;
            height: 2.375rem;
            padding: 0;
            border: 1px solid var(--ap-line);
            border-radius: 50%;
            background: #fff;
            color: var(--ap-ink);
            font: 1.125rem/1 "Material Symbols Rounded";
            font-feature-settings: "liga";
            cursor: pointer;
        }
        .ap-reader-mic:hover, .ap-reader-mic[aria-pressed="true"] {
            background: #e4f2ef;
            border-color: #a8bfbd;
            color: #075d56;
        }
        .ap-reader-voice-status {
            position: absolute;
            z-index: 2;
            inset-inline-end: 0;
            bottom: calc(100% + .375rem);
            width: max-content;
            max-width: 13rem;
            padding: .35rem .5rem;
            border: 1px solid var(--ap-line);
            border-radius: .4rem;
            background: #fff;
            color: var(--ap-ink);
            font-size: .8rem;
        }
        .ap-reader-voice-status:empty { display: none; }
        .st-key-reader_workspace [data-testid="stFormSubmitButton"] button {
            position: relative;
            width: 2.375rem;
            height: 2.375rem;
            min-width: 2.375rem;
            min-height: 2.375rem;
            padding: 0;
            border-radius: 50%;
        }
        .st-key-reader_workspace [data-testid="stFormSubmitButton"] [data-testid="stIconMaterial"] {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
        }
        .st-key-reader_workspace [data-testid="stFormSubmitButton"] button p {
            position: absolute;
            width: 1px;
            height: 1px;
            clip-path: inset(50%);
            overflow: hidden;
            white-space: nowrap;
        }
        @container (max-width: 36rem) {
            .st-key-reader_workspace [data-testid="stHorizontalBlock"]:has(.st-key-reader_projects) {
                flex-direction: column;
            }
            .st-key-reader_workspace [data-testid="stHorizontalBlock"]:has(.st-key-reader_projects) > [data-testid="stColumn"] {
                flex: 0 0 auto;
                width: 100%;
            }
        }
        .st-key-export_actions [data-testid="stHorizontalBlock"] { align-items: stretch; }
        .st-key-export_actions button {
            min-height: 2.75rem;
            border-color: var(--ap-line);
            background-color: var(--ap-surface);
        }
        .st-key-export_actions button:enabled:hover {
            border-color: var(--ap-teal);
            color: var(--ap-teal);
        }
        .st-key-export_preview [role="tablist"] { margin-top: .25rem; }
        .st-key-export_csv_preview { overflow: hidden; }
        [data-testid="stMainBlockContainer"]:has(.st-key-research_workspace) {
            padding-top: var(--ap-workspace-top, 5.5rem);
            padding-bottom: 1.5rem;
        }
        .st-key-research_workspace { row-gap: var(--ap-workspace-gap, .75rem); }
        .st-key-research_content { container-type: inline-size; }
        .st-key-research_content:has(.st-key-result_elapsed) { padding-bottom: 60dvh; }
        .st-key-research_content :is(
            [data-testid="stWidgetLabel"] p,
            [data-testid="stMarkdownContainer"] :is(p, li),
            [data-testid="stCaptionContainer"] p,
            [data-testid="stProgress"] p,
            [data-testid="stText"],
            [data-testid="stMultiSelectTagsContainer"] span,
            [data-testid="stSelectbox"] [role="group"]:has(> input[role="combobox"]) > :is(div, span),
            [role="tab"],
            input:not([type="checkbox"], [type="radio"]),
            textarea
        ):not([data-testid="stMetric"] *) { font-size: var(--ap-workspace-text-size); }
        /* Select menus are rendered outside the main content container. */
        body:has(.st-key-research_content [role="combobox"][aria-expanded="true"])
        :is([data-testid="stMultiSelectDropdown"], [data-testid="stSelectboxVirtualDropdown"])
        :is([role="option"], [role="option"] > *) { font-size: var(--ap-workspace-text-size); }
        /* Scale the 14px canvas text to 16px and offset the added grid width. */
        .st-key-research_content [data-testid="stFullScreenFrame"]:has(> [data-testid="stDataFrame"]) {
            zoom: calc(8 / 7);
            max-width: 87.5%;
        }
        @media (min-width: 641px) {
            .st-key-research_topic [data-testid="stWidgetLabel"] { padding-bottom: 1.5rem; }
        }
        [data-testid="stColumn"]:has(.st-key-search_history_panel) {
            position: sticky;
            top: var(--ap-history-top, 4.25rem);
            align-self: flex-start;
            z-index: 1;
        }
        .st-key-search_history_panel {
            background: #fff;
            row-gap: .625rem;
        }
        .st-key-search_history_panel[data-aligned] {
            flex: 0 0 auto;
            height: var(--ap-history-height);
        }
        .st-key-search_history_panel[data-aligned] > [data-testid="stLayoutWrapper"]:has(.st-key-search_history_list),
        .st-key-search_history_panel[data-aligned] .st-key-search_history_list {
            flex: 1 1 0;
            min-height: 0;
            max-height: none;
        }
        .st-key-search_history_panel :is([data-testid="stMarkdownContainer"]:has(h3), [data-testid="stCaptionContainer"]) {
            margin: 0;
        }
        .st-key-search_history_panel h3 { padding: 0; font-size: 1.35rem; }
        .st-key-search_history_panel [data-testid="stCaptionContainer"] p { margin: 0; font-size: .9375rem; }
        .st-key-search_history_panel [data-testid="stButton"] p { font-size: .975rem; }
        .st-key-search_history_list {
            max-height: min(27rem, max(6rem, calc(100dvh - 16rem)));
            overflow-y: auto;
            overscroll-behavior-y: contain;
            scrollbar-gutter: stable;
            row-gap: .5rem;
            padding: 0 .25rem .25rem 0;
        }
        .st-key-search_history_list [class*="st-key-history_record_"] {
            padding: .4rem .6rem;
            border: 1px solid var(--ap-line);
            border-radius: .5rem;
            row-gap: .125rem;
        }
        .st-key-search_history_list [class*="st-key-history_record_"]:has(button[kind="primary"]) {
            border-color: var(--ap-teal);
            background: #edf8f6;
        }
        .st-key-search_history_list [data-testid="stButton"] > button {
            display: block;
            min-height: 0;
            padding: 0;
            border: 0;
            background: transparent;
            color: var(--ap-ink);
            text-align: left;
        }
        .st-key-search_history_list [data-testid="stButton"] > button > div {
            width: 100%;
            justify-content: flex-start;
        }
        .st-key-search_history_list [data-testid="stButton"] > button:enabled:hover { color: var(--ap-teal); }
        .st-key-search_history_list [data-testid="stButton"] > button:focus-visible {
            outline: 2px solid var(--ap-teal);
            outline-offset: 2px;
        }
        .st-key-search_history_list [data-testid="stButton"] p {
            font-size: var(--ap-workspace-text-size);
            text-align: left;
            white-space: normal;
            overflow-wrap: anywhere;
            line-height: 1.4;
        }
        .st-key-search_history_list [class*="st-key-history_record_"] button:not([kind="tertiary"]) p {
            font-family: "Source Sans", "Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
            font-size: 1.0625rem;
        }
        .st-key-search_history_list [class*="st-key-history_delete_"] button > div {
            justify-content: flex-end;
        }
        .st-key-search_history_list [class*="st-key-history_delete_"] button p {
            color: var(--ap-muted);
            font-size: .9375rem;
            white-space: nowrap;
        }
        .st-key-search_history_list [class*="st-key-history_delete_"] button:enabled:hover p { color: #b42318; }
        [data-testid="stDialog"] {
            display: grid;
            place-items: center;
            padding: 1rem;
            background: rgb(22 32 42 / 30%);
        }
        [data-testid="stDialog"] > div:has(> [role="dialog"]) {
            margin: 0;
            max-width: 100%;
            max-height: calc(100dvh - 2rem);
            overflow-y: auto;
        }
        .ap-workflow-steps {
            display: flex;
            list-style: none;
            margin: 0;
            padding: .25rem 0 .5rem;
            overflow-x: auto;
        }
        .ap-workflow-steps li {
            position: relative;
            display: flex;
            flex: 1 0 5.5rem;
            flex-direction: column;
            align-items: center;
            gap: .375rem;
            white-space: nowrap;
        }
        .ap-workflow-steps li:not(:last-child)::after {
            position: absolute;
            content: "";
            top: .5625rem;
            left: calc(50% + .875rem);
            width: calc(100% - 1.75rem);
            border-top: 1px solid var(--ap-line);
        }
        .ap-workflow-steps [data-state="done"]::after { border-color: var(--ap-teal); }
        .ap-workflow-steps :is([data-state="pending"], [data-state="skipped"], [data-state="stopped"]) {
            color: var(--ap-muted);
        }
        .ap-workflow-step-icon {
            display: grid; place-items: center; flex: 0 0 1.125rem;
            width: 1.125rem; height: 1.125rem; color: var(--ap-teal);
        }
        :is([data-state="pending"], [data-state="skipped"], [data-state="stopped"]) > .ap-workflow-step-icon {
            color: var(--ap-muted);
        }
        [data-state="failed"] > .ap-workflow-step-icon { color: #b42318; }
        [data-state="partial"] > .ap-workflow-step-icon { color: #946400; }
        [data-state="running"] > .ap-workflow-step-icon::before {
            content: ""; width: .875rem; height: .875rem; border: 2px solid currentColor;
            border-right-color: transparent; border-radius: 50%; animation: ap-workflow-spin .8s linear infinite;
        }
        @keyframes ap-workflow-spin { to { transform: rotate(1turn); } }
        @media (prefers-reduced-motion: reduce) {
            [data-state="running"] > .ap-workflow-step-icon::before { animation: none; }
        }
        @media (max-width: 640px) {
            .ap-mark { --ap-mark-size: 3.5rem; }
            [data-testid="stColumn"]:has(.st-key-search_history_panel) { position: static; }
        }
        code { white-space: pre-wrap !important; overflow-wrap: anywhere; }
        </style>
    """
    if "unsafe_allow_javascript" in signature(st.html).parameters:
        st.html(
            styles + """
            <script>
            (() => {
                if (typeof window.scholarTraceWorkspaceAlignment === 'function') {
                    window.scholarTraceWorkspaceAlignment();
                }

                let frame = 0;
                let observed = [];
                let resultTabBar = null;
                let selectedResultTab = null;
                let voiceInput = null;
                const schedule = () => {
                    if (!frame) frame = requestAnimationFrame(alignWorkspace);
                };
                const resize = new ResizeObserver(schedule);
                const tabSelection = new MutationObserver(schedule);

                function textBounds(element) {
                    const text = document.createRange();
                    text.selectNodeContents(element);
                    return text.getBoundingClientRect();
                }

                function updateToolbar() {
                    const topbar = document.querySelector('[data-testid="stHeader"]');
                    const brand = document.querySelector('.st-key-research_workspace[data-brand-aligned] .ap-workspace-brand');
                    topbar?.toggleAttribute('data-brand-visible', Boolean(brand && brand.getBoundingClientRect().bottom > 0));
                }

                function updateResultTabs(main) {
                    const tabs = main?.querySelector('.st-key-research_result_tabs');
                    const bar = tabs?.querySelector('[role="tablist"]') ?? null;
                    if (bar !== resultTabBar) {
                        tabSelection.disconnect();
                        resultTabBar = bar;
                        selectedResultTab = null;
                        if (bar) tabSelection.observe(bar, {subtree: true, attributeFilter: ['aria-selected']});
                    }
                    if (!bar) return;
                    const top = main.getBoundingClientRect().top + parseFloat(getComputedStyle(bar).top);
                    const selected = bar.querySelector('[role="tab"][aria-selected="true"]');
                    const tabChanged = Boolean(selected && selectedResultTab && selected !== selectedResultTab);
                    if (selected) selectedResultTab = selected;
                    const pastTop = top - tabs.getBoundingClientRect().top;
                    if (tabChanged && pastTop > 1) main.scrollTop -= Math.ceil(pastTop);
                    bar.toggleAttribute('data-pinned', tabs.getBoundingClientRect().top <= top + 1 &&
                        bar.getBoundingClientRect().top >= top - 1);
                }

                function onScroll(event) {
                    if (event.target.matches?.('[data-testid="stMain"]')) {
                        updateToolbar();
                        updateResultTabs(event.target);
                    }
                    if (event.target.matches?.('[data-testid="stSidebarContent"]')) schedule();
                }

                function fitReaderViewport(main, reader) {
                    if (!reader?.offsetHeight) return;
                    const transcript = reader.querySelector('[class*="_transcript"]')?.parentElement;
                    if (!transcript) return;
                    const readerTop = reader.getBoundingClientRect().top + main.scrollTop - main.getBoundingClientRect().top;
                    const controlsHeight = reader.offsetHeight - transcript.offsetHeight;
                    const height = main.clientHeight - readerTop - controlsHeight - 8;
                    reader.style.setProperty('--ap-reader-transcript-height', `${Math.max(160, Math.floor(height))}px`);
                }

                function onWorkspaceClick(event) {
                    if (event.target.closest?.('.st-key-workspace_nav button, .st-key-read_ingested button, .st-key-search_history_list button, .st-key-library_read button')) {
                        document.querySelector('[data-testid="stMain"]')?.scrollTo({top: 0, behavior: 'instant'});
                    }
                    if (event.target.closest?.('.st-key-research_home button')) {
                        document.querySelectorAll('[data-testid="stMain"], [data-testid="stSidebarContent"]')
                            .forEach(element => element.scrollTo({top: 0, behavior: 'instant'}));
                        return;
                    }
                    const button = event.target.closest?.('.ap-reader-mic');
                    if (!button) return;
                    const status = button.parentElement.querySelector('[role="status"]');
                    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
                    if (!SpeechRecognition) {
                        status.textContent = '当前浏览器不支持语音识别。';
                        return;
                    }
                    if (voiceInput) {
                        voiceInput.stop();
                        return;
                    }
                    const field = button.closest('[data-testid="stForm"]')?.querySelector('textarea');
                    if (!field) return;
                    const recognition = new SpeechRecognition();
                    recognition.lang = 'zh-CN';
                    let message = '';
                    let received = false;
                    status.textContent = '正在听…';
                    button.setAttribute('aria-pressed', 'true');
                    voiceInput = recognition;
                    recognition.onresult = event => {
                        const transcript = Array.from(event.results, result => result[0].transcript).join(' ').trim();
                        if (!transcript || !field.isConnected) return;
                        const value = [field.value.trimEnd(), transcript].filter(Boolean).join(' ');
                        const limit = field.maxLength > 0 ? field.maxLength : value.length;
                        const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set;
                        setter.call(field, value.slice(0, limit));
                        field.dispatchEvent(new Event('input', {bubbles: true}));
                        field.focus({preventScroll: true});
                        received = true;
                    };
                    recognition.onerror = ({error}) => {
                        const messages = {'not-allowed': '请在浏览器中允许麦克风权限。',
                            'audio-capture': '未检测到麦克风。', 'network': '浏览器语音识别服务连接失败。'};
                        message = messages[error] || '未识别到语音，请重试。';
                    };
                    recognition.onend = () => {
                        voiceInput = null;
                        button.setAttribute('aria-pressed', 'false');
                        status.textContent = message || (received ? '' : '未识别到语音。');
                    };
                    try {
                        recognition.start();
                    } catch {
                        message = '无法启动语音识别，请检查麦克风权限。';
                        recognition.onend();
                    }
                }

                function alignWorkspace() {
                    frame = 0;
                    document.querySelector('.st-key-reader_workspace [data-testid="stForm"] textarea')
                        ?.setAttribute('writingsuggestions', 'false');
                    const panel = document.querySelector('.st-key-search_history_panel');
                    const sidebar = document.querySelector('[data-testid="stSidebarContent"]');
                    const controls = sidebar?.querySelector('[data-testid="stSidebarUserContent"]');
                    const taskHeading = controls?.querySelector('.ap-research-heading');
                    const topic = controls?.querySelector('.st-key-research_topic');
                    const submit = controls?.querySelector('.st-key-research_submit button');
                    const workspace = panel?.closest('.st-key-research_workspace');
                    const brand = workspace?.querySelector('.ap-workspace-brand');
                    const mainBlock = workspace?.closest('[data-testid="stMainBlockContainer"]');
                    const row = panel?.closest('[data-testid="stHorizontalBlock"]');
                    const main = panel?.closest('[data-testid="stMain"]');
                    const reader = main?.querySelector('.st-key-reader_chat_panel');
                    const elements = [sidebar, controls, taskHeading, topic, submit, brand, row, main, reader].filter(Boolean);
                    if (elements.length !== observed.length || elements.some((el, index) => el !== observed[index])) {
                        resize.disconnect();
                        elements.forEach(el => resize.observe(el));
                        observed = elements;
                    }
                    if (!panel || !mainBlock || !brand || !row || !main) return;

                    const desktop = window.innerWidth > 640;
                    const expand = document.querySelector('[data-testid="stExpandSidebarButton"]');
                    const wideLayout = desktop && sidebar?.clientWidth >= 160 && (!expand || expand.getAttribute('aria-expanded') === 'true');
                    const label = topic?.querySelector('[data-testid="stWidgetLabel"] p');
                    const field = topic?.querySelector('[data-testid="stTextAreaRootElement"], [data-baseweb="textarea"]');
                    const title = brand.querySelector('.ap-title');
                    let gap = -1;
                    if (wideLayout && taskHeading && label && field) {
                        const brandStart = textBounds(taskHeading).top;
                        const brandEnd = textBounds(label).bottom;
                        workspace.style.setProperty('--ap-brand-size', `${brandEnd - brandStart}px`);
                        const brandBox = brand.getBoundingClientRect();
                        gap = field.getBoundingClientRect().top - brandStart - brandBox.height;
                        if (gap >= 0) {
                            const padding = parseFloat(getComputedStyle(mainBlock).paddingTop);
                            const brandTop = brandBox.top + main.scrollTop;
                            const offset = padding + brandStart + sidebar.scrollTop - brandTop;
                            mainBlock.style.setProperty('--ap-workspace-top', `${Math.max(0, offset)}px`);
                            workspace.style.setProperty('--ap-workspace-gap', `${gap}px`);
                        }
                    }
                    // Keep the desktop header dimensions when the sidebar stops providing alignment measurements.
                    if (!desktop || wideLayout) workspace.toggleAttribute('data-brand-aligned', gap >= 0);
                    if (!workspace.hasAttribute('data-brand-aligned')) {
                        mainBlock.style.removeProperty('--ap-workspace-top');
                        workspace.style.removeProperty('--ap-workspace-gap');
                    }
                    workspace.style.setProperty('--ap-title-shift', `${title.getBoundingClientRect().top - textBounds(title).top}px`);

                    if (wideLayout && field && submit) {
                        const viewport = main.getBoundingClientRect();
                        const fieldTop = Math.max(field.getBoundingClientRect().top, viewport.top);
                        const bottom = Math.min(submit.getBoundingClientRect().bottom, viewport.bottom - 4);
                        const height = bottom - fieldTop;
                        panel.toggleAttribute('data-aligned', height >= 180);
                        workspace.style.setProperty('--ap-history-top', `${fieldTop - viewport.top}px`);
                        panel.style.setProperty('--ap-history-height', `${Math.max(0, height)}px`);
                    } else if (!desktop) {
                        panel.removeAttribute('data-aligned');
                        workspace.style.removeProperty('--ap-history-top');
                        panel.style.removeProperty('--ap-history-height');
                    }
                    updateToolbar();
                    updateResultTabs(main);
                    fitReaderViewport(main, reader);
                }

                const updates = new MutationObserver(schedule);
                updates.observe(document.body, {childList: true, subtree: true});
                window.addEventListener('resize', schedule);
                document.addEventListener('scroll', onScroll, {capture: true, passive: true});
                document.addEventListener('click', onWorkspaceClick);
                window.scholarTraceWorkspaceAlignment = () => {
                    cancelAnimationFrame(frame);
                    resize.disconnect();
                    tabSelection.disconnect();
                    updates.disconnect();
                    voiceInput?.abort();
                    window.removeEventListener('resize', schedule);
                    document.removeEventListener('scroll', onScroll, true);
                    document.removeEventListener('click', onWorkspaceClick);
                };
                schedule();
            })();
            </script>
            """,
            unsafe_allow_javascript=True,
        )
    else:
        st.markdown(styles, unsafe_allow_html=True)


def render_header() -> None:
    st.html(
        """
        <div class="ap-workspace-brand">
          <div class="ap-mark">S</div>
          <div class="ap-brand-copy">
            <div class="ap-title">ScholarTrace RAG</div>
            <div class="ap-subtitle">科研论文检索与证据问答工作台</div>
          </div>
        </div>
        """
    )


def _research_query_key() -> str:
    revision = st.session_state.get("research_query_revision", 0)
    return f"research_query_{revision}" if revision else "research_query"


def return_to_home() -> None:
    navigate("search")
    state = st.session_state
    if state.get("active_workflow_job_id"):
        state["research_in_background"] = True
    # Give the text area a fresh identity so the browser drops any unsubmitted draft.
    state["research_query_revision"] = state.get("research_query_revision", 0) + 1
    state.update(
        research_year_from=None, research_year=None, research_max_results=None,
        research_rounds=1, research_citations=True, research_model=None,
    )
    for key in (
        "pending_research_model", "research_model_notice", "research_workflow_citations",
        "opened_research_job", "last_workflow_job_id", "last_ingestion_job_id", "research_ingestions",
        "result", "logs", "output_path", "log_path", "workflow_notice", "partial_saved_options",
        "reader_thread_action", "active_pdf_preview", "library_ids", "library_page", "reader_scope",
        "library_query", "library_collection_filter", "library_source", "library_sort",
    ):
        state.pop(key, None)
    if "job" in st.query_params:
        del st.query_params["job"]


def render_controls() -> tuple[RunOptions, bool]:
    status = api_status()
    connected = bool(status["connected"])
    st.session_state["api_connected"] = connected
    if status.get("index_warning"):
        st.warning(status["index_warning"])
    workflow_active = bool(st.session_state.get("active_workflow_job_id"))
    cancelling = workflow_active and bool(st.session_state.get("research_cancelling"))
    with st.sidebar, st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.html('<h3 class="ap-research-heading">研究任务</h3>', width="content")
        st.button("返回主页", key="research_home", icon=":material/home:", type="tertiary",
                  help="返回主页", on_click=return_to_home)
    with st.sidebar.container(key="research_topic"):
        query = st.text_area(
            "研究主题",
            placeholder="例如：Swin UNETR medical image segmentation",
            height=198,
            key=_research_query_key(),
            disabled=workflow_active,
        )
    current_year = datetime.now().year
    with st.sidebar.container(key="research_filters"):
        st.markdown("起止年份")
        start_column, end_column = st.columns(2)
        start_year = start_column.number_input(
            "起始年份", min_value=1900, max_value=current_year, value=None, step=1,
            placeholder="起始年份", label_visibility="collapsed", key="research_year_from", disabled=workflow_active,
        )
        end_year = end_column.number_input(
            "截止年份", min_value=1900, max_value=current_year, value=None, step=1,
            placeholder="截止年份", label_visibility="collapsed", key="research_year", disabled=workflow_active,
        )
        invalid_range = start_year is not None and end_year is not None and start_year > end_year
        if invalid_range:
            st.error("起始年份不能晚于截止年份。")
    max_search_results = st.sidebar.number_input(
        "最大检索数量", min_value=1, value=None, step=1, placeholder="不限", key="research_max_results",
        help="留空时返回全部候选。填写后按最终排序保留前 N 篇。",
        disabled=workflow_active,
    )
    max_search_rounds = st.sidebar.number_input(
        "检索轮次", min_value=1, max_value=5, value=1, key="research_rounds",
        help="搜索最多执行几轮。轮次越多，系统有更多机会调整检索式，也可能花更长时间。",
        disabled=workflow_active,
    )
    enable_citation_tracking = st.sidebar.toggle(
        "引文追踪",
        value=True,
        key="research_citations",
        help="从搜索到的种子论文沿引用关系补充候选。",
        disabled=workflow_active,
    )
    research_selection = render_research_models(status, disabled=workflow_active)
    research_model_id, research_model_name = research_selection or (None, None)

    if cancelling:
        action = "取消中，等待当前步骤结束"
    elif workflow_active:
        action = "取消检索"
    else:
        action = "开始检索"
    run_clicked = st.sidebar.button(
        action,
        key="research_submit",
        type="primary",
        disabled=not connected or cancelling or (not workflow_active and (invalid_range or research_selection is None)),
        use_container_width=True,
        help="当前步骤结束后停止任务。" if workflow_active else "输入研究主题后开始检索。",
    )
    if not connected:
        st.sidebar.warning("研究服务未连接。")

    options = RunOptions(
        query=query,
        max_search_rounds=int(max_search_rounds),
        use_query_llm=True,
        research_model_id=research_model_id,
        research_model_name=research_model_name,
        enable_citation_tracking=enable_citation_tracking,
        publication_date_from=f"{start_year}-01-01" if start_year is not None else None,
        publication_date_to=f"{end_year}-12-31" if end_year is not None else None,
        max_search_results=max_search_results,
    )
    return options, run_clicked


def _research_model_choice(provider: str | None, model: str | None = None) -> str:
    return f"{provider}:{model}" if provider and model else provider or ""


def _research_model_selection(choice: str) -> tuple[str | None, str | None]:
    provider, _, model = choice.partition(":")
    return provider or None, model or None


def render_research_models(status: dict[str, Any], *, disabled: bool) -> tuple[str | None, str | None] | None:
    profiles = {}
    selected = None
    if status["connected"]:
        current = st.session_state.get("research_model")
        try:
            catalog = research_models()
        except WorkflowRunError:
            st.sidebar.caption("暂时无法读取检索模型列表，已保留原来的选择。")
            selected = current
        else:
            profiles = {item["id"]: item for item in catalog["models"]}
            selected = render_research_model_selector(profiles, catalog.get("default_label"), current, disabled=disabled)

    settings, sources = st.sidebar.columns(2)
    with settings.popover("配置检索模型", disabled=disabled or not profiles, use_container_width=True):
        if profiles:
            render_research_model_config(profiles, disabled=disabled)
    with sources.popover("检索来源", use_container_width=True):
        if status["connected"]:
            scholar = "Google Scholar" if status.get("serpapi") else "Google Scholar（待配置）"
            openalex = "OpenAlex" if status.get("openalex") else "OpenAlex（无密钥）"
            pubmed = "医学" if status.get("pubmed") else "待配置"
            acl = "会刊" if status.get("acl_anthology") else "待建索引"
            st.write(f"通用检索：{scholar}、{openalex}、arXiv")
            st.write(f"定向检索：PubMed（{pubmed}）、ACL Anthology（{acl}）")
            st.caption("Semantic Scholar 待启用")
        else:
            st.caption("连接研究服务后可查看检索来源。")
    return _research_model_selection(selected) if selected is not None else None


def render_research_model_selector(
    profiles: dict[str, Any], default_label: str | None, current: str | None, *, disabled: bool,
) -> str | None:
    choices = {}
    for item in profiles.values():
        if not item["configured"]:
            continue
        if item["kind"] == "local":
            choices[item["id"]] = item["label"]
        else:
            models = item["enabled_models"]
            for model in dict.fromkeys([item["model"], *models]):
                if model in models:
                    choices[_research_model_choice(item["id"], model)] = f"{model}（API 调用）"
    if default_label and default_label not in choices.values():
        choices = {"": default_label, **choices}
    pending = st.session_state.pop("pending_research_model", None)
    if pending:
        pending_provider, _ = _research_model_selection(pending)
        st.session_state.pop(f"research_api_key_{pending_provider}", None)
        st.session_state.pop(f"research_model_draft_{pending_provider}", None)
    preferred = pending or current
    if preferred in profiles and profiles[preferred]["kind"] == "api":
        preferred = _research_model_choice(preferred, profiles[preferred]["model"])
    if preferred not in choices:
        preferred = next(iter(choices), None)
    if preferred != current:
        st.session_state["research_model"] = preferred
    return st.sidebar.selectbox(
        "检索模型", options=list(choices), format_func=choices.get, key="research_model", disabled=disabled or not choices,
        placeholder="请先在下方添加检索模型",
        help="用于理解查询、生成检索式、评估结果和精排。论文问答的模型在问答区域选择。",
    )


def render_research_model_config(profiles: dict[str, Any], *, disabled: bool) -> None:
    profile_id = st.selectbox(
        "服务商或本地部署", list(profiles),
        format_func=lambda value: profiles[value]["provider"], key="manage_research_model",
    )
    profile = profiles[profile_id]
    local = profile["kind"] == "local"
    if notice := st.session_state.pop("research_model_notice", None):
        (st.success if notice["ok"] else st.info)(notice["message"])
    if profile["configured"]:
        if profile["enabled_models"]:
            st.caption("已添加：" + "、".join(profile["enabled_models"]))
        else:
            st.caption("已配置，可检查连接。")
    else:
        st.caption("配置完成后可在检索模型列表中选择。")
    if profile["configured"] and st.button("检查连接", key="check_research_model"):
        try:
            result = check_research_model(profile_id)
        except WorkflowRunError as exc:
            st.warning(str(exc))
        else:
            (st.success if result["ok"] else st.warning)(result["message"])
    with st.expander("填写或修改配置", expanded=not profile["configured"]):
        if local:
            with st.form(f"research_model_form_{profile_id}", clear_on_submit=True):
                st.caption("本地部署通过项目的千问启动脚本运行。换模型文件后，请在 Windows 上重启本地模型服务。")
                path = st.text_input("本机 GGUF 路径", type="password", max_chars=1024,
                                     placeholder="已配置时留空可保留原路径" if profile["configured"] else "输入文件路径或文件名")
                if st.form_submit_button("校验并保存", type="primary", disabled=disabled):
                    _save_research_model(profile_id, {"model_path": path} if path else {})
        else:
            render_cloud_model_config(profile, disabled=disabled)


def render_cloud_model_config(profile: dict[str, Any], *, disabled: bool) -> None:
    if disabled:
        return
    profile_id = profile["id"]
    draft_key = f"research_model_draft_{profile_id}"
    model_key = f"research_cloud_model_{profile_id}"
    secret = st.text_input(
        "API Key", type="password", max_chars=4096, key=f"research_api_key_{profile_id}",
        placeholder="留空可沿用现有密钥" if profile["configured"] else "填写该厂商的 API Key",
        on_change=lambda: st.session_state.pop(draft_key, None),
    ).strip()
    listing = st.session_state.get(draft_key) if secret else None
    refresh = st.button("刷新模型列表" if profile["configured"] or listing else "读取可用模型",
                        key=f"refresh_research_models_{profile_id}", disabled=not secret and not profile["configured"])
    if refresh or (profile["configured"] and not secret):
        try:
            listing = available_research_models(profile_id, api_key=secret, refresh=refresh)
        except WorkflowRunError as exc:
            st.warning(str(exc))
            return
        if secret:
            st.session_state[draft_key] = listing
    if not listing or not listing["models"]:
        st.caption("填写 API Key 后，点「读取可用模型」。")
        return
    if listing.get("stale"):
        st.warning(f"刷新失败，正在显示上次读取的列表。{listing['message']}")
    updated = datetime.fromisoformat(listing["updated_at"].replace("Z", "+00:00")).astimezone().strftime("%m-%d %H:%M %Z")
    st.caption(f"{len(listing['models'])} 个文本对话模型 · 更新于 {updated}")
    models = listing["models"]
    if st.session_state.get(model_key) not in models:
        st.session_state.pop(model_key, None)
    configured_model = profile["model"]
    initial_index = models.index(configured_model) if configured_model in models else None
    model = st.selectbox("模型", models, index=initial_index, placeholder="搜索或选择模型", key=model_key)
    if st.button("校验并添加", key=f"save_research_model_{profile_id}", type="primary", disabled=model is None):
        fields = {"model": model}
        if secret:
            fields["api_key"] = secret
        _save_research_model(profile_id, fields)


def _save_research_model(profile_id: str, fields: dict[str, str]) -> None:
    try:
        result = save_research_model(profile_id, fields)
    except WorkflowRunError as exc:
        st.warning(str(exc))
    else:
        st.session_state["research_model_notice"] = result
        if result.get("saved"):
            st.session_state["pending_research_model"] = _research_model_choice(profile_id, fields.get("model"))
        st.rerun()


def execute(options: RunOptions) -> None:
    if not options.query.strip():
        st.sidebar.error("请先输入研究主题。")
        return

    try:
        job_id = start_workflow(options)
    except WorkflowRunError as exc:
        st.session_state["workflow_notice"] = {
            "level": "error",
            "message": str(exc),
            "log_path": str(exc.log_path) if exc.log_path else None,
        }
        st.rerun()
        return

    navigate("search")
    st.session_state["active_workflow_job_id"] = job_id
    st.session_state["research_workflow_citations"] = options.enable_citation_tracking
    st.session_state["last_workflow_job_id"] = job_id
    st.session_state.pop("last_ingestion_job_id", None)
    st.session_state.pop("research_ingestions", None)
    st.session_state.pop("research_cancelling", None)
    st.session_state.pop("partial_saved_options", None)
    st.session_state["search_history_page"] = 0
    st.session_state["opened_research_job"] = job_id
    st.query_params["job"] = job_id
    st.session_state.pop("result", None)
    st.session_state.pop("output_path", None)
    st.session_state.pop("log_path", None)
    st.session_state.pop("workflow_notice", None)
    st.rerun()


def cancel_active_workflow() -> None:
    job_id = st.session_state.get("active_workflow_job_id")
    if not job_id:
        return
    try:
        snapshot = cancel_workflow(str(job_id))
    except WorkflowRunError as exc:
        st.session_state["workflow_notice"] = {"level": "error", "message": f"取消检索失败：{exc}"}
    else:
        if snapshot.get("status") in {"completed", "partial_success", "cancelled", "failed", "interrupted"}:
            _finish_active_workflow(snapshot)
        else:
            st.session_state["research_cancelling"] = True
            st.session_state["workflow_notice"] = {
                "level": "info",
                "message": "已请求取消。当前步骤结束后将停止，请等待任务状态更新。",
            }
    st.rerun()


def _store_workflow_result(snapshot: dict[str, Any]) -> None:
    st.session_state["result"] = snapshot.get("result")
    st.session_state["logs"] = list(snapshot.get("logs") or [])


def _record_finished_workflow(snapshot: dict[str, Any]) -> None:
    if snapshot.get("job_id") and snapshot.get("job_type", "research") == "research":
        st.session_state["last_workflow_job_id"] = snapshot["job_id"]
    status = snapshot.get("status")
    if isinstance(snapshot.get("result"), dict):
        _store_workflow_result(snapshot)
    else:
        st.session_state.pop("result", None)
        st.session_state["logs"] = list(snapshot.get("logs") or [])
    if status == "completed":
        st.session_state["workflow_notice"] = {"level": "success", "message": "检索完成，可以选择论文入库。"}
    elif status == "partial_success":
        st.session_state["workflow_notice"] = {
            "level": "warning", "message": str(snapshot.get("error") or "部分论文处理失败，请查看处理明细。"),
            "logs": snapshot.get("logs"),
        }
    elif status == "cancelled":
        st.session_state["workflow_notice"] = {
            "level": "warning", "message": "本次检索已取消，已完成的论文资源保留。", "logs": snapshot.get("logs"),
        }
    else:
        st.session_state["workflow_notice"] = {
            "level": "error" if status == "failed" else "warning",
            "message": str(snapshot.get("error") or "检索运行失败。"), "logs": snapshot.get("logs"),
        }


def _finish_active_workflow(snapshot: dict[str, Any]) -> None:
    st.session_state.pop("active_workflow_job_id", None)
    st.session_state.pop("research_cancelling", None)
    if st.session_state.pop("research_in_background", False):
        st.session_state.pop("workflow_notice", None)
    else:
        _record_finished_workflow(snapshot)


@st.fragment(run_every=1.0)
def render_active_workflow() -> None:
    job_id = st.session_state.get("active_workflow_job_id")
    if not job_id:
        return
    background = st.session_state.get("research_in_background", False) or st.session_state.get("workspace_page") in {"reader", "library"}
    try:
        snapshot = poll_workflow(str(job_id))
    except WorkflowRunError as exc:
        if not background:
            st.error(f"暂时无法查询任务：{exc}")
        return

    status = snapshot.get("status")
    if status in {"queued", "running", "cancelling"}:
        if background:
            return
        stage = str(snapshot.get("stage") or "")
        label = STAGE_LABELS.get(stage, "准备运行环境")
        if status == "cancelling":
            label = "等待当前步骤结束后取消"
        panel = st.status("正在运行研究工作流", state="running", expanded=True)
        panel.html(research_checklist(snapshot))
        st.progress(int(snapshot.get("progress") or 0), text=label)
        return

    _finish_active_workflow(snapshot)
    st.rerun()


def research_checklist(snapshot: dict[str, Any]) -> str:
    stages = [
        stage for stage in RESEARCH_STAGES
        if stage != "citation_tracking" or st.session_state.get("research_workflow_citations", True)
    ] + ["completed"]
    stage = snapshot.get("stage")
    logs = snapshot.get("logs") or []
    position = stages.index(stage) if stage in stages else -1
    rows = []
    for index, step in enumerate(stages):
        label = STAGE_LABELS.get(step, "检索完成")
        if index < position or any(f"完成阶段：{step}" in line for line in logs):
            state = "done"
        elif index == position:
            state = "running"
        else:
            state = "pending"
        rows.append((label, state))
    return workflow_steps(rows)


def workflow_steps(steps: list[tuple[str, str]]) -> str:
    symbols = {
        "done": ("✓", "已完成"), "running": ("", "运行中"), "pending": ("○", "待执行"),
        "skipped": ("–", "复用已有索引，本步跳过"), "stopped": ("–", "未确认完成"),
        "failed": ("×", "失败"), "partial": ("!", "部分完成"),
    }
    rows = []
    for label, state in steps:
        icon, description = symbols[state]
        rows.append(f'<li data-state="{state}" aria-label="{label}，{description}">'
                    f'<span class="ap-workflow-step-icon" aria-hidden="true">{icon}</span>{label}</li>')
    return '<ol class="ap-workflow-steps">' + "".join(rows) + "</ol>"


def render_workflow_notice() -> None:
    notice = st.session_state.get("workflow_notice")
    if not isinstance(notice, dict):
        return
    level = str(notice.get("level") or "info")
    message = str(notice.get("message") or "")
    getattr(st, level if level in {"success", "warning", "error", "info"} else "info")(message)
    logs = list(notice.get("logs") or [])
    if logs and level in {"warning", "error"}:
        st.download_button(
            "下载本次运行日志",
            data=("\n".join(logs) + "\n").encode("utf-8"),
            file_name="scholartrace_job.log",
            mime="text/plain",
            key="workflow_notice_log_download",
        )


def completed_manual_papers(ingestions: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        item["paper_id"]: {**item, "ingested_at": item.get("ingestion_finished_at") or snapshot.get("finished_at")}
        for snapshot in ingestions
        for item in (snapshot.get("result") or {}).get("papers", []) or []
        if isinstance(item, dict) and item.get("status") == "completed" and item.get("paper_id")
    }


def ingested_papers(
    result: dict[str, Any], candidates: list[dict[str, Any]], outputs: dict[str, dict[str, Any]],
    ingestions: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    literature = result.get("stages", {}).get("literature_database", {})
    ready = {}
    if literature.get("download_enabled") is not False and literature.get("rag_ingest_enabled") is not False:
        indexed = literature.get("ingestion_results") or []
        ready = {
            item["paper_id"]: item for item in indexed
            if isinstance(item, dict) and item.get("success") and item.get("paper_id")
        }
        if not indexed:
            ready = {paper_id: {"paper_id": paper_id} for paper_id in outputs}
    ready.update(completed_manual_papers(ingestions))
    if not ready:
        return []

    by_id = {
        paper["paper_id"]: {**paper, "original_rank": rank}
        for rank, paper in enumerate(candidates, start=1) if paper.get("paper_id") in ready
    }
    for paper in selected_papers(result):
        paper_id = paper.get("paper_id")
        if paper_id in ready:
            by_id[paper_id] = {**by_id.get(paper_id, {}), **paper}
    records = [{**entry, **by_id.get(paper_id, {})} for paper_id, entry in ready.items()]
    return sorted(records, key=lambda paper: paper.get("original_rank") or float("inf"))


def render_result(result: dict[str, Any]) -> None:
    outputs = rag_outputs(result)
    candidates = ranked_papers(result)
    ingestions = st.session_state.get("research_ingestions", {})
    ready = ingested_papers(result, candidates, outputs, ingestions.values())
    search_result = result.get("stages", {}).get("search_agent", {}).get("result", {})
    searched_count = search_result.get("total") or len(search_result.get("papers", []) or [])
    metrics = [
        ("检索结果数", f"{searched_count} 篇"),
        ("候选论文数", f"{len(candidates)} 篇"),
        ("入库论文数", f"{len(ready)} 篇"),
    ]
    columns = st.columns(len(metrics) + 1)
    for column, (label, value) in zip(columns, metrics):
        column.metric(label, value)
    with columns[-1], st.container(key="result_elapsed"):
        st.metric("总耗时", format_duration(result.get("elapsed_seconds", 0)))
        render_elapsed_details(result)
    render_candidate_selection(candidates, {paper["paper_id"] for paper in ready})

    job_id = st.session_state.get("last_workflow_job_id")
    candidate_tab, ingested_tab, export_tab = st.tabs(
        ["候选论文", "入库论文", "导出报告"], key="research_result_tabs",
    )
    with candidate_tab:
        render_papers(candidates, page_key=f"candidate_page_{job_id}")
    with ingested_tab:
        render_papers(
            ready, page_key=f"ingested_page_{job_id}", show_single_page_number=True, empty_message="本次暂无已入库论文。",
        )
    with export_tab:
        render_exports(result)
        render_report_details(result)


def render_papers(
    papers: list[dict[str, Any]], *, page_key: str,
    show_single_page_number: bool = False, empty_message: str = "没有获得可展示的论文。",
) -> None:
    page_size = 10
    page_count = max(1, (len(papers) + page_size - 1) // page_size)
    page = 1
    if show_single_page_number or page_count > 1:
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
            page = st.number_input("页码", min_value=1, max_value=page_count, key=page_key, disabled=page_count == 1,
                                   width=120, label_visibility="collapsed")
            st.caption(f"/ {page_count} 页")
    if not papers:
        st.info(empty_message)
        return
    start = (int(page) - 1) * page_size
    for index, paper in enumerate(papers[start:start + page_size], start=start + 1):
        with st.container(border=True):
            render_paper_card(paper, index)


def render_paper_card(paper: dict[str, Any], rank: int) -> None:
    title = escape(str(paper.get("title") or "未命名论文"))
    doi = str(paper.get("doi") or "").strip().removeprefix("https://doi.org/")
    doi_url = f"https://doi.org/{quote(doi, safe='/')}" if doi.startswith("10.") else ""
    for link in (paper.get("url"), doi_url, paper.get("pdf_url")):
        if not isinstance(link, str):
            continue
        try:
            destination = urlsplit(link)
        except ValueError:
            continue
        if destination.scheme in {"http", "https"} and destination.hostname:
            title = f'<a href="{escape(link, quote=True)}" target="_blank" rel="noopener noreferrer">{title}</a>'
            break

    score_text, relevance = paper_score_display(paper)
    source = paper.get("source")
    source_name = paper.get("venue") or {
        "arxiv": "arXiv", "google_scholar": "Google Scholar", "openalex": "OpenAlex",
        "acl_anthology": "ACL Anthology", "pubmed": "PubMed", "semantic_scholar": "Semantic Scholar",
    }.get(source, source or "来源未知")
    authors = [str(item) for item in paper.get("authors", []) or []]
    byline = ", ".join(authors[:3]) + (" 等" if len(authors) > 3 else "") if authors else "作者未知"
    citation_count = paper.get("citation_count")
    citations = "未知" if citation_count is None else str(citation_count)
    summary = escape(f"综合得分 {score_text or '未评分'} · {relevance} · 引用数 {citations}")
    publication = escape(f"{byline} · {source_name} · {paper.get('year') or '年份未知'}")
    full = escape(f"{', '.join(authors)} · {source_name}")
    abstract = " ".join(str(paper.get("abstract") or "暂无摘要。").split())
    body = escape(abstract)
    if len(abstract) > 220:
        snippet = escape(abstract[:220].rsplit(" ", 1)[0] or abstract[:220])
        body = (f'<div class="ap-summary-short">{snippet}…</div><details>'
                '<summary><span class="ap-open">展开摘要</span><span class="ap-close">收起摘要</span></summary>'
                f'{body}</details>')
    st.html(
        f'<div class="ap-paper-card"><h4>{rank}. {title}</h4>'
        f'<div class="ap-paper-meta ap-paper-score">{summary}</div>'
        f'<div class="ap-paper-meta ap-paper-source" title="{full}">{publication}</div>'
        f'<div class="ap-abstract">{body}</div></div>'
    )


def _open_reader_scope(ids: list[str], *, new_thread: bool = False) -> None:
    if set(st.session_state.get("reader_scope", [])) == set(ids) and not new_thread:
        st.session_state.reader_expanded = not st.session_state.get("reader_expanded", True)
        return
    start_reading(ids)
    if not new_thread:
        st.session_state[conversation_prefix(ids, "paper") + "_draft"] = False


def _short_paper_title(title):
    short, separator, _ = title.partition(":")
    return short if separator and len(short) <= 30 and short.strip() else title


def _reader_project(ids, labels, *, active, connected):
    suffix = conversation_prefix(ids, "paper")
    names = [_short_paper_title(labels[pid]) for pid in ids]
    display = names[0] if len(ids) == 1 else f"{len(ids)} 篇 · " + " / ".join(n[:24] for n in names)
    icon = ":material/description:" if len(ids) == 1 else ":material/forum:"
    with st.container(key=f"reader_project_row_{suffix}"):
        name, add = st.columns([1, .24], gap=None, vertical_alignment="center")
        name.button(display, key=f"reader_project_name_{suffix}", help=" · ".join(labels[pid] for pid in ids),
                    width="stretch", icon=icon, type="primary" if active else "tertiary",
                    on_click=_open_reader_scope, args=(ids,))
        add.button("新建对话", key=f"reader_project_add_{suffix}", help="新建对话",
                   icon=":material/add:", type="tertiary", disabled=not connected,
                   on_click=_open_reader_scope, args=(ids,), kwargs={"new_thread": True})
    if active and st.session_state.get("reader_expanded", True):
        return st.container(key="reader_project_threads")
    return None


def _timestamp(value: str | None) -> float:
    if not value:
        return 0.0
    parsed = datetime.fromisoformat(value)
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).timestamp()


def render_reader(papers, outputs, recent):
    unavailable = {p["paper_id"] for p in papers if p.get("_history_only")}
    labels = {p["paper_id"]: str(p.get("title") or p["paper_id"]) for p in papers}
    if not labels:
        st.info("请先从检索结果入库论文，或在论文库上传 PDF。")
        st.button("浏览论文库", on_click=navigate, args=("library",))
        return
    scope = st.session_state.get("reader_scope", [])
    if not set(scope).issubset(labels):
        st.warning("原会话包含当前不可用的论文，请在论文库检查入库状态或重新选择论文。")
        st.button("浏览论文库", on_click=navigate, args=("library",))
        return
    if not scope:
        if recent:
            start_reading(recent[0]["paper_ids"], recent[0]["conversation_id"])
        else:
            _open_reader_scope([papers[0]["paper_id"]])
        scope = st.session_state.reader_scope
    single = len(scope) == 1
    paper_id = scope[0] if single else None
    connected = bool(st.session_state.get("api_connected"))
    threads = None
    with st.container(key="reader_workspace"):
        projects, chat = st.columns([1, 2.5], gap="small")
    with projects, st.container(key="reader_projects", border=True):
        st.markdown("#### 论文与对话")
        st.button("选择论文", icon=":material/add:", key="choose_reader_papers", width="stretch",
                  on_click=navigate, args=("library",))
        keyword = ""
        if len(papers) > 10:
            keyword = st.text_input("查找论文", placeholder="筛选论文", label_visibility="collapsed")
        # Threads with the same paper set share one expandable project, regardless of selection order.
        groups = {}
        for session in recent:
            ids = session["paper_ids"]
            if len(ids) > 1 and set(ids) != set(scope):
                groups.setdefault(frozenset(ids), ids)
        projects_to_show = ([] if single else [scope]) + [[p["paper_id"]] for p in papers] + list(groups.values())
        for ids in projects_to_show:
            active = set(ids) == set(scope)
            if not active and not any(keyword.casefold() in labels[pid].casefold() for pid in ids):
                continue
            container = _reader_project(ids, labels, active=active,
                                        connected=connected and unavailable.isdisjoint(ids))
            if active:
                threads = container

    output = outputs.get(paper_id, {})
    with chat, st.container(border=True, key="reader_chat_panel"):
        heading = labels[paper_id] if single else f"跨论文问答 · {len(scope)} 篇"
        st.html(f'<div class="ap-reader-title">{escape(heading)}</div>')
        models = []
        if connected:
            try:
                models = answer_models()
            except WorkflowRunError as exc:
                st.warning(str(exc))
        with st.expander("论文导读", icon=":material/menu_book:"), st.container(key="paper_guide_sections_reader"):
            guide_id = paper_id if single else st.selectbox(
                "查看导读", scope, format_func=labels.get, key=conversation_prefix(scope, "paper") + "_guide",
                help="仅切换导读内容，提问仍会使用全部所选论文。",
            )
            render_paper_guide(guide_id, output=outputs.get(guide_id), guide_error=next(
                (paper.get("guide_error") for paper in papers if paper["paper_id"] == guide_id), None,
            ))
        saved_answers = [answer for answer in [output.get("answer"), *(output.get("interactive_answers") or [])]
                         if isinstance(answer, dict)]
        if saved_answers:
            with st.expander("检索时保存的问答"):
                for index, answer in enumerate(saved_answers):
                    with st.chat_message("user"):
                        st.write(answer.get("question") or "")
                    with st.chat_message("assistant"):
                        render_answer(answer, key=f"saved_reader_{paper_id}_{index}", compact=True)
        render_conversation(scope, key="paper", question_label="论文问题", submit_label="发送问题",
                            navigation=threads, paper_title=heading, model_options=models, expanded_key="reader_expanded",
                            read_only=not unavailable.isdisjoint(scope))
        if output.get("answer_error"):
            st.error(str(output["answer_error"]))


def render_mapping(value: Any, labels: dict[str, str], empty_message: str) -> None:
    if not isinstance(value, dict) or not value:
        st.info(empty_message)
        return
    for key, content in value.items():
        if key == "title" or not content:
            continue
        st.html(f"<div class='ap-section-title'>{escape(labels.get(key, key))}</div>")
        st.write(content)


def render_paper_guide(paper_id: str, *, output: dict[str, Any] | None = None,
                       guide_error: str | None = None) -> None:
    output = output or {}
    guide = None
    if st.session_state.get("api_connected"):
        try:
            guide = stored_reading_guide(paper_id)
        except WorkflowRunError as exc:
            st.warning(str(exc))
    if guide:
        render_mapping(guide, KNOWLEDGE_LABELS, "导读没有可展示的内容。")
        return
    if output.get("summary"):
        render_mapping(output["summary"], SUMMARY_LABELS, "摘要没有可展示的内容。")
    if output.get("knowledge"):
        render_mapping(output["knowledge"], KNOWLEDGE_LABELS, "知识抽取没有可展示的内容。")
    if guide_error:
        st.warning(guide_error)
    elif not (output.get("summary") or output.get("knowledge")):
        st.caption("暂无已保存的论文导读。")


def render_elapsed_details(result: dict[str, Any]) -> None:
    times = stage_times(result)
    maximum = max((seconds for _, seconds in times), default=0) or 1
    rows = []
    for name, seconds in times:
        label = escape(STAGE_LABELS.get(name, name))
        duration = escape(format_duration(seconds))
        width = max(0.0, min(100.0, 100 * seconds / maximum))
        rows.append(
            f'<div class="ap-elapsed-stage"><div class="ap-elapsed-row"><span>{label}</span>'
            f'<span class="ap-elapsed-value">{duration}</span></div>'
            f'<div class="ap-elapsed-bar" aria-hidden="true"><span style="width:{width:.2f}%"></span></div></div>'
        )
    contents = "".join(rows) if rows else "这次任务没有记录各阶段耗时。"
    st.html(
        '<span class="ap-elapsed-focus" tabindex="0" aria-label="总耗时，查看各阶段耗时" '
        'aria-describedby="ap-elapsed-breakdown"></span>'
        '<div class="ap-elapsed-details" id="ap-elapsed-breakdown" role="tooltip">'
        f'<div class="ap-elapsed-title">各阶段耗时</div>{contents}</div>'
    )


def render_report_details(result: dict[str, Any]) -> None:
    citation_stage = result.get("stages", {}).get("citation_tracking", {})
    citation = citation_stage.get("result", {}) if isinstance(citation_stage, dict) else {}
    if isinstance(citation, dict) and citation:
        with st.expander("引文追踪明细"):
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("种子论文", citation.get("seed_count", 0))
            col2.metric("第一层保留", citation.get("first_layer_retained_count", 0))
            col3.metric("第二层保留", citation.get("second_layer_retained_count", 0))
            col4.metric("追踪新增", citation.get("retained_count", 0))
            col5.metric("合并候选池", citation.get("merged_paper_count", 0))
            cache_hits = int(citation.get("cache_hit_count") or 0)
            api_calls = int(citation.get("api_call_count") or 0)
            cutoff = citation.get("publication_date_to") or "未限制"
            st.caption(
                f"OpenAlex API 调用 {api_calls} 次，缓存命中 {cache_hits} 次，"
                f"论文日期截止：{cutoff}"
            )

    literature = result.get("stages", {}).get("literature_database", {})
    ingestion = literature.get("ingestion_results") or []
    downloads = literature.get("download_results") or []
    if downloads:
        with st.expander("查看 Top 论文下载明细"):
            render_download_details(downloads)
    if ingestion:
        with st.expander("查看论文处理明细"):
            render_ingestion_details(ingestion, result)


def render_download_details(downloads: list[dict[str, Any]]) -> None:
    rows = []
    for item in downloads:
        if not isinstance(item, dict):
            continue
        success = bool(item.get("success"))
        if success and item.get("skipped"):
            status = "已存在，直接复用"
        elif success:
            status = "下载成功"
        elif item.get("need_user_upload"):
            status = "需要手动上传"
        else:
            status = "下载失败"
        file_path = str(item.get("file_path") or "")
        rows.append({
            "原始排名": item.get("original_rank") or None,
            "论文": item.get("title") or item.get("paper_id") or "未命名论文",
            "状态": status,
            "下载来源": item.get("engine_used") or "-",
            "本地文件": Path(file_path).name if file_path else "-",
            "说明": item.get("error") or ("文件已准备完成" if success else "未获得可用 PDF"),
        })
    if rows:
        st.dataframe(
            rows,
            hide_index=True,
            use_container_width=True,
            column_config={
                "原始排名": st.column_config.NumberColumn(width="small"),
                "论文": st.column_config.TextColumn(width="large"),
                "状态": st.column_config.TextColumn(width="medium"),
                "下载来源": st.column_config.TextColumn(width="small"),
                "本地文件": st.column_config.TextColumn(width="large"),
                "说明": st.column_config.TextColumn(width="large"),
            },
        )
    else:
        st.info("没有可显示的下载记录。")


def render_ingestion_details(
    ingestion: list[dict[str, Any]],
    result: dict[str, Any],
) -> None:
    papers = selected_papers(result)
    titles = {
        str(paper.get("paper_id") or ""): paper.get("title") or "未命名论文"
        for paper in papers
    }
    rows = []
    for item in ingestion:
        if not isinstance(item, dict):
            continue
        success = bool(item.get("success"))
        text_path = str(item.get("text_path") or "")
        paper_id = str(item.get("paper_id") or "")
        rows.append({
            "论文": titles.get(paper_id, paper_id or "未命名论文"),
            "处理状态": "RAG 处理完成" if success else "RAG 处理失败",
            "可检索片段": int(item.get("chunk_count") or 0),
            "资源状态": _availability_label(item.get("status")),
            "文本文件": Path(text_path).name if text_path else "-",
            "说明": item.get("error") or ("已写入向量知识库" if success else "未完成向量化"),
        })
    if rows:
        st.dataframe(
            rows,
            hide_index=True,
            use_container_width=True,
            column_config={
                "论文": st.column_config.TextColumn(width="large"),
                "处理状态": st.column_config.TextColumn(width="medium"),
                "可检索片段": st.column_config.NumberColumn(width="small"),
                "资源状态": st.column_config.TextColumn(width="small"),
                "文本文件": st.column_config.TextColumn(width="medium"),
                "说明": st.column_config.TextColumn(width="large"),
            },
        )
    else:
        st.info("没有可显示的处理记录。")


def _availability_label(value: Any) -> str:
    labels = {
        "FULL_AVAILABLE": "全文可用",
        "ABSTRACT_AVAILABLE": "仅摘要可用",
        "MISSING": "全文缺失",
        "UNAVAILABLE": "不可用",
    }
    text = str(value or "")
    return labels.get(text, text or "-")


def render_exports(result: dict[str, Any]) -> None:
    st.markdown("#### 下载本次检索结果")
    markdown = markdown_report(result)
    csv_bytes = papers_csv_bytes(ranked_papers(result))
    with st.container(key="export_actions"):
        col1, col2 = st.columns(2)
        col1.download_button(
            "下载候选论文 Markdown 报告", data=markdown.encode("utf-8"),
            file_name="scholartrace_candidate_papers.md", mime="text/markdown",
            width="stretch", on_click="ignore",
        )
        col2.download_button(
            "下载候选论文 CSV 文件", data=csv_bytes,
            file_name="scholartrace_candidate_papers.csv", mime="text/csv",
            width="stretch", on_click="ignore",
        )
    with st.container(key="export_preview"):
        report_tab, csv_tab = st.tabs(["预览 Markdown", "预览 CSV"])
        with report_tab, st.container(height=520, border=True):
            st.markdown(markdown)
        with csv_tab:
            reader = DictReader(StringIO(csv_bytes.decode("utf-8-sig")))
            rows = [
                {
                    **row,
                    "排名": int(row["排名"]),
                    "综合得分": float(row["综合得分"]) if row["综合得分"] else None,
                }
                for row in reader
            ]
            if rows:
                widths = {
                    "排名": 62,
                    "标题": 300,
                    "年份": 64,
                    "综合得分": 88,
                    "相关等级": 101,
                    "作者": 210,
                    "期刊或会议": 150,
                    "引用数": 72,
                    "DOI": 145,
                    "arXiv ID": 120,
                    "论文链接": 180,
                    "PDF 链接": 180,
                }
                columns = {
                    field: st.column_config.Column(width=width, alignment="left")
                    for field, width in widths.items()
                }
                columns["综合得分"] = st.column_config.NumberColumn(
                    width=widths["综合得分"], alignment="left", format="%.1f",
                )
                with st.container(border=False, key="export_csv_preview"):
                    st.dataframe(
                        rows, hide_index=True, height=520, column_order=list(columns), column_config=columns,
                    )
            else:
                st.info("本次没有可预览的候选论文。")


def render_navigation(page):
    with st.container(key="workspace_nav"):
        for column, (target, label, icon) in zip(st.columns(3, gap=None), (
            ("search", "论文检索", "search"), ("library", "我的论文库", "folder_open"),
            ("reader", "智能阅读", "menu_book"),
        )):
            column.button(label, key=f"nav_{target}", icon=f":material/{icon}:", width="stretch",
                          type="primary" if page == target else "tertiary", on_click=navigate, args=(target,))


def render_empty_state(papers, recent):
    connected = st.session_state.get("api_connected", False)
    with st.container(key="workspace_welcome", horizontal_alignment="center", vertical_alignment="center"):
        st.html("""
            <div class="ap-welcome">
              <span class="ap-welcome-icon" aria-hidden="true">find_in_page</span>
              <strong>从一个研究问题开始</strong>
              在左侧输入研究主题，或直接上传已有论文。
            </div>""")
        with st.container(horizontal=True, horizontal_alignment="center"):
            if st.button("上传论文", icon=":material/upload:", type="primary", disabled=not connected, key="home_upload"):
                upload_dialog()
            st.button("浏览论文库", icon=":material/folder_open:", key="home_library",
                      on_click=navigate, args=("library",))
    names = {p["paper_id"]: p["title"] for p in papers}
    with st.container(key="recent_heading", horizontal=True, vertical_alignment="center"):
        st.markdown("### 最近阅读")
        st.button("查看全部", icon=":material/arrow_forward:", icon_position="right", type="tertiary",
                  key="home_reader", on_click=navigate, args=("reader",))
    if not recent:
        st.caption("开始问答后，可以在这里继续最近的对话。")
    latest = {}
    for item in recent:
        latest.setdefault(tuple(sorted(item["paper_ids"])), item)
        if len(latest) == 3:
            break
    for item in latest.values():
        ids = item["paper_ids"]
        title = names[ids[0]] if len(ids) == 1 else f"跨论文对话 · {len(ids)} 篇"
        date = datetime.fromisoformat(item["last_question_at"])
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        subtitle = f'上次对话：{item["title"]}'
        with st.container(key=f'recent_row_{item["conversation_id"]}'):
            text, time = st.columns([4, 1], vertical_alignment="center")
            text.button(title, icon=":material/description:" if len(ids) == 1 else ":material/forum:",
                        key=f'resume_{item["conversation_id"]}', type="tertiary", width="stretch",
                        on_click=start_reading, args=(ids, item["conversation_id"]))
            text.html(f'<div class="ap-recent-subtitle">{escape(subtitle)}</div>')
            time.button(f"{date.astimezone():%Y-%m-%d %H:%M}  →", type="tertiary", width="stretch",
                        key=f'continue_{item["conversation_id"]}', help="继续对话",
                        on_click=start_reading, args=(ids, item["conversation_id"]))


def render_workspace(page, result):
    # Streamlit drops unmounted widgets. Keep view filters and pending selections across page changes.
    for key in list(st.session_state):
        if ((page != "library" and key in {"library_query", "library_source", "library_sort", "library_collection_filter"})
            or (page != "search" and key.startswith(("select_papers_", "candidate_page_", "ingested_page_")))
            or (key.startswith("conversation_paper_") and key.endswith(("_answer_mode", "_answer_model")))):
            st.session_state[key] = st.session_state[key]
    render_navigation(page)
    if page == "search":
        render_active_workflow()
        notice = st.session_state.get("workflow_notice") or {}
        if notice.get("level") != "success" or not st.session_state.get("research_ingestions"):
            render_workflow_notice()
        if isinstance(result, dict):
            if result.get("query"):
                st.subheader(str(result["query"]))
            if st.session_state.get("partial_saved_options"):
                st.caption("旧版只保存了结果和部分设置。缺失的设置在左侧显示为当前默认值。")
            render_result(result)
            return
        if st.session_state.get("active_workflow_job_id") and not st.session_state.get("research_in_background"):
            return
    elif st.session_state.get("active_workflow_job_id"):
        render_active_workflow()

    connected = st.session_state.get("api_connected")
    papers, recent = [], []
    if connected:
        try:
            papers = paper_library()
        except WorkflowRunError as exc:
            st.warning(str(exc))
        try:
            offset = 0
            while True:
                batch = recent_conversations([], limit=100, offset=offset)
                recent.extend(s for s in batch if s.get("last_question_at"))
                if len(batch) < 100 or (page == "search" and len({tuple(sorted(s["paper_ids"])) for s in recent}) >= 3):
                    break
                offset += len(batch)
        except WorkflowRunError as exc:
            st.warning(f"无法读取最近对话：{exc}")
    activity = {}
    for session in recent:
        for pid in session["paper_ids"]:
            activity.setdefault(pid, session["last_question_at"])
    if page == "library":
        if not connected:
            st.warning("论文库暂时无法连接，请检查研究服务。")
            return
        try:
            render_library(papers, activity)
        except WorkflowRunError as exc:
            st.warning(str(exc))
        return

    outputs = rag_outputs(result) if result else {}
    ready = {p["paper_id"]: p for p in papers if p.get("embedding_status") == "COMPLETED"}
    if result and page == "reader":
        # Archived jobs can predate the library endpoint. Explicit current index status takes priority.
        known = {p["paper_id"] for p in papers}
        batches = st.session_state.get("research_ingestions", {})
        for paper in ingested_papers(result, ranked_papers(result), outputs, batches.values()):
            pid = paper["paper_id"]
            if pid not in known or pid in ready:
                ready[pid] = {**paper, **ready.get(pid, {})}
    # Keep history visible when a restored database points to an older index.
    # Never treat a deleted paper or an orphaned session as available.
    for paper in papers:
        pid = paper["paper_id"]
        if pid in activity and pid not in ready:
            ready[pid] = {**paper, "_history_only": True}
    recent = [s for s in recent if s["paper_ids"] and set(s["paper_ids"]).issubset(ready)]
    if page == "reader":
        if connected:
            try:
                ids = list(ready)
                for i in range(0, len(ids), 500):
                    for pid, value in conversation_paper_activity(ids[i:i+500]).items():
                        activity.setdefault(pid, value)
            except WorkflowRunError as exc:
                st.warning(f"无法读取对话排序：{exc}")
        active = set(st.session_state.get("reader_scope", []))
        ordered = sorted(ready.values(), key=lambda p: (activity.get(p["paper_id"], ""),
                         p["paper_id"] in active, p.get("ingested_at") or ""), reverse=True)
        render_reader(ordered, outputs, recent)
    else:
        render_empty_state(papers, recent)


def restore_research_view() -> None:
    job_id = st.query_params.get("job", "")
    if not re.fullmatch(r"[0-9a-f]{32}", job_id) or job_id == st.session_state.get("opened_research_job"):
        return
    try:
        view = research_view(job_id)
    except WorkflowRunError as exc:
        st.warning(f"无法打开搜索记录：{exc}")
        return
    navigate("search")
    job = view["job"]
    st.session_state.pop("research_in_background", None)
    st.session_state["opened_research_job"] = job_id
    st.session_state["last_workflow_job_id"] = job_id
    st.session_state[_research_query_key()] = job["query"]
    st.session_state.pop("last_ingestion_job_id", None)
    st.session_state.pop("research_ingestions", None)
    st.session_state.pop("workflow_notice", None)
    st.session_state.pop("logs", None)
    options = view.get("options")
    st.session_state["partial_saved_options"] = not options
    st.session_state["research_max_results"] = (options or {}).get("max_search_results")
    if options:
        start = options.get("publication_date_from")
        cutoff = options.get("publication_date_to")
        st.session_state["research_year_from"] = int(start[:4]) if start else None
        st.session_state["research_year"] = min(int(cutoff[:4]), datetime.now().year) if cutoff else None
        st.session_state["research_rounds"] = min(options["max_search_rounds"], 5)
        st.session_state["research_citations"] = options["enable_citation_tracking"]
        st.session_state["research_workflow_citations"] = options["enable_citation_tracking"]
        provider = options.get("research_model_id")
        model = options.get("research_model_name")
        if provider and provider != "local-qwen" and not model:
            previous_model = (job.get("result") or {}).get("research_model") or {}
            model = previous_model.get("model") or str(previous_model.get("label") or "").partition(" · ")[2]
        st.session_state["research_model"] = _research_model_choice(provider, model)
    else:
        # Older export files contain results but do not store the full form.
        st.session_state.pop("research_workflow_citations", None)
        for key in ("research_year_from", "research_year", "research_rounds", "research_citations"):
            st.session_state.pop(key, None)
        st.session_state["research_model"] = ""
    ingestion = view.get("ingestion")
    batches = view.get("ingestions") or ([ingestion] if ingestion else [])
    if batches:
        st.session_state["research_ingestions"] = {batch["job_id"]: batch for batch in batches}
    if ingestion:
        st.session_state["last_ingestion_job_id"] = ingestion["job_id"]
        st.session_state[f"select_papers_{job_id}"] = [
            item["paper_id"] for item in (ingestion.get("result") or {}).get("papers", []) if item.get("paper_id")
        ]
    if job["status"] in ACTIVE_JOB_STATUSES:
        st.session_state["active_workflow_job_id"] = job_id
        st.session_state["research_cancelling"] = job["status"] == "cancelling"
        st.session_state.pop("result", None)
    else:
        st.session_state.pop("active_workflow_job_id", None)
        st.session_state.pop("research_cancelling", None)
        _record_finished_workflow(job)


@st.dialog("删除历史任务", dismissible=False)
def confirm_history_delete(job_id: str, title: str) -> None:
    with st.container(key="history_delete_dialog"):
        st.markdown(title)
        st.warning("此次检索的结果、日志和关联入库记录将永久删除。")
        cancel, confirm = st.columns(2)
    if cancel.button("取消", key="history_delete_cancel", width="stretch"):
        st.session_state.pop("pending_history_delete", None)
        st.rerun()
    if confirm.button("确认删除", key="history_delete_confirm", type="primary", width="stretch"):
        try:
            delete_search_history(job_id)
        except WorkflowRunError as exc:
            st.error(f"无法删除历史任务：{exc}")
            return
        if st.session_state.get("opened_research_job") == job_id:
            for key in (
                "opened_research_job", "last_workflow_job_id", "last_ingestion_job_id",
                "research_ingestions", "result", "logs", "workflow_notice", "partial_saved_options",
            ):
                st.session_state.pop(key, None)
        if st.query_params.get("job") == job_id:
            del st.query_params["job"]
        st.session_state.pop("pending_history_delete", None)
        st.session_state["search_history_deleted"] = True
        st.rerun()


def render_history() -> None:
    with st.container(border=True, key="search_history_panel"):
        st.markdown("### 历史任务")
        if st.session_state.pop("search_history_deleted", False):
            st.toast("历史任务已删除。")
        if not st.session_state.get("api_connected"):
            st.caption("服务连接后可查看搜索历史。")
            return
        page = st.session_state.get("search_history_page", 0)
        try:
            data = search_history(limit=HISTORY_PAGE_SIZE, offset=page * HISTORY_PAGE_SIZE)
        except WorkflowRunError as exc:
            st.warning(f"暂时无法读取历史任务：{exc}")
            return
        total = data.get("total")
        if total == 0 or (not data["items"] and page == 0):
            st.caption("还没有已保存的搜索结果。")
            return
        if total is not None:
            page_count = (total + HISTORY_PAGE_SIZE - 1) // HISTORY_PAGE_SIZE
            if page >= page_count:
                st.session_state["search_history_page"] = page_count - 1
                st.rerun()
            st.caption(f"共 {total} 条 · 第 {page + 1}/{page_count} 页")
        else:
            st.caption(f"第 {page + 1} 页")
        previous, next_page = st.columns(2)
        if previous.button("上一页", disabled=page == 0, key="history_previous", use_container_width=True):
            st.session_state["search_history_page"] = page - 1
            st.rerun()
        if next_page.button("下一页", disabled=not data["has_more"], key="history_next", use_container_width=True):
            st.session_state["search_history_page"] = page + 1
            st.rerun()
        active = bool(st.session_state.get("active_workflow_job_id"))
        with st.container(key="search_history_list"):
            for item in data["items"]:
                job_id = item["job_id"]
                date = datetime.fromisoformat(item["created_at"].replace("Z", "+00:00"))
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                title = re.sub(r"([\\`*_~\[\]<>#!])", r"\\\1", " ".join(item["query"].split()))
                selected = job_id == st.session_state.get("opened_research_job")
                detail = " · 正在查看" if selected else ""
                if item["status"] in {"partial_success", "failed"}:
                    detail += " · 原入库有失败"
                with st.container(key=f"history_record_{job_id}"):
                    if st.button(
                        title, key=f"history_{job_id}", type="primary" if selected else "secondary",
                        disabled=active, use_container_width=True,
                    ):
                        navigate("search")
                        st.query_params["job"] = job_id
                        st.rerun()
                    created, remove = st.columns([4, 1], gap="small", vertical_alignment="center")
                    created.caption(f"{date.astimezone():%Y-%m-%d %H:%M}{detail}")
                    if remove.button("删除", key=f"history_delete_{job_id}", type="tertiary",
                                     help="删除此条历史任务", width="stretch"):
                        st.session_state["pending_history_delete"] = (job_id, title)


def render_candidate_selection(candidates: list[dict[str, Any]], ready_ids: set[str]) -> None:
    source_id = st.session_state.get("last_workflow_job_id")
    with st.expander("选择论文入库", expanded=True, key="candidate_ingestion"):
        if not candidates or not source_id:
            st.info("没有可选论文，或检索任务 ID 尚未恢复。")
            return
        labels = {
            str(paper["paper_id"]): f"{rank}. {paper.get('title') or paper['paper_id']}"
            for rank, paper in enumerate(candidates, start=1)
            if paper.get("paper_id")
        }
        widget_key = f"select_papers_{source_id}"
        previous = st.session_state.get(widget_key, [])
        existing = [paper_id for paper_id in previous if paper_id in labels]
        if existing != previous:
            st.session_state[widget_key] = existing
        selection_limit = 20
        selected = st.multiselect(
            "已选论文", list(labels),
            format_func=labels.__getitem__,
            placeholder="请选择要入库的论文",
            key=widget_key,
            max_selections=selection_limit,
        )
        st.caption(f"已选{len(selected)}篇，本次最多可选{selection_limit}篇，入库后即可问答")
        pending = [paper_id for paper_id in selected if paper_id not in ready_ids]
        reused = len(selected) - len(pending)
        if reused and pending:
            st.info(f"已入库 {reused} 篇，将直接复用。本次只处理剩余 {len(pending)} 篇。")
        if (not reused or pending) and st.button("下载并入库", key="download_selected_papers", disabled=not pending, type="primary"):
            try:
                snapshot = start_selected_ingestion(str(source_id), pending)
            except WorkflowRunError as exc:
                st.error(str(exc))
            else:
                job_id = snapshot["job_id"]
                st.session_state["last_ingestion_job_id"] = job_id
                st.session_state.setdefault("research_ingestions", {})[job_id] = snapshot
                st.rerun()
        if ready_ids:
            targets = [pid for pid in selected if pid in ready_ids] or [pid for pid in labels if pid in ready_ids]
            with st.container(key="ready_to_read", horizontal=True, vertical_alignment="center"):
                text = f"所选 {reused} 篇均已入库" if reused and not pending else f"{len(ready_ids)} 篇论文入库完成"
                st.markdown(f"✓  **{text}**")
                if 1 <= len(targets) <= 5:
                    st.button("前往智能阅读", type="primary", key="read_ingested", icon=":material/arrow_forward:",
                              icon_position="right", on_click=start_reading, args=(targets,))
                else:
                    st.button("选择 1–5 篇阅读", type="primary", key="read_ingested",
                              on_click=navigate, args=("library",))
        render_ingestion_job()


def ingestion_checklist(status: str, stage: str | None, all_reused: bool, guide_states: set[str],
                        running=None) -> str:
    stages = ("starting", "download", "parse", "index", "guide")
    stage = {"waiting_parse": "parse", "waiting_index": "index", "ingest": "parse"}.get(stage, stage)
    position = stages.index(stage) if stage in stages else -1
    rows = []
    for index, name in enumerate(stages):
        label = INGESTION_STAGE_LABELS[name]
        if name == "guide" and status == "completed":
            state = "partial" if "failed" in guide_states else "done" if "completed" in guide_states else "skipped"
        elif status == "completed":
            state = "skipped" if all_reused and index > 0 else "done"
        elif status not in ACTIVE_JOB_STATUSES:
            state = "stopped"
        elif name in (running or ()):
            state = "running"
        elif index < position:
            state = "done"
        else:
            state = "running" if index == position and status in {"running", "cancelling"} else "pending"
        rows.append((label, state))
    label, state = {
        "completed": ("入库完成", "done"), "partial_success": ("部分完成", "partial"),
        "failed": ("入库失败", "failed"), "cancelled": ("已取消", "stopped"),
        "interrupted": ("已中断", "stopped"),
    }.get(status, ("入库完成", "pending"))
    return workflow_steps([*rows, (label, state)])


def _ingestion_elapsed(item: dict[str, Any], job: dict[str, Any], *, single_paper: bool) -> str:
    if item.get("elapsed_seconds") is not None:
        return format_duration(item["elapsed_seconds"])
    if item.get("status") == "running" and item.get("ingestion_started_at"):
        return format_duration(max(0.0, datetime.now(timezone.utc).timestamp() - _timestamp(item["ingestion_started_at"])))
    if single_paper and not item.get("reused") and job.get("started_at") and job.get("finished_at"):
        return format_duration(max(0.0, _timestamp(job["finished_at"]) - _timestamp(job["started_at"])))
    return "—"


@st.fragment(run_every=2.0)
def render_ingestion_job() -> None:
    job_id = st.session_state.get("last_ingestion_job_id")
    if not job_id:
        return
    ingestions = st.session_state.setdefault("research_ingestions", {})
    before = completed_manual_papers(ingestions.values()).keys()
    pending = [
        batch_id for batch_id, batch in ingestions.items()
        if batch.get("status") in ACTIVE_JOB_STATUSES
    ]
    if job_id not in ingestions:
        pending.append(job_id)
    for batch_id in pending:
        try:
            ingestions[batch_id] = poll_workflow(batch_id)
        except WorkflowRunError as exc:
            st.warning(f"暂时无法查询入库进度：{exc}")
    if before != completed_manual_papers(ingestions.values()).keys():
        st.rerun()

    snapshot = ingestions.get(job_id)
    if snapshot is None:
        return
    if snapshot.get("status") == "completed":
        with st.expander("入库明细", key=f"ingest_details_{job_id}"):
            _ingestion_details(job_id, snapshot, ingestions)
    else:
        st.markdown("### 论文入库进度")
        _ingestion_details(job_id, snapshot, ingestions)

    _render_recovery(ingestions)


def _render_recovery(ingestions):
    # Supplementary uploads run as one-paper jobs. Keep the rest of the failed batch accessible.
    blocked = set(completed_manual_papers(ingestions.values()))
    for batch in ingestions.values():
        if batch.get("status") in ACTIVE_JOB_STATUSES:
            blocked.update(p["paper_id"] for p in (batch.get("result") or {}).get("papers", []))
    for job_id, batch in ingestions.items():
        if batch.get("status") not in {"failed", "partial_success", "interrupted", "cancelled"}:
            continue
        for item in (batch.get("result") or {}).get("papers", []):
            pid = item["paper_id"]
            if item.get("status") != "failed" or item.get("stage") != "download" or pid in blocked:
                continue
            blocked.add(pid)
            with st.expander(f"补传 PDF · {item.get('title') or pid}"):
                file = st.file_uploader("请选择对应论文的 PDF（最大 50 MB）", type=["pdf"],
                                        key=f"recovery_file_{job_id}_{pid}")
                if st.button("上传并入库", key=f"recover_{job_id}_{pid}", disabled=not file):
                    try:
                        result = upload_pdf(file.name, file.getvalue(), item.get("title") or pid,
                                            paper_id=pid, recovery_job_id=job_id)
                        if linked := result.get("ingestion_job_id"):
                            st.session_state["last_ingestion_job_id"] = linked
                        st.rerun()
                    except WorkflowRunError as exc:
                        st.error(str(exc))


def _ingestion_details(job_id, snapshot, ingestions):
    status = snapshot.get("status") or "queued"
    stage = "等待当前步骤结束后取消" if status == "cancelling" else JOB_STATUS_LABELS.get(status, status)
    if status in {"queued", "running"}:
        stage = INGESTION_STAGE_LABELS.get(snapshot.get("stage"), "等待入库" if status == "queued" else "准备入库")
    papers = (snapshot.get("result") or {}).get("papers") or []
    pending_work = [item for item in papers if not item.get("reused")]
    guide_states = {item.get("guide_status", "skipped") for item in papers}
    running = [p.get("stage") for p in papers if p.get("status") == "running"]
    if len(set(running)) > 1 and status == "running":
        stage = " · ".join(f"{label} {running.count(k)} 篇"
                            for k, label in INGESTION_STAGE_LABELS.items() if k in running)
    st.html(ingestion_checklist(status, snapshot.get("stage"), bool(papers) and not pending_work, guide_states, running))
    st.progress(int(snapshot.get("progress") or 0), text=stage)
    if reused := len(papers) - len(pending_work):
        st.info(f"已复用 {reused} 篇现有索引。")
    visible_papers = [item for item in papers if not item.get("reused") or item.get("guide_error")]
    if visible_papers:
        st.dataframe([{
            "论文": item.get("title") or item.get("paper_id"),
            "状态": (INGESTION_STAGE_LABELS.get(item.get("stage"), stage) if item.get("status") == "running"
                   else JOB_STATUS_LABELS.get(item.get("status"), item.get("status"))),
            "尝试次数": item.get("attempts", 0),
            "片段数": item.get("chunk_count", 0),
            "耗时": _ingestion_elapsed(item, snapshot, single_paper=len(papers) == 1),
            "说明": item.get("error") or item.get("guide_error") or "",
        } for item in visible_papers], hide_index=True, use_container_width=True)
    if snapshot.get("error"):
        st.warning(str(snapshot["error"]))
    if snapshot.get("retryable") and status in {"failed", "partial_success", "interrupted", "cancelled", "queued"}:
        if st.button("重试未完成论文", key=f"retry_ingestion_{job_id}"):
            try:
                ingestions[job_id] = retry_selected_ingestion(job_id)
            except WorkflowRunError as exc:
                st.error(str(exc))
            else:
                st.rerun()
    if status in {"running", "queued"} and st.button("取消入库", key=f"cancel_ingestion_{job_id}"):
        try:
            ingestions[job_id] = cancel_workflow(job_id)
        except WorkflowRunError as exc:
            st.error(str(exc))
        else:
            st.rerun()


def main() -> None:
    apply_styles()
    restore_research_view()
    workflow_was_active = bool(st.session_state.get("active_workflow_job_id"))
    options, run_clicked = render_controls()
    if run_clicked:
        if workflow_was_active:
            cancel_active_workflow()
        else:
            execute(options)
    with st.container(key="research_workspace"):
        render_header()
        content, history = st.columns([5, 2], gap="large")
    with history:
        render_history()
    with content, st.container(key="research_content"):
        render_workspace(st.session_state.get("workspace_page", "search"), st.session_state.get("result"))
    if pending_delete := st.session_state.get("pending_history_delete"):
        confirm_history_delete(*pending_delete)
    elif thread_action := st.session_state.get("reader_thread_action"):
        render_thread_dialog(*thread_action)


if __name__ == "__main__":
    main()
