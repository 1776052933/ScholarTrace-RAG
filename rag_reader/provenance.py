"""Conservative source-role hints; bibliography stays available for citation queries."""
from __future__ import annotations

import re
from typing import Any, Mapping


_RELATED_SECTION = re.compile(r"^(?:related (?:work|studies|research)|prior (?:work|studies|research)|"
                              r"previous (?:work|studies|research)|literature review|相关工作|相关研究|文献综述)\b|"
                              r"^(?:相关工作|相关研究|文献综述)", re.I)
_EXPERIMENT_SECTION = re.compile(r"^(?:experiments?|evaluation|results?|methods?|methodology|"
                                 r"proposed (?:method|approach)|datasets?|data description|data collection|"
                                 r"实验|评估|评测|结果|方法|数据集|数据收集)", re.I)


def evidence_scope(section: str) -> str | None:
    """Label chapter context independently of the document item's type."""
    parts = [re.sub(r"^\s*\d+(?:\.\d+)*[.)]?\s+", "", part).strip()
             for part in section.split(":::")]
    if any(_RELATED_SECTION.match(part) for part in parts):
        return "related_work"
    if any(_EXPERIMENT_SECTION.match(part) for part in parts):
        return "paper_experiment"
    return None


def asks_about_prior_work(question: str) -> bool:
    return bool(re.search(r"\b(?:related|previous|prior|cited)\s+(?:work|research|stud(?:y|ies)|papers?)\b|"
                          r"\b(?:other|earlier)\s+(?:authors|studies|papers?)\b|"
                          r"\b(?:bibliograph\w*|which\b[^?]{0,55}\bcited)\b|前人|相关工作|早期研究|引用的论文|参考文献",
                          question, re.I))


def bibliography_entry(text: str) -> bool:
    text = text.strip()
    # Author-list/year punctuation distinguishes an entry from a narrative citation.
    return bool(re.match(r"^(?:\[\d+\]\s*)?(?:(?:van|von|de|del|da)\s+)?[A-ZÀ-ÖØ-Þ][\w'’\-]+,\s*[A-Z]\.", text)
                and re.search(r"\((?:19|20)\d{2}[a-z]?\)\.\s", text[:350]))


def source_role(text: str, metadata: Mapping[str, Any] | None = None) -> str:
    metadata = metadata or {}
    label = str(metadata.get('item_type') or '').casefold()
    section = str(metadata.get('section') or metadata.get('source_section') or '').strip().casefold()
    if (label in {'reference', 'bibliography'} or section in {'references', 'bibliography', 'citation:'}
            or re.match(r'^Citation:\s*\d+:', text.strip(), re.I) or bibliography_entry(text)):
        return 'bibliography'
    if label in {'section_header', 'title'}:
        return 'heading'
    if label == 'table':
        return 'table'
    from .splitter import _is_section_heading
    if '\n' not in text.strip() and _is_section_heading(text.strip()):
        return 'heading'
    return 'body'


def needs_paper_body(question: str) -> bool:
    """Gate by question text only; asking for citations is not a bibliography query."""
    if re.search(r'参考文献|引用了|被引用|书目|bibliograph|which.{0,50}(?:cited|referenced)|'
                 r'who.{0,30}cit|list.{0,30}references', question, re.I):
        return False
    return bool(re.search(
        r'(?:论文|本文|研究).{0,25}(?:研究什么|任务|贡献|提出|研究内容|主要研究|做了什么)|'
        r'(?:paper|article|study|work).{0,60}(?:about|focus|contribut|propos|task|investigat)|'
        r'(?:main|primary|research).{0,25}(?:task|contribution|objective|purpose)',
        question, re.I))


def answer_candidates(question: str, results: list[dict]) -> list[dict]:
    if not needs_paper_body(question):
        return results
    return [row for row in results
            if source_role(str(row['text']), row.get('metadata')) not in {'bibliography', 'heading'}]


def comparison_candidates(question: str, rows: list[dict], limit: int) -> list[dict]:
    """Reserve a slot for first-party method evidence on contribution comparisons."""
    if (asks_about_prior_work(question) or re.search(r"参考文献|引用了|bibliograph", question, re.I)
            or not re.search(r"贡献|提出|方法|信号|机制|创建者|模型|各自|对比|分别|"
                             r"\b(?:contributions?|propose\w*|methods?|approaches|compare|signals?)\b",
                             question, re.I)):
        return rows[:limit]
    preferred, body, background = None, [], []
    for row in rows:
        text = row["text"].strip()
        meta = row.get("metadata") or {}
        if source_role(text, meta) in {"bibliography", "heading"}:
            continue
        section = str(meta.get("section") or "")
        if (evidence_scope(section) == "related_work"
                or re.match(r"(?:baselines?|related work|prior work|early work)\b", text, re.I)
                or re.search(r"\bbaselines?\b", section, re.I)):
            background.append(row)
        elif preferred is None and re.search(r"\b(?:we (?:propose|present|introduce|develop|construct|release|design)|"
                       r"our (?:approach|model|method|framework|dataset))\b|本文提出|我们提出", text, re.I):
            preferred = row
        else:
            body.append(row)
    # Keep the reranker's order except for one first-party slot and the deferred background.
    return (([preferred] if preferred else []) + body + background)[:limit]
