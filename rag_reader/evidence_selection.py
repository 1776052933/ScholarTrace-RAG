"""Use one already-scored candidate to fill a specific gap in single-paper evidence."""
from __future__ import annotations

import re

from .provenance import asks_about_prior_work, evidence_scope, source_role


_DATA = re.compile(r"\b(?:datasets?|corpus|corpora|data sources?|training data)\b|数据集|语料|数据来源|训练数据", re.I)
_RESULT = re.compile(r"\b(?:experimental results?|performance|accuracy|precision|recall|F1[- ]?score|perplexity)\b"
                     r"|实验结果|准确率|召回率|性能|得分|分数", re.I)
_REPORT = re.compile(r"\b(?:we|our)\b[^.!?\n]{0,110}\b(?:use[ds]?|used|train\w*|evaluat\w*|test\w*|"
                     r"report\w*|experiment\w*|achiev\w*|collect\w*|obtain\w*|yield\w*)\b|"
                     r"(?:本文|我们).{0,35}(?:使用|采用|训练|评测|实验|报告|达到|收集|取得)", re.I)
_COMPARISON = re.compile(r"\b(?:compare\w*|difference|versus|vs\.?|respectively|both)\b|对比|比较|区别|差异|相比|分别|各自", re.I)
_LIST = re.compile(r"\b(?:list|enumerate)\b|\b(?:what|which)\b[^?]{0,30}\b(?:datasets|methods|models|tasks|metrics|baselines)\b"
                   r"|哪些|列出|分别", re.I)
_BASELINE_QUESTION = re.compile(r"\bbaselines?\b|\b(?:baseline|competing|competitive|comparison) (?:methods?|models?)\b"
                               r"|基线|对照(?:模型|方法)", re.I)
_BASELINE_LIST = re.compile(r"\b(?:baseline|comparison|competing|competitive) (?:methods?|models?)\b|对照方法|基线方法", re.I)
_NUMBERED_ITEM = re.compile(r"\((?:[1-9]\d*)\)|(?:^|\n)\s*\d+[.)]\s+")
_ANCHOR = re.compile(r"[‘“\"]([^’”\"\n]{2,45})[’”\"]|(?<![A-Za-z0-9])"
                     r"([A-Z]{2,}[A-Za-z0-9]*(?:[-_.][A-Za-z0-9]+)*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)(?![A-Za-z0-9])")
_METRICS = {"F1", "BLEU", "ROUGE", "ACC", "AUC", "MAP", "MRR", "P50", "P95", "TP", "FP", "FN", "PDF", "NLP"}


def _section(row):
    metadata = row.get("metadata") or {}
    return str(metadata.get("section") or metadata.get("source_section") or "")


def _explicit_report(row, topic):
    text = str(row["text"])
    return _REPORT.search(text) and (topic.search(text) or (topic is _DATA and re.search(r"\busing\b", text, re.I)))


def _covers(row, anchors):
    return {name for name, pattern in anchors.items() if pattern.search(str(row["text"]))}


def _usable(row):
    return (evidence_scope(_section(row)) != "related_work"
            and source_role(str(row["text"]), row.get("metadata")) not in {"heading", "bibliography"})


def _shingles(row):
    text = re.sub(r"[\W_]+", "", str(row["text"]).casefold())
    return {text[i:i + 8] for i in range(len(text) - 7)} if len(text) >= 80 else set()


def _baseline_list(row):
    text = str(row["text"])
    return (evidence_scope(_section(row)) == "paper_experiment" and _usable(row)
            and _BASELINE_LIST.search(text) and len(_NUMBERED_ITEM.findall(text)) >= 2)


def _replace_duplicate(selected, reserve):
    signatures = list(map(_shingles, selected))
    for index, shingles in enumerate(signatures):
        if shingles and any(len(shingles & previous) >= 0.85 * len(shingles) for previous in signatures[:index]):
            item = next((candidate for candidate in reserve if _usable(candidate)
                         and (new := _shingles(candidate))
                         and all(len(new & previous) < 0.60 * len(new) for previous in signatures)), None)
            if item is not None:
                return selected[:index] + selected[index + 1:] + [item]
    return selected


def select_ranked_evidence(question, ranked, limit):
    """Return at most limit passages using only a single cross-encoder ranking."""
    if not ranked or asks_about_prior_work(question):
        return ranked[:limit]
    selected = ranked[:limit]
    topic = next((pattern for pattern in (_DATA, _RESULT) if pattern.search(question)), None)
    pool = ranked
    if topic:
        direct = next((row for row in ranked if evidence_scope(_section(row)) == "paper_experiment"
                       and source_role(str(row["text"]), row.get("metadata")) not in {"heading", "bibliography"}
                       and _explicit_report(row, topic)), None)
        if direct is not None and any(evidence_scope(_section(row)) == "related_work" for row in selected):
            primary = [row for row in ranked if evidence_scope(_section(row)) != "related_work"]
            if len(primary) >= limit:
                pool = primary
            else:
                pool = primary + [row for row in ranked if evidence_scope(_section(row)) == "related_work"]
            pool = [direct] + [row for row in pool if row is not direct]
            selected = pool[:limit]

    if (len(selected) >= 2 and _LIST.search(question) and _BASELINE_QUESTION.search(question)
            and not any(_baseline_list(row) for row in selected)):
        extra = next((row for row in pool[limit:] if _baseline_list(row)), None)
        if extra is not None:
            return selected[:-1] + [extra]

    if not _COMPARISON.search(question) or len(selected) < 2:
        return _replace_duplicate(selected, pool[limit:]) if _LIST.search(question) else selected
    anchors = {}
    for quoted, identifier in _ANCHOR.findall(question):
        name = (quoted or identifier).strip()
        if not name or name.upper() in _METRICS:
            continue
        anchors[name.casefold()] = re.compile(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", re.I)
    if len(anchors) != 2:
        return _replace_duplicate(selected, pool[limit:]) if _LIST.search(question) else selected
    coverage = [_covers(row, anchors) for row in selected]
    present = set().union(*coverage)
    missing = set(anchors) - present
    if len(missing) != 1:
        return selected
    extra = next((row for row in pool[limit:] if _covers(row, anchors) & missing and _usable(row)), None)
    if extra is None:
        return selected
    # Preserve the main experiment evidence and the only occurrence of an
    # already covered entity when replacing the weakest redundant passage.
    for index in range(len(selected) - 1, 0, -1):
        if set().union(*coverage[:index], *coverage[index + 1:]) == present:
            return selected[:index] + selected[index + 1:] + [extra]
    return selected
