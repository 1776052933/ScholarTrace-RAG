"""Low-cost gates. Routing never reads reference answers or other conversations."""
import re

_REFERENCE = re.compile(r"(表|图|table|figure|fig\.?)\s*([0-9]+)(?!\d)", re.I)
_LIST = re.compile(r"哪些|分别|对比|比较|区别|数据集|基线|which|what (?:other|types|kinds)|baseline|datasets?|metrics|methods|compared to|\bvs\.?", re.I)
_NUMERIC = re.compile(r"多少|多大|几个|几次|比例|耗时|准确率|提高了|how (?:long|large|many|much)|size|percent|number|year|rank|when|accuracy|latency|speedup", re.I)


def _references(text):
    return {("table" if k.lower() in ("表", "table") else "figure", v) for k, v in _REFERENCE.findall(text)}


def focus_history(question, history):
    """Filter the rewrite input only when a reference points to a unique turn."""
    if len(history) < 4 or len(history) % 2:
        return history
    pairs = [history[i:i+2] for i in range(0, len(history), 2)]
    refs = _references(question)
    if refs:
        candidates = [p for p in pairs if refs <= _references(" ".join(m["content"] for m in p))]
        return candidates[0] if len(candidates) == 1 else history
    if re.match(r"^(?:那|所以|那么)?(?:它|该方法|这个方法|这种方法|上述方法|该模型|it\b)", question, re.I):
        return pairs[-1] if not re.search(r"前面|上上|之前|第一|对比|相比", question) else history
    terms = set(re.findall(r"(?=([\u4e00-\u9fff]{2}))", question))
    terms -= set("这个 那个 用的 使用 什么 模型 论文 方法 作者 结果 最终 影响 步骤 部分 怎么 实验 多少 这种 其中 研究 他们 进行".split())
    terms.update(re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", question))
    matches = set()
    for term in terms:
        hits = [i for i, pair in enumerate(pairs) if term.casefold() in pair[0]["content"].casefold()]
        if len(hits) == 1:
            matches.update(hits)
    return pairs[matches.pop()] if len(matches) == 1 else history


def retain_anchor(question, rewritten, history):
    """Keep one distinctive technical name as a search term, never as evidence."""
    if len(history) != 2 or not re.search(r"它|刚才|这个|这种|那种|上述|这一步|该模型|该方法|表\s*\d|图\s*\d", question):
        return rewritten
    words = re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{2,}\b", " ".join(m["content"] for m in history), re.ASCII)
    names = {w for w in words if any(c.isupper() or c.isdigit() for c in w[1:])
             and w.casefold() not in {"pdf", "doi", "api", "cpu", "gpu", "url", "http", "https"}}
    if len(names) != 1 or len(question) > 1900:
        return rewritten
    name = names.pop()
    # If the rewrite dropped a requested metric, keep the actual question.
    if any(t.lower() not in rewritten.lower() for t in re.findall(r"[A-Za-z][A-Za-z0-9-]+", question)):
        rewritten = question
    if name.casefold() not in rewritten.casefold() and len(rewritten) + len(name) + 2 <= 2000:
        return f"{name} {rewritten}"
    return rewritten


def needs_supplement(question, passages):
    if len(passages) < 2 or _LIST.search(question):
        return True
    terms = set(re.findall(r"[a-z]{4,}", question.lower())) - set(
        "these they this that about what when which where their from does were used have paper using authors other study between with work".split())
    numeric = _NUMERIC.search(question)
    if not terms:
        # For Chinese questions paired with English papers, avoid using an
        # arbitrary year or table number as evidence for a requested measure.
        signals = {"准确率": r"accuracy|准确率", "延迟": r"latency|延迟", "耗时": r"time|耗时",
                   "参数": r"parameter|参数", "样本": r"sample|example|样本", "层数": r"layer|层数"}
        required = [pattern for key, pattern in signals.items() if key in question]
        if not required:
            return True
        return not any(re.search(r"\d", text) and all(re.search(p, text, re.I) for p in required)
                       for text in passages)
    return not any((not numeric or re.search(r"\d", text)) and
                   (not terms or any(t.rstrip("s") in text.lower() for t in terms))
                   for text in passages)


def paired_questions(question):
    """Only split explicit parallel questions. Keep shared comparisons intact."""
    shared = re.fullmatch(r"(?:请|请问)?(?:这|上述|所选)?两篇(?:论文|文章)?分别(.{3,})[?？]", question.strip())
    if shared and not re.search(r"比较|对比|区别|差异|相同|不同|优劣|共同|哪篇|谁|更|相比", question):
        subquestion = "这篇论文" + shared[1] + "？"
        return subquestion, subquestion
    match = re.fullmatch(r"(?is)(?:(?:answer|in supplied|if evidence|请分别|分别回答)[^?？]*?[。.!！\n]\s*)?(?:paper|论文)?\s*A[:：]\s*(.+?)\s*"
                         r"(?:paper|论文)?\s*B[:：]\s*(.+)", question.strip())
    if match and not re.search(r"(?:paper|论文)?\s*C[:：]", match[2], re.I):
        a, b = (x.strip() for x in match.groups())
        if len(a) >= 5 and len(b) >= 5 and a.endswith(("?", "？")) and b.endswith(("?", "？")):
            return a, b
    return None


def evidence_limit(question):
    return 5 if _LIST.search(question) or _NUMERIC.search(question) else 3


def quantitative_question(question):
    return bool(_NUMERIC.search(question) or re.search(r"百分|延迟|提升|降低|%|吞吐|加速|比例|得分|分数|性能|score|ratio|percentage|f[- ]?1\b|precision|recall|召回率|精确率|样本数|样本量", question, re.I))
