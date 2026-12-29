"""High precision identity signals shared by discovery and ranking."""
import re
import unicodedata

_DOI = re.compile(r"(?<!\d)10\.\d{4,9}/[-._;()/:a-z0-9]+", re.I)
_ARXIV = re.compile(r"(?<![\d.])(?:0[4-9]|[1-9]\d)(?:0[1-9]|1[012])\.\d{4,5}(?:v\d+)?(?!\d)", re.I)


def identifiers(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    dois = {m.rstrip(".,;") for m in _DOI.findall(text)}
    return {d[:-1] if d.endswith(")") and "(" not in d else d for d in dois} | {
        re.sub(r"v\d+$", "", v) for v in _ARXIV.findall(_DOI.sub(" ", text))}


def paper_ids(paper):
    return identifiers(" ".join(getattr(paper, k, "") or "" for k in
                                ("doi", "arxiv_id", "url", "pdf_url", "paper_id")))


def normalized(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def explicit_titles(query):
    return {t.strip() for t in re.findall(r'[“"《]([^"”》\n]{8,240})["”》]', query)
            if len(normalized(t).split()) >= 4 or len(re.findall(r"[\u4e00-\u9fff]", t)) >= 8}


def priority(query, paper):
    """Keep the calculated score intact. Resolve explicit identifiers before titles."""
    if identifiers(query) & paper_ids(paper):
        return 2
    title, text = normalized(paper.title), normalized(query)
    if title and (title == text or title in {normalized(t) for t in explicit_titles(query)}):
        return 1
    if len(title.split()) >= 5 and len(title) >= 22 and f" {title} " in f" {text} ":
        return 1
    return 0


def missing_targets(query, papers):
    missing = identifiers(query)
    titles = {normalized(t): t for t in explicit_titles(query)}
    for paper in papers:
        missing.difference_update(paper_ids(paper))
        titles.pop(normalized(paper.title), None)
    return sorted(missing) + sorted(titles.values())
