"""arXiv Atom API 论文搜索。"""

from collections import OrderedDict
from email.utils import parsedate_to_datetime
from http.client import HTTPException
import logging
import re
from threading import Lock
import time
from typing import List
from urllib import error, parse, request
import xml.etree.ElementTree as ET

from ..schema import PaperMetadata


logger = logging.getLogger(__name__)
_ATOM = "{http://www.w3.org/2005/Atom}"
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class _ArxivFeed:
    """Share one connection slot and a short response cache across search jobs."""

    def __init__(self):
        self._lock = Lock()
        self._cache: OrderedDict[str, tuple[float, ET.Element]] = OrderedDict()
        self._next_request_at = 0.0

    def fetch(self, req: request.Request, budget_seconds: float) -> ET.Element | None:
        deadline = time.monotonic() + budget_seconds
        if not self._lock.acquire(timeout=budget_seconds):
            return None
        try:
            cached = self._cache.get(req.full_url)
            if cached and cached[0] > time.monotonic():
                self._cache.move_to_end(req.full_url)
                return cached[1]
            for _ in range(2):
                delay = max(0.0, self._next_request_at - time.monotonic())
                if deadline - time.monotonic() - delay < 0.5:
                    return None
                if delay:
                    time.sleep(delay)
                remaining = deadline - time.monotonic()
                if remaining < 0.5:
                    return None
                started = time.monotonic()
                self._next_request_at = started + 3.0
                try:
                    with request.urlopen(req, timeout=min(5.0, remaining)) as response:
                        root = ET.fromstring(response.read())
                except error.HTTPError as exc:
                    if exc.code in {429, 503}:
                        retry_after = _retry_after(exc.headers.get("Retry-After") if exc.headers else None)
                        cooldown = retry_after if retry_after is not None else (60.0 if exc.code == 429 else 3.0)
                        self._next_request_at = max(self._next_request_at, time.monotonic() + cooldown)
                    logger.info("arXiv Atom 请求返回 HTTP %d", exc.code)
                    exc.close()
                    if exc.code not in _RETRYABLE_STATUS:
                        return None
                except (error.URLError, TimeoutError, OSError, HTTPException) as exc:
                    logger.info("arXiv Atom 连接失败：%s", type(exc).__name__)
                except ET.ParseError:
                    logger.warning("arXiv Atom 返回无效 XML")
                    return None
                else:
                    entries = root.findall(f"{_ATOM}entry")
                    if root.tag != f"{_ATOM}feed" or any(
                        "/api/errors" in entry.findtext(f"{_ATOM}id", "") for entry in entries
                    ):
                        return None
                    ttl = 900.0 if entries else 120.0
                    self._cache[req.full_url] = (time.monotonic() + ttl, root)
                    self._cache.move_to_end(req.full_url)
                    if len(self._cache) > 128:
                        self._cache.popitem(last=False)
                    return root
            return None
        finally:
            self._lock.release()


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    if value.isdecimal():
        return float(value)
    try:
        return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError, OverflowError):
        return None


_FEED = _ArxivFeed()


class ArxivTool:
    source = "arxiv"
    _NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

    def __init__(self, timeout_seconds: float = 20.0):
        self.timeout_seconds = min(timeout_seconds, 8.0)

    def search(
        self,
        query: str,
        limit: int = 10,
        publication_date_to: str | None = None,
        *,
        publication_date_from: str | None = None,
    ) -> List[PaperMetadata]:
        """搜索 arXiv；任何 API 失败均返回空列表。"""
        if not query.strip() or limit < 1:
            return []
        search_query = f"all:{query}"
        start, cutoff = _compact_date(publication_date_from), _compact_date(publication_date_to)
        if start or cutoff:
            search_query += f" AND submittedDate:[{start or '00000000'}0000 TO {cutoff or '99991231'}2359]"
        params = parse.urlencode({
            "search_query": search_query,
            "start": 0,
            "max_results": min(limit, 100),
            "sortBy": "relevance",
        })
        req = request.Request(
            f"https://export.arxiv.org/api/query?{params}",
            headers={"User-Agent": "Auto-paper-search-agent/1.0"},
        )
        if self.timeout_seconds <= 0:
            return []
        root = _FEED.fetch(req, self.timeout_seconds)
        if root is None:
            return []

        papers = []
        for entry in root.findall("atom:entry", self._NS):
            try:
                title = _text(entry, "atom:title", self._NS)
                if not title:
                    continue
                published = _text(entry, "atom:published", self._NS)
                entry_url = _text(entry, "atom:id", self._NS)
                arxiv_id = _arxiv_id(entry_url)
                pdf_url = next(
                    (
                        str(link.attrib.get("href") or "").strip()
                        for link in entry.findall("atom:link", self._NS)
                        if link.attrib.get("title") == "pdf"
                        or link.attrib.get("type") == "application/pdf"
                    ),
                    "",
                )
                if not pdf_url and arxiv_id:
                    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
                papers.append(PaperMetadata(
                    title=" ".join(title.split()),
                    authors=[_text(author, "atom:name", self._NS) for author in entry.findall("atom:author", self._NS)],
                    abstract=" ".join(_text(entry, "atom:summary", self._NS).split()),
                    year=int(published[:4]) if published[:4].isdigit() else None,
                    publication_date=published[:10] if len(published) >= 10 else None,
                    venue="arXiv",
                    citation_count=None,
                    url=entry_url,
                    source=self.source,
                    doi=_text(entry, "arxiv:doi", self._NS) or None,
                    arxiv_id=arxiv_id,
                    pdf_url=pdf_url or None,
                    sources=[self.source],
                ))
            except (TypeError, ValueError):
                logger.debug("跳过格式异常的 arXiv 论文记录", exc_info=True)
        return papers


def search(query: str, limit: int = 10) -> List[PaperMetadata]:
    """模块级便捷接口。"""
    return ArxivTool().search(query, limit)


def _text(node, path, namespaces) -> str:
    child = node.find(path, namespaces)
    return child.text.strip() if child is not None and child.text else ""


def _arxiv_id(value: str) -> str | None:
    match = re.search(r"(?:abs|pdf)/(\d{4}\.\d{4,5}(?:v\d+)?)", value, re.I)
    return match.group(1) if match else None


def _compact_date(value: str | None) -> str:
    compact = re.sub(r"[^0-9]", "", value or "")
    return compact[:8] if len(compact) >= 8 else ""
