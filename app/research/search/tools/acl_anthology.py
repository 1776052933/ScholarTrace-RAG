"""Venue-targeted ACL Anthology search against a local SQLite FTS5 index."""

from contextlib import closing
from datetime import date
import logging
from pathlib import Path
import re
import sqlite3

from app.storage.database_config import data_root
from ..schema import PaperMetadata


logger = logging.getLogger(__name__)
_VENUES = re.compile(
    r"(?<![a-z])(?:acl anthology|computational linguistics|emnlp|naacl|eacl|aacl|ijcnlp|tacl|conll|coling|acl)(?![a-z])",
    re.I,
)
_YEARS = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_STOP_WORDS = frozenset("a an and are at by for from in is it of on or paper papers research the to what with findings venue conference journal".split())


def index_path() -> Path:
    return data_root() / "acl_anthology.sqlite3"


class AclAnthologyTool:
    source = "acl_anthology"

    def __init__(self, path: Path | None = None):
        self.path = index_path() if path is None else Path(path).resolve()

    @staticmethod
    def matches(query: str) -> bool:
        return bool(_VENUES.search(query))

    def search(
        self, query: str, limit: int = 10, publication_date_to: str | None = None, *,
        publication_date_from: str | None = None, original_query: str = "",
    ) -> list[PaperMetadata]:
        if limit < 1 or not self.path.is_file():
            return []
        words = dict.fromkeys(re.findall(r"[^\W_]+", _VENUES.sub("", query).casefold()))
        terms = [word for word in words if len(word) > 1 and word not in _STOP_WORDS and not _YEARS.fullmatch(word)]
        if not terms:
            return []
        params: list[str | int] = [" OR ".join(f'"{term}"' for term in terms[:32])]
        sql = "SELECT paper_id, title, abstract, authors, year, venue, doi FROM anthology WHERE anthology MATCH ?"
        context = original_query if self.matches(original_query) else query
        venues = {match.casefold() for match in _VENUES.findall(context)} - {"acl anthology"}
        if venues:
            codes = sorted("cl" if name == "computational linguistics" else name for name in venues)
            sql += " AND venue IN (" + ",".join("?" for _ in codes) + ")"
            params.extend(codes)
        if re.search(r"\bfindings\b", context, re.I):
            sql += " AND collection = 'findings'"
        years = set(_YEARS.findall(context))
        if len(years) == 1 and not re.search(r"\b(?:before|after|since|from|until)\b|截至|之前|以后|以来|之后", context, re.I):
            sql += " AND CAST(year AS INTEGER) = ?"
            params.append(int(next(iter(years))))
        for operator, bound in ((">=", publication_date_from), ("<=", publication_date_to)):
            if bound:
                try:
                    normalized = date.fromisoformat(bound).isoformat()
                except ValueError:
                    continue
                sql += f" AND available_date {operator} ?"
                params.append(normalized)
        sql += " ORDER BY bm25(anthology, 0, 3, 1), paper_id LIMIT ?"
        params.append(min(limit, 100))
        try:
            with closing(sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True, timeout=1.0)) as connection:
                rows = connection.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            logger.warning("ACL Anthology 本地索引查询失败：%s", type(exc).__name__)
            return []
        return [
            PaperMetadata(
                title=title, abstract=abstract, authors=authors.split("\n") if authors else [],
                year=int(year), venue=venue.upper(), doi=doi or None, source=self.source, sources=[self.source],
                url=f"https://aclanthology.org/{paper_id}/", pdf_url=f"https://aclanthology.org/{paper_id}.pdf",
            )
            for paper_id, title, abstract, authors, year, venue, doi in rows
        ]
