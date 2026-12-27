"""PubMed discovery through NCBI ESearch and one batched EFetch per query."""

from datetime import date
from http.client import HTTPException
import json
import logging
import re
from threading import Lock
import time
from urllib import error, parse, request
import xml.etree.ElementTree as ET

from ..schema import PaperMetadata


logger = logging.getLogger(__name__)
_MEDICAL_TOPIC = re.compile(
    r"\b(?:pubmed|medline|biomedic\w*|clinica?l\w*|medical|medicine|radiolog\w*|"
    r"patholog\w*|mammogra\w*|health\s?care|diabet\w*|cancer|oncolo\w*|genom\w*|"
    r"proteom\w*|pharmac\w*|drug discovery|patient\w*|surg\w*|disease\w*|neuroimag\w*)\b"
    r"|医学|医疗|临床|患者|病理|药物|基因组|疾病|癌症|肿瘤|糖尿病|乳腺|生物医学|手术|放射学",
    re.IGNORECASE,
)
_WORDS_FOR_SOURCE = re.compile(r"\b(?:pubmed|medline)\b", re.IGNORECASE | re.ASCII)
_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_LOCK = Lock()
_NEXT_REQUEST_AT = 0.0


class PubMedTool:
    source = "pubmed"

    def __init__(self, api_key: str, timeout_seconds: float = 20.0, *, email: str = ""):
        self._api_key = api_key.strip()
        self._timeout_seconds = min(timeout_seconds, 10.0)
        self._email = email.strip()

    @staticmethod
    def matches(query: str) -> bool:
        return bool(_MEDICAL_TOPIC.search(query))

    def search(
        self, query: str, limit: int = 10, publication_date_to: str | None = None, *,
        publication_date_from: str | None = None,
    ) -> list[PaperMetadata]:
        term = _WORDS_FOR_SOURCE.sub("", query).strip(" :：")
        if not self._api_key or not term or limit < 1 or self._timeout_seconds <= 0:
            return []
        deadline = time.monotonic() + self._timeout_seconds
        params = {"term": term, "retmax": min(limit, 100), "sort": "relevance", "retmode": "json"}
        if publication_date_from or publication_date_to:
            try:
                start = date.fromisoformat(publication_date_from) if publication_date_from else date(1800, 1, 1)
                cutoff = date.fromisoformat(publication_date_to) if publication_date_to else date.today()
            except ValueError:
                pass
            else:
                params.update(datetype="pdat", mindate=start.strftime("%Y/%m/%d"), maxdate=cutoff.strftime("%Y/%m/%d"))
        try:
            response = self._post("esearch", params, deadline)
            if response is None:
                return []
            ids = json.loads(response).get("esearchresult", {}).get("idlist", [])
            if not ids:
                return []
            articles = self._post("efetch", {"id": ",".join(ids), "retmode": "xml"}, deadline)
            if articles is None:
                return []
            papers = dict(_papers(ET.fromstring(articles)))
            return [papers[pmid] for pmid in ids if pmid in papers]
        except (TypeError, ValueError, AttributeError, ET.ParseError):
            logger.warning("PubMed 返回无法解析的论文数据")
            return []

    def _post(self, endpoint: str, params: dict, deadline: float) -> bytes | None:
        global _NEXT_REQUEST_AT
        values = {"db": "pubmed", "tool": "ScholarTraceRAG", **params, "api_key": self._api_key}
        if self._email:
            values["email"] = self._email
        req = request.Request(
            f"{_BASE_URL}/{endpoint}.fcgi",
            data=parse.urlencode(values).encode("utf-8"),
            headers={"User-Agent": "ScholarTraceRAG/1.0"},
        )
        if not _LOCK.acquire(timeout=max(0.0, deadline - time.monotonic())):
            return None
        try:
            wait = max(0.0, _NEXT_REQUEST_AT - time.monotonic())
            if deadline - time.monotonic() - wait < 0.5:
                return None
            if wait:
                time.sleep(wait)
            _NEXT_REQUEST_AT = time.monotonic() + 0.12
            with request.urlopen(req, timeout=max(0.1, min(5.0, deadline - time.monotonic()))) as response:
                return response.read()
        except error.HTTPError as exc:
            if exc.code == 429:
                header = (exc.headers.get("Retry-After") or "") if exc.headers else ""
                _NEXT_REQUEST_AT = time.monotonic() + max(1, int(header) if header.isdecimal() else 10)
            logger.info("PubMed %s 返回 HTTP %d", endpoint, exc.code)
            exc.close()
            return None
        except (error.URLError, TimeoutError, OSError, HTTPException) as exc:
            logger.info("PubMed %s 连接失败：%s", endpoint, type(exc).__name__)
            return None
        finally:
            _LOCK.release()


def _papers(root: ET.Element):
    for record in root.findall("PubmedArticle"):
        pmid = record.findtext("MedlineCitation/PMID", "").strip()
        article = record.find("MedlineCitation/Article")
        if not pmid.isdecimal() or article is None:
            continue
        title = _text(article.find("ArticleTitle"))
        if not title:
            continue
        year, published = _publication_date(article)
        abstract = "\n".join(
            f'{part.attrib["Label"]}: {body}' if part.get("Label") else body
            for part in article.findall("Abstract/AbstractText") if (body := _text(part))
        )
        authors = [
            _text(author.find("CollectiveName")) or " ".join(filter(None, [
                _text(author.find("ForeName")) or _text(author.find("Initials")),
                _text(author.find("LastName")),
            ]))
            for author in article.findall("AuthorList/Author")
        ]
        doi = _text(record.find("PubmedData/ArticleIdList/ArticleId[@IdType='doi']"))
        yield pmid, PaperMetadata(
            title=title, abstract=abstract, authors=[name for name in authors if name],
            venue=article.findtext("Journal/Title", ""), year=year, publication_date=published,
            doi=doi or None, url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            source=PubMedTool.source, sources=[PubMedTool.source],
        )


def _publication_date(article: ET.Element) -> tuple[int | None, str | None]:
    publication = article.find("Journal/JournalIssue/PubDate")
    if publication is None:
        publication = article.find("ArticleDate")
    if publication is None:
        return None, None
    year = re.search(r"\b\d{4}\b", publication.findtext("Year") or publication.findtext("MedlineDate", ""))
    if not year:
        return None, None
    year_value = int(year[0])
    month = publication.findtext("Month", "")
    try:
        month_value = int(month) if month.isdecimal() else _MONTHS.index(month[:3].lower()) + 1
        day = int(publication.findtext("Day", ""))
        return year_value, date(year_value, month_value, day).isoformat()
    except ValueError:
        return year_value, None


def _text(node: ET.Element | None) -> str:
    return " ".join("".join(node.itertext()).split()) if node is not None else ""
