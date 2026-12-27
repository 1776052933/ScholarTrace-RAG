from dataclasses import replace
from email.message import Message
from io import BytesIO
from urllib.error import HTTPError
from urllib.parse import parse_qs

from API_key import key_manager
from app.research.search import config as search_config
from app.research.search.config import SearchAgentConfig
from app.research.search.schema import SearchPlan, SearchQuery
from app.research.search.searcher import PaperSearcher
from app.research.search.tools import arxiv, pubmed
from app.research.search.tools.acl_anthology import AclAnthologyTool
from scripts.build_acl_anthology_index import build_index


def test_credentials_share_backend_lookup_and_hide_values(monkeypatch):
    for variable in ("SERPAPI_API_KEY", "OPENALEX_API_KEY", "SEMANTIC_SCHOLAR_API_KEY", "PUBMED_API_KEY"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(search_config, "dotenv_values", lambda *_, **__: {"PUBMED_API_KEY": "local-pubmed"})
    monkeypatch.setattr(key_manager, "key_get", lambda service: f"legacy-{service}")
    settings = SearchAgentConfig.from_env()
    assert settings.pubmed_api_key == "local-pubmed"
    assert settings.openalex_api_key == "legacy-openalex"
    assert "local-pubmed" not in repr(settings)
    monkeypatch.setenv("PUBMED_API_KEY", "environment-pubmed")
    assert SearchAgentConfig.from_env().pubmed_api_key == "environment-pubmed"


def test_arxiv_cache_and_retry_after_pause_other_queries(monkeypatch):
    feed = arxiv._ArxivFeed()
    monkeypatch.setattr(arxiv, "_FEED", feed)
    clock = [100.0]
    monkeypatch.setattr(arxiv.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(arxiv.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    timings = []
    result = b'''<feed xmlns="http://www.w3.org/2005/Atom"><entry>
      <id>https://arxiv.org/abs/1706.03762</id><title>Test paper</title></entry></feed>'''

    def open_feed(req, *, timeout):
        timings.append((clock[0], timeout))
        if len(timings) == 2:
            headers = Message()
            headers["Retry-After"] = "60"
            raise HTTPError(req.full_url, 429, "Too Many Requests", headers, BytesIO())
        return BytesIO(result)

    monkeypatch.setattr(arxiv.request, "urlopen", open_feed)
    assert arxiv.ArxivTool().search("transformer attention")[0].arxiv_id == "1706.03762"
    assert arxiv.ArxivTool().search("transformer attention")
    assert not arxiv.ArxivTool().search("second query")
    assert not arxiv.ArxivTool().search("third query")
    assert timings == [(100.0, 5.0), (103.0, 5.0)]
    clock[0] = 164.0
    assert arxiv.ArxivTool().search("third query")


def test_pubmed_posts_key_in_body_and_fetches_metadata_in_one_batch(monkeypatch):
    calls = []
    monkeypatch.setattr(pubmed, "_NEXT_REQUEST_AT", 0.0)
    xml = b'''<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>12</PMID><Article>
      <ArticleTitle>Clinical <i>AI</i></ArticleTitle><Journal><JournalIssue><PubDate>
      <Year>2024</Year><Month>Feb</Month><Day>9</Day></PubDate></JournalIssue><Title>Medicine</Title></Journal>
      <Abstract><AbstractText Label="RESULTS">Sample results</AbstractText></Abstract></Article></MedlineCitation>
      <PubmedData><ArticleIdList><ArticleId IdType="doi">10.1234/test</ArticleId></ArticleIdList></PubmedData>
      </PubmedArticle></PubmedArticleSet>'''

    def open_pubmed(req, *, timeout):
        assert "fixture-key" not in req.full_url
        assert req.get_method() == "POST"
        params = parse_qs(req.data.decode())
        assert params["api_key"] == ["fixture-key"]
        calls.append(params)
        return BytesIO(b'{"esearchresult":{"idlist":["12","34"]}}' if len(calls) == 1 else xml)

    monkeypatch.setattr(pubmed.request, "urlopen", open_pubmed)
    papers = pubmed.PubMedTool("fixture-key").search(
        "clinical AI", 2, "2024-02-29", publication_date_from="2024-01-01",
    )
    assert calls[0]["mindate"] == ["2024/01/01"]
    assert calls[0]["maxdate"] == ["2024/02/29"]
    assert calls[1]["id"] == ["12,34"]
    assert [(p.title, p.abstract, p.doi, p.publication_date) for p in papers] == [
        ("Clinical AI", "RESULTS: Sample results", "10.1234/test", "2024-02-09"),
    ]


def test_acl_anthology_indexes_metadata_and_routes_only_targeted_queries(tmp_path):
    xml_dir = tmp_path / "xml"
    xml_dir.mkdir()
    xml_dir.joinpath("2024.findings.xml").write_text('''<collection id="2024.findings">
      <volume id="emnlp" ingest-date="2024-11-01"><meta><year>2024</year></meta>
      <paper id="1"><title>Retrieval grounded <i>reasoning</i></title><abstract>Mixture of experts</abstract>
      <author><first>Ada</first><last>Example</last></author><doi>10.18653/v1/example</doi>
      <pdf hash="example"/></paper></volume><volume id="acl"><meta><year>2024</year></meta>
      <paper id="2"><title>Retrieval grounded reasoning</title><pdf hash="example"/></paper>
      </volume></collection>''', encoding="utf-8")
    target = tmp_path / "index.sqlite3"
    assert build_index(xml_dir, target) == (1, 2)
    tool = AclAnthologyTool(target)
    searcher = PaperSearcher({tool.source: tool})
    plan = SearchPlan(original_query="EMNLP Findings 2024",
                      search_round=1, strategy="search", queries=[
                          SearchQuery(query="retrieval grounded reasoning", source="all", purpose="search"),
                      ])
    result = searcher.search(plan)
    assert [paper.pdf_url for paper in result.papers] == ["https://aclanthology.org/2024.findings-emnlp.1.pdf"]
    assert result.papers[0].authors == ["Ada Example"]
    assert not searcher.search(plan, publication_date_to="2023-12-31").papers
    assert not searcher.search(plan, publication_date_to="2024-10-31").papers
    assert not searcher.search(plan, publication_date_from="2025-01-01").papers
    assert searcher.search(plan, publication_date_from="2024-11-01", publication_date_to="2024-11-01").papers
    assert not searcher.search(plan.model_copy(update={"original_query": "general RAG"})).papers


def test_pubmed_default_tool_requires_config_and_medical_intent():
    bare = SearchAgentConfig()
    assert "pubmed" not in PaperSearcher(config=bare).tools
    authenticated = replace(bare, pubmed_api_key="fixture-key")
    searcher = PaperSearcher(config=authenticated)
    tool = searcher.tools["pubmed"]
    assert tool.matches("肿瘤影像的机器学习方法")
    assert not tool.matches("retrieval augmented generation for programming languages")
