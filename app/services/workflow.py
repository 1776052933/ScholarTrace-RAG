"""Rank academic search candidates before the user selects papers for ingestion."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional

from app.config import ModelSettings
from app.workflows.contracts import _elapsed, _optional_iso_date, _required_text
from app.research.decomposition.pipeline import QueryDecompositionPipeline
from app.research.understanding.pipeline import QueryUnderstandingPipeline
from app.research.ranking.pipeline import RankingAgent
from app.research.search.citation_tracker import CitationTracker
from app.research.search.config import search_api_keys
from app.research.search.pipeline import SearchAgent


class WorkflowCancelled(RuntimeError):
    """Raised when a persisted M2 job is cancelled between workflow stages."""


class AutoPaperWorkflow:
    """组织论文检索和排序。

    所有组件都支持注入，既便于测试，也允许后续替换某个 Agent 而不修改主流程。
    """

    def __init__(
        self,
        query_understanding: Optional[Any] = None,
        query_decomposition: Optional[Any] = None,
        search_agent: Optional[Any] = None,
        ranking_agent: Optional[Any] = None,
        *,
        use_query_llm: bool = True,
        max_search_rounds: int = 3,
        checkpoint_path: str | Path = "./data/search_graph.sqlite3",
        citation_tracker: Optional[Any] = None,
        enable_citation_tracking: bool = True,
        model_settings: Optional[ModelSettings] = None,
        search_model_settings: Optional[ModelSettings] = None,
    ) -> None:
        if (
            isinstance(max_search_rounds, bool)
            or not isinstance(max_search_rounds, int)
            or max_search_rounds < 1
        ):
            raise ValueError("max_search_rounds must be a positive integer")

        _configure_project_api_keys()
        search_model = search_model_settings or model_settings
        if search_model is not None and search_model.api_key.get_secret_value():
            provider = search_model.client_kwargs()
            if query_understanding is None and use_query_llm:
                from app.research.understanding.llm_client import DeepSeekClient as UnderstandingClient
                query_understanding = QueryUnderstandingPipeline(
                    llm_client=UnderstandingClient(**provider, timeout_seconds=search_model.timeout_seconds),
                    use_llm=True,
                    fallback_to_rules=True,
                )
            if query_decomposition is None and use_query_llm:
                from app.research.decomposition.llm_client import DeepSeekClient as DecompositionClient
                query_decomposition = QueryDecompositionPipeline(
                    llm_client=DecompositionClient(**provider, timeout_seconds=search_model.timeout_seconds),
                    use_llm=True,
                    fallback_to_rules=True,
                )
            if search_agent is None:
                from app.research.search.config import SearchAgentConfig
                from app.research.search.evaluator import SearchEvaluator
                from app.research.search.llm_client import DeepSeekClient as SearchClient
                from app.research.search.planner import SearchPlanner
                from app.research.search.reflector import SearchReflector
                search_config = SearchAgentConfig.from_env()
                search_client = SearchClient(**provider, timeout_seconds=search_model.timeout_seconds)
                search_agent = SearchAgent(
                    config=search_config,
                    max_round=max_search_rounds,
                    planner=SearchPlanner(search_config, llm_client=search_client),
                    evaluator=SearchEvaluator(search_config, llm_client=search_client),
                    reflector=SearchReflector(llm_client=search_client, use_llm=search_config.use_llm),
                )
            if ranking_agent is None:
                from app.research.ranking.cache import EvaluationCache
                from app.research.ranking.evaluator import PaperEvaluator
                from app.research.ranking.llm_client import DeepSeekClient as RankingClient
                ranking_agent = RankingAgent(evaluator=PaperEvaluator(
                    llm_client=RankingClient(**provider, timeout=search_model.timeout_seconds),
                    cache=EvaluationCache(),
                ))
        self.query_understanding = query_understanding or QueryUnderstandingPipeline(
            use_llm=use_query_llm,
            fallback_to_rules=True,
        )
        self.query_decomposition = query_decomposition or QueryDecompositionPipeline(
            use_llm=use_query_llm,
            fallback_to_rules=True,
        )
        self.search_agent = search_agent or SearchAgent(max_round=max_search_rounds)
        if isinstance(self.search_agent, SearchAgent):
            from app.workflows.search import GraphSearchAgent
            self.search_agent = GraphSearchAgent(
                self.search_agent,
                checkpoint_path=checkpoint_path,
            )
        self.ranking_agent = ranking_agent or RankingAgent()
        self.citation_tracker = citation_tracker
        if self.citation_tracker is None and enable_citation_tracking:
            self.citation_tracker = CitationTracker(
                embedding_model=getattr(self.ranking_agent, "embedding_model", None),
            )

    def run(
        self,
        query: str,
        *,
        publication_date_from: Optional[str] = None,
        publication_date_to: Optional[str] = None,
        should_cancel: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """返回排好序的候选论文，入库由用户另行提交。"""
        from app.workflows.discovery import DiscoveryGraph

        query = _required_text(query, "query")
        publication_date_from = _optional_iso_date(publication_date_from)
        publication_date_to = _optional_iso_date(publication_date_to)
        if publication_date_from:
            publication_date_to = publication_date_to or date.today().isoformat()
            if publication_date_from > publication_date_to:
                raise ValueError("起始日期不能晚于截止日期")

        def check_cancel() -> None:
            if should_cancel is not None and should_cancel():
                raise WorkflowCancelled("research job was cancelled")

        check_cancel()
        started = perf_counter()
        discovery = DiscoveryGraph(self, check_cancel).invoke(
            query, publication_date_to, publication_date_from=publication_date_from,
        )
        return {
            "status": "completed",
            "query": query,
            "elapsed_seconds": _elapsed(started),
            "stages": discovery["stages"],
        }


def _configure_project_api_keys() -> None:
    """将项目 Key Manager 中的密钥映射到各模块统一使用的环境变量。"""
    try:
        from API_key.key_manager import key_get
    except ImportError:
        return
    keys = search_api_keys()
    for service in ("serpapi", "openalex"):
        if keys[service]:
            os.environ[f"{service.upper()}_API_KEY"] = keys[service]
    if not os.getenv("DEEPSEEK_API_KEY"):
        try:
            value = str(key_get("deepseek") or "").strip()
        except (OSError, RuntimeError, TypeError, ValueError):
            return
        if value:
            os.environ["DEEPSEEK_API_KEY"] = value
