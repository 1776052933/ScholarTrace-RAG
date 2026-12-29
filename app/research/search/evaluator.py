"""论文搜索结果相关性、质量与研究问题覆盖度评估。"""

import json
import logging
import math
import re
from typing import Optional

from app.research.targets import missing_targets, priority
from .config import SearchAgentConfig
from .llm_client import DeepSeekClient
from .prompts import SEARCH_EVALUATOR_PROMPT
from .schema import SearchEvaluation, SearchPlan, SearchResult


logger = logging.getLogger(__name__)


class SearchEvaluator:
    """使用 DeepSeek 评估 SearchResult，也提供确定性规则回退。"""

    def __init__(
        self,
        config: Optional[SearchAgentConfig] = None,
        llm_client: Optional[DeepSeekClient] = None,
    ) -> None:
        self.config = config or SearchAgentConfig.from_env()
        self.llm_client = llm_client

    def evaluate(self, search_result: SearchResult, search_plan: SearchPlan) -> SearchEvaluation:
        """调用 DeepSeek，从相关性、论文质量和问题覆盖度三个维度评估。"""
        client = self.llm_client or DeepSeekClient()
        self.llm_client = client
        payload = {
            "search_plan": search_plan.model_dump(mode="json"),
            "search_result": {
                "total": search_result.total,
                "query_used": search_result.query_used,
                "papers": [
                    {
                        "title": paper.title,
                        "abstract": paper.abstract[:1500],
                        "year": paper.year,
                        "venue": paper.venue,
                        "citation_count": paper.citation_count,
                        "source": paper.source,
                        "matched_queries": paper.matched_queries,
                    }
                    for paper in search_result.papers[:50]
                ],
            },
        }
        logger.info("调用 DeepSeek 评估 %d 篇论文", search_result.total)
        response = client.complete_json(
            SEARCH_EVALUATOR_PROMPT,
            json.dumps(payload, ensure_ascii=False),
            temperature=0.0,
            max_tokens=1800,
        )
        result = SearchEvaluation.model_validate(response)
        gaps = missing_targets(search_plan.original_query, search_result.papers)
        if gaps:
            result.need_refine = True
            result.coverage_score = min(result.coverage_score, len(search_plan.queries) /
                                        (len(search_plan.queries) + len(gaps)))
            result.missing_information.extend("指定论文未命中：" + g for g in gaps)
        return result

    def evaluate_with_rules(self, search_result: SearchResult, search_plan: SearchPlan) -> SearchEvaluation:
        """无需 LLM 的可解释评估，用作离线模式和异常回退。"""
        papers = search_result.papers
        gaps = missing_targets(search_plan.original_query, papers)
        missing = ["指定论文未命中：" + g for g in gaps]
        if not papers:
            return SearchEvaluation(relevance_score=0, quality_score=0, coverage_score=0,
                                    missing_information=missing or ["没有检索到论文"], need_refine=True)

        queries = {q.query.casefold(): _tokens(q.query) for q in search_plan.queries}
        covered = set()
        values = []
        for paper in papers:
            tokens = _tokens(paper.title + " " + paper.abstract)
            best = 0.0
            for query, terms in queries.items():
                overlap = len(tokens & terms)
                score = overlap / max(1, len(terms))
                if overlap >= min(2, len(terms)) and score >= self.config.relevance_threshold and terms:
                    covered.add(query)
                    best = max(best, score)
            citation = min(1.0, math.log1p(paper.citation_count or 0) / math.log(101))
            quality = 0.45 * citation + 0.25 * bool(paper.venue.strip()) + 0.30 * min(1, len(paper.abstract) / 500)
            if priority(search_plan.original_query, paper):
                best = 1.0
            values.append((best, quality))
        # Evaluate the useful head, not the volume of unrelated long-tail hits.
        limit = max(1, self.config.min_relevant_papers)
        head = sorted(values, reverse=True)[:limit]
        relevant = [v for v in head if v[0] > 0]
        relevance_score = sum(v[0] for v in head) / len(head)
        quality_score = sum(v[1] for v in relevant) / max(1, len(relevant))
        coverage_score = len(covered) / (len(queries) + len(gaps))
        # A pure identifier or exact title lookup needs only that paper.
        exact = not gaps and any(priority(search_plan.original_query, p) and
            (search_plan.original_query.strip(' “”"《》').casefold() == p.title.casefold()
             or not _tokens(re.sub(r"(?i)https?://|arxiv|doi|abs|org|pdf|10\.\d{4,9}/\S+", "", search_plan.original_query)))
            for p in papers)
        if exact:
            return SearchEvaluation(relevance_score=1, quality_score=round(quality_score, 4),
                                    coverage_score=1, missing_information=[], need_refine=False)
        if len(relevant) < limit:
            missing.append("相关论文数量不足")
        if quality_score < self.config.quality_threshold:
            missing.append("相关论文的来源、引用或摘要信息不足")
        if coverage_score < self.config.coverage_threshold:
            missing.extend("未覆盖的研究方向：" + q.query for q in search_plan.queries
                           if q.query.casefold() not in covered)
        return SearchEvaluation(relevance_score=round(relevance_score, 4),
                                quality_score=round(quality_score, 4),
                                coverage_score=round(coverage_score, 4),
                                missing_information=list(dict.fromkeys(missing)), need_refine=bool(missing))


def _tokens(text: str) -> set[str]:
    english = re.findall(r"[a-z][a-z0-9]+", text.casefold())
    chinese = [word[i:i+2] for word in re.findall(r"[\u4e00-\u9fff]{2,}", text)
               for i in range(len(word)-1)]
    stop = {"and", "the", "for", "with", "from", "using", "study", "paper", "papers", "论文", "研究", "查找", "关于"}
    return {token for token in [*english, *chinese] if token not in stop}

