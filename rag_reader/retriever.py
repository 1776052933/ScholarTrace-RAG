"""Retrieve paper passages with optional Milvus hybrid search and cross-encoder."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable, List, Mapping, Optional

from .embedding import EmbeddingModel, embedding_fingerprint
from .evidence_selection import select_ranked_evidence
from .schema import DocumentChunk
from .vector_store import VectorStore
from .provenance import answer_candidates, comparison_candidates, needs_paper_body, source_role


class PaperRetriever:
    def __init__(
        self,
        embedding_model: Optional[EmbeddingModel] = None,
        vector_store: Optional[VectorStore] = None,
        *,
        default_top_k: int = 5,
        retrieval_mode: str = "dense",
        candidate_k: int = 50,
        search_depth: int | None = None,
        single_paper_limits: tuple[int, int] | None = None,
        quick_comparison: bool = False,
        reranker: Any = None,
    ) -> None:
        if isinstance(default_top_k, bool) or not isinstance(default_top_k, int) or default_top_k <= 0:
            raise ValueError("default_top_k must be a positive integer")
        if isinstance(candidate_k, bool) or not isinstance(candidate_k, int) or candidate_k <= 0:
            raise ValueError("candidate_k must be a positive integer")
        if search_depth is not None and (isinstance(search_depth, bool) or
                                         not isinstance(search_depth, int) or search_depth <= 0):
            raise ValueError("search_depth must be a positive integer")
        if retrieval_mode not in {"dense", "bm25", "hybrid"}:
            raise ValueError("invalid retrieval mode")
        self.embedding_model = embedding_model or EmbeddingModel()
        self.vector_store = vector_store or VectorStore()
        self.default_top_k = default_top_k
        self.retrieval_mode = retrieval_mode
        self.candidate_k = candidate_k
        self.search_depth = search_depth if search_depth is not None else candidate_k * 2
        self.single_paper_limits = single_paper_limits
        self.reranker = reranker
        self.quick_comparison = quick_comparison

    def _search(
        self, question: str, vector: list[float] | None, *, top_k: int,
        paper_id: str | None = None, paper_ids: list[str] | None = None, single_paper: bool = False,
    ) -> list[dict[str, Any]]:
        search_depth, candidate_k = self.search_depth, self.candidate_k
        if single_paper and self.single_paper_limits is not None:
            search_depth, candidate_k = self.single_paper_limits
        candidate_limit = max(top_k, candidate_k) if self.reranker else top_k
        if getattr(self.vector_store, "supports_hybrid", False):
            return self.vector_store.search(
                vector, top_k=candidate_limit, paper_id=paper_id,
                paper_ids=paper_ids, query_text=question,
                mode=self.retrieval_mode, candidate_k=max(candidate_limit, search_depth),
            )
        if paper_ids is not None:
            merged = []
            for item in paper_ids:
                merged.extend(self.vector_store.search(vector, top_k=candidate_limit, paper_id=item))
            merged.sort(key=lambda row: float(row.get("score") or 0.0), reverse=True)
            seen = set()
            unique = []
            for row in merged:
                chunk_id = row.get("chunk_id")
                if chunk_id and chunk_id not in seen:
                    seen.add(chunk_id)
                    unique.append(row)
                if len(unique) >= candidate_limit:
                    break
            return unique
        return self.vector_store.search(vector, top_k=candidate_limit, paper_id=paper_id)

    def _retrieve(
        self, question: str, limit: int, *,
        paper_id: str | None = None, paper_ids: list[str] | None = None,
    ) -> list[DocumentChunk]:
        vector = self._query_vector(question)
        single_paper = paper_id is not None
        results = self._search(question, vector, top_k=limit, paper_id=paper_id, paper_ids=paper_ids,
                               single_paper=single_paper)
        results = self._body_candidates(question, results, paper_id=paper_id, top_k=limit,
                                        single_paper=single_paper)
        if self.reranker is not None:
            if single_paper and results:
                ranked = self.reranker.rerank(question, results, top_k=len(results))
                results = select_ranked_evidence(question, ranked, limit)
            else:
                results = self.reranker.rerank(question, results, top_k=limit)
        return _chunks(results[:limit], fallback_paper_id=paper_id)

    def _body_candidates(self, question: str, results: list[dict[str, Any]], *,
                         paper_id: str | None, top_k: int, single_paper: bool = False) -> list[dict[str, Any]]:
        accepted = answer_candidates(question, results)
        if (paper_id is None or not needs_paper_body(question) or len(accepted) >= 2):
            return accepted
        # Older PDF indexes may rank many bibliography entries above the paper's
        # own abstract. One bounded paper-scoped search recovers body evidence.
        focus = "What is the main research task and contribution of this paper?"
        extra = self._search(focus, self._query_vector(focus), top_k=max(top_k, 5), paper_id=paper_id,
                             single_paper=single_paper)
        seen = {row.get("chunk_id") for row in accepted}
        for row in answer_candidates(question, extra):
            if row.get("chunk_id") not in seen:
                accepted.append(row)
                seen.add(row.get("chunk_id"))
        return accepted

    def _query_vector(self, question: str) -> list[float] | None:
        if getattr(self.vector_store, "supports_hybrid", False) and self.retrieval_mode == "bm25":
            self.vector_store.prepare_bm25()
            return None
        embed = getattr(self.embedding_model, "embed_query", None) or self.embedding_model.embed
        vector = embed(question)
        if hasattr(self.vector_store, "ensure_embedding_compatible"):
            self.vector_store.ensure_embedding_compatible(
                embedding_fingerprint(self.embedding_model), len(vector)
            )
        return vector

    def retrieve_per_paper(self, paper_ids: Iterable[str], question: str, *,
                           top_k: Optional[int] = None, max_workers: int = 3) -> dict[str, List[DocumentChunk]]:
        """Embed once, overlap bounded Milvus queries, then rerank in input order."""
        ids = _paper_ids(paper_ids)
        if not ids:
            return {}
        question = _question(question)
        limit = _top_k(top_k, self.default_top_k)
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        vector = self._query_vector(question)
        # Balanced first pass requests at most three passages per paper. The graph
        # requests more on expansion, restoring the wider budget for missing papers.
        compact = self.quick_comparison and limit <= 3
        if len(ids) == 1 or not getattr(self.vector_store, "supports_hybrid", False):
            batches = [self._search(question, vector, top_k=limit, paper_id=paper_id,
                                    single_paper=compact) for paper_id in ids]
        else:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(ids)),
                                    thread_name_prefix="paper-evidence") as executor:
                futures = [executor.submit(self._search, question, vector, top_k=limit,
                                           paper_id=paper_id, single_paper=compact) for paper_id in ids]
                batches = [future.result() for future in futures]
        output = {}
        for paper_id, results in zip(ids, batches):
            results = self._body_candidates(question, results, paper_id=paper_id, top_k=limit,
                                            single_paper=compact)
            if self.reranker is not None:
                results = self.reranker.rerank(question, results,
                                               top_k=max(limit, len(results)) if self.quick_comparison else limit)
            if self.quick_comparison:
                results = comparison_candidates(question, results, limit)
            chunks = _chunks(results[:limit], fallback_paper_id=paper_id)
            if any(chunk.paper_id != paper_id for chunk in chunks):
                raise ValueError("retriever returned evidence outside the selected paper scope")
            output[paper_id] = chunks
        return output

    def retrieve(
        self, paper_id: Optional[str], question: str, *, top_k: Optional[int] = None
    ) -> List[DocumentChunk]:
        question = _question(question)
        limit = _top_k(top_k, self.default_top_k)
        if paper_id is not None:
            paper_id = paper_id.strip()
            if not paper_id:
                raise ValueError("paper_id must not be empty")
        return self._retrieve(question, limit, paper_id=paper_id)

    def retrieve_multiple(
        self, paper_ids: Iterable[str], question: str, *, top_k: Optional[int] = None
    ) -> List[DocumentChunk]:
        question = _question(question)
        limit = _top_k(top_k, self.default_top_k)
        ids = _paper_ids(paper_ids)
        if not ids:
            return []
        return self._retrieve(question, limit, paper_ids=ids)

    def retrieve_all(self, question: str, *, top_k: Optional[int] = None) -> List[DocumentChunk]:
        return self.retrieve(None, question, top_k=top_k)

    def search(
        self, question: str, *, paper_id: Optional[str] = None, top_k: Optional[int] = None
    ) -> List[DocumentChunk]:
        return self.retrieve(paper_id, question, top_k=top_k)


def _chunks(
    results: Iterable[Mapping[str, Any]], *, fallback_paper_id: Optional[str] = None
) -> List[DocumentChunk]:
    chunks = []
    for result in results:
        metadata = dict(result.get("metadata") or {})
        paper_id = str(metadata.get("paper_id") or fallback_paper_id or "").strip()
        chunk_id = str(result.get("chunk_id") or "").strip()
        text = str(result.get("text") or "").strip()
        if not paper_id or not chunk_id or not text:
            continue
        page = metadata.get("page")
        section = str(metadata.get("section") or "")
        role = source_role(text, metadata)
        metadata["evidence_role"] = role
        if role == "bibliography":
            metadata.setdefault("source_section", section)
            section = "References"
            metadata["section"] = section
        metadata["paper_id"] = paper_id
        metadata["retrieval_score"] = float(result.get("score") or 0.0)
        metadata["distance"] = float(result.get("distance") or 0.0)
        chunks.append(DocumentChunk(
            chunk_id=chunk_id, paper_id=paper_id, text=text,
            page=page, section=section, metadata=metadata,
        ))
    return chunks


def _question(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("question must be a string")
    value = value.strip()
    if not value:
        raise ValueError("question must not be empty")
    return value


def _top_k(value: Optional[int], default: int) -> int:
    result = default if value is None else value
    if isinstance(result, bool) or not isinstance(result, int) or result <= 0:
        raise ValueError("top_k must be a positive integer")
    return result


def _paper_ids(values: Iterable[str]) -> List[str]:
    if isinstance(values, (str, bytes)):
        values = [str(values)]
    result, seen = [], set()
    for raw in values:
        if not isinstance(raw, str):
            raise TypeError("paper_ids must contain only strings")
        value = raw.strip()
        if value and value not in seen:
            result.append(value)
            seen.add(value)
    return result
