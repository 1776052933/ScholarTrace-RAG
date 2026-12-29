"""Bounded LangGraph retrieval for evidence across selected papers."""
from __future__ import annotations

import os
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from observability.tracing import trace_span
from rag_reader.schema import DocumentChunk
from .retrieval_policy import evidence_limit, paired_questions
from rag_reader.langchain_retriever import ScopedPaperRetriever, to_chunk


def supplemental_passages(retriever, paper_id, query, initial, *, top_k, config=None):
    """Return up to three new passages without reordering the original evidence."""
    seen_ids = {part.chunk_id for part in initial}
    seen_text = {" ".join(part.text.split()) for part in initial}
    scoped = ScopedPaperRetriever(backend=retriever, paper_ids=(paper_id,), top_k=top_k + 3)
    extra = []
    for doc in scoped.invoke(query, config=config):
        chunk = to_chunk(doc)
        text = " ".join(chunk.text.split())
        if chunk.chunk_id in seen_ids or text in seen_text:
            continue
        extra.append(chunk)
        seen_ids.add(chunk.chunk_id)
        seen_text.add(text)
        if len(extra) == 3:
            break
    return extra


class EvidenceState(TypedDict, total=False):
    paper_ids: list[str]
    question: str
    top_k: int
    chunks: list[dict[str, Any]]
    missing_ids: list[str]
    absent_ids: list[str]
    rounds: int
    sufficient: bool
    stop_reason: str


class EvidenceGraph:
    """Expand retrieval when the global Top-K underrepresents selected papers.

    Coverage is a deterministic gate, not a claim that passages support an answer.
    The answer model must still decide whether the retrieved text is sufficient.
    """

    def __init__(self, retriever: Any, *, top_k: int = 5,
                 strategy: str | None = None, max_chunks: int | None = None,
                 max_expansions: int | None = None) -> None:
        self.retriever = retriever
        self.top_k = top_k
        self.strategy = strategy or os.getenv("RAG_EVIDENCE_STRATEGY", "coverage")
        if self.strategy not in {"coverage", "balanced"}:
            raise ValueError("RAG_EVIDENCE_STRATEGY must be coverage or balanced")
        self.max_chunks = int(max_chunks if max_chunks is not None else
                              os.getenv("RAG_EVIDENCE_MAX_CHUNKS", "10"))
        if self.max_chunks < 2:
            raise ValueError("RAG_EVIDENCE_MAX_CHUNKS must be at least 2")
        configured = int(os.getenv("RAG_EVIDENCE_MAX_EXPANSIONS", "1")) if max_expansions is None else max_expansions
        self.max_expansions = min(2, max(0, configured))
        graph = StateGraph(EvidenceState)
        for name, action in (
            ("retrieve", self._retrieve), ("assess", self._assess),
            ("expand", self._expand), ("finish", self._finish),
        ):
            def traced(state: EvidenceState, *, _name=name, _action=action):
                with trace_span(f"rag.evidence.{_name}",
                                input={"paper_ids": state["paper_ids"], "round": state["rounds"]}) as span:
                    result = _action(state)
                    span.update(output={"chunk_count": len(result.get("chunks", state.get("chunks", [])))})
                    return result
            graph.add_node(name, traced)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "assess")
        graph.add_conditional_edges("assess", self._route, {"expand": "expand", "finish": "finish"})
        graph.add_edge("expand", "assess")
        graph.add_edge("finish", END)
        self.graph = graph.compile()

    def run(self, paper_ids: list[str], question: str, *, config=None) -> tuple[list[DocumentChunk], dict[str, Any]]:
        with trace_span("rag.evidence_graph", input={"paper_ids": paper_ids}) as span:
            state = self.graph.invoke({
                "paper_ids": paper_ids, "question": question, "top_k": self.top_k,
                "chunks": [], "missing_ids": [], "rounds": 0,
            }, config=config)
            span.update(output={"chunk_count": len(state["chunks"]),
                                "expansions": state["rounds"],
                                "stop_reason": state["stop_reason"]})
        chunks = [DocumentChunk.model_validate(item) for item in state["chunks"]]
        return chunks, {
            "sufficient": state["sufficient"], "stop_reason": state["stop_reason"],
            "expansions": state["rounds"], "missing_paper_ids": state["missing_ids"],
            "absent_paper_ids": state["absent_ids"],
            "chunk_count": len(chunks),
        }

    def _retrieve_chunks(self, ids, question, top_k):
        retriever = ScopedPaperRetriever(backend=self.retriever, paper_ids=tuple(ids), top_k=top_k)
        return [to_chunk(document) for document in retriever.invoke(question)]

    def _retrieve_each(self, ids: list[str], question: str, top_k: int) -> dict[str, list[DocumentChunk]]:
        batch = getattr(self.retriever, "retrieve_per_paper", None)
        if callable(batch):
            found = batch(ids, question, top_k=top_k, max_workers=3)
            if set(found) != set(ids) or any(chunk.paper_id != paper_id
                                              for paper_id in ids for chunk in found[paper_id]):
                raise ValueError("per-paper retrieval returned an invalid paper scope")
            return found
        return {paper_id: self._retrieve_chunks([paper_id], question, top_k) for paper_id in ids}

    def _retrieve(self, state: EvidenceState) -> dict[str, Any]:
        ids = state["paper_ids"]
        if self.strategy == "balanced" and len(ids) > 1:
            if self.max_chunks < 2 * len(ids):
                raise ValueError("balanced evidence budget requires two chunks per selected paper")
            pair = paired_questions(state["question"]) if len(ids) == 2 else None
            per_paper = min(5 if pair else evidence_limit(state["question"]), self.max_chunks // len(ids))
            chunks = []
            seen = set()
            if pair:
                per_paper_chunks = {pid: self._retrieve_each([pid], q, per_paper)[pid]
                                    for pid, q in zip(ids, pair)}
            else:
                per_paper_chunks = self._retrieve_each(ids, state["question"], per_paper)
            for paper_id in ids:
                for chunk in per_paper_chunks[paper_id]:
                    if chunk.chunk_id not in seen:
                        chunks.append(chunk)
                        seen.add(chunk.chunk_id)
            return {"chunks": [chunk.model_dump(mode="json") for chunk in chunks]}
        found = self._retrieve_chunks(ids, state["question"], state["top_k"])
        return {"chunks": [chunk.model_dump(mode="json") for chunk in found]}

    @staticmethod
    def _assess(state: EvidenceState) -> dict[str, Any]:
        counts = {paper_id: 0 for paper_id in state["paper_ids"]}
        for chunk in state["chunks"]:
            if chunk["paper_id"] in counts:
                counts[chunk["paper_id"]] += 1
        # Two passages per paper reduce the chance of comparing one isolated line.
        missing = [paper_id for paper_id, count in counts.items() if count < 2]
        absent = [paper_id for paper_id, count in counts.items() if count == 0]
        return {"missing_ids": missing, "absent_ids": absent, "sufficient": not missing}

    def _route(self, state: EvidenceState) -> str:
        return "expand" if state["missing_ids"] and state["rounds"] < self.max_expansions else "finish"

    def _expand(self, state: EvidenceState) -> dict[str, Any]:
        chunks = [DocumentChunk.model_validate(item) for item in state["chunks"]]
        seen = {chunk.chunk_id for chunk in chunks}
        limit = min(8, max(2, state["top_k"] + 2 * (state["rounds"] + 1)))
        if len(state["paper_ids"]) == 1:
            paper_id = state["paper_ids"][0]
            per_paper_chunks = {paper_id: self._retrieve_chunks([paper_id], state["question"], limit)}
        else:
            pair = paired_questions(state["question"]) if len(state["paper_ids"]) == 2 else None
            if pair:
                per_paper_chunks = {pid: self._retrieve_each([pid], question, limit)[pid]
                                    for pid, question in zip(state["paper_ids"], pair)
                                    if pid in state["missing_ids"]}
            else:
                per_paper_chunks = self._retrieve_each(state["missing_ids"], state["question"], limit)
        for paper_id in state["missing_ids"]:
            needed = 2 - sum(chunk.paper_id == paper_id for chunk in chunks)
            for chunk in per_paper_chunks[paper_id]:
                if chunk.chunk_id not in seen:
                    chunks.append(chunk)
                    seen.add(chunk.chunk_id)
                    needed -= 1
                    if needed <= 0:
                        break
        return {"chunks": [chunk.model_dump(mode="json") for chunk in chunks],
                "rounds": state["rounds"] + 1}

    @staticmethod
    def _finish(state: EvidenceState) -> dict[str, Any]:
        reason = "covered" if state["sufficient"] else (
            "no_evidence" if not state["chunks"] else "expansion_limit"
        )
        return {"stop_reason": reason}
