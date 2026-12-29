from types import SimpleNamespace
from unittest.mock import Mock

from app.research.ranking.pipeline import RankingAgent
from app.research.ranking.schema import Paper
from app.research.search.config import SearchAgentConfig
from app.research.search.evaluator import SearchEvaluator
from app.research.search.planner import SearchPlanner
from app.research.search.reflector import SearchReflector
from app.research.search.schema import PaperMetadata, SearchInput, SearchResult
from app.research.targets import priority
from rag_reader.retrieval_policy import focus_history, needs_supplement, evidence_limit, retain_anchor
from rag_reader.support_gate import unsupported_measure


def evaluate(original, query, title, **kwargs):
    plan = SearchPlanner(SearchAgentConfig()).plan(SearchInput(
        original_query=original, sub_queries=[{"query": query}]), 1)
    papers = [PaperMetadata(title=title, source="arxiv", **kwargs)]
    result = SearchResult(total=1, query_used=query, papers=papers)
    return plan, result, SearchEvaluator(SearchAgentConfig()).evaluate_with_rules(result, plan)


def test_identifier_lookup_first_pass_and_missing_override():
    plan, result, ev = evaluate("arXiv:1706.03762", "attention transformer", "Attention Transformer")
    assert plan.queries[0].query == "1706.03762"
    assert ev.need_refine and ev.coverage_score < 1
    model = Mock()
    retry = SearchReflector(model).reflect(plan, result, ev)
    assert retry.queries[0].query == "arXiv:1706.03762"
    model.complete_json.assert_not_called()
    _, _, hit = evaluate("arXiv:1706.03762", "attention", "Attention", arxiv_id="1706.03762v3")
    assert not hit.need_refine and hit.coverage_score == 1


def test_generic_overlap_and_quality_are_distinct():
    _, _, low = evaluate("medical image segmentation", "medical image segmentation", "Image display")
    assert low.coverage_score == 0
    plan, result, ev = evaluate("image segmentation survey", "image segmentation", "Image Segmentation Methods")
    assert ev.coverage_score == 1 and ev.need_refine
    assert SearchReflector().reflect(plan, result, ev)


def test_exact_targets_survive_model_demotion_and_dedup():
    model = SimpleNamespace(encode_query=lambda _: [1, 0], encode_paper=lambda title, _: (
        [1, 0] if title == "Unrelated" else [0, 1]))
    judge = SimpleNamespace(evaluate_batch=lambda _, papers: [
        {"method_match": 0, "task_match": 0, "relevance_score": 0} for p in papers])
    agent = RankingAgent(embedding_model=model, evaluator=judge, llm_candidate_min=1, llm_candidate_max=1)
    exact = Paper(paper_id="target", title="Attention Is All You Need", doi="10.1234/xyz")
    other = Paper(paper_id="other", title="Unrelated", citation_count=500)
    result = agent.run(dict(original_query="请查 DOI:10.1234/XYZ。", research_intent="test"),
                       [other, exact.model_copy(update={"paper_id":"copy", "doi":None}), exact])
    assert result.papers[0].paper_id == "target" and agent.last_llm_evaluated_ids == {"target"}
    assert priority("请查《Attention Is All You Need》", exact)
    assert not priority("10.1234/xyz2", exact)


def test_entity_focus_does_not_merge_turns():
    hist = [{"role": r, "content": s} for r,s in [
        ("user","编码过程是什么？"), ("assistant","采用 SpanBERT，见表 2。"),
        ("user","训练过程是什么？"), ("assistant","用的是 AdamW，见表 3。")]]
    assert focus_history("表2中的结论？", hist) == hist[:2]
    assert focus_history("表20呢？", hist) == hist
    assert focus_history("编码和训练的区别？", hist) == hist
    assert "SpanBERT" in retain_anchor("这个方法的 F1 呢？", "模型如何？", hist[:2])
    assert "F1" in retain_anchor("这个方法的 F1 呢？", "模型如何？", hist[:2])


def test_explicit_comparison_queries():
    from rag_reader.retrieval_policy import paired_questions
    assert paired_questions("Paper A: How many layers? Paper B: Which corpus?") == ("How many layers?", "Which corpus?")
    assert paired_questions("论文A：用了什么方法？论文B：用了哪些数据？") == ("用了什么方法？","用了哪些数据？")
    assert not paired_questions("比较论文 A 和 B 的数据集")
    assert not paired_questions("A: method B: benchmark")


def test_adaptive_cost_and_attribution():
    assert not needs_supplement("How many layers?", ["We use 10 layers.", "Results"])
    assert needs_supplement("How many layers?", ["Many layers", "Results"])
    assert needs_supplement("分别用了哪些数据集？", ["Dataset A", "B"])
    assert evidence_limit("比较两篇的数据集") == 5
    cites = [SimpleNamespace(paper_id="x", excerpt="Time: 12 ms"),
             SimpleNamespace(paper_id="y", excerpt="Time: 14 ms")]
    assert unsupported_measure("耗时12秒", cites)
    assert unsupported_measure("A: 14毫秒。B: 12毫秒", cites, ["x","y"])
    assert not unsupported_measure("A: 12毫秒。B: 14毫秒", cites, ["x","y"])


def test_paired_answers_isolate_sources_and_do_not_repeat_deltas():
    import json
    from rag_reader.qa import PaperQA
    from rag_reader.schema import DocumentChunk

    class Retriever:
        def retrieve_per_paper(self, ids, question, **opts):
            assert len(ids) == 1 and opts["top_k"] == 5
            pid = ids[0]
            assert question == ("How many layers?" if pid == "a" else "Which corpus?")
            return {pid: [DocumentChunk(chunk_id=pid+str(i), paper_id=pid,
                                        text="Ten layers." if pid == "a" else "News.", page=1)
                          for i in (1, 2)]}

    class Model:
        model = "test"
        def chat(self, messages, **kwargs):
            data = json.loads(messages[-1]["content"])
            assert {c["paper_id"] for c in data["chunks"]} == {data["paper_id"]}
            # B attempts to cite A. It must not be published as supported.
            return json.dumps(dict(answer="Ten layers.", sources=["a1"], confidence=1.0))

        def stream_chat(self, messages, **kwargs):
            yield self.chat(messages, **kwargs)

    events = list(PaperQA(Retriever(), Model(), evidence_strategy="balanced").stream(
        ["a", "b"], "Paper A: How many layers? Paper B: Which corpus?"))
    answer = events[-1]["data"]
    assert answer["sources"] == ["a1"]
    assert answer["answer"] == "A: Ten layers.\n\nB: Insufficient cited evidence for this paper."
    assert "".join(e["data"]["text"] for e in events if e["event"] == "delta") == answer["answer"]


def test_unsupported_measure_is_never_streamed():
    import json
    from rag_reader.qa import PaperQA
    from rag_reader.schema import DocumentChunk

    class Model:
        model = "test"
        def chat(self, messages, **kwargs):
            return json.dumps(dict(answer="耗时12秒", sources=["a1"], confidence=0.99))

        def stream_chat(self, messages, **kwargs):
            yield self.chat(messages, **kwargs)

    retriever = SimpleNamespace(retrieve=lambda *args, **kwargs: [
        DocumentChunk(chunk_id="a"+str(i), paper_id="a", text="Time: 12 ms", page=1) for i in (1,2)])
    events = list(PaperQA(retriever, Model()).stream(["a"], "耗时多少？"))
    assert "12秒" not in str(events)
    assert events[-1]["data"]["confidence"] == 0


def test_explicit_metrics_counts_and_cross_paper_assignment():
    from rag_reader.retrieval_policy import paired_questions
    cites = [SimpleNamespace(paper_id="a", excerpt="Accuracy 91%. F1 85%. We used 1,000 samples."),
             SimpleNamespace(paper_id="b", excerpt="F1-score: 91%.")]
    assert unsupported_measure("F1 为 91%", cites[:1])
    assert unsupported_measure("F1 为 91%", [SimpleNamespace(paper_id="a", excerpt="Accuracy 91% F1 85%")])
    assert unsupported_measure("样本数为 900", cites)
    assert not unsupported_measure("样本量为1000，准确率91%，F1 为 85%。", cites[:1])
    assert unsupported_measure("论文 A：F1 为 91%。论文 B：F1 为 85%。", cites, ["a", "b"])
    assert not unsupported_measure("A: F1 85%\nB: F1 91%", cites, ["a", "b"])
    assert paired_questions("两篇论文分别用了哪些数据集？") == ("这篇论文用了哪些数据集？",)*2
    assert not paired_questions("两篇论文分别有哪些不同？")


def test_one_missing_paper_keeps_supported_half():
    import json
    from rag_reader.qa import PaperQA
    from rag_reader.schema import DocumentChunk

    class Retriever:
        def retrieve_per_paper(self, ids, question, **opts):
            assert question == "这篇论文用了哪些数据集？"
            return {pid: [] if pid == "b" else [
                DocumentChunk(chunk_id=f"a{i}", paper_id="a", text="Dataset: News.", page=1) for i in (1, 2)
            ] for pid in ids}

    class Model:
        model = "test"
        def stream_chat(self, messages, **kwargs):
            assert json.loads(messages[-1]["content"])["paper_id"] == "a"
            yield json.dumps(dict(answer="News", sources=["a1"], confidence=1.0))

    events = list(PaperQA(Retriever(), Model(), evidence_strategy="balanced").stream(
        ["a", "b"], "两篇论文分别用了哪些数据集？"))
    assert events[-1]["data"]["sources"] == ["a1"]
    assert "A: News" in events[-1]["data"]["answer"]
    assert "B: 该篇缺少" in events[-1]["data"]["answer"]
