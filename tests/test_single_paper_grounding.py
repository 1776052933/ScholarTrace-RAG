
"""Regression cases for a bounded, quote-grounded single-paper answer."""
import json
from types import SimpleNamespace as NS

from app.config import ModelSettings
from rag_reader.llm_client import DeepSeekClient
from rag_reader.qa import PaperQA
from rag_reader.schema import DocumentChunk


def chunk(name, text, section="Experiments"):
    return DocumentChunk(paper_id="p", chunk_id=name, text=text, section=section, page=2)


def claim(text, cid, quote):
    return {"text": text, "evidence": [{"id": cid, "quote": quote}]}


def draft(*claims, status="complete", terms=""):
    return {"status": status, "claims": list(claims), "search_terms": terms}


class Retriever:
    def __init__(self, first, extra=()):
        self.first, self.extra = first, extra
        self.calls = []

    def retrieve(self, paper_id, question, *, top_k):
        self.calls.append((paper_id, question))
        return list(self.first if len(self.calls) == 1 else self.extra)[:top_k]


class Model:
    model = "fixture-deepseek"

    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def chat(self, messages, **opts):
        self.calls.append(json.loads(messages[-1]["content"]))
        return json.dumps(next(self.outputs), ensure_ascii=False)

    def stream_chat(self, messages, **opts):
        raw = self.chat(messages, **opts)
        yield raw[:len(raw) // 2]
        yield raw[len(raw) // 2:]


def run(retriever, model, query):
    qa = PaperQA(retriever, model, grounded_single_paper=True)
    return list(qa.stream(["p"], query))


def test_retrieval_only_supplement_keeps_the_direct_answer_and_initial_order():
    first = chunk("first", "The paper studies classification.")
    second = chunk("second", "The training process uses an encoder.")
    additional = chunk("answer", "We used an English Wikipedia corpus for training.")
    retriever = Retriever([first, second], [second, first, additional])
    model = Model({"question": "Which dataset?", "answer": "English Wikipedia.",
                   "sources": ["answer"], "confidence": 0.8})
    qa = PaperQA(retriever, model, single_paper_supplement=True)
    events = list(qa.stream(["p"], "Which dataset?"))
    assert len(retriever.calls) == 2 and all(paper_id == "p" for paper_id, _ in retriever.calls)
    assert len(model.calls) == 1
    assert [c["chunk_id"] for c in model.calls[0]["chunks"]] == ["first", "second", "answer"]
    assert [e["data"]["stage"] for e in events if e["event"] == "status"] == [
        "retrieving", "supplementing", "generating",
    ]
    assert events[-1]["data"]["citations"][0]["chunk_id"] == "answer"


def test_supplement_is_paper_scoped_and_validated_before_output():
    first = "The training data were collected from the Dutch Bible."
    second = "El Quijote provided the Spanish test data."
    retriever = Retriever([chunk("a", first), chunk("b", "The authors used supervised training.")],
                          [chunk("a", first), chunk("c", second)])
    model = Model(
        draft(claim("The Dutch Bible was used.", "a", first), status="partial", terms="Spanish test corpus"),
        {"accepted": [1], "complete": False, "search_terms": "Spanish test corpus"},
        draft(claim("The Dutch Bible was used.", "a", first),
              claim("El Quijote provided the Spanish test data.", "c", second)),
        {"accepted": [1, 2], "complete": True, "search_terms": ""},
    )
    events = run(retriever, model, "Which datasets did they use?")
    stages = [e["data"]["stage"] for e in events if e["event"] == "status"]
    assert stages == ["retrieving", "generating", "verifying", "supplementing", "generating", "verifying", "grounded"]
    assert events[-2]["event"] == "delta"
    answer = events[-1]["data"]
    assert events[-2]["data"]["text"] == answer["answer"]
    assert answer["evidence_status"] == "supported"
    assert answer["sources"] == ["a", "c"]
    assert [c["claim_index"] for c in answer["citations"]] == [1, 2]
    assert answer["citations"][1]["excerpt"] == second
    assert len(retriever.calls) == 2
    assert all(pid == "p" for pid, _ in retriever.calls)
    assert "Spanish test corpus" in retriever.calls[1][1]
    assert not any("reference_answer" in call for call in model.calls)


def test_scalar_cannot_be_invented_from_ratio_or_invalid_quote():
    text = "This corpus has roughly 100 times more speakers."
    r = Retriever([chunk("a", text), chunk("b", "The speakers were anonymized.")])
    m = Model(draft(claim("100 speakers.", "a", text),
                    claim("The corpus has 420 speakers.", "b", "420 speakers were counted.")))
    answer = run(r, m, "How many speakers were included?")[-1]["data"]
    assert answer["evidence_status"] == "insufficient"
    assert not answer["sources"]
    assert len(m.calls) == 1
    assert len(r.calls) == 2


def test_external_work_cannot_supply_own_experiment_result():
    external = "In BIBREF7 the authors used the Microsoft N-Gram dataset."
    r = Retriever([chunk("a", external, "Related Work"), chunk("b", "This is a speech recognition paper.", "Introduction")])
    m = Model(draft(claim("They used Microsoft N-Gram.", "a", external)))
    events = run(r, m, "Which dataset do they use?")
    assert events[-1]["data"]["evidence_status"] == "insufficient"
    assert all("Microsoft N-Gram" not in e["data"]["text"] for e in events if e["event"] == "delta")


def test_review_rejection_drops_only_the_unsupported_claim():
    text = "The authors report 91% accuracy in the English experiment."
    bad = "It omits measuring performance on Japanese."
    r = Retriever([chunk("a", text), chunk("b", bad)])
    m = Model(draft(claim("English accuracy was 91%.", "a", text),
                    claim("There was no Japanese experiment.", "b", bad)),
              {"accepted": [1], "complete": False, "search_terms": "Japanese experiment results"})
    answer = run(r, m, "What were the experimental results for English and Japanese?")[-1]["data"]
    assert answer["evidence_status"] == "partial"
    assert "English accuracy was 91%" in answer["answer"]
    assert "There was no Japanese experiment" not in answer["answer"]
    assert answer["sources"] == ["a"]


def test_checked_claims_survive_an_unsuccessful_supplement():
    source = "The architecture uses a convolutional encoder."
    r = Retriever([chunk("a", source), chunk("b", "The authors introduce a new approach.")],
                  [chunk("c", "The evaluation took place on a workstation.")])
    m = Model(draft(claim("It uses a convolutional encoder.", "a", source),
                    status="partial", terms="architecture decoder"),
              draft(status="insufficient", terms="decoder type"))
    answer = run(r, m, "Describe the encoder and decoder.")[-1]["data"]
    assert answer["evidence_status"] == "partial"
    assert answer["sources"] == ["a"]
    assert len(r.calls) == 2


def test_timeframe_requires_boundaries_to_be_marked_complete():
    source = "The chart shows tweets per day throughout the two years analyzed."
    r = Retriever([chunk("a", source), chunk("b", "We applied entity detection.")])
    m = Model(draft(claim("The analysis lasted two years.", "a", source)),
              {"accepted": [1], "complete": True, "search_terms": ""})
    answer = run(r, m, "What is the timeframe of the events?")[-1]["data"]
    assert answer["evidence_status"] == "partial"
    assert "two years" in answer["answer"]
    assert len(r.calls) == 2


def test_exact_quote_must_actually_name_the_requested_platform():
    source = "After spam removal, we compute the agreement score between the turkers."
    r = Retriever([chunk("a", source), chunk("b", "Participants also provided comments.")])
    m = Model(draft(claim("They used Amazon Mechanical Turk.", "a", source)))
    answer = run(r, m, "What platform was used for crowdsourcing?")[-1]["data"]
    assert answer["evidence_status"] == "insufficient"
    assert "Amazon Mechanical Turk" not in answer["answer"]


def test_empty_first_pass_uses_only_the_one_targeted_supplement():
    text = "The paper trains a convolutional encoder in its first experiment."
    r = Retriever([], [chunk("a", text)])
    m = Model(draft(claim("The paper trains a convolutional encoder.", "a", text)))
    events = run(r, m, "Describe the encoder.")
    assert events[-1]["data"]["evidence_status"] == "supported"
    assert len(r.calls) == 2 and len(m.calls) == 1


def test_supplement_skips_repeated_top_passages_to_find_new_evidence():
    first = [chunk(str(i), f"Background description number {i}.") for i in range(5)]
    source = "We recruited annotators on Amazon Mechanical Turk."
    r = Retriever(first, [*first, chunk("crowd", source)])
    m = Model(draft(status="insufficient", terms="annotation platform"),
              draft(claim("They recruited on Amazon Mechanical Turk.", "crowd", source)),
              {"accepted": [1], "complete": True, "search_terms": ""})
    answer = run(r, m, "What platform was used for crowdsourcing?")[-1]["data"]
    assert answer["evidence_status"] == "supported"
    assert answer["sources"] == ["crowd"]
    assert len(r.calls) == 2
    assert "crowdsourcing platform annotation recruitment" in r.calls[1][1]


def test_yes_no_prefix_comes_from_reviewed_evidence():
    question = "Were any datasets other than WMT used?"
    source = "Evaluation used IWSLT14 as well as WMT14."
    r = Retriever([chunk("a", source)])
    m = Model(draft(claim(source, "a", source)),
              {"accepted": [1], "complete": True, "search_terms": "", "polarity": "yes"})
    answer = run(r, m, question)[-1]["data"]
    assert answer["answer"].startswith("Yes. ")
    assert answer["sources"] == ["a"]


def test_cloud_key_isolated_from_local_provider(monkeypatch):
    monkeypatch.delenv("SINGLE_PAPER_DEEPSEEK_API_KEY", raising=False)
    local = ModelSettings(api_key="local-secret", base_url="http://localhost:18510/v1", model="qwen")
    assert not local.for_single_paper().api_key.get_secret_value()
    cloud = ModelSettings(api_key="cloud-key")
    assert cloud.for_single_paper().api_key.get_secret_value() == "cloud-key"
    monkeypatch.setenv("SINGLE_PAPER_DEEPSEEK_API_KEY", "dedicated-key")
    config = local.for_single_paper()
    assert config.client_kwargs() == {"api_key": "dedicated-key", "model": "deepseek-v4-pro",
                                      "base_url": "https://api.deepseek.com"}


def test_verified_provider_requests_json_without_thinking():
    calls = []

    def complete(**kwargs):
        calls.append(kwargs)
        return NS(choices=[NS(message=NS(content='{"status":"insufficient","claims":[],"search_terms":""}'))],
                  usage=None)

    client = DeepSeekClient(api_key="test-fake-key", base_url="https://api.deepseek.com", model="deepseek-v4-pro",
                           thinking=False, json_output=True, _client=NS(chat=NS(completions=NS(create=complete))))
    client.chat([{"role": "user", "content": "Return a JSON object"}])
    assert calls[0]["model"] == "deepseek-v4-pro"
    assert calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}
    assert calls[0]["response_format"] == {"type": "json_object"}
