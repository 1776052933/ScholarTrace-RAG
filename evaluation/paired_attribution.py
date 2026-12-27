"""Controlled two-paper generation diagnostic using archived QASPER retrieval traces."""
import argparse
import json
import random
import re
from pathlib import Path
from time import monotonic


# Each target is one checkable fact. Search only the already retrieved eight chunks.
FACTS = [
    ("1607.00167", "What was the start month and year for current events?", r"january 2014"),
    ("1911.04128", "What sampling strategy addresses class imbalance?", r"over.?sampl"),
    ("1906.04287", "How many segmented words were used to train embeddings?", r"11,?529,?432"),
    ("2004.03090", "What role change task was studied?", r"role change detection"),
    ("1906.01502", "Which CoNLL years were used for named entity recognition?", r"2002.{0,30}2003"),
    ("1905.07894", "What is the name for combining features before classification?", r"early fusion"),
    ("1710.06923", "Which retail survey provided data?", r"annual retail trade survey"),
    ("2004.03090", "Which radio network supplied transcripts?", r"national public radio|\bNPR\b"),
    ("1709.04491", "Which Amazon dataset was used?", r"SNAP Amazon"),
    ("1906.04236", "How many actions were annotated?", r"14,?769"),
    ("2004.02214", "Which Chinese dataset focuses on gender?", r"gender.specific"),
]


def chunks_for(root, manifest, fact):
    from rag_reader.schema import DocumentChunk
    pid, _, pattern = fact
    for item in manifest:
        if item["paper_id"] != pid:
            continue
        trace = json.loads((root / "current" / (item["id"] + ".json")).read_text("utf8"))["trace"][0]
        rows = trace["chunks"]
        target = [c for c in rows if re.search(pattern, c["text"], re.I)]
        other = [c for c in rows if c not in target]
        if target and len(other) >= 3:
            return [DocumentChunk(chunk_id=c["id"], paper_id=pid, section=c["section"], text=c["text"],
                                  metadata={"title": item["title"]}) for c in [*other[:2], target[0], other[2]]]
    raise ValueError(f"Missing frozen passages for {pid}: {pattern}")


class FrozenPair:
    def __init__(self, evidence):
        self.evidence = evidence

    def retrieve_per_paper(self, ids, query, **kwargs):
        return {pid: self.evidence[pid] for pid in ids}


def trial(client, pair, evidence, prompt, labels):
    from rag_reader.qa import PaperQA
    ids = list(evidence)
    titles = [{"paper_id": pid, "title": evidence[pid][0].metadata["title"]} for pid in ids]
    question = "Answer in English, one line each labeled A and B, in supplied paper order. " + " ".join(
        f"Paper {letter}: {FACTS[i][1]}" for letter, i in zip("AB", pair))
    graph = PaperQA(FrozenPair(evidence), client, evidence_strategy="balanced").workflow
    graph.answer_prompt = prompt
    graph.label_papers = labels
    start = monotonic()
    for event in graph.stream(ids, question, paper_titles=titles, prompt_max_chars=16000, max_tokens=512):
        if event["event"] == "answer":
            ans = event["data"]
            return {"answer": ans["answer"], "sources": ans["sources"], "seconds": round(monotonic() - start, 2)}
    raise RuntimeError("no final answer")


def main():
    from app.config import get_answer_model
    from rag_reader.llm_client import DeepSeekClient
    from rag_reader.prompts import RAG_QA_PROMPT, MULTI_PAPER_INSTRUCTIONS
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((args.archive / "manifest.json").read_text("utf8"))["cases"]
    chunks = [chunks_for(args.archive, manifest, fact) for fact in FACTS]
    pairs = [(a, b) for a in range(len(FACTS)) for b in range(a) if FACTS[a][0] != FACTS[b][0]]
    profile = get_answer_model("qwen")
    client = DeepSeekClient(**profile.client_kwargs(), timeout=profile.timeout_seconds)
    for index, pair in enumerate(random.Random(27).sample(pairs, 30)):
        missing = index % 5 == 4
        evidence = {FACTS[i][0]: chunks[i][:3] for i in pair}
        if missing:
            evidence[FACTS[pair[1]][0]] = [*chunks[pair[1]][:2], chunks[pair[1]][3]]
        for arm, prompt in [("base", RAG_QA_PROMPT), ("scoped", RAG_QA_PROMPT + MULTI_PAPER_INSTRUCTIONS),
                            ("labeled", RAG_QA_PROMPT)]:
            path = args.output / f"{index:02d}-{arm}.json"
            if path.exists():
                continue
            row = dict(pair=pair, missing=missing, targets=[chunks[i][2].chunk_id for i in pair])
            row.update(trial(client, pair, evidence, prompt, arm == "labeled"))
            path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf8")
            print(index, arm, row["seconds"], flush=True)


if __name__ == "__main__":
    main()
