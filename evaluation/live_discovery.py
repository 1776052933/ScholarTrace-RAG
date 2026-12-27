"""Run fixed public queries through the application's local-Qwen discovery graph."""
import argparse
import json
import logging
import time
from pathlib import Path

from app.services.research_models import ResearchModels
from app.services.workflow import AutoPaperWorkflow


from evaluation.release_metrics import normalize


def measure(flow, case):
    started = time.monotonic()
    stages = flow.run(case["query"])["stages"]
    ranking = stages["ranking_agent"]["result"]
    papers = ranking["papers"]
    titles = [normalize(p["title"]) for p in papers]
    ranks = [titles.index(normalize(title)) + 1 if normalize(title) in titles else None
             for title in case["gold"]]
    return dict(id=case["id"], seconds=round(time.monotonic() - started, 2), ranks=ranks,
                candidates=len(papers), pdf_links=sum(bool(p.get("pdf_url")) for p in papers[:5]),
                stages={k: v["elapsed_seconds"] for k, v in stages.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    cases = json.loads(Path(__file__).with_name("fixtures").joinpath("discovery50.json").read_text("utf8"))
    args.output.mkdir(parents=True, exist_ok=True)
    model = ResearchModels(Path("/app/data/m2")).select("local-qwen")
    flow = AutoPaperWorkflow(search_model_settings=model.settings, max_search_rounds=1,
                             checkpoint_path=args.output / "search.sqlite3", enable_citation_tracking=False)
    for case in cases[:args.limit]:
        path = args.output / (case["id"] + ".json")
        if path.exists():
            continue
        try:
            result = measure(flow, case)
        except Exception as exc:
            result = {"id": case["id"], "error": type(exc).__name__}
        path.write_text(json.dumps(result), encoding="utf8")
        print(result, flush=True)


if __name__ == "__main__":
    main()
