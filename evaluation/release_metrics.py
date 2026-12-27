"""Summarize the fixed discovery suite, paired answer replay and single-paper archive."""
import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path
import re
import sqlite3
from statistics import mean, median
import unicodedata


FIXTURE = Path(__file__).with_name("fixtures") / "discovery50.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def normalize(title):
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", title).casefold())


def search_details(db):
    """Use only plain msgpack data in the local benchmark's own checkpoint."""
    import ormsgpack
    by_query = {}
    # A completed SQLite WAL database on a read-only mount cannot create -shm.
    # Never ignore uncheckpointed writes while the benchmark is still running.
    flags = "?mode=ro" if Path(str(db) + "-wal").exists() else "?mode=ro&immutable=1"
    with sqlite3.connect(db.resolve().as_uri() + flags, uri=True) as session:
        for (raw,) in session.execute(
            "SELECT checkpoint FROM checkpoints WHERE checkpoint_ns='' AND type='msgpack' "
            "AND checkpoint_id IN (SELECT MAX(checkpoint_id) FROM checkpoints GROUP BY thread_id)"
        ):
            data = ormsgpack.unpackb(raw)["channel_values"]
            result = data.get("final_result")
            if result:
                by_query[result["original_query"]] = result["papers"]
    return by_query


def summarize(rows):
    valid = [row for row in rows if "error" not in row]
    ranks = [min((n for n in row.get("ranks", []) if n), default=0) for row in rows]
    seconds = sorted(row["seconds"] for row in valid)
    return dict(n=len(rows), completed=len(valid),
                candidates_nonempty=sum(bool(r["candidates"]) for r in valid),
                any_hit=sum(bool(n) for n in ranks),
                hit_at_5=sum(0 < n <= 5 for n in ranks), hit_at_10=sum(0 < n <= 10 for n in ranks),
                mrr_at_10=round(mean(1/n if 0 < n <= 10 else 0 for n in ranks), 4),
                p50=round(median(seconds), 2) if seconds else None,
                p95=seconds[ceil(len(seconds)*0.95)-1] if seconds else None)


def discovery(root, checkpoints=False):
    cases = read(FIXTURE)
    rows = [read(root / (case["id"] + ".json")) for case in cases]
    assert len({r["id"] for r in rows}) == len(rows)
    metrics = {"all": summarize(rows)}
    for prefix in ("litsearch", "acl", "iclr", "pub"):
        metrics[prefix] = summarize([r for r in rows if r["id"].startswith(prefix)])
    good = [r for r in rows if "error" not in r]
    if good:
        metrics["stage_medians"] = {k: round(median(r["stages"][k] for r in good), 2)
                                    for k in good[0]["stages"]}
        metrics["top5_pdf_links"] = sum(r["pdf_links"] for r in good)
        metrics["top5_papers"] = sum(min(r["candidates"], 5) for r in good)
    if checkpoints:
        pool = search_details(root / "search.sqlite3")
        counts, sources = Counter(), Counter()
        for case, row in zip(cases, rows):
            if "error" in row:
                counts["error"] += 1
                continue
            candidates = pool.get(case["query"])
            if candidates is None:
                counts["unmatched_checkpoint"] += 1
                continue
            targets = {normalize(g) for g in case["gold"]}
            hits = [p for p in candidates if normalize(p["title"]) in targets]
            sources.update({s for p in hits for s in (p.get("sources") or [p["source"]])})
            best = min((r for r in row["ranks"] if r), default=None)
            counts["top10" if best and best <= 10 else "below10" if best else
                   "lost_after_search" if hits else "absent_from_search"] += 1
        metrics.update(breakdown=dict(counts), hit_sources=dict(sources))
    return metrics


def attribution(root):
    from evaluation.paired_attribution import FACTS
    report = {}
    for arm in ("base", "scoped", "labeled"):
        counts = Counter()
        for i in range(30):
            row = read(root / f"{i:02d}-{arm}.json")
            a, b = row["pair"]
            parts = re.split(r"\b(?:Paper )?B:", row["answer"], 1)
            if row["missing"]:
                counts["missing"] += 1
                counts["abstained_b"] += len(parts) > 1 and bool(re.search(
                    r"not (?:explicitly )?(?:stated|specified|mentioned|mention|directly|provided)|no explicit|"
                    r"cannot|unable|insufficient|doesn't|no information|not contain", parts[1], re.I))
                continue
            first = bool(re.search(FACTS[a][2], parts[0], re.I))
            second = len(parts) > 1 and bool(re.search(FACTS[b][2], parts[1], re.I))
            cited = all(chunk in row["sources"] for chunk in row["targets"])
            counts["complete"] += 1
            counts["fact_matches"] += first + second
            counts["both_facts"] += first and second
            counts["both_cited"] += cited
            counts["both_facts_and_citations"] += first and second and cited
        report[arm] = dict(counts)
    return report


def single(archive):
    rows = read(archive / "scored_cases.json")
    output = {}
    policies = {"off": lambda _: False, "on": lambda _: True,
                "skip_yes_no": lambda q: not re.match(
                    r"^(?:is|are|was|were|did|do|does|can|could|has|have|would|should|will)\b", q, re.I)}
    for name, use in policies.items():
        pairs = [(r, r["current" if use(r["question"]) else "before"]) for r in rows]
        output[name] = dict(n=len(rows), supplemental=sum(use(r["question"]) for r in rows),
                            f1=round(mean(b["normalized_f1"] for r, b in pairs), 5),
                            hit=sum(b["input_hit"] for r, b in pairs if r["evidence_known"]),
                            complete=sum(b["all_of_one_reference"] for r, b in pairs if r["evidence_known"]),
                            cited=sum(b["cited_chunk_hit"] for r, b in pairs if r["evidence_known"]),
                            correct_refusal=sum(b["refused"] for r, b in pairs if r["unanimous_none"]),
                            over_refusal=sum(b["refused"] for r, b in pairs if r["unanimous_answerable"]))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--discovery", type=Path)
    parser.add_argument("--checkpoints", action="store_true")
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--single", type=Path)
    args = parser.parse_args()
    report = {}
    if args.discovery:
        report["discovery"] = discovery(args.discovery, args.checkpoints)
    if args.pairs:
        report["pairs"] = attribution(args.pairs)
    if args.single:
        report["single"] = single(args.single)
    print(json.dumps(report, indent=2))
