"""Read-only smoke test against already indexed, public PDFs. No saved conversations."""
import argparse
import json
import os
from pathlib import Path
from time import monotonic

from app.papers.database import DatabaseManager
from app.services.questions import QuestionService


PAPERS = {
    "T": "arxiv:1706.03762",
    "R": "doi:10.18653/v1/2024.acl-long.585",
    "L": "doi:10.48550/arxiv.2509.21875",
    "S": "doi:10.18653/v1/2026.acl-long.1492",
}
QUESTIONS = [
    ("TR", "分别概括这两篇论文的核心贡献。"),
    ("RT", "哪篇提出 Transformer，哪篇发布了人工标注的幻觉检测语料？"),
    ("RS", "分别说明两篇论文如何使用 RAGTruth，它们都是这个语料库的创建者吗？"),
    ("RL", "两篇论文的幻觉检测粒度分别是什么？"),
    ("LS", "两篇论文分别使用什么信号检测幻觉？"),
    ("TR", "两篇论文是否都使用 BLEU 衡量翻译质量？分别列出原文支持的任务和指标。"),
    ("SR", "哪篇使用强化学习？另一篇的主要方法是什么？请区分相关工作与本文。"),
    ("TR", "分别说明两篇论文的实验对象，不能将词级标注和机器翻译混为一谈。"),
    ("RS", "分别给出两篇论文中人工标注的样本数，原文没给的明确指出。"),
    ("TL", "两篇论文中提到的 Transformer 都是作者自己提出的吗？"),
    ("RLS", "三篇论文各自的贡献是什么？每篇用一句话概括。"),
    ("TR", "两篇论文是否报告了作者各自的出生日期？"),
    ("T", "Transformer 的编码器堆叠了几层？"),
    ("T", "论文提出的模型叫什么？"),
    ("R", "RAGTruth 大约包含多少条生成回答？"),
    ("R", "论文中的人工标注在哪两个层级进行？"),
    ("R", "作者公开了每个标注员的家庭住址吗？"),
    ("T", "这篇论文使用了多少个 GPU，训练大模型花了多久？"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labeled", action="store_true")
    parser.add_argument("--quick-comparison", action="store_true")
    parser.add_argument("--only", type=int, help="Zero-based case index")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    service = QuestionService(DatabaseManager(os.environ["DATABASE_URL"]), Path("/app/data/m2"))
    reader = service.reader_for(list(PAPERS.values()), reranker_precision="int8", model_id="qwen")
    reader.retriever.quick_comparison = args.quick_comparison
    for i, (scope, question) in enumerate(QUESTIONS):
        if args.only is not None and i != args.only:
            continue
        if args.quick_comparison and len(scope) == 1:
            continue
        path = args.output / f"{i:02d}.json"
        if path.exists():
            continue
        ids = [PAPERS[k] for k in scope]
        titles = service.validate_papers(ids)
        graph = reader.qa.workflow
        graph.label_papers = args.labeled
        start = monotonic()
        row = {"scope": scope, "question": question}
        try:
            for event in graph.stream(ids, question, paper_titles=titles, max_tokens=768):
                if event["event"] == "delta":
                    row.setdefault("ttft", round(monotonic() - start, 2))
                if event["event"] == "answer":
                    data = event["data"]
                    row["answer"] = data["answer"]
                    row["evidence"] = [{"paper": scope[ids.index(c["paper_id"])], "page": c["page"],
                                        "excerpt": c["excerpt"]} for c in data["citations"]]
            if "answer" not in row:
                raise ValueError("No final answer")
        except Exception as exc:
            row["error"] = type(exc).__name__
        row["seconds"] = round(monotonic() - start, 2)
        path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf8")
        print(i, scope, row.get("error", "ok"), row["seconds"], flush=True)


if __name__ == "__main__":
    main()
