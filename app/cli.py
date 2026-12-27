"""Command-line entry point for the reusable ScholarTrace research workflow."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Optional, Sequence

from rag_reader.errors import error_info

from app.services.workflow import AutoPaperWorkflow

logger = logging.getLogger("auto_paper")

def build_workflow(args: argparse.Namespace) -> AutoPaperWorkflow:
    """根据命令行参数创建默认工作流。"""
    return AutoPaperWorkflow(
        use_query_llm=not args.no_query_llm,
        max_search_rounds=args.max_search_rounds,
        checkpoint_path=args.checkpoint_path,
        enable_citation_tracking=not args.skip_citation_tracking,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """命令行入口；成功返回 0，失败返回 1。"""
    args = _parse_args(argv)
    _configure_logging(args.log_level)
    query = " ".join(args.query).strip()
    try:
        workflow = build_workflow(args)
        result = workflow.run(
            query,
            publication_date_from=args.publication_date_from,
            publication_date_to=args.publication_date_to,
        )
        content = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            output_path = Path(args.output).expanduser()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(content, encoding="utf-8")
            logger.info("工作流结果已写入：%s", output_path.resolve())
        print(content)
        return 0
    except Exception as exc:
        logger.exception("ScholarTrace RAG 工作流失败")
        error = {
            "status": "failed",
            "query": query,
            "error_type": type(exc).__name__,
            "error_code": error_info(exc)["code"],
            "retryable": error_info(exc)["retryable"],
            "error": str(exc),
        }
        print(json.dumps(error, ensure_ascii=False, indent=2))
        return 1


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ScholarTrace RAG 科研论文检索与候选排序",
    )
    parser.add_argument("query", nargs="+", help="自然语言科研查询")
    parser.add_argument(
        "--max-search-rounds",
        type=int,
        default=3,
        help="Search Agent 最大迭代轮次",
    )
    parser.add_argument("--checkpoint-path", default="./data/search_graph.sqlite3", help="检索检查点数据库")
    parser.add_argument(
        "--no-query-llm",
        action="store_true",
        help="查询理解和拆解阶段使用规则，不调用 DeepSeek",
    )
    parser.add_argument("--output", default=None, help="将完整 JSON 结果写入文件")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别",
    )
    parser.add_argument(
        "--skip-citation-tracking",
        action="store_true",
        help="禁用两层 OpenAlex 引文追踪扩展",
    )
    parser.add_argument(
        "--publication-date-from",
        default=None,
        help="只检索该日期及以后发表的论文，格式为 YYYY-MM-DD",
    )
    parser.add_argument(
        "--publication-date-to",
        default=None,
        help="只检索该日期及以前发表的论文，格式为 YYYY-MM-DD",
    )
    return parser.parse_args(argv)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
