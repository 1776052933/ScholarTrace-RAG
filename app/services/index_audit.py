"""Read-only index diagnostics. Never create a collection or rewrite a paper."""
from dataclasses import dataclass

from sqlalchemy import select

from app.papers.models import PaperModel
from rag_reader.config import RAGSettings
from rag_reader.errors import IndexCompatibilityError
from rag_reader.store_factory import create_vector_store, milvus_index_scope


@dataclass(frozen=True)
class IndexAudit:
    warning: str = ""
    unavailable: frozenset[str] = frozenset()


def inspect_index(database):
    settings = RAGSettings.from_env()
    if settings.vector_backend != "milvus":
        return IndexAudit()
    with database.get_session() as session:
        rows = session.execute(select(PaperModel.paper_id, PaperModel.index_signature).where(
            PaperModel.embedding_status == "COMPLETED",
            PaperModel.index_signature.like("milvus:%"),
        ).order_by(PaperModel.paper_id)).all()
    return check_signatures(rows, settings)


def check_signatures(rows, settings):
    scope = milvus_index_scope(settings) + ":"
    if not rows:
        return IndexAudit()
    current = {pid: sig for pid, sig in rows if sig.startswith(scope)}
    hint = "请先核对索引配置，历史对话仍可查看。"
    if not current:
        return IndexAudit(f"当前集合或解析配置与已有的 {len(rows)} 篇论文均不匹配。"+hint,
                          frozenset(pid for pid, _ in rows))
    store = None
    try:
        store = create_vector_store(settings)
        if not store.preflight_ingestion(model_name=settings.embedding_model):
            return IndexAudit("未找到原向量集合。"+hint, frozenset(current))
        signature = store.existing_signature()
        missing = {pid for pid, sig in current.items() if sig != signature}
        # Bound startup work even for large libraries. Only flag verified failures.
        for pid in sorted(current.keys() - missing)[:12]:
            if not store.has_paper(pid):
                missing.add(pid)
        if missing:
            return IndexAudit(f"{len(missing)} 篇论文索引签名不符或未找到向量。"+hint, frozenset(missing))
        return IndexAudit()
    except IndexCompatibilityError:
        return IndexAudit("向量模型或索引结构不匹配。"+hint, frozenset(current))
    except Exception:
        return IndexAudit("向量服务暂时无法检查，历史对话仍可查看。")
    finally:
        if store is not None:
            store.client.close()
