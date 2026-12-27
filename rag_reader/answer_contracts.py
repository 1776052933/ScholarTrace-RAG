"""Answer validation and context budgets, independent of workflow orchestration."""
import json
import logging
import re
from typing import Any, Dict, Sequence

from pydantic import ValidationError

from .errors import RAGGenerationError
from .prompt_adapter import build_messages
from .schema import EvidenceCitation, RAGAnswer
from .provenance import evidence_scope, source_role

logger = logging.getLogger(__name__)


class RAGAnswerParseError(RAGGenerationError, ValueError):
    """The provider returned an invalid structured answer."""


def _parse_answer(content: str, question: str, chunks: Sequence[Any], *,
                  evidence_sufficient: bool = True,
                  reject_unknown_sources: bool = False) -> RAGAnswer:
    try:
        data = _extract_json(content)
        data["question"] = question
        valid_sources = {chunk.chunk_id for chunk in chunks}
        raw_sources = data.get("sources") or []
        if not isinstance(raw_sources, list):
            raise TypeError("sources must be a list")
        if reject_unknown_sources and any(not isinstance(source, str) or source not in valid_sources
                                          for source in raw_sources):
            raise ValueError("answer cited a chunk outside the supplied evidence")
        sources = list(dict.fromkeys(
            str(source) for source in raw_sources if str(source) in valid_sources
        ))
        data["sources"] = sources
        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        data["citations"] = [
            EvidenceCitation(
                paper_id=by_id[source].paper_id,
                chunk_id=source,
                title=str(by_id[source].metadata.get("title") or ""),
                page=by_id[source].page,
                section=by_id[source].section,
                excerpt=by_id[source].text,
                retrieval_score=by_id[source].metadata.get("retrieval_score"),
            )
            for source in sources
        ]
        if not sources:
            data["confidence"] = min(float(data.get("confidence") or 0.0), 0.5)
        if not evidence_sufficient:
            data["confidence"] = min(float(data.get("confidence") or 0.0), 0.5)
        return RAGAnswer.model_validate(data)
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
        logger.warning("DeepSeek 论文问答 JSON 解析失败")
        raise RAGAnswerParseError("invalid RAG answer JSON") from exc

def _extract_json(content: str) -> Dict[str, Any]:
    if not isinstance(content, str) or not content.strip():
        raise RAGAnswerParseError("DeepSeek returned empty answer")
    text = content.strip().lstrip("\ufeff")
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise RAGAnswerParseError("no valid JSON object found in DeepSeek response")


def _required_text(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    result = value.strip()
    if not result:
        raise ValueError(f"{name} must not be empty")
    return result


def _fit_evidence(prompt, payload, history, chunks, max_chars, *, label_papers=False):
    """Bound the entire serialized input, including history, JSON escaping and evidence."""
    used = []
    groups = {}
    for chunk in chunks:
        groups.setdefault(chunk.paper_id, []).append(chunk)
    ids = payload.get("paper_ids") or list(groups)
    labels = {pid: chr(65 + i) for i, pid in enumerate(ids)} if label_papers and len(ids) > 1 else {}

    def render():
        payload["chunks"] = [
            {"chunk_id": c.chunk_id, "paper_id": c.paper_id, "page": c.page,
             **({"paper_label": labels[c.paper_id]} if c.paper_id in labels else {}),
             "title": str(c.metadata.get("title") or ""),
             "section": "References" if source_role(c.text, c.metadata) == "bibliography" else c.section,
             "source_type": source_role(c.text, c.metadata),
             **({"evidence_scope": scope} if (scope := evidence_scope(c.section)) else {}),
             "text": c.text} for c in used
        ]
        return build_messages(prompt, payload, history=history)

    if len(json.dumps(render(), ensure_ascii=False)) > max_chars:
        raise RAGGenerationError("对话上下文超过输入预算，请缩短问题或新建会话。")
    if len(groups) > 1:
        used.extend(chunks)
        full = render()
        if len(json.dumps(full, ensure_ascii=False)) <= max_chars:
            return full, used
    # Pack the same rank from every paper before taking the next rank.
    # If even this rank is too large, binary-search a shared cap on its text.
    used.clear()
    for rank in range(max(map(len, groups.values()), default=0)):
        layer = [items[rank] for items in groups.values() if rank < len(items)]
        used.extend(layer)
        if len(json.dumps(render(), ensure_ascii=False)) <= max_chars:
            continue
        del used[-len(layer):]
        low, high = 0, max(len(c.text) for c in layer)
        while low < high:
            mid = (low + high + 1) // 2
            used.extend(c.model_copy(update={"text": c.text[:mid]}) for c in layer)
            fits = len(json.dumps(render(), ensure_ascii=False)) <= max_chars
            del used[-len(layer):]
            if fits:
                low = mid
            else:
                high = mid - 1
        if low >= 80:
            used.extend(c.model_copy(update={"text": c.text[:low]}) for c in layer)
        break
    # Dropping all evidence for one paper must never silently turn a comparison into a single-paper answer.
    if {c.paper_id for c in used} != {c.paper_id for c in chunks}:
        raise RAGGenerationError("输入预算不足以容纳所有论文的证据，请减少论文数量或新建会话。")
    return render(), used
