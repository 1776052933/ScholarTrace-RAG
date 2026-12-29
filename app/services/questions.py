"""Paper question service using the configured RAG index."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from uuid import uuid4
from typing import Any

from sqlalchemy import select
from app.storage.models import MultiPaperAnswerModel, PaperReadingGuideModel, QuestionAnswerModel, ResearchJobModel
from app.config import ModelSettings, configured_answer_models, get_answer_model
from app.papers.database import DatabaseManager
from app.papers.models import PaperFileModel, PaperModel
from app.services.research_models import ResearchModelError, ResearchModels, SelectedResearchModel
from rag_reader.config import RAGSettings, RerankerPrecision
from rag_reader.extractor import PaperKnowledgeExtractor, PaperKnowledgeParseError
from rag_reader.llm_client import DeepSeekClient
from rag_reader.pipeline import RAGReader
from rag_reader.schema import PaperDocument, PaperKnowledge
from rag_reader.store_factory import create_vector_store, milvus_index_scope
from observability.tracing import trace_span, flush_traces


class PaperIndexUnavailableError(RuntimeError):
    """The selected vector index does not contain this paper version."""


class QuestionService:
    def __init__(self, database: DatabaseManager, data_root: Path) -> None:
        self.database = database
        self.data_root = Path(data_root)

    def reading_guide(self, paper_id: str, *, model_id: str | None = None) -> PaperKnowledge:
        profile = get_answer_model(model_id) if model_id else configured_answer_models().get("qwen") or get_answer_model()
        input_limit = profile.prompt_max_chars or 60000
        document = self._guide_document(paper_id, input_limit)
        llm = DeepSeekClient(**profile.client_kwargs(), timeout=profile.timeout_seconds,
                             thinking=profile.thinking, json_output=profile.json_output)
        extractor = PaperKnowledgeExtractor(llm, max_input_chars=input_limit,
                                             max_output_tokens=profile.max_output_tokens or 3000)
        return extractor.extract(document)

    def stored_reading_guide(self, paper_id: str) -> PaperKnowledge | None:
        with self.database.get_session() as session:
            guide = session.get(PaperReadingGuideModel, paper_id)
            return PaperKnowledge.model_validate(guide.knowledge) if guide else None

    def research_guide_profile(self, discovery_job_id: str) -> SelectedResearchModel | None:
        with self.database.get_session() as session:
            job = session.get(ResearchJobModel, discovery_job_id)
            if job is None:
                raise KeyError(discovery_job_id)
            options = dict(job.options)
            recorded = (job.result or {}).get("research_model") or {}
        if options.get("source") == "local_library" or not (recorded or options.get("research_model_id")):
            return None
        model_id = options.get("research_model_id") or recorded.get("id")
        recorded_model = recorded.get("model")
        model_name = options.get("research_model_name")
        if model_id and model_id != "local-qwen" and recorded_model:
            model_name = recorded_model
        profile = ResearchModels(self.data_root).resolve(model_id, model_name=model_name)
        if recorded_model and profile.settings.model != recorded_model:
            raise ResearchModelError("原检索模型的配置已更改，无法使用原模型生成论文导读。")
        if not profile.settings.api_key.get_secret_value():
            raise ResearchModelError("原检索模型当前未配置。")
        return profile

    def save_ingestion_guide(self, paper_id: str, profile: SelectedResearchModel) -> PaperKnowledge:
        input_limit, output_limit = (16000, 1024) if profile.kind == "local" else (36000, 2048)
        document = self._guide_document(paper_id, input_limit)
        digest = sha256(document.content.encode("utf-8")).hexdigest()
        settings = profile.settings
        with self.database.get_session() as session:
            guide = session.get(PaperReadingGuideModel, paper_id)
            if guide and guide.model == settings.model and guide.source_digest == digest:
                return PaperKnowledge.model_validate(guide.knowledge)
        llm = DeepSeekClient(**settings.client_kwargs(), timeout=settings.timeout_seconds)
        result = PaperKnowledgeExtractor(llm, max_input_chars=input_limit, max_output_tokens=output_limit).extract(document)
        knowledge = result.model_dump(mode="json")
        if not any(value.strip() for key, value in knowledge.items() if key != "title"):
            raise PaperKnowledgeParseError("导读没有可展示的内容。")
        with self.database.get_session() as session:
            if session.get(PaperModel, paper_id, with_for_update=True) is None:
                raise KeyError(paper_id)
            guide = session.get(PaperReadingGuideModel, paper_id)
            if guide is None:
                guide = PaperReadingGuideModel(paper_id=paper_id)
                session.add(guide)
            guide.model = settings.model
            guide.source_digest = digest
            guide.knowledge = knowledge
            session.commit()
        return result

    def _guide_document(self, paper_id: str, input_limit: int) -> PaperDocument:
        paper = self.validate_papers([paper_id])[0]
        with self.database.get_session() as session:
            paths = session.scalars(select(PaperFileModel.file_path).where(
                PaperFileModel.paper_id == paper_id,
                PaperFileModel.file_type.in_(("text", "txt", "parsed_text")),
                PaperFileModel.status == "PARSED",
            ).order_by(PaperFileModel.id.desc())).all()
        if not paths:
            raise PaperIndexUnavailableError("该论文没有已解析的正文，请先入库。")
        for path in paths:
            try:
                with Path(path).open(encoding="utf-8") as parsed:
                    content = parsed.read(input_limit)
            except (OSError, UnicodeError):
                continue
            if content.strip():
                return PaperDocument(paper_id=paper_id, title=paper["title"], content=content)
        raise PaperIndexUnavailableError("找不到可读取的已解析正文，请重新解析论文。")

    def ask(self, paper_id: str, question: str, *, model_id: str | None = None) -> tuple[str, dict[str, Any]]:
        reader = self.reader_for([paper_id], **({"model_id": model_id} if model_id else {}))
        with trace_span("rag.question", input={"paper_ids": [paper_id]}) as span:
            answer = reader.ask(paper_id, question).model_dump(mode="json")
            span.update(output={"source_count": len(answer["sources"]),
                                "confidence": answer["confidence"]})
        answer_id = uuid4().hex
        with self.database.get_session() as session:
            session.add(QuestionAnswerModel(answer_id=answer_id, paper_id=paper_id, question=question, answer=answer))
            session.commit()
        flush_traces()
        return answer_id, answer

    def ask_many(self, paper_ids: list[str], question: str, *, model_id: str | None = None) -> tuple[str, dict[str, Any]]:
        if len(paper_ids) < 2 or len(paper_ids) > 5 or len(set(paper_ids)) != len(paper_ids):
            raise ValueError("select two to five distinct papers")
        reader = self.reader_for(paper_ids, **({"model_id": model_id} if model_id else {}))
        with trace_span("rag.question", input={"paper_ids": paper_ids}) as span:
            answer = reader.qa.ask_many(paper_ids, question).model_dump(mode="json")
            span.update(output={"source_count": len(answer["sources"]),
                                "confidence": answer["confidence"]})
        answer_id = uuid4().hex
        with self.database.get_session() as session:
            session.add(MultiPaperAnswerModel(
                answer_id=answer_id, paper_ids=paper_ids, question=question, answer=answer,
            ))
            session.commit()
        flush_traces()
        return answer_id, answer

    def validate_papers(self, paper_ids: list[str]) -> list[dict[str, str]]:
        settings = RAGSettings.from_env()
        titles = []
        with self.database.get_session() as session:
            for paper_id in paper_ids:
                paper = session.get(PaperModel, paper_id)
                if paper is None:
                    raise KeyError(paper_id)
                if settings.vector_backend == "milvus" and (
                    paper.embedding_status.casefold() != "completed"
                    or not (paper.index_signature or "").startswith(milvus_index_scope(settings) + ":")
                ):
                    raise PaperIndexUnavailableError(f"paper {paper_id} has not been rebuilt in the current Milvus index")
                titles.append({"paper_id": paper_id, "title": paper.title})
        return titles

    def reader_for(self, paper_ids: list[str], *, reranker_precision: RerankerPrecision = "fp32",
                   model_id: str | None = None, single_paper_supplement: bool | None = None) -> RAGReader:
        self.validate_papers(paper_ids)
        settings = RAGSettings.from_env()
        profile = get_answer_model(model_id) if model_id or len(paper_ids) == 1 else None
        provider = profile or ModelSettings.from_env()
        if len(paper_ids) == 1 and single_paper_supplement is not None:
            settings = settings.model_copy(update={"single_paper_supplement": single_paper_supplement})
        settings = settings.model_copy(update={
            "reranker_precision": reranker_precision,
            "llm_model": provider.model,
            "llm_base_url": provider.base_url,
            "llm_timeout_seconds": provider.timeout_seconds,
        })
        store = create_vector_store(settings, chroma_directory=str(self.data_root / "chroma"))
        if settings.vector_backend == "milvus":
            missing = [paper_id for paper_id in paper_ids if not store.has_paper(paper_id)]
            if missing:
                raise PaperIndexUnavailableError(f"papers absent from the current Milvus collection: {missing}")
        llm = DeepSeekClient(**provider.client_kwargs(), timeout=provider.timeout_seconds,
                             thinking=profile.thinking if profile else None,
                             json_output=profile.json_output if profile else False)
        return RAGReader(vector_store=store, llm_client=llm, settings=settings)

    def evidence(self, answer_id: str) -> list[dict[str, Any]]:
        with self.database.get_session() as session:
            row = session.get(QuestionAnswerModel, answer_id)
            if row is None:
                row = session.get(MultiPaperAnswerModel, answer_id)
            if row is None:
                raise KeyError(answer_id)
            return [dict(item) for item in row.answer.get("citations") or [] if isinstance(item, dict)]

    def export(self, answer_id: str) -> str:
        with self.database.get_session() as session:
            row = session.get(MultiPaperAnswerModel, answer_id)
            if row is None:
                row = session.get(QuestionAnswerModel, answer_id)
            if row is None:
                raise KeyError(answer_id)
            ids = row.paper_ids if isinstance(row, MultiPaperAnswerModel) else [row.paper_id]
            answer = row.answer
            lines = ["# ScholarTrace 论文问答", "", f"问题：{row.question}",
                     f"论文：{', '.join(ids)}", "", str(answer.get("answer") or ""), "", "## 引用", ""]
            for citation in answer.get("citations") or []:
                if isinstance(citation, dict):
                    lines.append(f"- {citation.get('title') or citation.get('paper_id') or '论文'}，"
                                 f"第 {citation.get('page') or '?'} 页，"
                                 f"chunk `{citation.get('chunk_id') or ''}`："
                                 f"{str(citation.get('excerpt') or '').replace(chr(10), ' ')[:500]}")
            return "\n".join(lines).strip() + "\n"
