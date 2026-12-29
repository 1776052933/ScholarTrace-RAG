"""Durable, scoped conversations with bounded history and atomic streamed turns."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import hashlib
import json
import logging
import os
from typing import Any, Iterator
from uuid import uuid4

from pydantic import BaseModel, Field
from sqlalchemy import case, delete, func, or_, select, update

from ai_components.provider import assistant_content, chat_response
from app.config import AnswerMode, get_answer_model
from app.storage.models import (
    ConversationModel, ConversationTurnModel, MultiPaperAnswerModel, QuestionAnswerModel, utc_now,
)
from observability.tracing import flush_traces, trace_span
from rag_reader.errors import RAGGenerationError
from rag_reader.llm_client import DeepSeekNetworkError, DeepSeekTimeoutError, OpenAI


logger = logging.getLogger(__name__)


class ConversationBusyError(RuntimeError):
    pass


class ConversationSettings(BaseModel):
    history_max_turns: int = Field(default=10, ge=0, le=30)
    history_max_chars: int = Field(default=6000, ge=0, le=30000)
    prompt_max_chars: int = Field(default=24000, ge=4000, le=200000)
    max_output_tokens: int = Field(default=2048, ge=128, le=8192)
    lease_seconds: int = Field(default=900, ge=120, le=3600)

    @classmethod
    def from_env(cls):
        return cls(**{name: os.environ["CHAT_" + name.upper()]
                      for name in cls.model_fields if "CHAT_" + name.upper() in os.environ})


@dataclass
class PreparedTurn:
    conversation_id: str
    turn_id: str
    question: str
    paper_ids: list[str]
    papers: list[dict[str, str]]
    history: list[dict[str, str]]
    context: dict[str, Any]
    settings: ConversationSettings
    answer_mode: AnswerMode = "standard"
    model_id: str | None = None
    title_question: str | None = None
    title_model_id: str | None = None


def scope_key(paper_ids: list[str]) -> str:
    return hashlib.sha256(json.dumps(sorted(paper_ids), ensure_ascii=False).encode()).hexdigest()


def _short_title(text: str) -> str:
    return " ".join(text.split()).strip(" \t\"'“”`#")[:60]


def _generate_title(question: str, model_id: str | None) -> str:
    try:
        profile = get_answer_model(model_id)
        timeout = min(profile.timeout_seconds, 8.0)
        with OpenAI(api_key=profile.api_key.get_secret_value(), base_url=profile.base_url,
                    timeout=timeout, max_retries=0) as client:
            options = {"response_format": {"type": "json_object"}} if profile.json_output else {}
            if profile.thinking is not None:
                options["extra_body"] = {"thinking": {"type": "enabled" if profile.thinking else "disabled"}}
            response = chat_response(client, profile.model, [
                {"role": "system", "content": "把用户的第一条问题概括为同语种的简短会话标题。"
                 "标题只概括问题，不回答问题。只返回 JSON 对象，包含字符串字段 title。"},
                {"role": "user", "content": question},
            ], timeout, temperature=0, max_tokens=100, response_options=options)
        text = assistant_content(response).strip()
        raw, end = text.find("{"), text.rfind("}")
        if raw != -1 and end > raw:
            text = json.loads(text[raw:end + 1])["title"]
        if title := _short_title(text):
            return title
    except Exception as exc:
        logger.warning("Conversation title generation failed: %s", type(exc).__name__)
    return _short_title(question) or "论文对话"


def bounded_history(turns, settings: ConversationSettings) -> list[dict[str, str]]:
    """Take a suffix of complete exchanges; never include a half-finished answer."""
    pairs = []
    for turn in reversed(turns[-settings.history_max_turns:] if settings.history_max_turns else []):
        pair = [{"role": "user", "content": turn.question},
                {"role": "assistant", "content": str(turn.answer["answer"])}]
        candidate = pair + [message for previous in reversed(pairs) for message in previous]
        if len(json.dumps(candidate, ensure_ascii=False)) > settings.history_max_chars:
            break
        pairs.append(pair)
    return [message for pair in reversed(pairs) for message in pair]


class ConversationService:
    def __init__(self, database, questions, *, settings: ConversationSettings | None = None):
        self.database = database
        self.questions = questions
        self.settings = settings or ConversationSettings.from_env()

    def create(self, paper_ids: list[str], title: str | None = None, *, auto_title: bool = False) -> dict[str, Any]:
        papers = self.questions.validate_papers(paper_ids)
        pending = auto_title and not title
        row = ConversationModel(
            conversation_id=uuid4().hex, paper_ids=paper_ids, scope_key=scope_key(paper_ids),
            title=(title or ("新对话" if pending else " / ".join(p["title"] for p in papers)))[:200],
            auto_title_pending=pending,
        )
        with self.database.get_session() as session:
            session.add(row)
            session.commit()
            return self._summary(row)

    @staticmethod
    def _summary(row) -> dict[str, Any]:
        return {"conversation_id": row.conversation_id, "title": row.title,
                "paper_ids": row.paper_ids, "turn_count": row.turn_count,
                "active_turn_id": row.active_turn_id,
                "created_at": row.created_at.isoformat(), "updated_at": row.updated_at.isoformat(),
                "last_question_at": row.last_question_at.isoformat() if row.last_question_at else None}

    def recent(self, paper_ids: list[str] | None = None, limit: int = 20, *, offset: int = 0):
        statement = select(ConversationModel)
        if paper_ids:
            statement = statement.where(ConversationModel.scope_key == scope_key(paper_ids))
        with self.database.get_session() as session:
            return [self._summary(row) for row in session.scalars(
                statement.order_by(func.coalesce(ConversationModel.last_question_at, ConversationModel.created_at).desc(),
                                   ConversationModel.conversation_id.desc())
                .offset(offset).limit(limit),
            )]

    def paper_activity(self, paper_ids: list[str]) -> dict[str, str]:
        by_scope = {scope_key([paper_id]): paper_id for paper_id in paper_ids}
        latest = func.max(ConversationModel.last_question_at)
        with self.database.get_session() as session:
            rows = session.execute(select(ConversationModel.scope_key, latest).where(
                ConversationModel.scope_key.in_(by_scope), ConversationModel.last_question_at.is_not(None),
            ).group_by(ConversationModel.scope_key))
            return {by_scope[scope]: last_question.isoformat() for scope, last_question in rows}

    def rename(self, conversation_id: str, title: str) -> dict[str, Any]:
        with self.database.get_session() as session:
            row = session.get(ConversationModel, conversation_id, with_for_update=True)
            if row is None:
                raise KeyError(conversation_id)
            row.title = title
            row.auto_title_pending = False
            session.commit()
            return self._summary(row)

    def delete(self, conversation_id: str) -> None:
        cutoff = utc_now() - timedelta(seconds=self.settings.lease_seconds)
        with self.database.get_session() as session:
            row = session.get(ConversationModel, conversation_id, with_for_update=True)
            if row is None:
                raise KeyError(conversation_id)
            if row.active_turn_id and (row.active_since is None or row.active_since >= cutoff):
                raise ConversationBusyError("当前对话正在生成回答，请等回答结束后再删除。")
            turns = select(ConversationTurnModel.turn_id).where(ConversationTurnModel.conversation_id == conversation_id)
            session.execute(delete(QuestionAnswerModel).where(QuestionAnswerModel.answer_id.in_(turns)))
            session.execute(delete(MultiPaperAnswerModel).where(MultiPaperAnswerModel.answer_id.in_(turns)))
            session.execute(delete(ConversationTurnModel).where(ConversationTurnModel.conversation_id == conversation_id))
            session.delete(row)
            session.commit()

    def get(self, conversation_id: str, *, limit: int = 50, before: int | None = None):
        with self.database.get_session() as session:
            row = session.get(ConversationModel, conversation_id)
            if row is None:
                raise KeyError(conversation_id)
            statement = select(ConversationTurnModel).where(
                ConversationTurnModel.conversation_id == conversation_id,
            )
            if before is not None:
                statement = statement.where(ConversationTurnModel.turn_number < before)
            turns = list(reversed(session.scalars(statement.order_by(
                ConversationTurnModel.turn_number.desc()).limit(limit + 1)).all()))
            has_older = len(turns) > limit
            turns = turns[-limit:]
            return {**self._summary(row), "has_older": has_older, "turns": [
                {"turn_id": t.turn_id, "turn_number": t.turn_number, "status": t.status,
                 "question": t.question, "retrieval_question": t.retrieval_question,
                 "answer": t.answer, "context": t.context, "error": t.error,
                 "created_at": t.created_at.isoformat()} for t in turns
            ]}

    def begin(self, conversation_id: str, question: str, *, answer_mode: AnswerMode = "standard",
              model_id: str | None = None, single_paper_supplement: bool | None = None) -> PreparedTurn:
        now = utc_now()
        cutoff = now - timedelta(seconds=self.settings.lease_seconds)
        with self.database.get_session() as session:
            row = session.get(ConversationModel, conversation_id)
            if row is None:
                raise KeyError(conversation_id)
            profile = get_answer_model(model_id) if model_id else None
            settings = self.settings
            if profile:
                settings = settings.model_copy(update={
                    "prompt_max_chars": min(settings.prompt_max_chars, profile.prompt_max_chars or settings.prompt_max_chars),
                    "max_output_tokens": min(settings.max_output_tokens, profile.max_output_tokens or settings.max_output_tokens),
                })
            papers = self.questions.validate_papers(row.paper_ids)
            turn_id = uuid4().hex
            old_active = row.active_turn_id
            values = {"active_turn_id": turn_id, "active_since": now, "turn_count": row.turn_count + 1,
                      "updated_at": now, "last_question_at": now}
            title_question = title_model_id = None
            if row.auto_title_pending:
                title_question, title_model_id = question, model_id
                if row.turn_count == 0:
                    values["title"] = case((ConversationModel.auto_title_pending, _short_title(question) or "新对话"),
                                           else_=ConversationModel.title)
                else:
                    first = session.scalar(select(ConversationTurnModel).where(
                        ConversationTurnModel.conversation_id == conversation_id,
                    ).order_by(ConversationTurnModel.turn_number).limit(1))
                    if first is not None:
                        title_question, title_model_id = first.question, (first.context or {}).get("model_id")
            result = session.execute(update(ConversationModel).where(
                ConversationModel.conversation_id == conversation_id,
                ConversationModel.turn_count == row.turn_count,
                or_(ConversationModel.active_turn_id.is_(None), ConversationModel.active_since < cutoff),
            ).values(**values),
                execution_options={"synchronize_session": False})
            if result.rowcount != 1:
                raise ConversationBusyError("当前会话正在生成回答，请等待完成后继续。")
            if old_active:
                session.execute(update(ConversationTurnModel).where(
                    ConversationTurnModel.turn_id == old_active,
                    ConversationTurnModel.status == "generating",
                ).values(status="interrupted", error="上次生成已失联，请重新提问。", finished_at=now))
            completed = session.scalars(select(ConversationTurnModel).where(
                ConversationTurnModel.conversation_id == conversation_id,
                ConversationTurnModel.status == "completed",
            ).order_by(ConversationTurnModel.turn_number.desc()).limit(self.settings.history_max_turns)).all()
            history = bounded_history(list(reversed(completed)), self.settings)
            context = {"answer_mode": answer_mode, "history_turns": len(history) // 2,
                       "history_chars": len(json.dumps(history, ensure_ascii=False)),
                       "history_max_turns": self.settings.history_max_turns,
                       "history_max_chars": self.settings.history_max_chars,
                       "prompt_max_chars": settings.prompt_max_chars}
            if len(papers) == 1 and single_paper_supplement is not None:
                context["single_paper_supplement"] = single_paper_supplement
            if profile:
                context.update(model_id=profile.id, model_label=profile.label)
            session.add(ConversationTurnModel(
                turn_id=turn_id, conversation_id=conversation_id, turn_number=row.turn_count + 1,
                question=question, status="generating", context=context,
            ))
            session.commit()
            return PreparedTurn(conversation_id, turn_id, question, list(row.paper_ids),
                                papers, history, context, settings, answer_mode, model_id, title_question, title_model_id)

    def stream(self, turn: PreparedTurn) -> Iterator[dict[str, Any]]:
        completed = False
        try:
            yield {"event": "meta", "data": {
                "conversation_id": turn.conversation_id, "turn_id": turn.turn_id,
                "paper_ids": turn.paper_ids, "context": turn.context,
            }}
            options = {"reranker_precision": "int8"} if turn.answer_mode == "fast" else {}
            if "single_paper_supplement" in turn.context:
                options["single_paper_supplement"] = turn.context["single_paper_supplement"]
            if turn.model_id:
                options["model_id"] = turn.model_id
            reader = self.questions.reader_for(turn.paper_ids, **options)
            retrieval_question = turn.question
            with trace_span("rag.conversation_turn", input={
                "conversation_id": turn.conversation_id, "turn_id": turn.turn_id,
                "paper_ids": turn.paper_ids,
                "answer_mode": turn.answer_mode,
            }) as span:
                for event in reader.qa.stream(
                    turn.paper_ids, turn.question,
                    history=turn.history, paper_titles=turn.papers,
                    prompt_max_chars=turn.settings.prompt_max_chars,
                    max_tokens=turn.settings.max_output_tokens,
                ):
                    if event["event"] == "status" and "retrieval_question" in event["data"]:
                        retrieval_question = event["data"]["retrieval_question"]
                    if event["event"] == "status" and "prompt_chars" in event["data"]:
                        turn.context["prompt_chars"] = event["data"]["prompt_chars"]
                    if event["event"] == "status" and event["data"].get("stage") == "grounded":
                        turn.context.update({field: event["data"][field]
                                             for field in ("evidence_status", "supplemented", "extra_chunks")})
                    if event["event"] == "answer":
                        answer = event["data"]
                        title = _generate_title(turn.title_question, turn.title_model_id) if turn.title_question else None
                        self._complete(turn, retrieval_question, answer, title=title)
                        span.update(output={"answer_id": turn.turn_id,
                                            "source_count": len(answer.get("sources", []))})
                        completed = True
                        yield {"event": "done", "data": {
                            "conversation_id": turn.conversation_id, "turn_id": turn.turn_id,
                            "answer_id": turn.turn_id, "answer": answer,
                            "retrieval_question": retrieval_question, "context": turn.context,
                        }}
                        return
                    yield event
            raise RAGGenerationError("回答流未完整结束。")
        except GeneratorExit:
            if not completed:
                self.fail(turn, "cancelled", "连接已断开，本轮未完成，未加入后续上下文。")
            raise
        except (DeepSeekNetworkError, DeepSeekTimeoutError) as exc:
            label = turn.context.get("model_label") or "所选模型"
            if isinstance(exc, DeepSeekTimeoutError):
                message = f"{label} 响应超时。请重试，或切换回答模型。"
            elif turn.model_id == "qwen":
                message = f"无法连接 {label}。请确认千问服务已启动，或切换回答模型后重试。"
            else:
                message = f"与 {label} 的连接失败或中断。请重试，或切换回答模型。"
            self.fail(turn, "failed", message)
            raise RAGGenerationError(message) from exc
        except Exception:
            self.fail(turn, "failed", "本轮生成失败，未加入后续上下文，请重试。")
            raise
        finally:
            if not completed:
                self.fail(turn, "cancelled", "本轮未完成，请重试。")
            flush_traces()

    def _complete(self, turn, retrieval_question, answer, *, title=None):
        with self.database.get_session() as session:
            released = session.execute(update(ConversationModel).where(
                ConversationModel.conversation_id == turn.conversation_id,
                ConversationModel.active_turn_id == turn.turn_id,
            ).values(active_turn_id=None, active_since=None, updated_at=utc_now()))
            if released.rowcount != 1:
                raise ConversationBusyError("本轮生成已过期，请刷新会话。")
            if title:
                session.execute(update(ConversationModel).where(
                    ConversationModel.conversation_id == turn.conversation_id, ConversationModel.auto_title_pending.is_(True),
                ).values(title=title, auto_title_pending=False))
            row = session.get(ConversationTurnModel, turn.turn_id)
            row.status, row.answer = "completed", answer
            row.retrieval_question, row.context, row.finished_at = retrieval_question, turn.context, utc_now()
            if len(turn.paper_ids) == 1:
                session.add(QuestionAnswerModel(answer_id=turn.turn_id, paper_id=turn.paper_ids[0],
                                               question=turn.question, answer=answer))
            else:
                session.add(MultiPaperAnswerModel(answer_id=turn.turn_id, paper_ids=turn.paper_ids,
                                                 question=turn.question, answer=answer))
            session.commit()

    def fail(self, turn, status, message):
        with self.database.get_session() as session:
            session.execute(update(ConversationTurnModel).where(
                ConversationTurnModel.turn_id == turn.turn_id,
                ConversationTurnModel.status == "generating",
            ).values(status=status, error=message, finished_at=utc_now()))
            session.execute(update(ConversationModel).where(
                ConversationModel.conversation_id == turn.conversation_id,
                ConversationModel.active_turn_id == turn.turn_id,
            ).values(active_turn_id=None, active_since=None))
            session.commit()
