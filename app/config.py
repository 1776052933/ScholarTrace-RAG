"""Validated, server-owned model provider configuration for M2."""
from __future__ import annotations

import os
from typing import Annotated, Literal
from urllib.parse import urlsplit

from ai_components.provider import DEFAULT_BASE_URL, DEFAULT_MODEL, resolve_provider
from pydantic import BaseModel, ConfigDict, Field, SecretStr, TypeAdapter, field_validator


AnswerMode = Literal["standard", "fast"]
AnswerModelId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")]
ResearchModelId = Literal["deepseek", "openai", "gemini", "grok", "claude", "qwen-cloud", "kimi", "glm", "local-qwen"]
RESEARCH_MODEL_NAME_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9_.:@/-]{0,199}$"


class AnswerModelUnavailableError(ValueError):
    pass


class ModelSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    api_key: SecretStr = SecretStr("")
    model: str = Field(default=DEFAULT_MODEL, min_length=1)
    base_url: str = Field(default=DEFAULT_BASE_URL, min_length=1)
    timeout_seconds: float = Field(default=60.0, gt=0)

    @classmethod
    def from_env(cls) -> "ModelSettings":
        def legacy_key() -> str:
            try:
                from API_key.key_manager import key_get
                return str(key_get("deepseek") or "").strip()
            except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
                return ""
        provider = resolve_provider(key_fallback=legacy_key)
        return cls(
            api_key=SecretStr(provider.api_key),
            model=provider.model,
            base_url=provider.base_url,
            timeout_seconds=os.getenv("DEEPSEEK_TIMEOUT") or 60.0,
        )

    def client_kwargs(self) -> dict[str, str]:
        return {
            "api_key": self.api_key.get_secret_value(),
            "model": self.model,
            "base_url": self.base_url.rstrip("/"),
        }

    def for_single_paper(self) -> "ModelSettings":
        cloud = urlsplit(self.base_url)
        key = os.getenv("SINGLE_PAPER_DEEPSEEK_API_KEY", "").strip()
        if not key and cloud.scheme == "https" and cloud.netloc == "api.deepseek.com":
            key = self.api_key.get_secret_value()
        return self.model_copy(update={"api_key": SecretStr(key), "model": "deepseek-v4-pro",
                                       "base_url": DEFAULT_BASE_URL})


class AnswerModel(ModelSettings):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    id: AnswerModelId
    label: str = Field(min_length=1, max_length=80)
    api_key: SecretStr = Field(min_length=1)
    model: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    thinking: bool | None = None
    json_output: bool = False
    prompt_max_chars: int | None = Field(default=None, ge=4000, le=200000)
    max_output_tokens: int | None = Field(default=None, ge=128, le=8192)

    @field_validator("base_url")
    @classmethod
    def http_endpoint(cls, value: str) -> str:
        url = urlsplit(value)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("expected a server URL without embedded credentials")
        return value.rstrip("/")


def configured_answer_models() -> dict[str, AnswerModel]:
    default = ModelSettings.from_env()
    models = {}
    try:
        deepseek = default.for_single_paper()
        if deepseek.api_key.get_secret_value():
            models["deepseek"] = AnswerModel(**deepseek.model_dump(), id="deepseek", label="DeepSeek V4 Pro",
                                             thinking=False, json_output=True)

        local_key = os.getenv("LOCAL_QWEN_API_KEY", "").strip()
        local_url = os.getenv("LOCAL_QWEN_BASE_URL", "").strip()
        if default.model == "qwen3-4b-local" and urlsplit(default.base_url).hostname in {
                "127.0.0.1", "localhost", "host.docker.internal", "::1"}:
            local_key = local_key or default.api_key.get_secret_value()
            local_url = local_url or default.base_url
        if local_key:
            models["qwen"] = AnswerModel(id="qwen", label="Qwen3-4B（本机）", model="qwen3-4b-local",
                                         api_key=local_key, base_url=local_url or "http://127.0.0.1:18510/v1",
                                         timeout_seconds=180, prompt_max_chars=16000, max_output_tokens=1024)

        raw = os.getenv("RAG_ANSWER_MODELS_JSON", "").strip()
        for item in TypeAdapter(list[AnswerModel]).validate_json(raw or "[]"):
            if item.id in models:
                raise ValueError("duplicate model id")
            models[item.id] = item
    except ValueError:
        raise AnswerModelUnavailableError("回答模型配置有误，请检查模型列表和连接地址。") from None
    return models


def get_answer_model(model_id: str | None = None) -> AnswerModel:
    models = configured_answer_models()
    if model_id is None and models:
        return next(iter(models.values()))
    if model_id in models:
        return models[model_id]
    raise AnswerModelUnavailableError("所选回答模型未配置。" if model_id else "请在 API 服务端配置回答模型。")
