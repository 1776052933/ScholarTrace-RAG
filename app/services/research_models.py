"""Private configuration and connection checks for the paper-search workflow."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path, PureWindowsPath
import re
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic
from typing import Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from app.config import ModelSettings, RESEARCH_MODEL_NAME_PATTERN, ResearchModelId


_LOCAL_ID = "local-qwen"
_LOCAL_FILE = "Qwen3-4B-Q4_K_M.gguf"


@dataclass(frozen=True)
class _ProviderPreset:
    label: str
    model: str
    base_url: str
    key_env: str


_PROVIDERS = {
    "deepseek": _ProviderPreset("DeepSeek", "deepseek-v4-pro", "https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "openai": _ProviderPreset("OpenAI", "gpt-6-luna", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "gemini": _ProviderPreset("Google Gemini", "gemini-3.8-flash", "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "grok": _ProviderPreset("xAI（Grok）", "grok-4.7", "https://api.grok.com/v1", "XAI_API_KEY"),
    "claude": _ProviderPreset("Anthropic（Claude）", "claude-sonnet-5-6", "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY"),
    "qwen-cloud": _ProviderPreset("阿里云百炼（通义千问）", "qwen-plus", "https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
    "kimi": _ProviderPreset("月之暗面（Kimi）", "kimi-k3.1-pro", "https://api.moonshot.cn/v1", "MOONSHOT_API_KEY"),
    "glm": _ProviderPreset("智谱 AI（GLM）", "glm-5.4", "https://open.bigmodel.cn/api/paas/v4", "ZHIPUAI_API_KEY"),
}
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}
_LEGACY_DEEPSEEK_MODELS = {"deepseek-chat", "deepseek-reasoner"}
_NON_DIALOGUE = re.compile(
    r"(?:^|[./:_-])(?:embedding[s]?|embed|rerank(?:er)?|tts|stt|whisper|transcrib\w*|transcription|"
    r"speech|voice|audio|image[s]?|imagen|dall-e|imagine|video|veo|sora|realtime|live|moderation|"
    r"robotics|computer-use|search|codex)(?=$|[./:_-])|^(?:babbage|davinci|gpt-3\.5-turbo-instruct)(?:-|$)", re.I,
)
_MODEL_LIST_TTL = 24 * 60 * 60
_MODEL_LIST_RETRY = 60


def _display_label(model: str, kind: Literal["api", "local"]) -> str:
    method = "本地大模型" if kind == "local" else "API 调用"
    return f"{model}（{method}）"


class ResearchModelError(ValueError):
    """A safe message that can be shown in the UI."""


class ResearchModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, str_strip_whitespace=True)

    model: str | None = Field(default=None, pattern=RESEARCH_MODEL_NAME_PATTERN)
    api_key: SecretStr | None = Field(default=None, max_length=4096)
    model_path: SecretStr | None = Field(default=None, max_length=1024)


class ResearchModelOption(BaseModel):
    id: ResearchModelId
    provider: str
    kind: Literal["api", "local"]
    label: str
    model: str | None = None
    enabled_models: list[str] = Field(default_factory=list)
    configured: bool
    checked: bool = False


class ResearchModelCatalog(BaseModel):
    default_label: str | None
    models: list[ResearchModelOption]


class ResearchModelCheck(BaseModel):
    ok: bool
    message: str
    saved: bool = False


class ResearchModelListRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    api_key: SecretStr | None = Field(default=None, max_length=4096)
    refresh: bool = False


class ResearchModelList(BaseModel):
    models: list[str]
    updated_at: datetime
    stale: bool = False
    message: str = ""


@dataclass(frozen=True)
class _ModelListCache:
    result: ResearchModelList | None
    refresh_after: float
    error: str = ""

    def response(self) -> ResearchModelList:
        if self.result is None:
            raise ResearchModelError(self.error)
        return self.result.model_copy(update={"stale": bool(self.error), "message": self.error})


@dataclass(frozen=True)
class SelectedResearchModel:
    settings: ModelSettings
    label: str
    kind: Literal["api", "local"]


class ResearchModels:
    def __init__(self, data_root: Path):
        self._file = data_root / "private" / "research_models.json"
        self._lock = Lock()
        self._model_list_lock = Lock()
        self._model_lists: OrderedDict[tuple[str, str], _ModelListCache] = OrderedDict()

    def catalog(self) -> ResearchModelCatalog:
        saved = self._read()
        default = ModelSettings.from_env()
        host = urlsplit(default.base_url).hostname
        kind = "local" if host in _LOCAL_HOSTS else "api"
        name = default.model
        if kind == "local":
            name = (self._local_display_name(saved) if name == "qwen3-4b-local" or name.startswith("scholartrace-local-")
                    else PureWindowsPath(name).stem)
        default_label = None if host == "api.deepseek.com" and name in _LEGACY_DEEPSEEK_MODELS else _display_label(name, kind)
        return ResearchModelCatalog(default_label=default_label, models=[
            self._option(model_id, saved) for model_id in (*_PROVIDERS, _LOCAL_ID)
        ])

    def select(self, model_id: ResearchModelId | None, *, model_name: str | None = None) -> SelectedResearchModel:
        selected = self.resolve(model_id, model_name=model_name)
        if model_id is not None:
            self._probe(selected)
        return selected

    def resolve(self, model_id: ResearchModelId | None, *, model_name: str | None = None) -> SelectedResearchModel:
        if model_name is not None and model_id in {None, _LOCAL_ID}:
            raise ResearchModelError("请为已配置的云端厂商选择已添加的型号。")
        if model_id is None:
            default = ModelSettings.from_env()
            kind = "local" if urlsplit(default.base_url).hostname in _LOCAL_HOSTS else "api"
            return SelectedResearchModel(default, default.model, kind)
        saved = self._read()
        if model_name is not None:
            entry = saved.get(model_id, {})
            if model_name not in _enabled_cloud_models(entry, _PROVIDERS[model_id].model):
                raise ResearchModelError("请先在「配置检索模型」中添加所选型号。")
            saved[model_id] = {**entry, "model": model_name}
        return self._resolve(model_id, saved)

    def check(self, model_id: ResearchModelId) -> ResearchModelCheck:
        try:
            self._probe(self._resolve(model_id, self._read()))
        except ResearchModelError as exc:
            return ResearchModelCheck(ok=False, message=str(exc))
        return ResearchModelCheck(ok=True, message="连接正常，服务端已识别配置的模型。")

    def available_models(self, model_id: ResearchModelId, request: ResearchModelListRequest) -> ResearchModelList:
        if model_id == _LOCAL_ID:
            raise ResearchModelError("本地模型从 GGUF 文件配置，无需读取厂商模型列表。")
        saved = self._read()
        if key := _clean_key(request.api_key):
            saved[model_id] = {**saved.get(model_id, {}), "api_key": key}
        selected = self._resolve(model_id, saved)
        key_fingerprint = sha256(selected.settings.api_key.get_secret_value().encode()).hexdigest()
        cache_key = model_id, key_fingerprint
        with self._model_list_lock:
            cached = self._model_lists.get(cache_key)
            if cached:
                self._model_lists.move_to_end(cache_key)
                if not request.refresh and monotonic() < cached.refresh_after:
                    return cached.response()

        try:
            rows = self._fetch_models(selected)
            names = _model_ids(rows, text_only=True)
            if not names:
                raise ResearchModelError("厂商没有返回符合筛选条件的文本对话模型，请检查该密钥的模型访问权限。")
            result = ResearchModelList(models=sorted(names, key=str.casefold), updated_at=datetime.now(timezone.utc))
            updated = _ModelListCache(result, monotonic() + _MODEL_LIST_TTL)
        except ResearchModelError as exc:
            updated = _ModelListCache(cached.result if cached else None, monotonic() + _MODEL_LIST_RETRY, str(exc))

        with self._model_list_lock:
            latest = self._model_lists.get(cache_key)
            if updated.error and latest is not cached and latest and latest.result:
                return latest.response()
            self._model_lists[cache_key] = updated
            self._model_lists.move_to_end(cache_key)
            if len(self._model_lists) > 32:
                self._model_lists.popitem(last=False)
        return updated.response()

    def refresh_configured_model_lists(self) -> None:
        for model_id in _PROVIDERS:
            try:
                self.available_models(model_id, ResearchModelListRequest())
            except ResearchModelError:
                continue  # No saved key, or the failure is reported through the catalog cache.

    def save(self, model_id: ResearchModelId, config: ResearchModelConfig) -> ResearchModelCheck:
        with self._lock:
            saved = self._read()
            if model_id == _LOCAL_ID:
                if config.api_key is not None or config.model is not None:
                    raise ResearchModelError("本地模型只需填写 GGUF 路径。")
                supplied = config.model_path.get_secret_value().strip() if config.model_path else ""
                filename = self._local_file(supplied or self._saved_local_file(saved))
                saved[_LOCAL_ID] = {"file": filename}
                self._write(saved)
                check = self.check(_LOCAL_ID)
                return ResearchModelCheck(ok=check.ok, message=f"模型路径已保存。{check.message}", saved=True)

            if config.model_path is not None:
                raise ResearchModelError("云端模型需要模型名称和 API Key。")
            previous = saved.get(model_id, {})
            model = config.model or previous.get("model") or _PROVIDERS[model_id].model
            key = _clean_key(config.api_key)
            entry = {"model": model, "api_key": key or previous.get("api_key", "")}
            saved[model_id] = entry
            available = self._probe(self._resolve(model_id, saved))
            enabled = [name for name in _enabled_cloud_models(previous) if name in available]
            entry["enabled_models"] = list(dict.fromkeys([*enabled, model]))
            entry["verified"] = True
            self._write(saved)
            return ResearchModelCheck(ok=True, message="连接正常，型号已加入检索列表。", saved=True)

    def _option(self, model_id: ResearchModelId, saved: dict) -> ResearchModelOption:
        entry = saved.get(model_id, {})
        if model_id == _LOCAL_ID:
            kind, provider, model = "local", "本地模型", None
            name = self._local_display_name(saved)
        else:
            preset = _PROVIDERS[model_id]
            kind, provider, model = "api", preset.label, entry.get("model") or preset.model
            name = model
        try:
            self._resolve(model_id, saved)
            configured = True
        except ResearchModelError:
            configured = False
        enabled_models = _enabled_cloud_models(entry, model) if configured and kind == "api" else []
        return ResearchModelOption(id=model_id, provider=provider, kind=kind, label=_display_label(name, kind), model=model,
                                   enabled_models=enabled_models, configured=configured, checked=configured and bool(entry.get("verified")))

    def _resolve(self, model_id: ResearchModelId, saved: dict) -> SelectedResearchModel:
        entry = saved.get(model_id, {})
        if model_id == _LOCAL_ID:
            filename = self._local_file(self._saved_local_file(saved))
            key = os.getenv("LOCAL_QWEN_API_KEY", "").strip()
            endpoint = os.getenv("LOCAL_QWEN_BASE_URL", "http://127.0.0.1:18510/v1").strip()
            if not key:
                default = ModelSettings.from_env()
                if default.model == "qwen3-4b-local" and urlsplit(default.base_url).hostname in _LOCAL_HOSTS:
                    key = default.api_key.get_secret_value()
                    endpoint = default.base_url
            if not key or urlsplit(endpoint).hostname not in _LOCAL_HOSTS:
                raise ResearchModelError("本地服务还未配置，请先运行项目的千问启动脚本。")
            alias = "qwen3-4b-local" if filename.lower() == _LOCAL_FILE.lower() else (
                "scholartrace-local-" + sha256(filename.lower().encode("utf-8")).hexdigest()[:12]
            )
            settings = ModelSettings(api_key=SecretStr(key), model=alias, base_url=endpoint, timeout_seconds=180)
            return SelectedResearchModel(settings, "本地模型（llama.cpp）", "local")

        preset = _PROVIDERS[model_id]
        key = entry.get("api_key") or ""
        if not key:
            if model_id == "deepseek":
                key = ModelSettings.from_env().for_single_paper().api_key.get_secret_value()
            else:
                key = os.getenv(preset.key_env, "").strip()
        if not key:
            raise ResearchModelError(f"请先配置 {preset.label} 的 API Key。")
        model = entry.get("model") or preset.model
        settings = ModelSettings(api_key=SecretStr(key), model=model, base_url=preset.base_url, timeout_seconds=90)
        return SelectedResearchModel(settings, f"{preset.label} · {model}", "api")

    @staticmethod
    def _saved_local_file(saved: dict) -> str:
        return saved.get(_LOCAL_ID, {}).get("file") or _LOCAL_FILE

    def _local_display_name(self, saved: dict) -> str:
        filename = PureWindowsPath(self._saved_local_file(saved))
        return "Qwen3-4B" if filename.name.casefold() == _LOCAL_FILE.casefold() else filename.stem

    @staticmethod
    def _local_file(value: str) -> str:
        host_root = os.getenv("SCHOLARTRACE_LOCAL_MODELS_DIR", "F:/qwen/models" if os.name == "nt" else "./data/models")
        model_root = Path(os.getenv("RESEARCH_LOCAL_MODEL_ROOT") or host_root).resolve()
        windows_path = PureWindowsPath(value)
        try:
            if windows_path.is_absolute():
                value = windows_path.relative_to(PureWindowsPath(host_root)).as_posix()
            elif Path(value).is_absolute():
                value = Path(value).relative_to(model_root).as_posix()
            elif windows_path.drive or windows_path.root:
                raise ValueError
            target = (model_root / value.replace("\\", "/")).resolve()
            relative = target.relative_to(model_root).as_posix()
            if not re.fullmatch(r"[^:\x00-\x1f]+\.gguf", relative, re.IGNORECASE) or not target.is_file():
                raise ValueError
            with target.open("rb") as file:
                if file.read(4) != b"GGUF":
                    raise ValueError
        except (OSError, ValueError, RuntimeError):
            raise ResearchModelError("在已配置的本机模型目录中找不到可读的 GGUF 文件。请检查路径。") from None
        return relative

    def _probe(self, selected: SelectedResearchModel) -> set[str]:
        names = _model_ids(self._fetch_models(selected))
        if selected.settings.model not in names:
            message = ("本地服务正在运行其他模型。请重启本地服务以加载所选模型。" if selected.kind == "local"
                       else "密钥通过校验，服务端未列出该模型。请检查模型 ID 和权限。")
            raise ResearchModelError(message)
        return names

    @staticmethod
    def _fetch_models(selected: SelectedResearchModel) -> list[dict]:
        settings = selected.settings
        local = selected.kind == "local"
        host = urlsplit(settings.base_url).hostname
        headers = {"Authorization": f"Bearer {settings.api_key.get_secret_value()}"}
        params = {}
        cursor_parameter = {"api.anthropic.com": "after_id", "api.openai.com": "after"}.get(host)
        if host == "api.anthropic.com":
            headers["anthropic-version"] = "2026-10-21"
            params = {"limit": 1000}
        rows = []
        seen_cursors = set()
        deadline = monotonic() + (2.0 if local else 8.0)
        try:
            while monotonic() < deadline and len(seen_cursors) < 12:
                response = httpx.get(
                    f"{settings.base_url.rstrip('/')}/models", headers=headers, params=params or None,
                    timeout=max(0.1, deadline - monotonic()), follow_redirects=False, trust_env=not local,
                )
                response.raise_for_status()
                page = response.json()
                if not isinstance(page.get("data"), list):
                    raise ValueError
                rows.extend(page["data"])
                if not cursor_parameter or not page.get("has_more"):
                    return rows
                cursor = page.get("last_id")
                if not isinstance(cursor, str) or not cursor or cursor in seen_cursors:
                    break
                seen_cursors.add(cursor)
                params[cursor_parameter] = cursor
            raise ResearchModelError("读取厂商模型列表时未能完成分页，请稍后重试。")
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in {401, 403}:
                message = "密钥或访问权限校验失败，请检查密钥和服务账号。"
            elif status == 429:
                message = "模型服务当前限流，请稍后重试。"
            else:
                message = f"暂时无法验证模型服务（HTTP {status}）。"
            raise ResearchModelError(message) from None
        except ResearchModelError:
            raise
        except (httpx.RequestError, ValueError, TypeError, AttributeError):
            message = "本地模型服务尚未连接。请先运行千问启动脚本，再检查连接。" if local else "连接模型服务失败，请检查网络后重试。"
            raise ResearchModelError(message) from None

    def _read(self) -> dict:
        try:
            value = json.loads(self._file.read_text(encoding="utf-8"))
            if not isinstance(value, dict) or not all(isinstance(item, dict) for item in value.values()):
                raise ValueError
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            raise ResearchModelError("本机模型配置文件无法读取。") from None
        return value

    def _write(self, value: dict) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with NamedTemporaryFile(dir=self._file.parent, prefix=".research-models-", mode="w", encoding="utf-8", delete=False) as pending:
            staged = Path(pending.name)
            try:
                json.dump(value, pending)
                pending.flush()
                pending.close()
                staged.replace(self._file)
            finally:
                pending.close()
                staged.unlink(missing_ok=True)


def _clean_key(secret: SecretStr | None) -> str:
    value = secret.get_secret_value().strip() if secret else ""
    if any(char.isspace() or not char.isascii() for char in value):
        raise ResearchModelError("API Key 格式有误，请重新填写。")
    return value


def _enabled_cloud_models(entry: dict, fallback: str | None = None) -> list[str]:
    models = entry.get("enabled_models")
    if not isinstance(models, list):
        models = [entry.get("model") or fallback]
    return list(dict.fromkeys(name for name in models if isinstance(name, str) and re.fullmatch(RESEARCH_MODEL_NAME_PATTERN, name)))


def _model_ids(rows: list[dict], *, text_only: bool = False) -> set[str]:
    names = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        if text_only and row.get("lifecycle") in ("retired", "shutdown"):
            continue
        metadata = row.get("modalities") if isinstance(row.get("modalities"), dict) else {}
        inputs = row.get("input_modalities") or metadata.get("input")
        outputs = row.get("output_modalities") or metadata.get("output")
        if text_only and any(isinstance(values, list) and values and "text" not in values for values in (inputs, outputs)):
            continue
        aliases = row.get("aliases")
        for item in [row.get("id"), *(aliases if isinstance(aliases, list) else [])]:
            if not isinstance(item, str):
                continue
            model = item.removeprefix("models/")
            if not re.fullmatch(RESEARCH_MODEL_NAME_PATTERN, model) or (text_only and _NON_DIALOGUE.search(model)):
                continue
            names.add(model)
    return names
