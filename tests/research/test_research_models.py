import json
from types import SimpleNamespace

import httpx
import pytest

from ai_components.provider import chat_response
from app.api.schemas import ResearchOptions
from app.services import research_models
from app.services.research_models import ResearchModelConfig, ResearchModelError, ResearchModelListRequest, ResearchModels


def test_cloud_key_is_verified_and_never_returned(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    registry = ResearchModels(tmp_path)
    assert not next(item for item in registry.catalog().models if item.id == "openai").configured

    def models(url, *, headers, **_):
        request = httpx.Request("GET", url)
        assert url == "https://api.openai.com/v1/models"
        if headers["Authorization"] != "Bearer dummy-openai-key":
            return httpx.Response(401, request=request, json={"error": "test secret rejection"})
        return httpx.Response(200, request=request, json={"data": [{"id": "gpt-6-luna"}]})

    monkeypatch.setattr(httpx, "get", models)
    assert registry.save("openai", ResearchModelConfig(api_key="dummy-openai-key")).ok
    with pytest.raises(ResearchModelError, match="密钥或访问权限"):
        registry.save("openai", ResearchModelConfig(api_key="invalid-test-key"))
    restored = ResearchModels(tmp_path)
    assert "dummy-openai-key" not in restored.catalog().model_dump_json()
    assert next(item for item in restored.catalog().models if item.id == "openai").label == "gpt-6-luna（API 调用）"
    assert restored.save("openai", ResearchModelConfig()).ok
    assert restored.select("openai").settings.model == "gpt-6-luna"


def test_saving_second_deepseek_model_preserves_first_and_hides_legacy_default(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    calls = []

    def list_models(url, *, headers, **_):
        calls.append(headers["Authorization"])
        return httpx.Response(200, request=httpx.Request("GET", url), json={"data": [
            {"id": "deepseek-v4-pro"}, {"id": "deepseek-flash"}, {"id": "other-model"},
        ]})

    monkeypatch.setattr(httpx, "get", list_models)
    registry = ResearchModels(tmp_path)
    old_store = tmp_path / "private" / "research_models.json"
    old_store.parent.mkdir()
    old_store.write_text(json.dumps({"deepseek": {
        "model": "deepseek-v4-pro", "api_key": "shared-fixture-key", "verified": True,
    }}), encoding="utf-8")
    assert registry.catalog().default_label is None
    assert registry.save("deepseek", ResearchModelConfig(model="deepseek-flash")).saved
    profile = next(item for item in registry.catalog().models if item.id == "deepseek")
    assert profile.enabled_models == ["deepseek-v4-pro", "deepseek-flash"]
    assert registry.select("deepseek", model_name="deepseek-v4-pro").settings.model == "deepseek-v4-pro"
    assert registry.select("deepseek", model_name="deepseek-flash").settings.model == "deepseek-flash"
    assert registry.select("deepseek").settings.model == "deepseek-flash"
    with pytest.raises(ResearchModelError, match="添加所选型号"):
        registry.select("deepseek", model_name="other-model")
    assert calls == ["Bearer shared-fixture-key"] * 4


def test_local_path_is_private_and_limited_to_configured_model_directory(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    model_dir.joinpath("study.gguf").write_bytes(b"GGUF\0")
    tmp_path.joinpath("outside.gguf").write_bytes(b"GGUF\0")
    monkeypatch.setenv("RESEARCH_LOCAL_MODEL_ROOT", str(model_dir))
    monkeypatch.setenv("SCHOLARTRACE_LOCAL_MODELS_DIR", "F:/qwen/models")
    monkeypatch.setenv("LOCAL_QWEN_API_KEY", "fixture-local-secret")
    monkeypatch.setenv("LOCAL_QWEN_BASE_URL", "http://host.docker.internal:18510/v1")
    registry = ResearchModels(tmp_path)

    def stopped(req, **_):
        raise httpx.ConnectError("fixture offline")

    monkeypatch.setattr(httpx, "get", stopped)
    result = registry.save("local-qwen", ResearchModelConfig(model_path="F:/qwen/models/study.gguf"))
    assert result.saved and not result.ok
    assert next(item for item in registry.catalog().models if item.id == "local-qwen").label == "study（本地大模型）"
    with pytest.raises(ResearchModelError, match="本地模型服务尚未连接"):
        registry.select("local-qwen")
    with pytest.raises(ResearchModelError, match="找不到可读的 GGUF"):
        registry.save("local-qwen", ResearchModelConfig(model_path="../outside.gguf"))
    assert all(value not in registry.catalog().model_dump_json() for value in ("study.gguf", "fixture-local-secret"))


@pytest.mark.parametrize(("provider", "model", "base_url"), [
    ("grok", "grok-4.7", "https://api.grok.com/v1"),
    ("claude", "claude-sonnet-5-6", "https://api.anthropic.com/v1"),
    ("qwen-cloud", "qwen-plus", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    ("kimi", "kimi-k3.1-pro", "https://api.moonshot.cn/v1"),
    ("glm", "glm-5.4", "https://open.bigmodel.cn/api/paas/v4"),
])
def test_api_presets_verify_and_resolve_official_models(tmp_path, monkeypatch, provider, model, base_url):
    def list_models(url, *, headers, params, **_):
        assert url == f"{base_url}/models"
        assert headers["Authorization"] == "Bearer fixture-api-key"
        if provider == "claude":
            assert headers["anthropic-version"] == "2026-10-21"
            assert params == {"limit": 1000}
        return httpx.Response(200, request=httpx.Request("GET", url), json={"data": [{"id": model}]})

    monkeypatch.setattr(httpx, "get", list_models)
    registry = ResearchModels(tmp_path)
    assert registry.save(provider, ResearchModelConfig(api_key="fixture-api-key")).saved
    options = ResearchOptions(query="Test search", research_model_id=provider)
    assert registry.select(options.research_model_id).settings.base_url == base_url
    item = next(item for item in registry.catalog().models if item.id == provider)
    assert item.checked and item.label == f"{model}（API 调用）"


def test_openai_reasoning_models_receive_compatible_chat_arguments():
    client = SimpleNamespace(base_url="https://api.openai.com/v1",
                             chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: kwargs)))
    arguments = chat_response(client, "gpt-6-luna", [], 5, temperature=0, max_tokens=250)
    assert arguments["max_completion_tokens"] == 250
    assert arguments["reasoning_effort"] == "none"
    assert "temperature" not in arguments and "max_tokens" not in arguments


def test_kimi_k3_uses_its_supported_sampling_and_output_parameters():
    client = SimpleNamespace(base_url="https://api.moonshot.cn/v1",
                             chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: kwargs)))
    arguments = chat_response(client, "kimi-k3.1-pro", [], 5, temperature=0, max_tokens=250)
    assert arguments["max_completion_tokens"] == 250
    assert "temperature" not in arguments and "max_tokens" not in arguments


def test_cloud_catalog_paginates_filters_and_keeps_each_credentials_list_separate(tmp_path, monkeypatch):
    calls = []

    def list_models(url, *, headers, params, **_):
        calls.append((headers["Authorization"], params))
        if headers["Authorization"] == "Bearer other-fixture-key":
            payload = {"data": [{"id": "other-chat-model"}]}
        elif params and params.get("after") == "page-1":
            payload = {"has_more": False, "data": [
                {"id": "new-model-instruct"},
                {"id": "custom-voice", "output_modalities": ["audio"]},
            ]}
        else:
            payload = {"has_more": True, "last_id": "page-1", "data": [
                {"id": "gpt-new-chat", "aliases": ["gpt-new"]},
                {"id": "text-embedding-3-small"},
                {"id": "gpt-retired", "lifecycle": "retired"},
            ]}
        return httpx.Response(200, request=httpx.Request("GET", url), json=payload)

    monkeypatch.setattr(httpx, "get", list_models)
    registry = ResearchModels(tmp_path)
    request = ResearchModelListRequest(api_key="first-fixture-key")
    result = registry.available_models("openai", request)
    assert result.models == ["gpt-new", "gpt-new-chat", "new-model-instruct"]
    assert registry.available_models("openai", request) == result
    assert len(calls) == 2
    other = registry.available_models("openai", ResearchModelListRequest(api_key="other-fixture-key"))
    assert other.models == ["other-chat-model"]
    assert not registry._file.exists()


def test_cloud_catalog_refreshes_saved_credentials_and_keeps_last_success_on_failure(tmp_path, monkeypatch):
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY", "XAI_API_KEY", "ANTHROPIC_API_KEY", "DASHSCOPE_API_KEY",
                "MOONSHOT_API_KEY", "ZHIPUAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "saved-fixture-key")
    monkeypatch.setattr(ResearchModels, "_resolve", _configured_openai_only(ResearchModels._resolve))
    ticks = [0.0]
    calls = []
    monkeypatch.setattr(research_models, "monotonic", lambda: ticks[0])

    def list_models(url, **_):
        calls.append(url)
        if len(calls) == 2:
            return httpx.Response(503, request=httpx.Request("GET", url))
        return httpx.Response(200, request=httpx.Request("GET", url), json={
            "data": [{"id": "original-chat" if len(calls) == 1 else "new-chat"}],
        })

    monkeypatch.setattr(httpx, "get", list_models)
    registry = ResearchModels(tmp_path)
    request = ResearchModelListRequest()
    assert registry.available_models("openai", request).models == ["original-chat"]
    registry.refresh_configured_model_lists()
    assert len(calls) == 1
    ticks[0] = 86401.0
    registry.refresh_configured_model_lists()
    cached = registry.available_models("openai", request)
    assert cached.stale and cached.models == ["original-chat"]
    assert len(calls) == 2
    refreshed = registry.available_models("openai", ResearchModelListRequest(refresh=True))
    assert not refreshed.stale and refreshed.models == ["new-chat"]


def _configured_openai_only(resolve):
    def select_openai(self, model_id, saved):
        if model_id != "openai":
            raise ResearchModelError("Fixture: no configured key")
        return resolve(self, model_id, saved)
    return select_openai
