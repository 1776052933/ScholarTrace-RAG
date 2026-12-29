"""搜索 Agent 配置。"""

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import dotenv_values

from API_key import key_manager


@dataclass(frozen=True)
class SearchAgentConfig:
    max_rounds: int = 3
    results_per_task: int = 10
    target_papers: int = 15
    min_relevant_papers: int = 5
    relevance_threshold: float = 0.25
    quality_threshold: float = 0.72
    coverage_threshold: float = 0.7
    request_timeout_seconds: float = 20.0
    use_llm: bool = False
    serpapi_api_key: str = field(default="", repr=False)
    openalex_api_key: str = field(default="", repr=False)
    openalex_mailto: str = ""
    pubmed_api_key: str = field(default="", repr=False)
    pubmed_email: str = ""

    @classmethod
    def from_env(cls) -> "SearchAgentConfig":
        env = os.environ
        keys = search_api_keys()
        return cls(
            max_rounds=int(env.get("SEARCH_AGENT_MAX_ROUNDS", cls.max_rounds)),
            results_per_task=int(env.get("SEARCH_AGENT_RESULTS_PER_TASK", cls.results_per_task)),
            target_papers=int(env.get("SEARCH_AGENT_TARGET_PAPERS", cls.target_papers)),
            min_relevant_papers=int(env.get("SEARCH_AGENT_MIN_RELEVANT", cls.min_relevant_papers)),
            relevance_threshold=float(env.get("SEARCH_AGENT_RELEVANCE_THRESHOLD", cls.relevance_threshold)),
            coverage_threshold=float(env.get("SEARCH_AGENT_COVERAGE_THRESHOLD", cls.coverage_threshold)),
            quality_threshold=float(env.get("SEARCH_AGENT_QUALITY_THRESHOLD", cls.quality_threshold)),
            request_timeout_seconds=float(env.get("SEARCH_AGENT_TIMEOUT", cls.request_timeout_seconds)),
            use_llm=env.get("SEARCH_AGENT_USE_LLM", "false").lower() in {"1", "true", "yes"},
            serpapi_api_key=keys["serpapi"],
            openalex_api_key=keys["openalex"],
            openalex_mailto=env.get("OPENALEX_MAILTO", ""),
            pubmed_api_key=keys["pubmed"],
            pubmed_email=env.get("PUBMED_EMAIL", ""),
        )


def search_api_keys() -> dict[str, str]:
    """Read search credentials from the backend environment or legacy local store."""
    local = dotenv_values(Path(__file__).resolve().parents[3] / ".env", interpolate=False)
    keys = {}
    for service in ("serpapi", "openalex", "semantic_scholar", "pubmed"):
        variable = f"{service.upper()}_API_KEY"
        value = (os.getenv(variable) or "").strip() or (local.get(variable) or "").strip()
        if not value:
            try:
                value = str(key_manager.key_get(service) or "").strip()
            except (OSError, RuntimeError, TypeError, ValueError):
                value = ""
        keys[service] = value
    return keys
