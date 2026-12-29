"""Streamlit's HTTP-only client for the M2 API."""
from __future__ import annotations

import os
import json
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import quote, urlencode

import httpx


@dataclass(frozen=True)
class RunOptions:
    query: str
    max_search_rounds: int = 1
    use_query_llm: bool = True
    research_model_id: str | None = None
    research_model_name: str | None = None
    enable_citation_tracking: bool = True
    publication_date_from: str | None = None
    publication_date_to: str | None = None
    max_search_results: int | None = None


class WorkflowRunError(RuntimeError):
    def __init__(self, message: str, *, turn_id: str | None = None) -> None:
        super().__init__(message)
        self.log_path = None
        self.turn_id = turn_id


def _base_url() -> str:
    return os.getenv("AUTO_PAPER_API_URL", "http://127.0.0.1:8000").rstrip("/")


def _request(method: str, path: str, *, payload: dict[str, Any] | None = None, timeout: float = 15.0) -> Any:
    try:
        with httpx.Client(base_url=_base_url(), timeout=timeout) as client:
            response = client.request(method, path, json=payload)
            response.raise_for_status()
            if response.status_code == 204:
                return None
            return response.json()
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        raise WorkflowRunError(str(detail or f"API 返回 HTTP {exc.response.status_code}")) from exc
    except (httpx.RequestError, ValueError) as exc:
        raise WorkflowRunError(f"无法连接研究 API：{exc}") from exc


def api_status() -> dict[str, Any]:
    try:
        status = _request("GET", "/api/v1/health", timeout=2.0)
    except WorkflowRunError:
        status = {}
    result = {name: bool(status.get(name)) for name in (
        "connected", "database", "deepseek", "serpapi", "openalex", "pubmed", "acl_anthology", "semantic_scholar",
    )}
    result["database_backend"] = str(status.get("database_backend") or "")
    result["database_name"] = str(status.get("database_name") or "")
    result["index_warning"] = str(status.get("index_warning") or "")
    return result


def research_models() -> dict[str, Any]:
    return _request("GET", "/api/v1/research-models", timeout=3.0)


def check_research_model(model_id: str) -> dict[str, Any]:
    return _request("POST", f"/api/v1/research-models/{model_id}/check", timeout=10.0)


def available_research_models(model_id: str, *, api_key: str = "", refresh: bool = False) -> dict[str, Any]:
    payload: dict[str, bool | str] = {"refresh": refresh}
    if api_key:
        payload["api_key"] = api_key
    return _request("POST", f"/api/v1/research-models/{model_id}/available-models", payload=payload, timeout=15.0)


def save_research_model(model_id: str, fields: dict[str, str]) -> dict[str, Any]:
    return _request("PUT", f"/api/v1/research-models/{model_id}", payload=fields, timeout=10.0)


def start_workflow(options: RunOptions) -> str:
    payload = asdict(options)
    if options.max_search_results is None:
        payload.pop("max_search_results")
    snapshot = _request("POST", "/api/v1/jobs", payload=payload)
    return str(snapshot["job_id"])


def poll_workflow(job_id: str) -> dict[str, Any]:
    return dict(_request("GET", f"/api/v1/jobs/{job_id}"))


def cancel_workflow(job_id: str) -> dict[str, Any]:
    return dict(_request("POST", f"/api/v1/jobs/{job_id}/cancel"))


def search_history(*, limit: int, offset: int) -> dict[str, Any]:
    return dict(_request("GET", f"/api/v1/search-history?limit={limit}&offset={offset}"))


def delete_search_history(job_id: str) -> None:
    _request("DELETE", f"/api/v1/search-history/{job_id}")


def research_view(job_id: str) -> dict[str, Any]:
    return dict(_request("GET", f"/api/v1/jobs/{job_id}/view"))


def stored_reading_guide(paper_id: str) -> dict[str, Any] | None:
    return _request("GET", f"/api/v1/reading-guide?{urlencode({'paper_id': paper_id})}")


def start_selected_ingestion(
    discovery_job_id: str, paper_ids: list[str], *,
    download_engine: str = "academic_oa", download_timeout: int = 30,
) -> dict[str, Any]:
    return dict(_request("POST", "/api/v1/ingestions", payload={
        "discovery_job_id": discovery_job_id,
        "paper_ids": paper_ids,
        "download_engine": download_engine,
        "download_timeout": download_timeout,
    }))


def retry_selected_ingestion(job_id: str) -> dict[str, Any]:
    return dict(_request("POST", f"/api/v1/ingestions/{job_id}/retry"))


def paper_library(limit: int | None = None) -> list[dict[str, Any]]:
    papers = []
    while limit is None or len(papers) < limit:
        size = 500 if limit is None else min(500, limit - len(papers))
        page = _request("GET", f"/api/v1/papers?recent_first=true&limit={size}&offset={len(papers)}")
        if not page or (papers and page[0]["paper_id"] == papers[0]["paper_id"]):
            break
        papers.extend(page)
        if len(page) < size:
            break
    return papers


def upload_pdf(filename: str, data: bytes, title: str, collection_id: str | None = None,
               paper_id: str | None = None, *, recovery_job_id: str | None = None) -> dict[str, Any]:
    try:
        with httpx.Client(base_url=_base_url(), timeout=httpx.Timeout(120.0, connect=10.0)) as client:
            response = client.post("/api/v1/papers/upload", files={"file": (filename, data, "application/pdf")},
                                   data={"title": title, "collection_id": collection_id or "",
                                         "paper_id": paper_id or "", "recovery_job_id": recovery_job_id or ""})
            response.raise_for_status()
            return dict(response.json())
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        raise WorkflowRunError(str(detail or f"上传失败：HTTP {exc.response.status_code}")) from exc
    except (httpx.RequestError, ValueError) as exc:
        raise WorkflowRunError(f"上传失败：{exc}") from exc


def paper_pdf(paper_id: str) -> bytes:
    try:
        with httpx.Client(base_url=_base_url(), timeout=30.0) as client:
            response = client.get("/api/v1/pdf", params={"paper_id": paper_id})
            response.raise_for_status()
            return response.content
    except httpx.HTTPError as exc:
        raise WorkflowRunError(f"无法获取 PDF：{exc}") from exc


def paper_pdf_url(paper_id: str, page: int) -> str:
    public = os.getenv("AUTO_PAPER_PUBLIC_API_URL", "").rstrip("/")
    if not public:
        internal = _base_url()
        public = (f"http://127.0.0.1:{os.getenv('SCHOLARTRACE_API_PORT', '8000')}"
                  if internal.startswith("http://api:") else internal)
    return f"{public}/api/v1/pdf?{urlencode({'paper_id': paper_id})}#page={page}"


def paper_page_preview(paper_id: str, page: int, excerpt: str) -> tuple[bytes, int]:
    try:
        with httpx.Client(base_url=_base_url(), timeout=35.0) as client:
            response = client.post("/api/v1/pdf/preview",
                                   json={"paper_id": paper_id, "page": page, "excerpt": excerpt})
            response.raise_for_status()
            return response.content, int(response.headers.get("X-Highlight-Count", "0"))
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        raise WorkflowRunError(str(detail or f"PDF 预览返回 HTTP {exc.response.status_code}")) from exc
    except (httpx.RequestError, ValueError) as exc:
        raise WorkflowRunError(f"无法加载 PDF 原文页：{exc}") from exc


def reindex_paper(paper_id: str) -> dict[str, Any]:
    return dict(_request("POST", f"/api/v1/papers/{quote(paper_id, safe='')}/reindex"))


def delete_uploaded_paper(paper_id: str) -> None:
    _request("DELETE", f"/api/v1/papers/{paper_id}")


def paper_collections() -> list[dict[str, Any]]:
    return list(_request("GET", "/api/v1/collections"))


def create_collection(name: str) -> dict[str, Any]:
    return dict(_request("POST", "/api/v1/collections", payload={"name": name}))


def rename_collection(collection_id: str, name: str) -> dict[str, Any]:
    return dict(_request("PATCH", f"/api/v1/collections/{collection_id}", payload={"name": name}))


def delete_collection(collection_id: str) -> None:
    _request("DELETE", f"/api/v1/collections/{collection_id}")


def add_collection_paper(collection_id: str, paper_id: str) -> dict[str, Any]:
    return dict(_request("POST", f"/api/v1/collections/{collection_id}/papers", payload={"paper_id": paper_id}))


def remove_collection_paper(collection_id: str, paper_id: str) -> dict[str, Any]:
    return dict(_request("DELETE", f"/api/v1/collections/{collection_id}/papers/{quote(paper_id, safe='')}"))


def ask_multiple_papers(paper_ids: list[str], question: str) -> dict[str, Any]:
    return dict(_request("POST", "/api/v1/questions/multi", payload={
        "paper_ids": paper_ids, "question": question,
    }, timeout=240.0))


def export_answer(answer_id: str) -> str:
    try:
        with httpx.Client(base_url=_base_url(), timeout=15.0) as client:
            response = client.get(f"/api/v1/answers/{answer_id}/export")
            response.raise_for_status()
            return response.text
    except (httpx.HTTPError, ValueError) as exc:
        raise WorkflowRunError(f"无法导出问答：{exc}") from exc


def ask_paper_question(paper_id: str, question: str, *, deepseek_api_key: str | None = None) -> dict[str, Any]:
    if deepseek_api_key:
        raise WorkflowRunError("M2 的模型密钥在 API 服务端配置")
    response = _request("POST", "/api/v1/questions", payload={"paper_id": paper_id, "question": question}, timeout=240.0)
    return dict(response["answer"])


def create_conversation(paper_ids: list[str], *, title: str | None = None, auto_title: bool = False) -> dict[str, Any]:
    payload: dict[str, Any] = {"paper_ids": paper_ids}
    if title:
        payload["title"] = title
    if auto_title:
        payload["auto_title"] = True
    return dict(_request("POST", "/api/v1/conversations", payload=payload))


def recent_conversations(paper_ids: list[str], *, limit: int = 20, offset: int = 0) -> list[dict[str, Any]]:
    query = urlencode([("paper_id", value) for value in paper_ids] + [("limit", str(limit)), ("offset", str(offset))])
    return list(_request("GET", f"/api/v1/conversations?{query}"))


def get_conversation(conversation_id: str, *, before: int | None = None) -> dict[str, Any]:
    suffix = f"?before={before}" if before is not None else ""
    return dict(_request("GET", f"/api/v1/conversations/{conversation_id}{suffix}"))


def conversation_paper_activity(paper_ids: list[str]) -> dict[str, str]:
    return dict(_request("POST", "/api/v1/conversations/paper-activity", payload={"paper_ids": paper_ids}))


def rename_conversation(conversation_id: str, title: str) -> None:
    _request("PATCH", f"/api/v1/conversations/{conversation_id}", payload={"title": title})


def delete_conversation(conversation_id: str) -> None:
    _request("DELETE", f"/api/v1/conversations/{conversation_id}")


def answer_models() -> list[dict[str, str]]:
    return list(_request("GET", "/api/v1/answer-models"))


def stream_conversation(conversation_id: str, question: str, *, answer_mode: str = "standard",
                        model_id: str | None = None, single_paper_supplement: bool | None = None):
    """Consume POST SSE as it arrives; a missing final done event is a failed exchange."""
    done = False
    try:
        timeout = httpx.Timeout(240.0, connect=10.0)
        payload = {"question": question, "answer_mode": answer_mode}
        if single_paper_supplement is not None:
            payload["single_paper_supplement"] = single_paper_supplement
        if model_id:
            payload["model_id"] = model_id
        with httpx.Client(base_url=_base_url(), timeout=timeout) as client:
            with client.stream("POST", f"/api/v1/conversations/{conversation_id}/messages/stream",
                               json=payload,
                               headers={"Accept": "text/event-stream"}) as response:
                if response.is_error:
                    response.read()
                    try:
                        detail = response.json().get("detail")
                    except ValueError:
                        detail = None
                    raise WorkflowRunError(str(detail or f"API 返回 HTTP {response.status_code}"))
                if "text/event-stream" not in response.headers.get("content-type", ""):
                    raise WorkflowRunError("API 未返回有效的问答事件流。")
                event, data = "message", []
                for line in response.iter_lines():
                    if line.startswith(":"):
                        continue
                    if not line:
                        if data:
                            payload = json.loads("\n".join(data))
                            if not isinstance(payload, dict):
                                raise ValueError("invalid SSE event payload")
                            if event == "error":
                                raise WorkflowRunError(str(payload.get("message") or "回答生成失败"),
                                                       turn_id=payload.get("turn_id"))
                            done = event == "done"
                            yield {"event": event, "data": payload}
                            if done:
                                return
                        event, data = "message", []
                    elif line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:"):
                        data.append(line[5:].lstrip(" "))
        if not done:
            raise WorkflowRunError("回答连接提前结束，本轮未确认完成，请刷新会话后重试。")
    except (httpx.HTTPError, ValueError) as exc:
        raise WorkflowRunError(f"回答流连接失败：{exc}") from exc
