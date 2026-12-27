"""Optional multilingual cross-encoder reranking for retrieved passages."""
from __future__ import annotations

import math
from threading import Lock
from typing import Any, Sequence

from .config import RerankerPrecision
from .errors import RAGModelError


class _Int8CrossEncoder:
    """Pairwise CPU inference for a dynamically quantized BGE reranker."""

    def __init__(self, model_name: str) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if "fbgemm" not in torch.backends.quantized.supported_engines:
            raise RAGModelError("此环境的 PyTorch 不支持快速回答所需的 INT8 重排，请选择标准回答。")
        model = AutoModelForSequenceClassification.from_pretrained(model_name).to("cpu").eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.torch = torch
        engine = torch.backends.quantized.engine
        try:
            torch.backends.quantized.engine = "fbgemm"
            self.model = torch.ao.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True,
            )
        finally:
            torch.backends.quantized.engine = engine
        if not any(isinstance(layer, torch.ao.nn.quantized.dynamic.Linear)
                   for layer in self.model.modules()):
            raise RAGModelError("快速回答的 BGE 模型未成功启用 INT8 重排，请选择标准回答。")

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        questions, passages = zip(*pairs)
        inputs = self.tokenizer(list(questions), list(passages), padding=True,
                                truncation=True, max_length=512, return_tensors="pt")
        with self.torch.inference_mode():
            return self.model(**inputs).logits.flatten().tolist()


class CrossEncoderReranker:
    _cache: dict[tuple[str, RerankerPrecision], Any] = {}
    _lock = Lock()

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", *,
                 precision: RerankerPrecision = "fp32", model: Any = None) -> None:
        if not model_name.strip():
            raise ValueError("model_name is required")
        if precision not in {"fp32", "int8"}:
            raise ValueError("reranker precision must be fp32 or int8")
        self.model_name = model_name.strip()
        self.precision = precision
        self._model = model

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        key = self.model_name, self.precision
        with self._lock:
            if key not in self._cache:
                if self.precision == "int8":
                    self._cache[key] = _Int8CrossEncoder(self.model_name)
                else:
                    try:
                        from sentence_transformers import CrossEncoder
                    except ImportError as exc:
                        raise ImportError("cross-encoder reranking requires sentence-transformers") from exc
                    self._cache[key] = CrossEncoder(self.model_name, max_length=512)
            self._model = self._cache[key]
        return self._model

    def rerank(
        self, question: str, results: Sequence[dict[str, Any]], *, top_k: int
    ) -> list[dict[str, Any]]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if not results:
            return []
        pairs = [(question, str(item["text"])) for item in results]
        scores = self._get_model().predict(pairs)
        if len(scores) != len(results):
            raise RuntimeError("cross-encoder returned the wrong number of scores")
        ranked = []
        for index, (item, raw) in enumerate(zip(results, scores)):
            raw_score = float(raw)
            if not math.isfinite(raw_score):
                raise ValueError("cross-encoder produced a non-finite score")
            # CrossEncoder models may return either logits or activated values.
            # The order uses raw scores; the bounded value is only for citations.
            bounded = raw_score
            if self.precision == "int8" or not 0.0 <= raw_score <= 1.0:
                bounded = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, raw_score))))
            updated = dict(item)
            metadata = dict(updated.get("metadata") or {})
            metadata.update({
                "first_stage_score": item.get("score"),
                "rerank_score": bounded,
                "raw_rerank_score": raw_score,
                "rerank_precision": self.precision,
            })
            updated["metadata"] = metadata
            updated["score"] = bounded
            updated["distance"] = 1.0 - bounded
            ranked.append((raw_score, index, updated))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [item for _, _, item in ranked[:top_k]]
