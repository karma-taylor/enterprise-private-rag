"""Unified Model Gateway for LLM, Embedding, and Reranker backends.

Supports seamless switching between:
- Cloud APIs (e.g., DeepSeek) with explicit external egress approval
- Private on-premise inference servers (vLLM / Ollama / HuggingFace TEI)
- Local in-process SentenceTransformer / CrossEncoder fallback
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import re
from time import perf_counter
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx


class GatewayError(RuntimeError):
    def __init__(self, status_code: int, code: str, stage: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.stage = stage
        self.public_message = message


def is_private_endpoint(base_url: str) -> bool:
    """Private/on-prem hosts do not transmit data outside the intranet."""
    host = (urlparse(base_url).hostname or "").lower()
    if host in {"localhost", "127.0.0.1", "::1", "ollama", "vllm", "tei", "host.docker.internal"}:
        return True
    if host.startswith(("10.", "192.168.", "172.16.", "172.17.", "172.18.", "172.19.", "172.2", "172.30.", "172.31.")):
        return True
    return host.endswith(".local") or host.endswith(".internal")


class Embedder(Protocol):
    dim: int
    model_name: str

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    model_name: str

    def score(self, query: str, documents: list[str]) -> list[tuple[float, float]]:
        """Return list of (raw_score, calibrated_probability_0_to_1)."""
        ...


class LLMGateway(Protocol):
    model_name: str

    def complete_json(self, messages: list[dict[str, str]]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return (parsed_json_payload, usage_and_latency_metadata)."""
        ...


class DeterministicHashEmbedder:
    """Fast, zero-download deterministic embedder for unit tests and CI."""

    def __init__(self, dim: int = 256, model_name: str = "deterministic-hash-v1"):
        self.dim = dim
        self.model_name = model_name
        self._token_re = re.compile(r"[a-z0-9][a-z0-9._/-]*|[\u4e00-\u9fff]{1,2}")

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        lowered = (text or "").lower()
        tokens = self._token_re.findall(lowered)
        # Add CJK bigrams for stronger Chinese semantic overlap in hash mode
        for span in re.findall(r"[\u4e00-\u9fff]{2,}", lowered):
            tokens.extend(span[i : i + 2] for i in range(len(span) - 1))
        if not tokens:
            return vec
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0 else vec

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class LocalSentenceTransformerEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "cpu", dim: int = 1024, batch_size: int = 16):
        self.model_name = model_name
        self.device = device
        self.dim = dim
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()
        if vectors:
            self.dim = len(vectors[0])
        return vectors


class HttpEmbedder:
    """OpenAI / HuggingFace TEI compatible HTTP embedding client."""

    def __init__(self, endpoint: str, model_name: str, api_key: str = "", dim: int = 1024, timeout: float = 30.0):
        self.endpoint = endpoint.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.dim = dim
        self.timeout = timeout

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = self.endpoint if self.endpoint.endswith("/embeddings") else f"{self.endpoint}/v1/embeddings"
        try:
            response = httpx.post(
                url,
                headers=headers,
                json={"model": self.model_name, "input": texts},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
            data = sorted(payload["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in data]
            if vectors:
                self.dim = len(vectors[0])
            return vectors
        except Exception as exc:
            raise GatewayError(503, "EMBEDDING_SERVICE_UNAVAILABLE", "retrieval", f"向量服务不可用：{exc}") from exc


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


class StrictLocalReranker:
    """CrossEncoder reranker with explicit token-length validation (no silent truncation)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cpu",
        max_length: int = 2048,
        batch_size: int = 8,
    ):
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self.device, max_length=self.max_length)
        return self._model

    def score(self, query: str, documents: list[str]) -> list[tuple[float, float]]:
        if not documents:
            return []
        model = self._load()
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is not None:
            for idx, doc in enumerate(documents):
                encoded = tokenizer(query, doc, truncation=False, add_special_tokens=True)
                token_count = len(encoded["input_ids"])
                if token_count > self.max_length:
                    raise GatewayError(
                        422,
                        "RERANKER_INPUT_TOO_LONG",
                        "rerank",
                        f"重排候选 #{idx} 长度 {token_count} 超过上限 {self.max_length}，禁止静默截断。",
                    )
        raw_scores = [
            float(val)
            for val in model.predict(
                [(query, doc) for doc in documents],
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
        ]
        # CrossEncoder may output probabilities [0,1] or raw logits depending on model activation_fn
        results: list[tuple[float, float]] = []
        for raw in raw_scores:
            prob = raw if 0.0 <= raw <= 1.0 and getattr(model, "default_activation_function", None) is not None else _sigmoid(raw)
            results.append((raw, prob))
        return results


class HttpReranker:
    """HTTP reranker client compatible with HuggingFace TEI / vLLM / Cohere-style /rerank."""

    def __init__(self, endpoint: str, model_name: str, api_key: str = "", timeout: float = 30.0):
        self.endpoint = endpoint.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout

    def score(self, query: str, documents: list[str]) -> list[tuple[float, float]]:
        if not documents:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = self.endpoint if self.endpoint.endswith("/rerank") else f"{self.endpoint}/rerank"
        try:
            response = httpx.post(
                url,
                headers=headers,
                json={"model": self.model_name, "query": query, "texts": documents, "documents": documents, "truncate": False},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
            items = payload.get("results", payload) if isinstance(payload, dict) else payload
            scored: dict[int, float] = {}
            for item in items:
                idx = int(item["index"])
                val = float(item.get("relevance_score", item.get("score", 0.0)))
                scored[idx] = val
            results = []
            for idx in range(len(documents)):
                raw = scored.get(idx, 0.0)
                prob = raw if 0.0 <= raw <= 1.0 else _sigmoid(raw)
                results.append((raw, prob))
            return results
        except Exception as exc:
            raise GatewayError(503, "RERANKER_SERVICE_UNAVAILABLE", "rerank", f"重排服务不可用：{exc}") from exc


class LexicalFallbackReranker:
    """Lightweight deterministic reranker for CPU/CI environments without model weights."""

    def __init__(self, model_name: str = "lexical-overlap-reranker-v1"):
        self.model_name = model_name
        self._tok = re.compile(r"[a-z0-9][a-z0-9._/-]*|[\u4e00-\u9fff]{2}")

    def _features(self, text: str) -> set[str]:
        low = (text or "").lower()
        feats = set(self._tok.findall(low))
        for span in re.findall(r"[\u4e00-\u9fff]{2,}", low):
            feats.update(span[i : i + 2] for i in range(len(span) - 1))
            feats.update(span[i : i + 3] for i in range(len(span) - 2))
        return feats

    def score(self, query: str, documents: list[str]) -> list[tuple[float, float]]:
        q_feats = self._features(query)
        if not q_feats:
            return [(0.0, 0.0) for _ in documents]
        out = []
        for doc in documents:
            d_feats = self._features(doc)
            overlap = len(q_feats & d_feats)
            ratio = overlap / max(len(q_feats), 1)
            # Boost exact numeric/identifier containment
            nums = set(re.findall(r"\d+(?:\.\d+)?", query))
            num_bonus = 0.2 if nums and nums.issubset(set(re.findall(r"\d+(?:\.\d+)?", doc))) else 0.0
            prob = min(0.99, ratio * 0.85 + num_bonus)
            out.append((prob, prob))
        return out


@dataclass
class OpenAICompatibleLLMGateway:
    """Unified gateway supporting cloud DeepSeek or private intranet vLLM/Ollama."""

    base_url: str
    api_key: str
    model_name: str
    timeout_seconds: float = 60.0
    external_llm_approved: bool = False
    provider_label: str = "openai_compatible"
    call_count: int = 0
    last_metadata: dict[str, Any] = field(default_factory=dict)

    def complete_json(self, messages: list[dict[str, str]]) -> tuple[dict[str, Any], dict[str, Any]]:
        private = is_private_endpoint(self.base_url)
        if not private and not self.external_llm_approved:
            raise GatewayError(
                503,
                "EXTERNAL_LLM_NOT_APPROVED",
                "preflight",
                "当前指向外部云端模型且未开启 EXTERNAL_LLM_APPROVED=true；请切换内网私有模型或显式批准外发。",
            )
        if not private and not self.api_key:
            raise GatewayError(503, "LLM_NOT_CONFIGURED", "model", "未配置外部模型 API Key。")

        from openai import OpenAI

        started = perf_counter()
        self.call_count += 1
        try:
            client = OpenAI(
                api_key=self.api_key or "private-local-key",
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                max_retries=0,
            )
            response = client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.0,
            )
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status in {401, 403}:
                raise GatewayError(503, "LLM_AUTH_FAILED", "model", "模型网关认证失败，请检查密钥配置。") from exc
            if isinstance(exc, (TimeoutError, httpx.TimeoutException)) or type(exc).__name__ == "APITimeoutError":
                raise GatewayError(504, "LLM_TIMEOUT", "model", "模型推理超时，本轮未生成答案。") from exc
            raise GatewayError(503, "LLM_UNAVAILABLE", "model", f"模型网关不可用：{type(exc).__name__}") from exc

        elapsed_ms = round((perf_counter() - started) * 1000, 2)
        if not response.choices or not response.choices[0].message.content:
            raise GatewayError(502, "LLM_OUTPUT_EMPTY", "model", "模型未返回有效 JSON 内容。")
        try:
            parsed = json.loads(response.choices[0].message.content)
        except json.JSONDecodeError as exc:
            raise GatewayError(502, "LLM_OUTPUT_INVALID", "model", "模型返回非合法 JSON。") from exc

        usage = getattr(response, "usage", None)
        meta = {
            "provider": self.provider_label,
            "private_endpoint": private,
            "requested_model": self.model_name,
            "response_model": getattr(response, "model", self.model_name),
            "latency_ms": elapsed_ms,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
        }
        self.last_metadata = meta
        return parsed, meta


class ExtractiveMockLLMGateway:
    """Grounded deterministic mock LLM for offline demos and unit tests.

    Selects verbatim citation units from the provided authorized evidence context.
    """

    def __init__(self, model_name: str = "grounded-mock-v1"):
        self.model_name = model_name
        self.call_count = 0

    def complete_json(self, messages: list[dict[str, str]]) -> tuple[dict[str, Any], dict[str, Any]]:
        started = perf_counter()
        self.call_count += 1
        user_payload = json.loads(messages[-1]["content"])
        question = user_payload.get("question", "")
        evidence = user_payload.get("evidence", [])
        if not evidence:
            return (
                {
                    "decision": "UNRESOLVED",
                    "core_conclusion": None,
                    "detailed_rules": [],
                    "has_version_conflict": False,
                    "version_note": "",
                    "unresolved_reason": "未检索到满足权限且可核验的原文证据。",
                },
                {"provider": "mock", "private_endpoint": True, "response_model": self.model_name, "latency_ms": 0.5},
            )

        # Pick top evidence items with verified citation units
        claims = []
        policy_versions: dict[str, set[str]] = {}
        for item in evidence:
            pid = item.get("policy_id", "")
            eff = item.get("effective_date", "")
            if pid and eff:
                policy_versions.setdefault(pid, set()).add(eff)
            units = item.get("citation_units") or []
            if not units:
                continue
            # Prefer a unit with highest lexical overlap with the question
            q_chars = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", question.lower()))
            best_unit = max(
                units,
                key=lambda u: len(q_chars & set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", u["text"].lower()))),
            )
            claims.append(
                {
                    "claim": f"依据《{item['policy_name']}》：{best_unit['text']}",
                    "source_id": item["source_id"],
                    "citation_unit_id": best_unit["citation_unit_id"],
                    "quote": best_unit["text"],
                }
            )
            if len(claims) >= 3:
                break

        if not claims:
            return (
                {
                    "decision": "UNRESOLVED",
                    "core_conclusion": None,
                    "detailed_rules": [],
                    "has_version_conflict": False,
                    "version_note": "",
                    "unresolved_reason": "命中的片段不包含可逐字回溯的原文引用单元。",
                },
                {"provider": "mock", "private_endpoint": True, "response_model": self.model_name, "latency_ms": 0.5},
            )

        has_conflict = any(len(dates) > 1 for dates in policy_versions.values())
        version_note = "检测到同一制度编号存在多个生效日期版本，请以最新生效版本为准。" if has_conflict else ""
        elapsed_ms = round((perf_counter() - started) * 1000, 2)
        return (
            {
                "decision": "ANSWERED",
                "core_conclusion": claims[0],
                "detailed_rules": claims[1:],
                "has_version_conflict": has_conflict,
                "version_note": version_note,
                "unresolved_reason": "",
            },
            {
                "provider": "mock",
                "private_endpoint": True,
                "requested_model": self.model_name,
                "response_model": self.model_name,
                "latency_ms": elapsed_ms,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            },
        )
