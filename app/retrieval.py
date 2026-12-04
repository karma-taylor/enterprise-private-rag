"""Generic Enterprise Hybrid Retrieval Engine.

Key design upgrades over legacy single-node retrieval:
1. Zero hardcoded business/corpus rules: domain aliases & custom patterns are loaded
   optionally via external YAML DomainSchema plugins.
2. Pre-filter ACL (pushdown): unauthorized chunks are excluded BEFORE Dense/BM25/Exact
   candidate search so high-scoring restricted documents never crowd out authorized hits.
3. Threshold separation: Dense mode filters by cosine score; Hybrid+Rerank mode filters
   by calibrated reranker probability (fixing the RRF <= 0.0164 vs min_score=0.35 bug).
4. Table closure expansion: any selected table_row automatically brings its paired
   table_header into context without displacing primary Top-K results.
5. Full X-Ray RetrievalTrace emitted on every search for observability and ablation eval.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from time import perf_counter
from typing import Any, Literal
import unicodedata

import yaml

from .domain import ChunkRecord, RetrievalHit, RetrievalTrace
from .gateway import Embedder, Reranker


_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_./:-]{1,64}|[\u4e00-\u9fff]")
_IDENTIFIER_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9][A-Za-z0-9._/-]{2,64}(?![A-Za-z0-9])")
_CN_DOC_NO_RE = re.compile(
    r"(?:[〔【\[]\s*20\d{2}\s*[〕】\]]\s*\d{1,6}\s*号|第\s*[0-9一二三四五六七八九十百零〇]+\s*(?:条|章|号令|款))",
    re.I,
)
_DATE_RE = re.compile(
    r"20\d{2}[年\-/\.](?:0?[1-9]|1[0-2])[月\-/\.](?:[0-3]?\d)日?|20\d{2}[\-/\.](?:0?[1-9]|1[0-2])[\-/\.](?:[0-3]?\d)"
)
_NUMBER_UNIT_RE = re.compile(
    r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:%|万元|亿元|元|美元|工作日|天|日|个月|月|年|小时|人|项|次)?"
)
_QUOTED_TITLE_RE = re.compile(r"《([^《》\r\n]{2,120})》")


@dataclass(frozen=True)
class DomainSchema:
    """Optional external domain plugin loaded from YAML; empty by default."""

    schema_name: str = "generic"
    query_aliases: dict[str, str] = field(default_factory=dict)
    field_aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)
    identifier_patterns: tuple[re.Pattern[str], ...] = ()

    @classmethod
    def from_yaml(cls, path: Path | str | None) -> "DomainSchema":
        if not path:
            return cls()
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        aliases = {str(k): str(v) for k, v in (raw.get("query_aliases") or {}).items()}
        fields = {
            str(k): tuple(str(x) for x in (v or []))
            for k, v in (raw.get("field_aliases") or {}).items()
        }
        patterns = tuple(re.compile(str(p), re.I) for p in (raw.get("identifier_patterns") or []))
        return cls(
            schema_name=str(raw.get("schema_name") or "custom"),
            query_aliases=aliases,
            field_aliases=fields,
            identifier_patterns=patterns,
        )


def normalize_text(value: str) -> str:
    return unicodedata.normalize("NFKC", value or "").strip()


def tokenize_lexical(value: str) -> list[str]:
    low = normalize_text(value).lower()
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(low):
        tok = match.group(0)
        tokens.append(tok)
    for span in re.findall(r"[\u4e00-\u9fff]{2,}", low):
        tokens.extend(span[i : i + 2] for i in range(len(span) - 1))
        tokens.extend(span[i : i + 3] for i in range(len(span) - 2))
    for match in _DATE_RE.finditer(low):
        tokens.append(match.group(0).replace("年", "-").replace("月", "-").replace("日", ""))
    return tokens


def extract_exact_features(value: str, schema: DomainSchema) -> set[str]:
    norm = normalize_text(value)
    low = norm.lower()
    features: set[str] = set()

    for match in _IDENTIFIER_RE.finditer(norm):
        raw = match.group(0).lower()
        if any(c.isalpha() for c in raw) and any(c.isdigit() for c in raw):
            features.add(f"id:{raw}")
            compact = re.sub(r"[^a-z0-9]", "", raw)
            if len(compact) >= 6:
                features.add(f"idcompact:{compact}")

    for match in _CN_DOC_NO_RE.finditer(norm):
        cleaned = re.sub(r"\s+", "", match.group(0))
        cleaned = cleaned.replace("〔", "[").replace("〕", "]").replace("【", "[").replace("】", "]")
        features.add(f"docref:{cleaned}")

    for match in _DATE_RE.finditer(low):
        features.add("date:" + match.group(0).replace("年", "-").replace("月", "-").replace("日", ""))

    for match in _NUMBER_UNIT_RE.finditer(low):
        val = re.sub(r"\s+", "", match.group(0)).replace(",", "")
        if any(ch.isdigit() for ch in val) and len(val) >= 2:
            features.add(f"num:{val}")

    for pattern in schema.identifier_patterns:
        for match in pattern.finditer(norm):
            features.add("schema_id:" + re.sub(r"\s+", "", match.group(0).lower()))

    compact_low = re.sub(r"\s+", "", low)
    for canonical, aliases in schema.field_aliases.items():
        if any(re.sub(r"\s+", "", alias.lower()) in compact_low for alias in aliases):
            features.add(f"field:{canonical}")

    return features


def expand_query_with_schema(question: str, schema: DomainSchema) -> list[str]:
    norm = normalize_text(question)
    variants = [norm]
    expanded = norm
    for alias, replacement in schema.query_aliases.items():
        if alias in expanded and replacement not in expanded:
            expanded = f"{expanded} {replacement}"
    if expanded != norm:
        variants.append(expanded)
    # Multi-clause split for explicit comparison questions (e.g. "A与B的区别" / "分别")
    if re.search(r"分别|对比|区别|不同|以及", norm):
        parts = [p.strip(" ，,；;？?。") for p in re.split(r"[，,；;]|以及|与|和", norm) if len(p.strip()) >= 5]
        for part in parts[:2]:
            if part not in variants:
                variants.append(part)
    return variants


def select_context_order(ranked_ids: list[str], required_ids: list[str], limit: int) -> list[str]:
    """Select Top-K while guaranteeing required IDs without reordering the unified ranking."""
    required = set(required_ids)
    selected = set(r for r in required if r in ranked_ids)
    for cid in ranked_ids:
        if len(selected) >= limit:
            break
        selected.add(cid)
    return [cid for cid in ranked_ids if cid in selected]


def score_bm25(query: str, chunks: list[ChunkRecord], limit: int) -> list[tuple[str, float]]:
    """Deterministic BM25 over a pre-filtered candidate pool (used for sqlite/in-memory or exact rerank)."""
    if not chunks or limit <= 0:
        return []
    q_tokens = list(dict.fromkeys(tokenize_lexical(query)))
    if not q_tokens:
        return []

    doc_tokens: dict[str, Counter[str]] = {}
    doc_freq: Counter[str] = Counter()
    doc_lens: dict[str, int] = {}
    for chunk in chunks:
        searchable = f"{chunk.policy_name} {chunk.section} {' '.join(chunk.table_headers)} {chunk.text}"
        counts = Counter(tokenize_lexical(searchable))
        doc_tokens[chunk.source_id] = counts
        doc_lens[chunk.source_id] = sum(counts.values())
        for tok in counts:
            doc_freq[tok] += 1

    n_docs = len(chunks)
    avg_len = sum(doc_lens.values()) / max(n_docs, 1)
    scores: dict[str, float] = defaultdict(float)
    for tok in q_tokens:
        df = doc_freq.get(tok, 0)
        if df == 0:
            continue
        idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        for cid, counts in doc_tokens.items():
            tf = counts.get(tok, 0)
            if tf == 0:
                continue
            denom = tf + 1.5 * (1.0 - 0.75 + 0.75 * doc_lens[cid] / max(avg_len, 1.0))
            scores[cid] += idf * tf * 2.5 / denom

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:limit]


def score_exact(query: str, chunks: list[ChunkRecord], schema: DomainSchema, limit: int) -> list[tuple[str, float]]:
    """High-precision exact feature channel (article numbers, doc codes, numbers/units, table cells)."""
    if not chunks or limit <= 0:
        return []
    q_feats = extract_exact_features(query, schema)
    q_titles = _QUOTED_TITLE_RE.findall(query)
    if not q_feats and not q_titles:
        return []

    weights = {"docref:": 4.0, "id:": 3.5, "idcompact:": 3.0, "schema_id:": 3.5, "date:": 2.0, "num:": 1.5, "field:": 1.2}
    scored: list[tuple[str, float]] = []
    for chunk in chunks:
        searchable = f"{chunk.policy_name} {chunk.section} {' '.join(chunk.table_headers)} {chunk.text}"
        c_feats = extract_exact_features(searchable, schema)
        overlap = q_feats & c_feats
        score = 0.0
        for feat in overlap:
            prefix = feat.split(":", 1)[0] + ":"
            score += weights.get(prefix, 1.0)
        for title in q_titles:
            if title in chunk.policy_name:
                score += 4.0
        # Extra precision boost when a table_row cell matches an exact entity/number from the query
        if chunk.chunk_type == "table_row" and chunk.cells:
            norm_q = normalize_text(query).lower()
            for cell_val in chunk.cells.values():
                v = normalize_text(cell_val).lower()
                if len(v) >= 2 and v in norm_q:
                    score += 2.5
        if score > 0:
            scored.append((chunk.source_id, score))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:limit]


def _rerank_document_text(chunk: ChunkRecord, header_by_table: dict[tuple[str, str], ChunkRecord]) -> str:
    """Format chunk for reranker; pair table_row with its same-document table_header so columns are unambiguous."""
    parts = [f"文件：{chunk.policy_name}"]
    if chunk.section and chunk.section != "正文":
        parts.append(f"章节：{chunk.section}")
    key = (chunk.document_id, chunk.table_id) if chunk.table_id else None
    if chunk.chunk_type == "table_row" and key is not None and key in header_by_table:
        parts.append(f"表头：{header_by_table[key].text}")
    parts.append(chunk.text)
    return "\n".join(parts)


class HybridRetriever:
    """Enterprise generic retrieval pipeline with Pre-filter ACL, Hybrid RRF, Reranker, and Table Closure."""

    def __init__(
        self,
        store: Any,
        embedder: Embedder,
        reranker: Reranker | None = None,
        *,
        mode: Literal["dense", "hybrid"] = "hybrid",
        candidate_k: int = 60,
        rerank_k: int = 12,
        top_k: int = 6,
        dense_min_score: float = 0.35,
        reranker_min_score: float = 0.15,
        dense_weight: float = 0.35,
        lexical_weight: float = 0.35,
        exact_weight: float = 0.30,
        rrf_k: int = 60,
        enable_table_closure: bool = True,
        domain_schema: DomainSchema | None = None,
    ):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.mode = mode
        self.candidate_k = candidate_k
        self.rerank_k = rerank_k
        self.top_k = top_k
        self.dense_min_score = dense_min_score
        self.reranker_min_score = reranker_min_score
        self.dense_weight = dense_weight
        self.lexical_weight = lexical_weight
        self.exact_weight = exact_weight
        self.rrf_k = rrf_k
        self.enable_table_closure = enable_table_closure
        self.domain_schema = domain_schema or DomainSchema()

    def search(
        self,
        question: str,
        profile: dict[str, Any],
        *,
        top_k: int | None = None,
        mode: Literal["dense", "hybrid"] | None = None,
        acl_strategy: Literal["pre_filter", "post_filter"] = "pre_filter",
        use_reranker: bool | None = None,
        enable_table_closure: bool | None = None,
        include_superseded: bool = False,
    ) -> tuple[list[ChunkRecord], list[RetrievalHit], RetrievalTrace]:
        started = perf_counter()
        timings: dict[str, float] = {}
        active_mode = mode or self.mode
        active_top_k = top_k or self.top_k
        active_rerank = (self.reranker is not None) if use_reranker is None else (use_reranker and self.reranker is not None)
        active_closure = self.enable_table_closure if enable_table_closure is None else enable_table_closure

        explicit_sources = _QUOTED_TITLE_RE.findall(question)
        # In cross-version comparison queries (include_superseded=True), a single quoted title
        # may be compared against an unquoted older revision, so keep policy_names open.
        strict_policy_filter = explicit_sources if (explicit_sources and not include_superseded) else None
        query_variants = expand_query_with_schema(question, self.domain_schema)

        # 1. Determine visible pool via Pre-filter ACL (pushdown to storage) or Post-filter (E0 ablation only)
        t0 = perf_counter()
        total_chunks = self.store.count_chunks(include_superseded=include_superseded)
        if acl_strategy == "pre_filter":
            acl_profile = profile
            visible_chunks = self.store.list_visible_chunks(
                profile=profile,
                policy_names=strict_policy_filter,
                include_superseded=include_superseded,
            )
            acl_visible_count = len(visible_chunks)
        else:
            acl_profile = None
            visible_chunks = self.store.list_visible_chunks(
                profile=None,
                policy_names=strict_policy_filter,
                include_superseded=include_superseded,
            )
            acl_visible_count = sum(1 for c in visible_chunks if c.metadata_status == "classified" and c.access.allows(profile))
        timings["acl_scope_ms"] = round((perf_counter() - t0) * 1000, 2)

        if not visible_chunks:
            trace = RetrievalTrace(
                mode=active_mode,
                acl_strategy=acl_strategy,
                total_corpus_chunks=total_chunks,
                acl_visible_chunks=0,
                explicit_sources=explicit_sources,
                query_variants=query_variants,
                timings_ms={**timings, "total_ms": round((perf_counter() - started) * 1000, 2)},
            )
            return [], [], trace

        chunk_by_id = {c.source_id: c for c in visible_chunks}

        # 2. Dense channel (pushdown ACL when pre_filter)
        t_dense = perf_counter()
        query_vectors = self.embedder.encode(query_variants)
        dense_scores: dict[str, float] = {}
        dense_rrf: dict[str, float] = defaultdict(float)
        dense_fetch_k = active_top_k * 2 if (active_mode == "dense" and acl_strategy == "post_filter") else self.candidate_k
        for vec in query_vectors:
            hits = self.store.dense_search(
                vec,
                limit=dense_fetch_k,
                profile=acl_profile,
                policy_names=strict_policy_filter,
                include_superseded=include_superseded,
            )
            for rank, (cid, score) in enumerate(hits, start=1):
                if cid not in chunk_by_id:
                    continue
                dense_scores[cid] = max(dense_scores.get(cid, -1.0), score)
                dense_rrf[cid] += 1.0 / (self.rrf_k + rank)
        dense_ranked = sorted(dense_scores.items(), key=lambda item: (-item[1], item[0]))[: self.candidate_k]
        timings["dense_ms"] = round((perf_counter() - t_dense) * 1000, 2)

        # Pure Dense mode
        if active_mode == "dense":
            filtered_dense = []
            for rank, (cid, score) in enumerate(dense_ranked, start=1):
                chunk = chunk_by_id[cid]
                if acl_strategy == "post_filter" and not (chunk.metadata_status == "classified" and chunk.access.allows(profile)):
                    continue
                if score < self.dense_min_score:
                    continue
                filtered_dense.append(
                    RetrievalHit(
                        source_id=cid,
                        score=round(score, 6),
                        stage="dense",
                        channel_ranks={"dense": rank},
                        dense_score=round(score, 6),
                    )
                )
            selected_hits = filtered_dense[:active_top_k]
            selected_chunks = [chunk_by_id[h.source_id] for h in selected_hits]
            trace = RetrievalTrace(
                mode="dense",
                acl_strategy=acl_strategy,
                total_corpus_chunks=total_chunks,
                acl_visible_chunks=acl_visible_count,
                explicit_sources=explicit_sources,
                query_variants=query_variants,
                dense_hits=[{"source_id": cid, "score": round(sc, 4)} for cid, sc in dense_ranked[:10]],
                fused_candidates=len(dense_ranked),
                reranker_used=False,
                threshold_applied={"type": "dense_cosine", "min_score": self.dense_min_score},
                selected_hits=[h.model_dump() for h in selected_hits],
                timings_ms={**timings, "total_ms": round((perf_counter() - started) * 1000, 2)},
            )
            return selected_chunks, selected_hits, trace

        # 3. Lexical (BM25 / Postgres FTS) + Exact Feature channels
        t_lex = perf_counter()
        lexical_scores: dict[str, float] = {}
        exact_scores: dict[str, float] = {}
        # Prefer table_row & paragraph as primary recall targets; headers are brought in via table closure
        primary_pool = [c for c in visible_chunks if c.chunk_type != "table_header"] or visible_chunks

        for variant in query_variants:
            for cid, sc in score_bm25(variant, primary_pool, self.candidate_k):
                lexical_scores[cid] = max(lexical_scores.get(cid, 0.0), sc)
            for cid, sc in score_exact(variant, primary_pool, self.domain_schema, self.candidate_k):
                exact_scores[cid] = max(exact_scores.get(cid, 0.0), sc)
        # Also blend native PostgreSQL full-text search if store provides it
        if hasattr(self.store, "lexical_search"):
            for variant in query_variants:
                for cid, sc in self.store.lexical_search(
                    variant,
                    limit=self.candidate_k,
                    profile=acl_profile,
                    policy_names=strict_policy_filter,
                    include_superseded=include_superseded,
                ):
                    if cid in chunk_by_id and chunk_by_id[cid].chunk_type != "table_header":
                        lexical_scores[cid] = max(lexical_scores.get(cid, 0.0), sc)

        lexical_ranked = sorted(lexical_scores.items(), key=lambda item: (-item[1], item[0]))[: self.candidate_k]
        exact_ranked = sorted(exact_scores.items(), key=lambda item: (-item[1], item[0]))[: self.candidate_k]
        timings["lexical_exact_ms"] = round((perf_counter() - t_lex) * 1000, 2)

        # 4. Weighted Reciprocal Rank Fusion (RRF)
        rrf_scores: dict[str, float] = defaultdict(float)
        channel_ranks: dict[str, dict[str, int]] = defaultdict(dict)
        for name, weight, ranked_list in (
            ("dense", self.dense_weight, [(cid, sc) for cid, sc in dense_ranked if chunk_by_id[cid].chunk_type != "table_header"]),
            ("lexical", self.lexical_weight, lexical_ranked),
            ("exact", self.exact_weight, exact_ranked),
        ):
            for rank, (cid, _) in enumerate(ranked_list, start=1):
                rrf_scores[cid] += weight / (self.rrf_k + rank)
                channel_ranks[cid][name] = rank

        fused_ids = [cid for cid, _ in sorted(rrf_scores.items(), key=lambda item: (-item[1], item[0]))[: self.candidate_k]]
        if acl_strategy == "post_filter":
            fused_ids = [
                cid for cid in fused_ids if chunk_by_id[cid].metadata_status == "classified" and chunk_by_id[cid].access.allows(profile)
            ]

        # Pre-index table_header chunks scoped by (document_id, table_id) to prevent cross-document collision
        header_by_table: dict[tuple[str, str], ChunkRecord] = {
            (c.document_id, c.table_id): c for c in visible_chunks if c.chunk_type == "table_header" and c.table_id
        }

        # 5. Rerank stage (using calibrated reranker probability for thresholding, never RRF score!)
        rerank_pool_ids = fused_ids[: self.rerank_k]
        selected_hits: list[RetrievalHit] = []
        threshold_info: dict[str, Any]
        if active_rerank and rerank_pool_ids:
            t_rerank = perf_counter()
            docs_for_rerank = [_rerank_document_text(chunk_by_id[cid], header_by_table) for cid in rerank_pool_ids]
            scored_pairs = self.reranker.score(question, docs_for_rerank)
            reranked_items: list[RetrievalHit] = []
            for cand_rank, (cid, (raw_score, prob)) in enumerate(zip(rerank_pool_ids, scored_pairs), start=1):
                reranked_items.append(
                    RetrievalHit(
                        source_id=cid,
                        score=round(prob, 6),
                        stage="rerank",
                        channel_ranks={**channel_ranks[cid], "candidate": cand_rank},
                        dense_score=round(dense_scores[cid], 6) if cid in dense_scores else None,
                        lexical_score=round(lexical_scores[cid], 6) if cid in lexical_scores else None,
                        exact_score=round(exact_scores[cid], 6) if cid in exact_scores else None,
                        rrf_score=round(rrf_scores[cid], 6),
                        reranker_score=round(raw_score, 6),
                        reranker_probability=round(prob, 6),
                    )
                )
            reranked_items.sort(key=lambda h: (-h.score, -(h.rrf_score or 0.0), h.source_id))
            threshold_info = {
                "type": "reranker_probability",
                "min_score": self.reranker_min_score,
                "note": "Threshold applied to reranker probability (0..1), decoupled from RRF scale.",
            }
            selected_hits = [h for h in reranked_items if h.score >= self.reranker_min_score][:active_top_k]
            timings["rerank_ms"] = round((perf_counter() - t_rerank) * 1000, 2)
        else:
            # No reranker: filter by channel signal presence (never apply dense_min_score to RRF!)
            threshold_info = {
                "type": "rrf_top_k_with_signal_guard",
                "dense_min_score_when_dense_only": self.dense_min_score,
                "note": "Without reranker, candidates with lexical/exact match or dense>=min_score are kept.",
            }
            for rank, cid in enumerate(fused_ids, start=1):
                has_non_dense = cid in lexical_scores or cid in exact_scores
                if not has_non_dense and dense_scores.get(cid, 0.0) < self.dense_min_score:
                    continue
                selected_hits.append(
                    RetrievalHit(
                        source_id=cid,
                        score=round(rrf_scores[cid], 6),
                        stage="rrf",
                        channel_ranks=channel_ranks[cid],
                        dense_score=round(dense_scores[cid], 6) if cid in dense_scores else None,
                        lexical_score=round(lexical_scores[cid], 6) if cid in lexical_scores else None,
                        exact_score=round(exact_scores[cid], 6) if cid in exact_scores else None,
                        rrf_score=round(rrf_scores[cid], 6),
                    )
                )
                if len(selected_hits) >= active_top_k:
                    break

        # 6. Table Closure Expansion: append paired table_header without displacing primary Top-K hits
        closure_added: list[str] = []
        if active_closure:
            selected_id_set = {h.source_id for h in selected_hits}
            extra_hits: list[RetrievalHit] = []
            for hit in list(selected_hits):
                chunk = chunk_by_id[hit.source_id]
                key = (chunk.document_id, chunk.table_id) if chunk.table_id else None
                if chunk.chunk_type == "table_row" and key is not None and key in header_by_table:
                    header_chunk = header_by_table[key]
                    if header_chunk.source_id not in selected_id_set:
                        # Final ACL verification before attaching closure chunk
                        if header_chunk.metadata_status == "classified" and header_chunk.access.allows(profile):
                            selected_id_set.add(header_chunk.source_id)
                            closure_added.append(header_chunk.source_id)
                            extra_hits.append(
                                RetrievalHit(
                                    source_id=header_chunk.source_id,
                                    score=hit.score,
                                    stage="closure",
                                    is_closure=True,
                                    closure_for=hit.source_id,
                                )
                            )
            selected_hits.extend(extra_hits)

        selected_chunks = [chunk_by_id[h.source_id] for h in selected_hits]
        trace = RetrievalTrace(
            mode=active_mode,
            acl_strategy=acl_strategy,
            total_corpus_chunks=total_chunks,
            acl_visible_chunks=acl_visible_count,
            explicit_sources=explicit_sources,
            query_variants=query_variants,
            dense_hits=[{"source_id": cid, "score": round(sc, 4)} for cid, sc in dense_ranked[:10]],
            lexical_hits=[{"source_id": cid, "score": round(sc, 4)} for cid, sc in lexical_ranked[:10]],
            exact_hits=[{"source_id": cid, "score": round(sc, 4)} for cid, sc in exact_ranked[:10]],
            fused_candidates=len(fused_ids),
            reranker_used=active_rerank,
            reranker_model=self.reranker.model_name if active_rerank and self.reranker else None,
            threshold_applied=threshold_info,
            closure_added_ids=closure_added,
            selected_hits=[h.model_dump() for h in selected_hits],
            timings_ms={**timings, "total_ms": round((perf_counter() - started) * 1000, 2)},
        )
        return selected_chunks, selected_hits, trace
