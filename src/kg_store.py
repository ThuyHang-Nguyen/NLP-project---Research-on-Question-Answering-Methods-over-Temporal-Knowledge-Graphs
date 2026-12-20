"""Hybrid KG + Chunk Store with BGE-M3 dense caching, BM25, RRF fusion, and inverse edges (r^-1).

Automatically caches embeddings to disk (.npy / .faiss) and exposes release_dense_model()
so Colab T4 notebooks can free embedding VRAM before loading the 7B quantized LLM.
"""

from __future__ import annotations

import gc
import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from constants import INVERSE_RELATION_MAP
from utils import load_alias_map, normalize_vn, read_jsonl, resolve_entity, tokenize_vn

try:
    from rank_bm25 import BM25Okapi as _RankBM25Okapi
except ImportError:  # pragma: no cover
    _RankBM25Okapi = None

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None


class _SimpleBM25:
    """Pure-Python BM25Okapi fallback when rank_bm25 is not installed."""

    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.N = len(tokenized_docs)
        self.doc_freqs: list[Counter[str]] = [Counter(d) for d in tokenized_docs]
        self.doc_lens = [len(d) for d in tokenized_docs]
        self.avgdl = (sum(self.doc_lens) / self.N) if self.N else 1.0
        df: dict[str, int] = defaultdict(int)
        for c in self.doc_freqs:
            for tok in c:
                df[tok] += 1
        self.idf = {tok: math.log(1.0 + (self.N - f + 0.5) / (f + 0.5)) for tok, f in df.items()}

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float32)
        for i in range(self.N):
            freq = self.doc_freqs[i]
            dl = self.doc_lens[i]
            s = 0.0
            for q in query_tokens:
                if q in freq:
                    f = freq[q]
                    denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                    s += self.idf.get(q, 0.0) * (f * (self.k1 + 1.0)) / denom
            scores[i] = s
        return scores


def triplet_to_text(triplet: dict[str, Any]) -> str:
    q = triplet.get("qualifiers", {}) or {}
    hoi = q.get("hoi", "")
    the_luc = q.get("the_luc", "")
    extra = f" (Hồi {hoi}" + (f", thế lực: {the_luc}" if the_luc else "") + ")" if hoi else ""
    return f"{triplet['head']} --[{triplet['relation']}]--> {triplet['tail']}{extra}"


class KGStore:
    """In-memory hybrid index + adjacency graph over Thủy Hử chunks and triplets."""

    def __init__(
        self,
        chunks_path: str | Path,
        triplets_path: str | Path | None = None,
        aliases_path: str | Path = "data/aliases.json",
        cache_dir: str | Path = "data/cache",
        dense_model: str = "BAAI/bge-m3",
        use_dense: bool = True,
        use_bm25: bool = True,
        use_underthesea: bool = False,
        preload_dense_only: bool = False,
    ) -> None:
        self.chunks_path = Path(chunks_path)
        self.triplets_path = Path(triplets_path) if triplets_path else None
        self.aliases_path = Path(aliases_path)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.dense_model_name = dense_model
        self.use_dense = bool(use_dense)
        self.use_bm25 = bool(use_bm25)
        self.use_underthesea = bool(use_underthesea)

        self.chunks: list[dict[str, Any]] = read_jsonl(self.chunks_path)
        self.chunk_by_id: dict[str, dict[str, Any]] = {c["chunk_id"]: c for c in self.chunks}

        self.triplets: list[dict[str, Any]] = read_jsonl(self.triplets_path) if self.triplets_path else []
        self.triplet_by_id: dict[str, dict[str, Any]] = {t["triplet_id"]: t for t in self.triplets}

        self.alias_map, self.alias_entries = load_alias_map(self.aliases_path)
        # Sorted alias surface forms (longest first) for entity spotting in queries
        self._alias_surface_forms: list[tuple[str, str]] = sorted(
            [(k, v) for k, v in self.alias_map.items() if len(k) >= 3],
            key=lambda kv: -len(kv[0]),
        )

        # Adjacency lists storing forward edges and inverse edges separately
        self.adj_forward: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.adj_inverse: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._build_graph()

        # Sparse BM25 indices
        self._chunk_bm25 = None
        self._triplet_bm25 = None
        if self.use_bm25:
            self._build_bm25()

        # Dense indices (BGE-M3 + FAISS/numpy, with graceful TF-IDF fallback locally)
        self._st_model = None
        self._tfidf_chunk_vec = None
        self._tfidf_chunk_mat = None
        self._tfidf_trip_vec = None
        self._tfidf_trip_mat = None
        self._chunk_embs: np.ndarray | None = None
        self._triplet_embs: np.ndarray | None = None
        self._chunk_faiss = None
        self._triplet_faiss = None
        self._dense_mode = "none"

        if self.use_dense:
            self._init_dense_indices(preload_only=preload_dense_only)

    def _build_graph(self) -> None:
        self.adj_forward.clear()
        self.adj_inverse.clear()
        for t in self.triplets:
            h_norm = normalize_vn(t["head"])
            t_norm = normalize_vn(t["tail"])
            rel = t["relation"]
            inv_rel = INVERSE_RELATION_MAP.get(rel, f"{rel}_inv")
            edge_meta = {
                "triplet_id": t["triplet_id"],
                "hoi": int((t.get("qualifiers") or {}).get("hoi", 0) or 0),
                "the_luc": (t.get("qualifiers") or {}).get("the_luc", ""),
                "giai_doan": (t.get("qualifiers") or {}).get("giai_doan", ""),
                "source_chunk_id": t.get("source_chunk_id", ""),
                "confidence": float(t.get("confidence", 0.85)),
            }
            self.adj_forward[h_norm].append(
                {**edge_meta, "direction": "fwd", "src": t["head"], "rel": rel, "dst": t["tail"], "triplet": t}
            )
            self.adj_inverse[t_norm].append(
                {**edge_meta, "direction": "inv", "src": t["tail"], "rel": inv_rel, "dst": t["head"], "triplet": t}
            )

    def _build_bm25(self) -> None:
        bm25_cls = _RankBM25Okapi if _RankBM25Okapi is not None else _SimpleBM25
        if self.chunks:
            chunk_toks = [tokenize_vn(c["text_vi"], self.use_underthesea) for c in self.chunks]
            self._chunk_bm25 = bm25_cls(chunk_toks)
        if self.triplets:
            trip_toks = [tokenize_vn(triplet_to_text(t), self.use_underthesea) for t in self.triplets]
            self._triplet_bm25 = bm25_cls(trip_toks)

    def _cache_key(self, kind: str, texts: list[str]) -> str:
        h = hashlib.sha256()
        h.update(self.dense_model_name.encode("utf-8"))
        h.update(str(len(texts)).encode("utf-8"))
        for sample in texts[:20] + texts[-20:]:
            h.update(sample[:120].encode("utf-8"))
        return f"{kind}_{h.hexdigest()[:12]}"

    def _try_load_st_model(self):
        if self._st_model is not None:
            return self._st_model
        try:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.dense_model_name)
            return self._st_model
        except Exception:
            return None

    def release_dense_model(self) -> None:
        """Release sentence-transformers model from GPU VRAM (crucial on Colab T4)."""
        if self._st_model is not None:
            del self._st_model
            self._st_model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _init_dense_indices(self, preload_only: bool = False) -> None:
        chunk_texts = [c["text_vi"] for c in self.chunks]
        trip_texts = [triplet_to_text(t) for t in self.triplets]

        # 1) Try cached BGE-M3 .npy embeddings first
        c_key = self._cache_key("chunks", chunk_texts) if chunk_texts else ""
        t_key = self._cache_key("triplets", trip_texts) if trip_texts else ""
        c_npy = self.cache_dir / f"{c_key}.npy"
        t_npy = self.cache_dir / f"{t_key}.npy"

        need_chunks = bool(chunk_texts) and not c_npy.exists()
        need_trips = bool(trip_texts) and not t_npy.exists()

        if need_chunks or need_trips:
            model = self._try_load_st_model() if self.dense_model_name != "tfidf" else None
            if model is not None:
                if need_chunks:
                    embs = model.encode(
                        chunk_texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False
                    ).astype(np.float32)
                    np.save(c_npy, embs)
                if need_trips:
                    embs = model.encode(
                        trip_texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
                    ).astype(np.float32)
                    np.save(t_npy, embs)
                self._dense_mode = "st"
            else:
                self._build_tfidf_fallback(chunk_texts, trip_texts)
                return
        else:
            self._dense_mode = "st"

        if chunk_texts and c_npy.exists():
            self._chunk_embs = np.load(c_npy).astype(np.float32)
            if faiss is not None:
                idx = faiss.IndexFlatIP(self._chunk_embs.shape[1])
                idx.add(self._chunk_embs)
                self._chunk_faiss = idx
        if trip_texts and t_npy.exists():
            self._triplet_embs = np.load(t_npy).astype(np.float32)
            if faiss is not None:
                idx = faiss.IndexFlatIP(self._triplet_embs.shape[1])
                idx.add(self._triplet_embs)
                self._triplet_faiss = idx

        if preload_only:
            self.release_dense_model()

    def _build_tfidf_fallback(self, chunk_texts: list[str], trip_texts: list[str]) -> None:
        """Clean local CPU fallback when sentence-transformers/BGE-M3 is unavailable."""
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._dense_mode = "tfidf"
        if chunk_texts:
            self._tfidf_chunk_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
            self._tfidf_chunk_mat = self._tfidf_chunk_vec.fit_transform([normalize_vn(t) for t in chunk_texts])
        if trip_texts:
            self._tfidf_trip_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
            self._tfidf_trip_mat = self._tfidf_trip_vec.fit_transform([normalize_vn(t) for t in trip_texts])

    def _dense_scores_chunks(self, query: str) -> np.ndarray | None:
        if not self.chunks or not self.use_dense:
            return None
        if self._dense_mode == "tfidf" and self._tfidf_chunk_vec is not None:
            qv = self._tfidf_chunk_vec.transform([normalize_vn(query)])
            return np.asarray((self._tfidf_chunk_mat @ qv.T).toarray()).ravel().astype(np.float32)
        if self._chunk_embs is not None:
            model = self._try_load_st_model()
            if model is not None:
                qv = model.encode([query], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
                return np.asarray(self._chunk_embs @ qv[0]).ravel()
        return None

    def _dense_scores_triplets(self, query: str) -> np.ndarray | None:
        if not self.triplets or not self.use_dense:
            return None
        if self._dense_mode == "tfidf" and self._tfidf_trip_vec is not None:
            qv = self._tfidf_trip_vec.transform([normalize_vn(query)])
            return np.asarray((self._tfidf_trip_mat @ qv.T).toarray()).ravel().astype(np.float32)
        if self._triplet_embs is not None:
            model = self._try_load_st_model()
            if model is not None:
                qv = model.encode([query], normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
                return np.asarray(self._triplet_embs @ qv[0]).ravel()
        return None

    @staticmethod
    def _rrf_combine(score_lists: list[np.ndarray], k_rrf: int = 60) -> np.ndarray:
        n = len(score_lists[0])
        fused = np.zeros(n, dtype=np.float32)
        for scores in score_lists:
            order = np.argsort(-scores)
            for rank, idx in enumerate(order):
                if scores[idx] <= 0.0 and len(score_lists) > 1:
                    continue
                fused[idx] += 1.0 / (k_rrf + rank + 1)
        return fused

    def search_chunks(
        self, query: str, top_k: int = 6, preferred_hois: list[int] | None = None
    ) -> list[dict[str, Any]]:
        if not self.chunks:
            return []
        score_lists: list[np.ndarray] = []
        d_scores = self._dense_scores_chunks(query)
        if d_scores is not None:
            score_lists.append(d_scores)
        if self._chunk_bm25 is not None:
            b_scores = np.asarray(
                self._chunk_bm25.get_scores(tokenize_vn(query, self.use_underthesea)), dtype=np.float32
            )
            score_lists.append(b_scores)
        if not score_lists:
            return self.chunks[:top_k]

        fused = self._rrf_combine(score_lists)
        if preferred_hois:
            pref_set = set(preferred_hois)
            for i, c in enumerate(self.chunks):
                if int(c["hoi_num"]) in pref_set:
                    fused[i] *= 1.25
        top_idx = np.argsort(-fused)[:top_k]
        return [{**self.chunks[i], "_score": float(fused[i])} for i in top_idx]

    def search_triplets(
        self, query: str, top_k: int = 15, preferred_hois: list[int] | None = None
    ) -> list[dict[str, Any]]:
        if not self.triplets:
            return []
        score_lists: list[np.ndarray] = []
        d_scores = self._dense_scores_triplets(query)
        if d_scores is not None:
            score_lists.append(d_scores)
        if self._triplet_bm25 is not None:
            b_scores = np.asarray(
                self._triplet_bm25.get_scores(tokenize_vn(query, self.use_underthesea)), dtype=np.float32
            )
            score_lists.append(b_scores)
        if not score_lists:
            return self.triplets[:top_k]

        fused = self._rrf_combine(score_lists)
        if preferred_hois:
            pref_set = set(preferred_hois)
            for i, t in enumerate(self.triplets):
                if int((t.get("qualifiers") or {}).get("hoi", 0) or 0) in pref_set:
                    fused[i] *= 1.25
        top_idx = np.argsort(-fused)[:top_k]
        return [{**self.triplets[i], "_score": float(fused[i])} for i in top_idx]

    def extract_seed_entities(self, query: str, use_aliases: bool = True) -> list[str]:
        """Extract canonical or surface seed entities from a Vietnamese query."""
        q_norm = normalize_vn(query)
        seeds: list[str] = []
        seen: set[str] = set()

        if use_aliases:
            for surface_norm, canon in self._alias_surface_forms:
                if re.search(rf"(?<!\w){re.escape(surface_norm)}(?!\w)", q_norm):
                    key = normalize_vn(canon)
                    if key not in seen:
                        seen.add(key)
                        seeds.append(canon)
        else:
            # Without alias mapping, only match exact canonical surface strings or capitalized spans
            for entry in self.alias_entries:
                cn = normalize_vn(entry["canonical"])
                if cn and re.search(rf"(?<!\w){re.escape(cn)}(?!\w)", q_norm):
                    if cn not in seen:
                        seen.add(cn)
                        seeds.append(entry["canonical"])

        # Fallback: capitalized proper-noun spans (e.g., "Hoàng Văn Bính", "Chúc Gia Trang")
        for m in re.finditer(r"(?:[A-ZÀ-Ỹ][a-zà-ỹ]+\s+){1,3}[A-ZÀ-Ỹ][a-zà-ỹ]+", query or ""):
            span = m.group(0).strip()
            resolved = resolve_entity(span, self.alias_map, use_aliases=use_aliases)
            key = normalize_vn(resolved)
            if key and key not in seen and key not in ("hồi", "trong thủy hử"):
                seen.add(key)
                seeds.append(resolved)
        return seeds

    def get_neighbors(
        self,
        entity: str,
        use_inverse: bool = True,
        use_aliases: bool = True,
        preferred_hois: list[int] | None = None,
        max_edges: int = 20,
    ) -> list[dict[str, Any]]:
        """Return 1-hop KG edges incident to entity (forward + optional inverse r^-1)."""
        key_entity = resolve_entity(entity, self.alias_map, use_aliases=use_aliases)
        norm_key = normalize_vn(key_entity)
        edges = list(self.adj_forward.get(norm_key, []))
        if use_inverse:
            edges.extend(self.adj_inverse.get(norm_key, []))

        if preferred_hois:
            pref = set(preferred_hois)
            edges.sort(key=lambda e: (0 if e["hoi"] in pref else 1, -e["confidence"]))
        else:
            edges.sort(key=lambda e: -e["confidence"])
        return edges[:max_edges]
