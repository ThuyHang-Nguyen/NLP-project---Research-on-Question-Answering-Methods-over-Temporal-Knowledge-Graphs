"""Iterative Construction-Integration (ICI) Triplet iRAG Retriever (CIRAG adaptation).

Key features (matching 1.docx Section 2):
  - Construction: alias-aware seed extraction + hybrid BGE-M3/BM25 triplet search
    + 1-hop graph expansion (forward + optional inverse r^-1) + chapter-scope boost
    + visited triplet_id deduplication (prevents infinite loops).
  - Integration: LLM filters evidence triplets into memory M, checks sufficiency
    for early stopping, and generates targeted sub-queries (greedy or multi_branch).
  - Cross-tier Chunk Linking: pulls original text_vi (+ optional text_src) via
    source_chunk_id within a strict context token budget.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from kg_store import KGStore, triplet_to_text
from llm_client import LLMClient
from utils import estimate_tokens, extract_json_payload, extract_mentioned_hois, normalize_vn

ICI_SYSTEM_PROMPT = (
    "ici_integrator: Bạn là bộ đánh giá bằng chứng triplet cho bài toán hỏi đáp đa bước (multi-hop QA) "
    "trên truyện Thủy Hử. CHỈ trả về đúng một JSON object hợp lệ."
)


def build_integration_prompt(
    original_question: str,
    current_sub_query: str,
    cur_hop: int,
    max_hops: int,
    memory_triplets: list[dict[str, Any]],
    candidate_triplets: list[dict[str, Any]],
) -> str:
    mem_block = (
        "\n".join(f"- [{t['triplet_id']}] {triplet_to_text(t)}" for t in memory_triplets)
        if memory_triplets
        else "(chưa có)"
    )
    cand_block = "\n".join(f"- [{t['triplet_id']}] {triplet_to_text(t)}" for t in candidate_triplets)
    return (
        f"CÂU HỎI GỐC: {original_question}\n"
        f"TRUY VẤN BƯỚC NÀY: {current_sub_query}\n"
        f"BƯỚC HIỆN TẠI: {cur_hop} / {max_hops}\n\n"
        f"BỘ NHỚ BẰNG CHỨNG ĐÃ CHỌN (M):\n{mem_block}\n\n"
        f"ỨNG VIÊN TRIPLET MỚI:\n{cand_block}\n\n"
        "NHIỆM VỤ:\n"
        "Chọn các triplet_id thực sự hữu ích để trả lời CÂU HỎI GỐC, đánh giá xem bằng chứng đã đủ chưa, "
        "và nếu chưa đủ thì sinh 1 sub_query ngắn gọn nhắm vào mắt xích còn thiếu.\n"
        "CHỈ trả về JSON object đúng format:\n"
        '{"selected_triplet_ids": ["h39_t0001"], "sufficient": false, "sub_query": "...", "reason": "..."}'
    )


class IRAGRetriever:
    def __init__(self, store: KGStore, llm: LLMClient) -> None:
        self.store = store
        self.llm = llm

    def _expand_candidates(
        self,
        query: str,
        top_k_triplets: int,
        use_aliases: bool,
        use_inverse: bool,
        visited_tids: set[str],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        pref_hois = extract_mentioned_hois(query)
        seeds = self.store.extract_seed_entities(query, use_aliases=use_aliases)

        candidates: list[dict[str, Any]] = []
        seen_local: set[str] = set()

        def add_trip(t: dict[str, Any], boost: float = 0.0) -> None:
            tid = t["triplet_id"]
            if tid in visited_tids or tid in seen_local:
                return
            seen_local.add(tid)
            copy = dict(t)
            copy["_score"] = float(t.get("_score", 0.1)) + boost
            candidates.append(copy)

        # 1) Hybrid retrieval over triplets
        for t in self.store.search_triplets(query, top_k=top_k_triplets, preferred_hois=pref_hois):
            add_trip(t, boost=0.05)

        # 2) 1-hop graph expansion from seed entities (forward + optional inverse r^-1)
        for seed in seeds[:5]:
            for edge in self.store.get_neighbors(
                seed,
                use_inverse=use_inverse,
                use_aliases=use_aliases,
                preferred_hois=pref_hois,
                max_edges=8,
            ):
                dir_bonus = 0.03 if edge["direction"] == "fwd" else 0.025
                add_trip(edge["triplet"], boost=dir_bonus)

        candidates.sort(key=lambda x: -float(x.get("_score", 0.0)))
        return candidates[: max(top_k_triplets, 18)], seeds

    def link_chunks_within_budget(
        self,
        selected_triplets: list[dict[str, Any]],
        fallback_query: str,
        max_context_tokens: int = 2400,
        use_bilingual: bool = False,
        top_k_chunks: int = 6,
    ) -> list[dict[str, Any]]:
        """Cross-tier Tier-1 linking: pull source chunks for selected triplets within token budget."""
        chunk_votes: Counter[str] = Counter()
        for t in selected_triplets:
            cid = t.get("source_chunk_id", "")
            if cid and cid in self.store.chunk_by_id:
                chunk_votes[cid] += 1

        ranked_ids = [cid for cid, _ in chunk_votes.most_common()]
        # If selected triplets cover fewer chunks than needed, gently fill with hybrid chunk search
        if len(ranked_ids) < top_k_chunks:
            pref_hois = extract_mentioned_hois(fallback_query)
            for c in self.store.search_chunks(fallback_query, top_k=top_k_chunks, preferred_hois=pref_hois):
                if c["chunk_id"] not in ranked_ids:
                    ranked_ids.append(c["chunk_id"])

        chosen: list[dict[str, Any]] = []
        used_tokens = 0
        for cid in ranked_ids:
            chunk = self.store.chunk_by_id.get(cid)
            if not chunk:
                continue
            text_len = estimate_tokens(chunk["text_vi"])
            if use_bilingual and chunk.get("text_src"):
                text_len += estimate_tokens(chunk["text_src"]) // 2
            if chosen and used_tokens + text_len > max_context_tokens:
                continue
            chosen.append(chunk)
            used_tokens += text_len
            if len(chosen) >= top_k_chunks:
                break
        return chosen

    def retrieve(
        self,
        question: str,
        max_hops: int = 2,
        top_k_triplets: int = 15,
        top_k_chunks: int = 6,
        max_context_tokens: int = 2400,
        use_aliases: bool = True,
        use_inverse: bool = True,
        use_bilingual: bool = False,
        early_stop: bool = True,
        search_mode: str = "greedy",
        use_ici_llm: bool = True,
    ) -> dict[str, Any]:
        """Run iterative ICI retrieval and return selected triplets, linked chunks, and stats."""
        memory_triplets: list[dict[str, Any]] = []
        memory_ids: set[str] = set()
        visited_tids: set[str] = set()
        trace: list[dict[str, Any]] = []
        total_ptok = 0
        total_ctok = 0
        total_lat = 0.0

        active_queries: list[str] = [question]
        hops_executed = 0

        for hop in range(1, max(1, int(max_hops)) + 1):
            hops_executed = hop
            round_candidates: list[dict[str, Any]] = []
            round_seen: set[str] = set()
            all_seeds: list[str] = []

            for sub_q in active_queries:
                cands, seeds = self._expand_candidates(
                    sub_q,
                    top_k_triplets=top_k_triplets,
                    use_aliases=use_aliases,
                    use_inverse=use_inverse,
                    visited_tids=visited_tids,
                )
                all_seeds.extend(seeds)
                for c in cands:
                    if c["triplet_id"] not in round_seen:
                        round_seen.add(c["triplet_id"])
                        round_candidates.append(c)

            if not round_candidates:
                trace.append({"hop": hop, "queries": active_queries, "num_candidates": 0, "stopped": "no_candidates"})
                break

            visited_tids.update(c["triplet_id"] for c in round_candidates)

            # One-shot mode (B2): skip LLM integration/sub-query loop
            if not use_ici_llm:
                selected_now = round_candidates[:top_k_triplets]
                for t in selected_now:
                    if t["triplet_id"] not in memory_ids:
                        memory_ids.add(t["triplet_id"])
                        memory_triplets.append(t)
                trace.append(
                    {
                        "hop": hop,
                        "queries": active_queries,
                        "num_candidates": len(round_candidates),
                        "selected_ids": [t["triplet_id"] for t in selected_now],
                        "sufficient": True,
                    }
                )
                break

            # Integration phase (LLM evaluates evidence & optionally produces sub_query)
            prompt = build_integration_prompt(
                original_question=question,
                current_sub_query=" | ".join(active_queries),
                cur_hop=hop,
                max_hops=max_hops,
                memory_triplets=memory_triplets,
                candidate_triplets=round_candidates,
            )
            resp = self.llm.generate(prompt, system_prompt=ICI_SYSTEM_PROMPT, max_new_tokens=256)
            total_ptok += resp["prompt_tokens"]
            total_ctok += resp["completion_tokens"]
            total_lat += resp["latency_s"]

            cand_map = {c["triplet_id"]: c for c in round_candidates}
            selected_ids: list[str] = []
            sufficient = False
            next_sub_query = ""
            try:
                parsed = extract_json_payload(resp["text"], expect="object")
                raw_ids = parsed.get("selected_triplet_ids", [])
                if isinstance(raw_ids, list):
                    selected_ids = [str(tid) for tid in raw_ids if str(tid) in cand_map]
                sufficient = bool(parsed.get("sufficient", False))
                next_sub_query = str(parsed.get("sub_query", "")).strip()
            except Exception:
                # Safe fallback: keep top-4 highest-scoring candidates
                selected_ids = [c["triplet_id"] for c in round_candidates[:4]]
                sufficient = hop >= max_hops

            if not selected_ids:
                selected_ids = [c["triplet_id"] for c in round_candidates[:3]]

            for tid in selected_ids:
                if tid not in memory_ids:
                    memory_ids.add(tid)
                    memory_triplets.append(cand_map[tid])

            trace.append(
                {
                    "hop": hop,
                    "queries": active_queries,
                    "seeds": list(dict.fromkeys(all_seeds)),
                    "num_candidates": len(round_candidates),
                    "selected_ids": selected_ids,
                    "sufficient": sufficient,
                    "next_sub_query": next_sub_query,
                }
            )

            if early_stop and sufficient:
                break
            if hop >= max_hops:
                break

            # Prepare next hop query(ies)
            next_queries: list[str] = []
            if next_sub_query:
                next_queries.append(next_sub_query)
            if search_mode == "multi_branch":
                # Keep top newly discovered bridge entities as an additional branch
                known_norms = {normalize_vn(s) for s in all_seeds}
                bridge_ents: list[str] = []
                for tid in selected_ids:
                    t = cand_map[tid]
                    for ent in (t["tail"], t["head"]):
                        if normalize_vn(ent) not in known_norms and ent not in bridge_ents:
                            bridge_ents.append(ent)
                if bridge_ents:
                    next_queries.append(f"{question} ({', '.join(bridge_ents[:2])})")
            if not next_queries:
                # Construct bridge query from tail entities of selected triplets
                tails = [cand_map[tid]["tail"] for tid in selected_ids[:2]]
                next_queries.append(f"{question} — tập trung vào {', '.join(tails)}")
            active_queries = next_queries[:2] if search_mode == "multi_branch" else next_queries[:1]

        selected_chunks = self.link_chunks_within_budget(
            selected_triplets=memory_triplets,
            fallback_query=question,
            max_context_tokens=max_context_tokens,
            use_bilingual=use_bilingual,
            top_k_chunks=top_k_chunks,
        )

        return {
            "selected_triplets": memory_triplets,
            "selected_chunks": selected_chunks,
            "num_hops": hops_executed,
            "trace": trace,
            "prompt_tokens": total_ptok,
            "completion_tokens": total_ctok,
            "latency_s": round(total_lat, 4),
        }
