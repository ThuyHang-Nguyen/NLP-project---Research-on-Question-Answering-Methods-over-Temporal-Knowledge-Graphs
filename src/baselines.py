"""Fair baselines B0, B1, B2 sharing the exact same LLMClient and generate_answer()."""

from __future__ import annotations

from typing import Any

from generator import generate_answer, run_irag_query
from kg_store import KGStore
from llm_client import LLMClient
from utils import estimate_tokens, extract_mentioned_hois


def run_b0_norag(question: str, config: dict[str, Any], llm: LLMClient) -> dict[str, Any]:
    """B0: Direct LLM without any retrieved context (measures parametric knowledge leakage)."""
    gen = generate_answer(
        question=question,
        selected_triplets=[],
        selected_chunks=[],
        llm=llm,
        mode="norag",
        max_new_tokens=int(config.get("max_new_tokens", 384)),
    )
    return {
        "predicted_answer": gen["text"],
        "retrieved_chunk_ids": [],
        "retrieved_triplets": [],
        "num_hops": 0,
        "prompt_tokens": gen["prompt_tokens"],
        "completion_tokens": gen["completion_tokens"],
        "latency_s": gen["latency_s"],
        "error_msg": None,
    }


def run_b1_denserag(question: str, config: dict[str, Any], store: KGStore, llm: LLMClient) -> dict[str, Any]:
    """B1: Single-shot dense/hybrid chunk RAG capped to the same context token budget as M1."""
    top_k = int(config.get("top_k_chunks", 6))
    max_ctx = int(config.get("max_context_tokens", 2400))
    pref_hois = extract_mentioned_hois(question)

    candidates = store.search_chunks(question, top_k=top_k * 2, preferred_hois=pref_hois)
    selected: list[dict[str, Any]] = []
    used = 0
    for c in candidates:
        tok = estimate_tokens(c["text_vi"])
        if selected and used + tok > max_ctx:
            continue
        selected.append(c)
        used += tok
        if len(selected) >= top_k:
            break

    gen = generate_answer(
        question=question,
        selected_triplets=[],
        selected_chunks=selected,
        llm=llm,
        use_bilingual=bool(config.get("use_bilingual", False)),
        mode="rag",
        max_new_tokens=int(config.get("max_new_tokens", 384)),
    )
    return {
        "predicted_answer": gen["text"],
        "retrieved_chunk_ids": [c["chunk_id"] for c in selected],
        "retrieved_triplets": [],
        "num_hops": 1,
        "prompt_tokens": gen["prompt_tokens"],
        "completion_tokens": gen["completion_tokens"],
        "latency_s": gen["latency_s"],
        "error_msg": None,
    }


def run_b2_oneshot_triplet(
    question: str, config: dict[str, Any], store: KGStore, llm: LLMClient
) -> dict[str, Any]:
    """B2: Single-shot triplet retrieval + cross-tier chunk link (no iterative ICI loop)."""
    cfg_b2 = {**config, "max_hops": 1, "early_stop": True}
    return run_irag_query(question=question, config=cfg_b2, store=store, llm=llm, use_ici_llm=False)
