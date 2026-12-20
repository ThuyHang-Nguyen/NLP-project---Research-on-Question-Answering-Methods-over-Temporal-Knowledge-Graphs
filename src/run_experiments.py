"""Resume-safe experiment runner for B0, B1, B2, M1, and all ablation configs."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from baselines import run_b0_norag, run_b1_denserag, run_b2_oneshot_triplet
from generator import run_irag_query
from kg_store import KGStore
from llm_client import LLMClient
from utils import append_jsonl, load_yaml_config, read_jsonl


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _store_signature(cfg: dict[str, Any]) -> tuple[Any, ...]:
    chunks_p = cfg["chunks_bilingual_path"] if cfg.get("use_bilingual") else cfg["chunks_vi_path"]
    trips_p = cfg["triplets_refined_path"] if cfg.get("use_refiner", True) else cfg["triplets_raw_path"]
    return (chunks_p, trips_p, cfg["aliases_path"], cfg.get("dense_model", "BAAI/bge-m3"), bool(cfg.get("use_dense", True)))


def run_single_config(
    cfg_path: Path,
    qa_path: Path,
    out_path: Path,
    llm: LLMClient,
    store_cache: dict[tuple[Any, ...], KGStore],
    overrides: dict[str, Any] | None = None,
) -> Path:
    cfg = load_yaml_config(cfg_path)
    if overrides:
        cfg.update(overrides)
    set_seed(int(cfg.get("seed", 42)))
    exp_name = cfg.get("exp_name", cfg_path.stem)
    method = cfg.get("method", "irag")

    qa_rows = read_jsonl(qa_path)
    existing = read_jsonl(out_path)
    done_ids = {r["id"] for r in existing if r.get("error_msg") in (None, "")}
    pending = [q for q in qa_rows if q["id"] not in done_ids]

    print(f"\n[{exp_name}] method={method} | {len(qa_rows)} QA | {len(done_ids)} done | {len(pending)} pending")
    if not pending:
        return out_path

    store: KGStore | None = None
    if method != "b0_norag":
        sig = _store_signature(cfg)
        if sig not in store_cache:
            chunks_p, trips_p, aliases_p, dense_model, use_dense = sig
            store = KGStore(
                chunks_path=chunks_p,
                triplets_path=trips_p,
                aliases_path=aliases_p,
                cache_dir=cfg.get("cache_dir", "data/cache"),
                dense_model=dense_model,
                use_dense=use_dense,
                use_bm25=bool(cfg.get("use_bm25", True)),
                use_underthesea=bool(cfg.get("use_underthesea", False)),
            )
            store_cache[sig] = store
        else:
            store = store_cache[sig]

    for q in tqdm(pending, desc=exp_name):
        qid = q["id"]
        question = q["question"]
        try:
            if method == "b0_norag":
                res = run_b0_norag(question, cfg, llm)
            elif method == "b1_denserag":
                assert store is not None
                res = run_b1_denserag(question, cfg, store, llm)
            elif method == "b2_oneshot_triplet":
                assert store is not None
                res = run_b2_oneshot_triplet(question, cfg, store, llm)
            elif method == "irag":
                assert store is not None
                res = run_irag_query(question, cfg, store, llm, use_ici_llm=True)
            else:
                raise ValueError(f"Unknown method: {method!r}")
            record = {
                "id": qid,
                "exp_name": exp_name,
                "predicted_answer": res["predicted_answer"],
                "retrieved_chunk_ids": res["retrieved_chunk_ids"],
                "retrieved_triplets": res["retrieved_triplets"],
                "num_hops": res["num_hops"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "latency_s": res["latency_s"],
                "error_msg": None,
            }
        except Exception as exc:
            record = {
                "id": qid,
                "exp_name": exp_name,
                "predicted_answer": "",
                "retrieved_chunk_ids": [],
                "retrieved_triplets": [],
                "num_hops": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "latency_s": 0.0,
                "error_msg": str(exc),
            }
        append_jsonl(out_path, record)

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Thủy Hử iRAG baselines and ablations.")
    parser.add_argument("--config", type=Path, help="Single YAML config file")
    parser.add_argument("--configs", nargs="+", type=Path, help="Multiple YAML configs (reuses loaded model/store)")
    parser.add_argument("--qa", type=Path, default=Path("data/qa/qa_test.jsonl"))
    parser.add_argument("--out", type=Path, help="Output JSONL path (for single --config)")
    parser.add_argument("--out_dir", type=Path, default=Path("results"))
    parser.add_argument("--backend", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--dense_model", type=str, default=None)
    parser.add_argument("--triplets_raw", type=Path, default=None)
    parser.add_argument("--triplets_refined", type=Path, default=None)
    parser.add_argument("--cache_dir", type=Path, default=None)
    parser.add_argument("--no_4bit", action="store_true")
    args = parser.parse_args()

    cfg_list = args.configs if args.configs else ([args.config] if args.config else [])
    if not cfg_list:
        raise ValueError("Provide --config <file> or --configs <files...>")

    first_cfg = load_yaml_config(cfg_list[0])
    backend = args.backend or first_cfg.get("backend", "hf_local")
    model = args.model or first_cfg.get("model", "Qwen/Qwen2.5-7B-Instruct")
    cache_dir = args.cache_dir or first_cfg.get("cache_dir", "data/cache")

    overrides: dict[str, Any] = {"backend": backend, "model": model, "cache_dir": str(cache_dir)}
    if args.dense_model:
        overrides["dense_model"] = args.dense_model
    if args.triplets_raw:
        overrides["triplets_raw_path"] = str(args.triplets_raw)
    if args.triplets_refined:
        overrides["triplets_refined_path"] = str(args.triplets_refined)

    llm = LLMClient(
        backend=backend,
        model=model,
        temperature=float(first_cfg.get("temperature", 0.0)),
        max_new_tokens=int(first_cfg.get("max_new_tokens", 384)),
        cache_dir=Path(cache_dir) / "llm_cache",
        load_in_4bit=not args.no_4bit,
    )
    store_cache: dict[tuple[Any, ...], KGStore] = {}

    for cfg_path in cfg_list:
        cfg_meta = load_yaml_config(cfg_path)
        exp_name = cfg_meta.get("exp_name", cfg_path.stem)
        out_path = args.out if (args.out and len(cfg_list) == 1) else (args.out_dir / f"{exp_name}.jsonl")
        run_single_config(cfg_path, args.qa, out_path, llm, store_cache, overrides=overrides)


if __name__ == "__main__":
    main()
