"""Automatic evaluation metrics for Thủy Hử multi-hop QA (EM, Token-F1, Chunk/Triplet Recall).

Computes macro averages overall AND broken down by hop_type (2-hop-bridge, 3-hop-bridge, comparison),
along with avg_tokens, avg_latency_s, and avg_hops.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from utils import load_alias_map, normalize_vn, read_jsonl, resolve_entity, tokenize_vn


def compute_em(pred: str, gold: str) -> float:
    return 1.0 if normalize_vn(pred) == normalize_vn(gold) else 0.0


def compute_token_f1(pred: str, gold: str, use_underthesea: bool = False) -> float:
    pt = tokenize_vn(pred, use_underthesea=use_underthesea)
    gt = tokenize_vn(gold, use_underthesea=use_underthesea)
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    pc, gc = Counter(pt), Counter(gt)
    common = sum((pc & gc).values())
    if common == 0:
        return 0.0
    prec = common / len(pt)
    rec = common / len(gt)
    return 2.0 * prec * rec / (prec + rec)


def compute_chunk_metrics(pred_cids: list[str], gold_cids: list[str]) -> tuple[float, float]:
    ps = set(pred_cids or [])
    gs = set(gold_cids or [])
    if not gs:
        return 0.0, 0.0
    if not ps:
        return 0.0, 0.0
    inter = len(ps & gs)
    rec = inter / len(gs)
    prec = inter / len(ps)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return rec, f1


def compute_triplet_recall(
    pred_triplets: list[list[str]],
    gold_triplets: list[list[str]],
    alias_map: dict[str, str],
) -> float:
    if not gold_triplets:
        return 0.0
    if not pred_triplets:
        return 0.0

    def canon_pair(tr: list[str]) -> tuple[str, str]:
        h = normalize_vn(resolve_entity(tr[0], alias_map, use_aliases=True))
        t = normalize_vn(resolve_entity(tr[2], alias_map, use_aliases=True))
        return tuple(sorted([h, t]))  # type: ignore[return-value]

    pred_pairs = {canon_pair(tr) for tr in pred_triplets if len(tr) == 3}
    hits = 0
    for g in gold_triplets:
        if len(g) != 3:
            continue
        if canon_pair(g) in pred_pairs:
            hits += 1
    return hits / len(gold_triplets)


def evaluate_file(
    result_path: Path,
    qa_by_id: dict[str, dict[str, Any]],
    alias_map: dict[str, str],
    use_underthesea: bool = False,
) -> dict[str, Any]:
    rows = read_jsonl(result_path)
    per_item: list[dict[str, Any]] = []
    by_hop: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in rows:
        q = qa_by_id.get(r["id"])
        if not q:
            continue
        em = compute_em(r.get("predicted_answer", ""), q["answer"])
        f1 = compute_token_f1(r.get("predicted_answer", ""), q["answer"], use_underthesea=use_underthesea)
        c_rec, c_f1 = compute_chunk_metrics(r.get("retrieved_chunk_ids", []), q.get("supporting_chunk_ids", []))
        t_rec = compute_triplet_recall(r.get("retrieved_triplets", []), q.get("gold_triplets", []), alias_map)
        item = {
            "id": r["id"],
            "hop_type": q.get("hop_type", "unknown"),
            "em": em,
            "f1": f1,
            "chunk_recall": c_rec,
            "chunk_f1": c_f1,
            "triplet_recall": t_rec,
            "total_tokens": int(r.get("prompt_tokens", 0)) + int(r.get("completion_tokens", 0)),
            "latency_s": float(r.get("latency_s", 0.0)),
            "num_hops": float(r.get("num_hops", 0.0)),
            "has_error": bool(r.get("error_msg")),
        }
        per_item.append(item)
        by_hop[item["hop_type"]].append(item)

    def agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"n": 0}
        n = len(items)
        return {
            "n": n,
            "em": round(100.0 * sum(x["em"] for x in items) / n, 2),
            "f1": round(100.0 * sum(x["f1"] for x in items) / n, 2),
            "chunk_recall": round(100.0 * sum(x["chunk_recall"] for x in items) / n, 2),
            "chunk_f1": round(100.0 * sum(x["chunk_f1"] for x in items) / n, 2),
            "triplet_recall": round(100.0 * sum(x["triplet_recall"] for x in items) / n, 2),
            "avg_tokens": round(sum(x["total_tokens"] for x in items) / n, 1),
            "avg_latency_s": round(sum(x["latency_s"] for x in items) / n, 3),
            "avg_hops": round(sum(x["num_hops"] for x in items) / n, 2),
            "error_count": sum(1 for x in items if x["has_error"]),
        }

    exp_name = rows[0].get("exp_name", result_path.stem) if rows else result_path.stem
    return {
        "exp_name": exp_name,
        "result_file": result_path.name,
        "overall": agg(per_item),
        "by_hop_type": {ht: agg(items) for ht, items in sorted(by_hop.items())},
        "per_item": per_item,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute automatic metrics for experiment result JSONLs.")
    parser.add_argument("--results", nargs="+", required=True, help="Result JSONL path(s) or glob patterns")
    parser.add_argument("--qa", type=Path, default=Path("data/qa/qa_test.jsonl"))
    parser.add_argument("--aliases", type=Path, default=Path("data/aliases.json"))
    parser.add_argument("--out", type=Path, default=Path("results/metrics_summary.json"))
    parser.add_argument("--use_underthesea", action="store_true")
    args = parser.parse_args()

    files: list[Path] = []
    for pat in args.results:
        expanded = sorted(glob.glob(pat))
        if expanded:
            files.extend(Path(p) for p in expanded)
        elif Path(pat).exists():
            files.append(Path(pat))
    files = [f for f in files if f.suffix == ".jsonl" and "judge" not in f.name]

    qa_by_id = {q["id"]: q for q in read_jsonl(args.qa)}
    alias_map, _ = load_alias_map(args.aliases)

    summary: dict[str, Any] = {}
    print(f"{'Experiment':<24} {'N':>4} {'EM':>7} {'F1':>7} {'C-Rec':>7} {'T-Rec':>7} {'Tok':>8} {'Hops':>6} {'Lat(s)':>7}")
    print("-" * 86)
    for fp in files:
        res = evaluate_file(fp, qa_by_id, alias_map, use_underthesea=args.use_underthesea)
        summary[res["exp_name"]] = res
        o = res["overall"]
        if o.get("n", 0) > 0:
            print(
                f"{res['exp_name']:<24} {o['n']:>4} {o['em']:>7.2f} {o['f1']:>7.2f} "
                f"{o['chunk_recall']:>7.2f} {o['triplet_recall']:>7.2f} {o['avg_tokens']:>8.1f} "
                f"{o['avg_hops']:>6.2f} {o['avg_latency_s']:>7.3f}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved detailed metrics to {args.out}")


if __name__ == "__main__":
    main()
