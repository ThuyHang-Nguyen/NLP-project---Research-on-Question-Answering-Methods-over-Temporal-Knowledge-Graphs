"""Validate merged QA JSONL dataset, check B0 parametric leakage, and split dev/test."""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Allow importing from ../src
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from baselines import run_b0_norag
from constants import DEFAULT_HOI_END, DEFAULT_HOI_START, RANDOM_SEED
from llm_client import LLMClient
from utils import load_alias_map, normalize_vn, read_jsonl, tokenize_vn, write_jsonl

REQUIRED_FIELDS = [
    "id",
    "question",
    "answer",
    "hop_type",
    "hoi_refs",
    "supporting_chunk_ids",
    "gold_triplets",
    "author",
]


def jaccard_sim(a: str, b: str) -> float:
    sa = set(tokenize_vn(a))
    sb = set(tokenize_vn(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def token_f1(pred: str, gold: str) -> float:
    pt = tokenize_vn(pred)
    gt = tokenize_vn(gold)
    if not pt or not gt:
        return 0.0
    pc, gc = Counter(pt), Counter(gt)
    common = sum((pc & gc).values())
    if common == 0:
        return 0.0
    prec = common / len(pt)
    rec = common / len(gt)
    return 2 * prec * rec / (prec + rec)


def validate_qa(
    rows: list[dict[str, Any]],
    chunks_path: Path,
    aliases_path: Path,
    hoi_start: int = DEFAULT_HOI_START,
    hoi_end: int = DEFAULT_HOI_END,
) -> tuple[list[str], list[str], dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []

    chunks = read_jsonl(chunks_path)
    chunk_ids = {c["chunk_id"] for c in chunks}
    alias_map, _ = load_alias_map(aliases_path)
    corpus_norm = " ".join(normalize_vn(c["text_vi"]) for c in chunks)

    seen_ids: set[str] = set()
    hop_dist: Counter[str] = Counter()
    hoi_dist: Counter[int] = Counter()
    author_dist: Counter[str] = Counter()
    total_gold_triplets = 0
    covered_gold_entities = 0
    total_gold_entities = 0

    for idx, row in enumerate(rows, start=1):
        rid = row.get("id", f"<row_{idx}>")
        missing = [f for f in REQUIRED_FIELDS if f not in row or row[f] in (None, "")]
        if missing:
            errors.append(f"[{rid}] Missing required fields: {missing}")
            continue
        if rid in seen_ids:
            errors.append(f"[{rid}] Duplicate QA id")
        seen_ids.add(rid)

        hop_dist[str(row["hop_type"])] += 1
        author_dist[str(row["author"])] += 1

        hoi_refs = row["hoi_refs"]
        if not isinstance(hoi_refs, list) or not hoi_refs:
            errors.append(f"[{rid}] hoi_refs must be a non-empty list")
        else:
            for h in hoi_refs:
                if not isinstance(h, int) or not (hoi_start <= h <= hoi_end):
                    errors.append(f"[{rid}] hoi_ref {h!r} outside [{hoi_start}, {hoi_end}]")
                else:
                    hoi_dist[h] += 1

        sup_cids = row["supporting_chunk_ids"]
        if not isinstance(sup_cids, list) or not sup_cids:
            errors.append(f"[{rid}] supporting_chunk_ids must be a non-empty list")
        else:
            for cid in sup_cids:
                if cid not in chunk_ids:
                    errors.append(f"[{rid}] supporting_chunk_id {cid!r} not found in {chunks_path.name}")

        gtrips = row["gold_triplets"]
        if not isinstance(gtrips, list) or not gtrips:
            warnings.append(f"[{rid}] gold_triplets is empty")
        else:
            total_gold_triplets += len(gtrips)
            for tr in gtrips:
                if not isinstance(tr, (list, tuple)) or len(tr) != 3:
                    errors.append(f"[{rid}] Invalid gold_triplet format (expected [h,r,t]): {tr!r}")
                    continue
                for ent in (tr[0], tr[2]):
                    total_gold_entities += 1
                    e_norm = normalize_vn(ent)
                    if e_norm in corpus_norm or e_norm in alias_map:
                        covered_gold_entities += 1
                    else:
                        warnings.append(f"[{rid}] Gold entity not matched in corpus/aliases: {ent!r}")

    # Near-duplicate question detection
    near_dups: list[tuple[str, str, float]] = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            qi = rows[i].get("question", "")
            qj = rows[j].get("question", "")
            sim = jaccard_sim(qi, qj)
            if sim >= 0.78:
                near_dups.append((rows[i].get("id", ""), rows[j].get("id", ""), round(sim, 3)))
                warnings.append(f"Near-duplicate questions ({sim:.2f}): {rows[i].get('id')} <-> {rows[j].get('id')}")

    summary = {
        "num_questions": len(rows),
        "num_errors": len(errors),
        "num_warnings": len(warnings),
        "hop_type_distribution": dict(hop_dist),
        "author_distribution": dict(author_dist),
        "hoi_ref_distribution": dict(sorted(hoi_dist.items())),
        "total_gold_triplets": total_gold_triplets,
        "gold_entity_coverage": round(covered_gold_entities / total_gold_entities, 3) if total_gold_entities else 0.0,
        "near_duplicates": near_dups,
    }
    return errors, warnings, summary


def stratified_split(
    rows: list[dict[str, Any]], dev_size: int = 30, seed: int = RANDOM_SEED
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_hop: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_hop[str(r.get("hop_type", "unknown"))].append(r)
    dev: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    total = len(rows)
    target_dev = min(dev_size, max(1, total // 4)) if total > 4 else 1

    for hop, items in sorted(by_hop.items()):
        items = list(items)
        rng.shuffle(items)
        k = max(1, round(target_dev * len(items) / total)) if len(items) > 1 else 0
        dev.extend(items[:k])
        test.extend(items[k:])
    dev.sort(key=lambda r: r["id"])
    test.sort(key=lambda r: r["id"])
    return dev, test


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Thủy Hử multi-hop QA dataset.")
    parser.add_argument("--input", nargs="+", required=True, help="QA JSONL path(s) or glob patterns")
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks/chunks_vi.jsonl"))
    parser.add_argument("--aliases", type=Path, default=Path("data/aliases.json"))
    parser.add_argument("--hoi_start", type=int, default=DEFAULT_HOI_START)
    parser.add_argument("--hoi_end", type=int, default=DEFAULT_HOI_END)
    parser.add_argument("--report_out", type=Path, default=None)
    parser.add_argument("--split", action="store_true", help="Write stratified qa_dev.jsonl and qa_test.jsonl")
    parser.add_argument("--dev_size", type=int, default=30)
    parser.add_argument("--out_dir", type=Path, default=Path("data/qa"))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--check_b0_leakage", action="store_true")
    parser.add_argument("--backend", type=str, default="mock")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    args = parser.parse_args()

    files: list[Path] = []
    for pat in args.input:
        expanded = sorted(glob.glob(pat))
        if expanded:
            files.extend(Path(p) for p in expanded)
        elif Path(pat).exists():
            files.append(Path(pat))
    if not files:
        raise FileNotFoundError(f"No QA files matched: {args.input}")

    rows: list[dict[str, Any]] = []
    for fp in files:
        rows.extend(read_jsonl(fp))

    errors, warnings, summary = validate_qa(rows, args.chunks, args.aliases, args.hoi_start, args.hoi_end)

    if args.check_b0_leakage:
        llm = LLMClient(backend=args.backend, model=args.model, temperature=0.0)
        flagged = []
        for r in rows:
            res = run_b0_norag(r["question"], {"max_new_tokens": 128}, llm)
            f1 = token_f1(res["predicted_answer"], r["answer"])
            if f1 >= 0.70:
                flagged.append({"id": r["id"], "b0_f1": round(f1, 3), "b0_pred": res["predicted_answer"][:120]})
        summary["b0_leakage_flagged"] = flagged

    print("Validation summary:", json.dumps(summary, ensure_ascii=False, indent=2))
    if warnings:
        print(f"\nWarnings ({len(warnings)}):")
        for w in warnings[:20]:
            print("  -", w)
    if errors:
        print(f"\nERRORS ({len(errors)}):")
        for e in errors[:30]:
            print("  !", e)

    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps({"summary": summary, "errors": errors, "warnings": warnings}, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.split and not errors:
        dev, test = stratified_split(rows, dev_size=args.dev_size, seed=args.seed)
        write_jsonl(args.out_dir / "qa_dev.jsonl", dev)
        write_jsonl(args.out_dir / "qa_test.jsonl", test)
        print(f"\nStratified split complete (seed={args.seed}): dev={len(dev)}, test={len(test)}")

    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
