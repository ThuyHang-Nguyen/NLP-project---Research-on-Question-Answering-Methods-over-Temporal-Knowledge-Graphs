"""Merge raw triplet shards, propose alias clusters CSV, and apply 4-stage KG refinement.

Stages (aligned with 1.docx):
  1. Drop empty/malformed/self-loop triplets and split simple compound tails when safe.
  2. Canonicalize head/tail via aliases.json and lock relation strictly to 12 labels.
  3. Preserve qualifiers (hoi, the_luc, giai_doan), confidence, and source_chunk_id.
  4. Deduplicate on (head, relation, tail, hoi) keeping highest confidence while preserving
     temporal changes across different chapters/stages.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from constants import RELATION_FALLBACK_MAP, VALID_RELATION_SET
from utils import load_alias_map, normalize_vn, read_jsonl, resolve_entity, write_jsonl

TITLE_PREFIXES = (
    "đầu lĩnh ", "quân sư ", "thái úy ", "thái sư ", "tri phủ ", "đô đầu ",
    "giáo đầu ", "viên ngoại ", "đại quan nhân ", "chân nhân ", "tướng quân ",
    "đại sư ", "phó tướng ", "học cứu ", "bảo chính ", "trại chủ ", "lão ",
)


def strip_titles(name: str) -> str:
    s = normalize_vn(name)
    changed = True
    while changed:
        changed = False
        for pref in TITLE_PREFIXES:
            if s.startswith(pref):
                s = s[len(pref) :].strip()
                changed = True
    return s


def export_alias_clusters(
    triplets: list[dict[str, Any]],
    alias_map: dict[str, str],
    out_csv: Path,
    top_n: int = 150,
    use_embeddings: bool = False,
) -> int:
    """Cluster near-duplicate entities for quick human review (TF-IDF/difflib or BGE-M3)."""
    counter = Counter()
    for t in triplets:
        counter[t["head"]] += 1
        counter[t["tail"]] += 1

    entities = [e for e, _ in counter.most_common(400) if len(e.strip()) >= 2]
    stripped = {e: strip_titles(e) for e in entities}

    # Optional dense similarity matrix via BGE-M3 when explicitly enabled
    sim_matrix = None
    if use_embeddings and len(entities) > 1:
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer("BAAI/bge-m3")
            embs = model.encode(entities, normalize_embeddings=True, show_progress_bar=False)
            sim_matrix = np.matmul(embs, embs.T)
        except Exception:
            sim_matrix = None

    groups: list[tuple[str, list[str], float, int]] = []
    visited: set[str] = set()
    for i, ent in enumerate(entities):
        if ent in visited:
            continue
        members = [ent]
        best_sim = 0.0
        for j in range(i + 1, len(entities)):
            cand = entities[j]
            if cand in visited:
                continue
            same_alias = (
                normalize_vn(ent) in alias_map
                and normalize_vn(cand) in alias_map
                and alias_map[normalize_vn(ent)] == alias_map[normalize_vn(cand)]
            )
            if same_alias:
                score = 1.0
            elif stripped[ent] and stripped[ent] == stripped[cand]:
                score = 0.95
            elif sim_matrix is not None:
                score = float(sim_matrix[i, j])
            else:
                score = difflib.SequenceMatcher(None, stripped[ent], stripped[cand]).ratio()
            if score >= 0.80:
                members.append(cand)
                best_sim = max(best_sim, score)
        if len(members) > 1:
            visited.update(members)
            canon = resolve_entity(members[0], alias_map, use_aliases=True)
            total_freq = sum(counter[m] for m in members)
            groups.append((canon, members, round(best_sim, 3), total_freq))

    groups.sort(key=lambda x: (-x[3], -x[2]))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cluster_id", "suggested_canonical", "members", "similarity", "total_freq", "status"])
        for idx, (canon, members, sim, freq) in enumerate(groups[:top_n], start=1):
            w.writerow([f"C{idx:03d}", canon, " | ".join(members), sim, freq, "REVIEW"])
    return min(len(groups), top_n)


def split_compound_tail(tail: str) -> list[str]:
    """Split obvious short entity lists like 'A và B' when safe; otherwise keep intact."""
    t = tail.strip()
    if len(t) > 60:
        return [t]
    parts = re.split(r"\s+(?:và|cùng)\s+", t)
    if len(parts) > 1 and all(1 <= len(p.split()) <= 4 for p in parts):
        return [p.strip(" ,.;") for p in parts if p.strip(" ,.;")]
    return [t]


def refine_triplets(
    raw_triplets: list[dict[str, Any]],
    alias_map: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats = {
        "raw_count": len(raw_triplets),
        "dropped_empty_or_self": 0,
        "dropped_invalid_relation": 0,
        "relation_fallback_mapped": 0,
        "split_compound_extra": 0,
        "entities_canonicalized": 0,
        "dedup_removed": 0,
    }

    stage_kept: list[dict[str, Any]] = []
    for t in raw_triplets:
        head = str(t.get("head", "")).strip(" \"'.,;")
        rel = normalize_vn(str(t.get("relation", ""))).replace(" ", "_")
        tail_raw = str(t.get("tail", "")).strip(" \"'.,;")
        if not head or not rel or not tail_raw:
            stats["dropped_empty_or_self"] += 1
            continue

        # Enforce 12 locked relation labels
        if rel not in VALID_RELATION_SET:
            mapped = RELATION_FALLBACK_MAP.get(rel)
            if mapped:
                rel = mapped
                stats["relation_fallback_mapped"] += 1
            else:
                stats["dropped_invalid_relation"] += 1
                continue

        tails = split_compound_tail(tail_raw)
        if len(tails) > 1:
            stats["split_compound_extra"] += len(tails) - 1

        quals = t.get("qualifiers") if isinstance(t.get("qualifiers"), dict) else {}
        hoi_num = int(quals.get("hoi", 0) or 0)
        the_luc_raw = str(quals.get("the_luc", "")).strip()
        the_luc = resolve_entity(the_luc_raw, alias_map, use_aliases=True) if the_luc_raw else ""

        h_canon = resolve_entity(head, alias_map, use_aliases=True)
        if h_canon != head:
            stats["entities_canonicalized"] += 1

        for tail in tails:
            t_canon = resolve_entity(tail, alias_map, use_aliases=True)
            if t_canon != tail:
                stats["entities_canonicalized"] += 1
            if normalize_vn(h_canon) == normalize_vn(t_canon):
                stats["dropped_empty_or_self"] += 1
                continue
            stage_kept.append(
                {
                    "triplet_id": t.get("triplet_id", ""),
                    "head": h_canon,
                    "relation": rel,
                    "tail": t_canon,
                    "qualifiers": {
                        "hoi": hoi_num,
                        "the_luc": the_luc,
                        "giai_doan": str(quals.get("giai_doan", f"hoi_{hoi_num}")).strip(),
                    },
                    "confidence": float(t.get("confidence", 0.85)),
                    "source_chunk_id": str(t.get("source_chunk_id", "")).strip(),
                }
            )

    # Stage 4: Temporal-preserving deduplication on (head, relation, tail, hoi)
    best_by_key: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for row in stage_kept:
        key = (
            normalize_vn(row["head"]),
            row["relation"],
            normalize_vn(row["tail"]),
            int(row["qualifiers"]["hoi"]),
        )
        prev = best_by_key.get(key)
        if prev is None or row["confidence"] > prev["confidence"]:
            if prev is not None:
                stats["dedup_removed"] += 1
            best_by_key[key] = row
        else:
            stats["dedup_removed"] += 1

    refined = sorted(
        best_by_key.values(),
        key=lambda x: (int(x["qualifiers"]["hoi"]), x["source_chunk_id"], x["triplet_id"]),
    )
    # Reassign clean sequential refined IDs only if missing
    seen_ids: set[str] = set()
    by_hoi_seq: dict[int, int] = defaultdict(int)
    for row in refined:
        tid = row.get("triplet_id", "")
        hoi = int(row["qualifiers"]["hoi"])
        if not tid or tid in seen_ids:
            by_hoi_seq[hoi] += 1
            tid = f"h{hoi}_r{by_hoi_seq[hoi]:04d}"
            row["triplet_id"] = tid
        seen_ids.add(tid)

    raw_entities = {normalize_vn(t.get("head", "")) for t in raw_triplets} | {
        normalize_vn(t.get("tail", "")) for t in raw_triplets
    }
    ref_entities = {normalize_vn(t["head"]) for t in refined} | {normalize_vn(t["tail"]) for t in refined}
    rel_dist = Counter(t["relation"] for t in refined)

    stats.update(
        {
            "refined_count": len(refined),
            "raw_unique_entities": len(raw_entities - {""}),
            "refined_unique_entities": len(ref_entities - {""}),
            "relation_distribution": dict(rel_dist.most_common()),
        }
    )
    return refined, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge raw triplet shards and run 4-stage KG refinement.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Input shard JSONL files or glob patterns")
    parser.add_argument("--aliases", type=Path, default=Path("data/aliases.json"))
    parser.add_argument("--raw_out", type=Path, default=Path("data/triplets/triplets_raw.jsonl"))
    parser.add_argument("--refined_out", type=Path, default=Path("data/triplets/triplets_refined.jsonl"))
    parser.add_argument("--clusters_csv", type=Path, default=Path("data/triplets/alias_clusters_review.csv"))
    parser.add_argument("--stats_out", type=Path, default=Path("data/triplets/refiner_stats.json"))
    parser.add_argument("--use_embeddings", action="store_true")
    args = parser.parse_args()

    matched_files: list[Path] = []
    for pat in args.inputs:
        expanded = sorted(glob.glob(pat))
        if expanded:
            matched_files.extend(Path(p) for p in expanded)
        elif Path(pat).exists():
            matched_files.append(Path(pat))
    if not matched_files:
        raise FileNotFoundError(f"No shard files matched: {args.inputs}")

    raw_triplets: list[dict[str, Any]] = []
    for fp in matched_files:
        raw_triplets.extend(read_jsonl(fp))
    write_jsonl(args.raw_out, raw_triplets)

    alias_map, _ = load_alias_map(args.aliases)
    n_clusters = export_alias_clusters(
        raw_triplets, alias_map, args.clusters_csv, top_n=150, use_embeddings=args.use_embeddings
    )
    refined, stats = refine_triplets(raw_triplets, alias_map)
    stats["alias_clusters_exported"] = n_clusters
    stats["num_input_shards"] = len(matched_files)

    write_jsonl(args.refined_out, refined)
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    args.stats_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Refiner stats:", json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
