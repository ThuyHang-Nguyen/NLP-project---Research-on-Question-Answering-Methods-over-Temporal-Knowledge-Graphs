"""Error analysis & case study pair extractor for Thủy Hử iRAG.

Exports:
  - error_cases_m1.csv: up to 40 lowest-F1 M1 cases with 7 blank taxonomy columns for human tagging
  - case_study_pairs.csv: B1_wrong_M1_right (wins) and M1_wrong_B1_right (failures) with triplet chains
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from constants import ERROR_TAXONOMY, MEMBER_SHARDS
from metrics import compute_chunk_metrics, compute_token_f1
from utils import read_jsonl


def export_error_analysis(
    m1_path: Path,
    b1_path: Path,
    qa_path: Path,
    chunks_path: Path,
    out_errors_csv: Path,
    out_cases_csv: Path,
    top_n_errors: int = 40,
) -> tuple[int, int]:
    qa_by_id = {q["id"]: q for q in read_jsonl(qa_path)}
    chunk_by_id = {c["chunk_id"]: c for c in read_jsonl(chunks_path)}
    m1_rows = {r["id"]: r for r in read_jsonl(m1_path)}
    b1_rows = {r["id"]: r for r in read_jsonl(b1_path)}

    members = list(MEMBER_SHARDS.keys())
    scored: list[dict[str, Any]] = []
    case_pairs: list[dict[str, Any]] = []

    for qid, q in qa_by_id.items():
        m1 = m1_rows.get(qid)
        b1 = b1_rows.get(qid)
        if not m1:
            continue
        m1_f1 = compute_token_f1(m1.get("predicted_answer", ""), q["answer"])
        m1_crec, _ = compute_chunk_metrics(m1.get("retrieved_chunk_ids", []), q.get("supporting_chunk_ids", []))
        scored.append(
            {
                "id": qid,
                "hop_type": q.get("hop_type", ""),
                "hoi_refs": q.get("hoi_refs", []),
                "question": q["question"],
                "gold_answer": q["answer"],
                "m1_pred": m1.get("predicted_answer", ""),
                "m1_f1": round(m1_f1, 3),
                "m1_chunk_recall": round(m1_crec, 3),
                "m1_num_hops": m1.get("num_hops", 0),
                "gold_chunks": q.get("supporting_chunk_ids", []),
                "m1_chunks": m1.get("retrieved_chunk_ids", []),
                "m1_triplets": m1.get("retrieved_triplets", []),
            }
        )

        if b1:
            b1_f1 = compute_token_f1(b1.get("predicted_answer", ""), q["answer"])
            diff = m1_f1 - b1_f1
            if diff >= 0.10:
                label = "B1_wrong_M1_right"
            elif diff <= -0.10:
                label = "M1_wrong_B1_right"
            else:
                continue
            excerpt_cids = (m1.get("retrieved_chunk_ids", []) or q.get("supporting_chunk_ids", []))[:2]
            excerpt = " | ".join(
                f"[{cid}] {chunk_by_id[cid]['text_vi'][:160]}"
                for cid in excerpt_cids
                if cid in chunk_by_id
            )
            case_pairs.append(
                {
                    "pair_type": label,
                    "id": qid,
                    "hop_type": q.get("hop_type", ""),
                    "question": q["question"],
                    "gold_answer": q["answer"],
                    "b1_f1": round(b1_f1, 3),
                    "b1_pred": b1.get("predicted_answer", ""),
                    "m1_f1": round(m1_f1, 3),
                    "m1_pred": m1.get("predicted_answer", ""),
                    "f1_delta": round(diff, 3),
                    "m1_triplet_chain": " ; ".join("->".join(t) for t in m1.get("retrieved_triplets", [])[:6]),
                    "chunk_excerpt": excerpt,
                }
            )

    scored.sort(key=lambda x: (x["m1_f1"], x["m1_chunk_recall"], x["id"]))
    err_subset = scored[:top_n_errors]

    out_errors_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_errors_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "assigned_to",
                "hop_type",
                "hoi_refs",
                "m1_f1",
                "m1_chunk_recall",
                "m1_num_hops",
                "question",
                "gold_answer",
                "m1_pred",
                "gold_chunks",
                "m1_chunks",
                "m1_triplets",
                "error_category",
                "analysis_note",
            ]
        )
        for idx, row in enumerate(err_subset):
            w.writerow(
                [
                    row["id"],
                    members[idx % len(members)],
                    row["hop_type"],
                    str(row["hoi_refs"]),
                    row["m1_f1"],
                    row["m1_chunk_recall"],
                    row["m1_num_hops"],
                    row["question"],
                    row["gold_answer"],
                    row["m1_pred"],
                    "|".join(row["gold_chunks"]),
                    "|".join(row["m1_chunks"]),
                    " ; ".join("->".join(t) for t in row["m1_triplets"][:6]),
                    "",
                    f"Valid categories: {', '.join(ERROR_TAXONOMY)}",
                ]
            )

    case_pairs.sort(key=lambda x: (x["pair_type"], -abs(x["f1_delta"])))
    out_cases_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_cases_csv.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = [
            "pair_type", "id", "hop_type", "question", "gold_answer",
            "b1_f1", "b1_pred", "m1_f1", "m1_pred", "f1_delta",
            "m1_triplet_chain", "chunk_excerpt",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for cp in case_pairs:
            w.writerow(cp)

    return len(err_subset), len(case_pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export M1 error cases and B1 vs M1 case study pairs.")
    parser.add_argument("--m1", type=Path, required=True)
    parser.add_argument("--b1", type=Path, required=True)
    parser.add_argument("--qa", type=Path, default=Path("data/qa/qa_test.jsonl"))
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks/chunks_vi.jsonl"))
    parser.add_argument("--out_errors", type=Path, default=Path("results/error_cases_m1.csv"))
    parser.add_argument("--out_cases", type=Path, default=Path("results/case_study_pairs.csv"))
    parser.add_argument("--top_n", type=int, default=40)
    args = parser.parse_args()

    n_err, n_case = export_error_analysis(
        args.m1, args.b1, args.qa, args.chunks, args.out_errors, args.out_cases, top_n_errors=args.top_n
    )
    print(f"Exported {n_err} error cases -> {args.out_errors} | {n_case} case pairs -> {args.out_cases}")


if __name__ == "__main__":
    main()
