"""Ragas-style LLM-as-a-Judge (Context Precision, Context Recall, strict Faithfulness)
plus human-evaluation sheet export and Cohen's Kappa agreement computation.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

from sklearn.metrics import cohen_kappa_score
from tqdm import tqdm

from constants import MEMBER_SHARDS, RANDOM_SEED
from llm_client import LLMClient
from utils import append_jsonl, extract_json_payload, read_jsonl

JUDGE_SYSTEM_PROMPT = (
    "ragas_judge: Bạn là giám khảo đánh giá hệ thống RAG trên tiểu thuyết Thủy Hử (bản CPR_06). "
    "CHỈ trả về đúng một JSON object hợp lệ."
)


def build_judge_prompt(question: str, context_text: str, pred_answer: str, gold_answer: str) -> str:
    return (
        f"CÂU HỎI: {question}\n\n"
        f"NGỮ CẢNH:\n{context_text[:3500]}\n\n"
        f"CÂU TRẢ LỜI: {pred_answer}\n\n"
        f"ĐÁP ÁN CHUẨN: {gold_answer}\n\n"
        "YÊU CẦU CHẤM ĐIỂM (từ 0.0 đến 1.0):\n"
        "- context_precision: Mức độ các đoạn trong NGỮ CẢNH thực sự liên quan và ít nhiễu.\n"
        "- context_recall: Mức độ NGỮ CẢNH chứa đủ bằng chứng để suy ra ĐÁP ÁN CHUẨN.\n"
        "- faithfulness: Mức độ CÂU TRẢ LỜI bám sát CHỈ NGỮ CẢNH đã truy hồi. "
        "QUY TẮC NGHIÊM NGẶT: nếu câu trả lời đúng nhờ trí nhớ ngoài sách mà KHÔNG có bằng chứng trong NGỮ CẢNH thì PHẢI cho điểm thấp (<= 0.3).\n"
        'CHỈ trả về JSON:\n{"context_precision": 0.0, "context_recall": 0.0, "faithfulness": 0.0, "judge_reason": "..."}'
    )


def run_judge(
    results_path: Path,
    qa_path: Path,
    chunks_path: Path,
    out_path: Path,
    llm: LLMClient,
) -> dict[str, Any]:
    results = read_jsonl(results_path)
    qa_by_id = {q["id"]: q for q in read_jsonl(qa_path)}
    chunk_by_id = {c["chunk_id"]: c for c in read_jsonl(chunks_path)}

    existing = read_jsonl(out_path)
    done_ids = {r["id"] for r in existing}
    pending = [r for r in results if r["id"] not in done_ids and r["id"] in qa_by_id]

    for r in tqdm(pending, desc=f"Judge {results_path.stem}"):
        q = qa_by_id[r["id"]]
        c_texts = [
            f"[{cid}] {chunk_by_id[cid]['text_vi']}"
            for cid in r.get("retrieved_chunk_ids", [])
            if cid in chunk_by_id
        ]
        ctx = "\n\n".join(c_texts) if c_texts else "(Không có ngữ cảnh truy hồi)"
        prompt = build_judge_prompt(q["question"], ctx, r.get("predicted_answer", ""), q["answer"])
        try:
            resp = llm.generate(prompt, system_prompt=JUDGE_SYSTEM_PROMPT, max_new_tokens=220)
            parsed = extract_json_payload(resp["text"], expect="object")
            record = {
                "id": r["id"],
                "exp_name": r.get("exp_name", results_path.stem),
                "context_precision": round(max(0.0, min(1.0, float(parsed.get("context_precision", 0.0)))), 3),
                "context_recall": round(max(0.0, min(1.0, float(parsed.get("context_recall", 0.0)))), 3),
                "faithfulness": round(max(0.0, min(1.0, float(parsed.get("faithfulness", 0.0)))), 3),
                "judge_reason": str(parsed.get("judge_reason", "")).strip(),
            }
        except Exception as exc:
            record = {
                "id": r["id"],
                "exp_name": r.get("exp_name", results_path.stem),
                "context_precision": 0.0,
                "context_recall": 0.0,
                "faithfulness": 0.0,
                "judge_reason": f"JUDGE_ERROR: {exc}",
            }
        append_jsonl(out_path, record)

    all_rows = read_jsonl(out_path)
    if not all_rows:
        return {"n": 0}
    n = len(all_rows)
    return {
        "n": n,
        "context_precision": round(sum(x["context_precision"] for x in all_rows) / n, 3),
        "context_recall": round(sum(x["context_recall"] for x in all_rows) / n, 3),
        "faithfulness": round(sum(x["faithfulness"] for x in all_rows) / n, 3),
    }


def export_human_eval_sheet(
    results_path: Path,
    qa_path: Path,
    judge_path: Path | None,
    out_csv: Path,
    seed: int = RANDOM_SEED,
) -> int:
    """Export 44 unique rows (40 individual + 4 shared across TV1-TV4) or scale down on smaller sets."""
    results = read_jsonl(results_path)
    qa_by_id = {q["id"]: q for q in read_jsonl(qa_path)}
    judge_by_id = {j["id"]: j for j in read_jsonl(judge_path)} if judge_path and judge_path.exists() else {}

    rng = random.Random(seed)
    pool = [r for r in results if r["id"] in qa_by_id]
    rng.shuffle(pool)

    members = list(MEMBER_SHARDS.keys())
    if len(pool) >= 44:
        selected = pool[:44]
        shared_count = 4
    else:
        selected = pool
        shared_count = min(4, max(1, len(pool) // 3))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "assigned_to",
                "is_shared",
                "hop_type",
                "question",
                "gold_answer",
                "predicted_answer",
                "retrieved_chunk_ids",
                "judge_faithfulness",
                "judge_reason",
                "human_faithfulness_bin",
                "human_note",
            ]
        )
        for idx, r in enumerate(selected):
            q = qa_by_id[r["id"]]
            j = judge_by_id.get(r["id"], {})
            is_shared = idx < shared_count
            assigned = "ALL(TV1-TV4)" if is_shared else members[(idx - shared_count) % len(members)]
            w.writerow(
                [
                    r["id"],
                    assigned,
                    "YES" if is_shared else "NO",
                    q.get("hop_type", ""),
                    q["question"],
                    q["answer"],
                    r.get("predicted_answer", ""),
                    "|".join(r.get("retrieved_chunk_ids", [])),
                    j.get("faithfulness", ""),
                    j.get("judge_reason", ""),
                    "",
                    "",
                ]
            )
    return len(selected)


def compute_agreement(sheet_csv: Path, threshold: float = 0.5) -> dict[str, Any]:
    """Compute judge-vs-human % agreement and Cohen's Kappa from a completed human_eval_sheet.csv."""
    j_bins: list[int] = []
    h_bins: list[int] = []
    with sheet_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            jv = row.get("judge_faithfulness", "").strip()
            hv = row.get("human_faithfulness_bin", "").strip()
            if jv == "" or hv == "":
                continue
            j_bins.append(1 if float(jv) >= threshold else 0)
            h_bins.append(1 if float(hv) >= threshold else 0)
    if not j_bins:
        return {"n_annotated": 0, "exact_agreement": None, "cohen_kappa": None}
    exact = sum(1 for a, b in zip(j_bins, h_bins) if a == b) / len(j_bins)
    try:
        kappa = float(cohen_kappa_score(h_bins, j_bins)) if len(set(h_bins) | set(j_bins)) > 1 else 1.0
    except Exception:
        kappa = 0.0
    return {
        "n_annotated": len(j_bins),
        "exact_agreement": round(exact, 4),
        "cohen_kappa": round(kappa, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ragas-style LLM-as-a-Judge evaluation.")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--qa", type=Path, default=Path("data/qa/qa_test.jsonl"))
    parser.add_argument("--chunks", type=Path, default=Path("data/chunks/chunks_vi.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--export_human_sheet", type=Path, default=None)
    parser.add_argument("--compute_agreement", type=Path, default=None)
    parser.add_argument("--backend", type=str, default="hf_local")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--cache_dir", type=Path, default=Path("data/cache/llm_cache"))
    args = parser.parse_args()

    if args.compute_agreement:
        agr = compute_agreement(args.compute_agreement)
        print("Human vs Judge agreement:", json.dumps(agr, ensure_ascii=False, indent=2))
        return

    llm = LLMClient(backend=args.backend, model=args.model, temperature=0.0, cache_dir=args.cache_dir)
    agg = run_judge(args.results, args.qa, args.chunks, args.out, llm)
    print(f"Judge summary ({args.results.name}):", json.dumps(agg, ensure_ascii=False, indent=2))

    if args.export_human_sheet:
        cnt = export_human_eval_sheet(args.results, args.qa, args.out, args.export_human_sheet)
        print(f"Exported {cnt} rows to {args.export_human_sheet}")


if __name__ == "__main__":
    main()
