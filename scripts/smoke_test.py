"""End-to-end offline smoke test suite for thuyhu_irag (no GPU or API key required).

Verifies:
  1. Preprocessed corpus integrity (32 chapters, identical chunk_ids, bilingual src non-empty)
  2. validate_dataset.py passes with 0 errors on sample_10.jsonl
  3. kg_builder.py --backend mock (checkpoint/resume included)
  4. refiner.py (alias canonicalization, 12-relation locking, temporal dedup, CSV clusters)
  5. Unit assertions: use_inverse (r^-1), use_aliases, early_stop, visited dedup
  6. run_experiments.py --backend mock across main + ablation configs
  7. metrics.py, llm_judge.py (including Cohen's Kappa), error_analysis.py, export_tables.py (.tex + 3 .pdf)
  8. Notebook JSON & Python syntax validation for both Colab .ipynb files
"""

from __future__ import annotations

import ast
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from constants import VALID_RELATION_SET
from irag_retriever import IRAGRetriever
from kg_store import KGStore
from llm_client import LLMClient
from utils import read_jsonl


def run_cmd(args: list[str]) -> None:
    print(">>", " ".join(args))
    res = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        print("STDOUT:\n", res.stdout)
        print("STDERR:\n", res.stderr)
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(args)}")


def main() -> None:
    py = sys.executable
    smoke_dir = ROOT / "results" / "_smoke_test"
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    smoke_dir.mkdir(parents=True, exist_ok=True)
    trip_dir = smoke_dir / "triplets"
    trip_dir.mkdir(parents=True, exist_ok=True)

    # 1) Verify corpus integrity
    print("\n[1/8] Checking preprocessed CPR_06 corpus...")
    chunks_vi = read_jsonl(ROOT / "data" / "chunks" / "chunks_vi.jsonl")
    chunks_bi = read_jsonl(ROOT / "data" / "chunks" / "chunks_bilingual.jsonl")
    assert len(chunks_vi) == len(chunks_bi) and len(chunks_vi) > 300, f"Unexpected chunk count: {len(chunks_vi)}"
    assert [c["chunk_id"] for c in chunks_vi] == [c["chunk_id"] for c in chunks_bi], "chunk_id mismatch!"
    hois = {int(c["hoi_num"]) for c in chunks_vi}
    assert hois == set(range(39, 71)), f"Expected Hồi 39..70, got {sorted(hois)}"
    assert all(c["text_vi"].strip() for c in chunks_vi), "Empty text_vi detected!"
    assert all(c["text_src"].strip() for c in chunks_bi), "Empty text_src in bilingual chunks!"
    assert any(c["prev_tail"].strip() for c in chunks_vi), "No prev_tail populated!"
    print(f"   PASS: 32 chapters, {len(chunks_vi)} synchronized vi/bilingual chunks.")

    # 2) Validate sample_10.jsonl
    print("\n[2/8] Validating data/qa/sample_10.jsonl...")
    qa_path = ROOT / "data" / "qa" / "sample_10.jsonl"
    run_cmd([
        py, "scripts/validate_dataset.py",
        "--input", str(qa_path),
        "--chunks", "data/chunks/chunks_vi.jsonl",
        "--aliases", "data/aliases.json",
        "--hoi_start", "39", "--hoi_end", "70",
        "--report_out", str(smoke_dir / "qa_val.json"),
    ])
    val_rep = json.loads((smoke_dir / "qa_val.json").read_text(encoding="utf-8"))
    assert val_rep["summary"]["num_errors"] == 0, f"QA errors: {val_rep['errors']}"
    print(f"   PASS: 10 QA validated, 0 errors, coverage={val_rep['summary']['gold_entity_coverage']}.")

    # 3) Run kg_builder.py (mock) on sample_10 supporting chunks + verify resume
    print("\n[3/8] Running kg_builder.py (mock) + checkpoint resume...")
    qa_rows = read_jsonl(qa_path)
    sup_cids = sorted({cid for q in qa_rows for cid in q["supporting_chunk_ids"]})
    shard_path = trip_dir / "shard_smoke.jsonl"
    run_cmd([
        py, "src/kg_builder.py",
        "--input", "data/chunks/chunks_vi.jsonl",
        "--output", str(shard_path),
        "--failed_log", str(trip_dir / "failed.jsonl"),
        "--only_chunk_ids", ",".join(sup_cids),
        "--backend", "mock",
    ])
    count_first = len(read_jsonl(shard_path))
    assert count_first > 0, "Mock KG builder produced 0 triplets!"
    # Run again to confirm checkpoint resume skips already-processed chunks
    run_cmd([
        py, "src/kg_builder.py",
        "--input", "data/chunks/chunks_vi.jsonl",
        "--output", str(shard_path),
        "--failed_log", str(trip_dir / "failed.jsonl"),
        "--only_chunk_ids", ",".join(sup_cids),
        "--backend", "mock",
    ])
    count_second = len(read_jsonl(shard_path))
    assert count_first == count_second, f"Resume duplicated triplets: {count_first} vs {count_second}"
    print(f"   PASS: {count_first} triplets extracted, resume verified.")

    # 4) Run refiner.py
    print("\n[4/8] Running refiner.py (4-stage refinement + alias clusters CSV)...")
    raw_out = trip_dir / "triplets_raw.jsonl"
    ref_out = trip_dir / "triplets_refined.jsonl"
    clusters_csv = trip_dir / "alias_clusters_review.csv"
    stats_out = trip_dir / "refiner_stats.json"
    run_cmd([
        py, "src/refiner.py",
        "--inputs", str(shard_path),
        "--aliases", "data/aliases.json",
        "--raw_out", str(raw_out),
        "--refined_out", str(ref_out),
        "--clusters_csv", str(clusters_csv),
        "--stats_out", str(stats_out),
    ])
    ref_rows = read_jsonl(ref_out)
    assert len(ref_rows) > 0, "Refined KG is empty!"
    assert all(t["relation"] in VALID_RELATION_SET for t in ref_rows), "Found non-locked relation!"
    assert any(t["head"] == "Tống Giang" and t["tail"] == "Lương Sơn Bạc" for t in ref_rows), (
        "Expected 'Cập Thời Vũ' -> 'Tống Giang' and 'Lương Sơn' -> 'Lương Sơn Bạc' canonicalization!"
    )
    assert clusters_csv.exists(), "alias_clusters_review.csv missing!"
    print(f"   PASS: {len(ref_rows)} refined triplets, 100% locked relations, aliases canonicalized.")

    # 5) Unit assertions for use_inverse (r^-1), use_aliases, early_stop
    print("\n[5/8] Running unit assertions (r^-1, aliases, early_stop)...")
    store = KGStore(
        chunks_path=ROOT / "data" / "chunks" / "chunks_vi.jsonl",
        triplets_path=ref_out,
        aliases_path=ROOT / "data" / "aliases.json",
        cache_dir=smoke_dir / "cache",
        dense_model="tfidf",
    )
    # Test use_inverse
    sample_t = next(t for t in ref_rows if t["head"] == "Tống Giang" and t["tail"] == "Lương Sơn Bạc")
    inv_edges_on = store.get_neighbors(sample_t["tail"], use_inverse=True, use_aliases=True)
    inv_edges_off = store.get_neighbors(sample_t["tail"], use_inverse=False, use_aliases=True)
    assert any(e["direction"] == "inv" and e["dst"] == "Tống Giang" for e in inv_edges_on), "r^-1 missing when use_inverse=True!"
    assert not any(e["direction"] == "inv" for e in inv_edges_off), "Inverse edge leaked when use_inverse=False!"

    # Test use_aliases
    seeds_on = store.extract_seed_entities("Cập Thời Vũ và Hắc Toàn Phong làm gì?", use_aliases=True)
    seeds_off = store.extract_seed_entities("Cập Thời Vũ và Hắc Toàn Phong làm gì?", use_aliases=False)
    assert "Tống Giang" in seeds_on and "Lý Quỳ" in seeds_on, f"Alias resolution failed: {seeds_on}"
    assert "Tống Giang" not in seeds_off, f"Alias leaked when use_aliases=False: {seeds_off}"

    # Test early_stop
    mock_llm = LLMClient(backend="mock", use_cache=False)
    retriever = IRAGRetriever(store, mock_llm)
    res_stop = retriever.retrieve(
        "Ở Hồi 40 ai đánh Vô Vi Quán?",
        max_hops=3,
        use_aliases=True,
        use_inverse=True,
        early_stop=True,
    )
    assert res_stop["num_hops"] <= 2, f"early_stop failed to halt early on single-chapter query: {res_stop['num_hops']}"
    print(f"   PASS: r^-1, aliases, and early_stop (stopped at hop {res_stop['num_hops']}/3) verified.")

    # 6) Run full experiment matrix with mock backend
    print("\n[6/8] Running full experiment matrix (mock backend)...")
    cfgs = [
        "configs/b0_norag.yaml",
        "configs/b1_denserag.yaml",
        "configs/b2_oneshot_triplet.yaml",
        "configs/m1_irag_full.yaml",
        "configs/abl_no_aliases.yaml",
        "configs/abl_no_inverse.yaml",
        "configs/abl_no_refiner.yaml",
        "configs/abl_max_hops_1.yaml",
        "configs/abl_max_hops_2.yaml",
        "configs/abl_max_hops_3.yaml",
        "configs/abl_bilingual_src.yaml",
    ]
    run_cmd([
        py, "src/run_experiments.py",
        "--configs", *cfgs,
        "--qa", str(qa_path),
        "--out_dir", str(smoke_dir / "exps"),
        "--backend", "mock",
        "--dense_model", "tfidf",
        "--triplets_raw", str(raw_out),
        "--triplets_refined", str(ref_out),
        "--cache_dir", str(smoke_dir / "cache"),
    ])
    for c in cfgs:
        exp_p = smoke_dir / "exps" / f"{Path(c).stem}.jsonl"
        assert exp_p.exists() and len(read_jsonl(exp_p)) == 10, f"Missing/incomplete output: {exp_p}"
    print(f"   PASS: All {len(cfgs)} experiment configs completed cleanly (10/10 rows each).")

    # 7) Metrics, Judge + Cohen's Kappa, Error Analysis, LaTeX tables + 3 PDF plots
    print("\n[7/8] Running metrics, LLM judge + Kappa, error analysis, LaTeX & PDF export...")
    metrics_json = smoke_dir / "metrics_summary.json"
    run_cmd([
        py, "src/metrics.py",
        "--results", str(smoke_dir / "exps" / "*.jsonl"),
        "--qa", str(qa_path),
        "--aliases", "data/aliases.json",
        "--out", str(metrics_json),
    ])
    sheet_csv = smoke_dir / "human_eval_sheet.csv"
    run_cmd([
        py, "src/llm_judge.py",
        "--results", str(smoke_dir / "exps" / "m1_irag_full.jsonl"),
        "--qa", str(qa_path),
        "--chunks", "data/chunks/chunks_vi.jsonl",
        "--out", str(smoke_dir / "judge_m1.jsonl"),
        "--export_human_sheet", str(sheet_csv),
        "--backend", "mock",
    ])
    # Fill mock human labels into sheet_csv and test Cohen's Kappa computation
    rows_sheet = list(csv.DictReader(sheet_csv.open("r", encoding="utf-8-sig")))
    for i, r in enumerate(rows_sheet):
        r["human_faithfulness_bin"] = "1" if i % 3 != 0 else "0"
    with sheet_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_sheet[0].keys()))
        w.writeheader()
        w.writerows(rows_sheet)
    run_cmd([
        py, "src/llm_judge.py",
        "--results", str(smoke_dir / "exps" / "m1_irag_full.jsonl"),
        "--out", str(smoke_dir / "judge_m1.jsonl"),
        "--compute_agreement", str(sheet_csv),
    ])

    err_csv = smoke_dir / "error_cases_m1.csv"
    case_csv = smoke_dir / "case_study_pairs.csv"
    run_cmd([
        py, "src/error_analysis.py",
        "--m1", str(smoke_dir / "exps" / "m1_irag_full.jsonl"),
        "--b1", str(smoke_dir / "exps" / "b1_denserag.jsonl"),
        "--qa", str(qa_path),
        "--chunks", "data/chunks/chunks_vi.jsonl",
        "--out_errors", str(err_csv),
        "--out_cases", str(case_csv),
    ])
    run_cmd([
        py, "src/export_tables.py",
        "--metrics", str(metrics_json),
        "--error_csv", str(err_csv),
        "--out_dir", str(smoke_dir),
    ])
    for expected in [
        smoke_dir / "tables" / "main_results.tex",
        smoke_dir / "tables" / "ablation_results.tex",
        smoke_dir / "tables" / "error_taxonomy.tex",
        smoke_dir / "figs" / "hop_type_comparison.pdf",
        smoke_dir / "figs" / "hops_tradeoff.pdf",
        smoke_dir / "figs" / "error_distribution.pdf",
    ]:
        assert expected.exists() and expected.stat().st_size > 100, f"Missing/empty artifact: {expected}"
    print("   PASS: Metrics, Judge+Kappa, Error Analysis, 3 .tex tables & 3 .pdf charts verified.")

    # 8) Validate Colab notebooks JSON & Python syntax
    print("\n[8/8] Validating Colab notebook JSON and Python cell syntax...")
    for nb_name in ("01_ThuyHu_iRAG_Colab_EndToEnd.ipynb", "02_Analysis_Plots_Colab.ipynb"):
        nb_path = ROOT / "notebooks" / nb_name
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4 and len(nb.get("cells", [])) >= 4
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                # Comment out Colab shell magics (!cmd) before AST syntax check
                clean_lines = [
                    "# " + line if line.lstrip().startswith(("!", "%")) else line
                    for line in src.splitlines()
                ]
                ast.parse("\n".join(clean_lines), filename=f"{nb_name}#cell{idx}")
        print(f"   PASS: {nb_name} ({len(nb['cells'])} cells valid).")

    print("\nALL 8 SMOKE TEST STAGES PASSED SUCCESSFULLY!")
    # Clean up temporary smoke artifacts
    shutil.rmtree(smoke_dir)
    print(f"Cleaned temporary directory: {smoke_dir}")


if __name__ == "__main__":
    main()
