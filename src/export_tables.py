"""Auto-export ACL-ready LaTeX tables (.tex) and 3 vector PDF plots from metrics_summary.json."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from constants import ERROR_TAXONOMY

MAIN_ORDER = ["b0_norag", "b1_denserag", "b2_oneshot_triplet", "m1_irag_full"]
ABL_ORDER = [
    "m1_irag_full",
    "abl_no_aliases",
    "abl_no_inverse",
    "abl_no_refiner",
    "abl_max_hops_1",
    "abl_max_hops_2",
    "abl_max_hops_3",
    "abl_bilingual_src",
]

DISPLAY_NAMES = {
    "b0_norag": "B0: No-RAG",
    "b1_denserag": "B1: Dense/Hybrid RAG",
    "b2_oneshot_triplet": "B2: One-Shot Triplet",
    "m1_irag_full": "M1: Triplet iRAG (Full)",
    "abl_no_aliases": "w/o Alias Canonicalization",
    "abl_no_inverse": "w/o Inverse Edges ($r^{-1}$)",
    "abl_no_refiner": "w/o 4-Stage Refinement",
    "abl_max_hops_1": "max\\_hops = 1",
    "abl_max_hops_2": "max\\_hops = 2",
    "abl_max_hops_3": "max\\_hops = 3",
    "abl_bilingual_src": "w/ Bilingual Han--Viet",
}


def write_latex_table(
    metrics: dict[str, Any], order: list[str], caption: str, label: str, out_path: Path
) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Method & EM & F1 & C-Rec & T-Rec & Avg Tok \\",
        r"\midrule",
    ]
    for key in order:
        if key not in metrics:
            continue
        o = metrics[key]["overall"]
        name = DISPLAY_NAMES.get(key, key.replace("_", r"\_"))
        lines.append(
            f"{name} & {o['em']:.1f} & {o['f1']:.1f} & {o['chunk_recall']:.1f} & "
            f"{o['triplet_recall']:.1f} & {o['avg_tokens']:.0f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\end{table}",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_error_taxonomy_table(error_csv: Path | None, out_path: Path) -> dict[str, int]:
    counts: Counter[str] = Counter()
    if error_csv and error_csv.exists():
        with error_csv.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                cat = row.get("error_category", "").strip()
                if cat:
                    counts[cat] += 1
    total = sum(counts.values())
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Error Category & Count & \% \\",
        r"\midrule",
    ]
    for cat in ERROR_TAXONOMY:
        c = counts.get(cat, 0)
        pct = (100.0 * c / total) if total else 0.0
        lines.append(f"{cat.replace('&', r'\&')} & {c} & {pct:.1f}\\% \\\\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Qualitative error distribution of M1 (Triplet iRAG) across 7 categories.}",
            r"\label{tab:error_taxonomy}",
            r"\end{table}",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dict(counts)


def plot_hop_type_comparison(metrics: dict[str, Any], out_pdf: Path) -> None:
    keys = [k for k in MAIN_ORDER if k in metrics]
    if not keys:
        return
    hop_types = sorted({ht for k in keys for ht in metrics[k].get("by_hop_type", {}).keys()})
    if not hop_types:
        return

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    x = np.arange(len(hop_types))
    width = 0.8 / max(1, len(keys))
    palette = ["#7f8c8d", "#3498db", "#e67e22", "#16a085"]

    for idx, k in enumerate(keys):
        f1_vals = [metrics[k]["by_hop_type"].get(ht, {}).get("f1", 0.0) for ht in hop_types]
        rec_vals = [metrics[k]["by_hop_type"].get(ht, {}).get("chunk_recall", 0.0) for ht in hop_types]
        lbl = DISPLAY_NAMES.get(k, k).split(":")[0]
        offset = (idx - (len(keys) - 1) / 2.0) * width
        axes[0].bar(x + offset, f1_vals, width, label=lbl, color=palette[idx % len(palette)])
        axes[1].bar(x + offset, rec_vals, width, label=lbl, color=palette[idx % len(palette)])

    for ax, title in zip(axes, ["Token-F1 (%)", "Support Chunk Recall (%)"]):
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(hop_types, fontsize=8, rotation=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_ylim(0, 105)

    axes[1].legend(fontsize=7, loc="upper right", frameon=True)
    fig.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_hops_tradeoff(metrics: dict[str, Any], out_pdf: Path) -> None:
    hop_keys = [k for k in ("abl_max_hops_1", "abl_max_hops_2", "abl_max_hops_3") if k in metrics]
    if not hop_keys:
        return
    xs = [metrics[k]["overall"]["avg_tokens"] for k in hop_keys]
    ys = [metrics[k]["overall"]["f1"] for k in hop_keys]
    lats = [metrics[k]["overall"]["avg_latency_s"] for k in hop_keys]
    labels = [f"Hops={k[-1]}\n({lat:.2f}s)" for k, lat in zip(hop_keys, lats)]

    fig, ax = plt.subplots(figsize=(3.8, 2.7))
    ax.plot(xs, ys, marker="o", linewidth=2, color="#16a085")
    for x, y, lbl in zip(xs, ys, labels):
        ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5)
    ax.set_xlabel("Avg Total Tokens / Query", fontsize=8.5)
    ax.set_ylabel("Token-F1 (%)", fontsize=8.5)
    ax.set_title("ICI Efficiency Trade-off (max_hops)", fontsize=9, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_error_distribution(error_counts: dict[str, int], out_pdf: Path) -> None:
    total = sum(error_counts.values())
    vals = [(100.0 * error_counts.get(cat, 0) / total) if total else 0.0 for cat in ERROR_TAXONOMY]
    y = np.arange(len(ERROR_TAXONOMY))

    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    bars = ax.barh(y, vals, color="#c0392b", alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(ERROR_TAXONOMY, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Share of Annotated M1 Errors (%)", fontsize=8)
    title = "M1 Error Taxonomy Distribution" + (" (awaiting annotation)" if total == 0 else f" (n={total})")
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, v in zip(bars, vals):
        ax.text(v + 0.8, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7)
    ax.set_xlim(0, max(10.0, max(vals) * 1.25 if vals else 10.0))
    fig.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ACL LaTeX tables and vector PDF plots.")
    parser.add_argument("--metrics", type=Path, default=Path("results/metrics_summary.json"))
    parser.add_argument("--error_csv", type=Path, default=Path("results/error_cases_m1.csv"))
    parser.add_argument("--out_dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    tables_dir = args.out_dir / "tables"
    figs_dir = args.out_dir / "figs"

    write_latex_table(
        metrics,
        MAIN_ORDER,
        "Main comparison on Thủy Hử (Hồi 39--70) multi-hop QA.",
        "tab:main_results",
        tables_dir / "main_results.tex",
    )
    write_latex_table(
        metrics,
        ABL_ORDER,
        "Ablation study of Triplet iRAG components on Thủy Hử (Hồi 39--70).",
        "tab:ablation_results",
        tables_dir / "ablation_results.tex",
    )
    err_counts = write_error_taxonomy_table(args.error_csv, tables_dir / "error_taxonomy.tex")

    plot_hop_type_comparison(metrics, figs_dir / "hop_type_comparison.pdf")
    plot_hops_tradeoff(metrics, figs_dir / "hops_tradeoff.pdf")
    plot_error_distribution(err_counts, figs_dir / "error_distribution.pdf")

    print(f"Exported LaTeX tables to {tables_dir} and vector PDFs to {figs_dir}")


if __name__ == "__main__":
    main()
