"""Prepare Thủy Hử (CPR_06) parallel corpus for Triplet iRAG.

Reads:
  - CPR_06/04_dong_hang/THUY_HU_parallel_v3.tsv (8,987 aligned Han-Viet pairs)
  - CPR_06/05_kiem_tra/kiem_tra_v2/ho_so_toan_70_hoi_CPR_06_v2.csv (GIU rows for chapter mapping)
  - CPR_06/03_text_sach/Viet/Hoi_XXX.txt (clean chapter titles & verification)

Writes (under --out_dir, default: data/):
  - chapters/hoi_39.jsonl ... hoi_70.jsonl
  - chunks/chunks_vi.jsonl (Vietnamese-only chunks, text_src="")
  - chunks/chunks_bilingual.jsonl (identical chunk_ids, text_src=aligned Chinese)
  - chunks/corpus_stats.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path

from constants import DEFAULT_HOI_END, DEFAULT_HOI_START, MEMBER_SHARDS


def clean_text(text: str) -> str:
    """Normalize Unicode NFC and collapse excessive whitespace without breaking Vietnamese."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    # Strip stray outer CSV/Excel double-quote wrapper if only wrapping the entire cell
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"' and text.count('"') == 2:
        text = text[1:-1].strip()
    elif len(text) >= 2 and text[0] == '"' and text[-1] not in ('"', '”') and text.count('"') == 1:
        text = text[1:].strip()
    return text


def norm_cmp(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text or "").replace("\ufeff", "").split())


def parse_hoi_num(raw_hoi: str) -> int:
    """Parse chapter number string (e.g., '39', '039', '004-005')."""
    s = (raw_hoi or "").strip()
    m = re.match(r"(\d+)", s)
    if not m:
        raise ValueError(f"Cannot parse hoi number from: {raw_hoi!r}")
    return int(m.group(1))


def extract_chapter_title(viet_txt_path: Path, hoi_num: int) -> str:
    if not viet_txt_path.exists():
        return f"Hồi {hoi_num}"
    raw = viet_txt_path.read_text(encoding="utf-8-sig")
    lines = [clean_text(line) for line in raw.splitlines() if clean_text(line)]
    if not lines:
        return f"Hồi {hoi_num}"
    header = " | ".join(lines[:3])
    return header[:240]


def last_n_sentences(text: str, n: int = 4, max_words: int = 90) -> str:
    """Extract the last 3-5 sentences of a chunk as prev_tail for coreference resolution."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return ""
    sents = re.split(r"(?<=[.!?…])\s+", cleaned)
    tail = " ".join(sents[-n:]).strip()
    words = tail.split()
    if len(words) > max_words:
        tail = " ".join(words[-max_words:])
    return tail


def load_aligned_pairs(cpr_dir: Path) -> list[dict]:
    tsv_path = cpr_dir / "04_dong_hang" / "THUY_HU_parallel_v3.tsv"
    csv_path = cpr_dir / "05_kiem_tra" / "kiem_tra_v2" / "ho_so_toan_70_hoi_CPR_06_v2.csv"

    if not tsv_path.exists():
        raise FileNotFoundError(f"Missing parallel TSV: {tsv_path}")
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing metadata CSV: {csv_path}")

    with tsv_path.open("r", encoding="utf-8-sig") as f:
        tsv_rows = []
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(f"Expected 2 tab-separated columns in TSV, got {len(parts)}: {line[:120]!r}")
            tsv_rows.append((parts[0], parts[1]))

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        giu_rows = [r for r in csv.DictReader(f) if r.get("Quyet_dinh", "").strip() == "GIU"]

    if len(tsv_rows) != len(giu_rows):
        raise ValueError(f"Row count mismatch: TSV={len(tsv_rows)} vs CSV GIU={len(giu_rows)}")

    records: list[dict] = []
    han_mismatches = 0
    for idx, ((han_tsv, viet_tsv), meta) in enumerate(zip(tsv_rows, giu_rows)):
        if norm_cmp(han_tsv) != norm_cmp(meta.get("Han_noi_dung", "")):
            han_mismatches += 1
        hoi_raw = meta.get("Hoi", "")
        hoi_num = parse_hoi_num(hoi_raw)
        records.append(
            {
                "global_idx": idx,
                "hoi_num": hoi_num,
                "hoi_raw": hoi_raw,
                "ma_cap": meta.get("Ma_cap", f"PAIR_{idx:05d}").strip(),
                "nhan_loi": meta.get("Nhan_loi_da_xac_dinh", "").strip(),
                "text_src": clean_text(han_tsv),
                "text_vi": clean_text(viet_tsv),
            }
        )

    if han_mismatches > 0:
        raise RuntimeError(
            f"Detected {han_mismatches} Han content mismatches between TSV v3 and CSV GIU rows!"
        )
    return records


def chunk_chapter_pairs(
    hoi_num: int,
    chapter_title: str,
    pairs: list[dict],
    target_words: int = 450,
    min_tail_words: int = 120,
    overlap_pairs: int = 1,
) -> tuple[list[dict], list[dict]]:
    """Group consecutive Han-Viet pairs into chapter-bounded chunks with identical chunk_ids."""
    if not pairs:
        return [], []

    groups: list[tuple[int, int, list[dict]]] = []
    start = 0
    n = len(pairs)

    while start < n:
        end = start
        wc = 0
        while end < n:
            pw = len(pairs[end]["text_vi"].split())
            if end > start and wc + pw > target_words + 60:
                break
            wc += pw
            end += 1
            if wc >= target_words:
                break
        # Merge tiny trailing remainder into previous chunk
        if end == n and wc < min_tail_words and groups:
            prev_s, _, prev_items = groups[-1]
            seen_ids = {p["global_idx"] for p in prev_items}
            merged = list(prev_items)
            for p in pairs[start:end]:
                if p["global_idx"] not in seen_ids:
                    merged.append(p)
            groups[-1] = (prev_s, end - 1, merged)
            break

        groups.append((start, end - 1, pairs[start:end]))
        if end >= n:
            break
        next_start = max(start + 1, end - overlap_pairs)
        start = next_start

    chunks_vi: list[dict] = []
    chunks_bi: list[dict] = []
    prev_vi_text = ""

    for c_idx, (p_start, p_end, items) in enumerate(groups, start=1):
        chunk_id = f"h{hoi_num}_c{c_idx:03d}"
        text_vi = "\n".join(p["text_vi"] for p in items if p["text_vi"])
        text_src = "\n".join(p["text_src"] for p in items if p["text_src"])
        prev_tail = last_n_sentences(prev_vi_text, n=4) if prev_vi_text else ""
        word_count_vi = len(text_vi.split())
        ma_caps = [p["ma_cap"] for p in items]
        qc_flags = [p["nhan_loi"] for p in items if p.get("nhan_loi")]

        base_meta = {
            "chunk_id": chunk_id,
            "hoi_num": hoi_num,
            "chapter_title": chapter_title,
            "text_vi": text_vi,
            "prev_tail": prev_tail,
            "pair_start": p_start,
            "pair_end": p_end,
            "ma_caps": ma_caps,
            "qc_flags": qc_flags,
            "word_count_vi": word_count_vi,
        }
        chunks_vi.append({**base_meta, "text_src": ""})
        chunks_bi.append({**base_meta, "text_src": text_src})
        prev_vi_text = text_vi

    return chunks_vi, chunks_bi


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess CPR_06 Thủy Hử corpus into chunks.")
    parser.add_argument(
        "--cpr_dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "CPR_06",
        help="Path to CPR_06 directory",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
        help="Output data directory (default: thuyhu_irag/data)",
    )
    parser.add_argument("--hoi_start", type=int, default=DEFAULT_HOI_START)
    parser.add_argument("--hoi_end", type=int, default=DEFAULT_HOI_END)
    parser.add_argument("--target_words", type=int, default=450)
    parser.add_argument("--overlap_pairs", type=int, default=1)
    args = parser.parse_args()

    if args.hoi_start < 1 or args.hoi_end > 70 or args.hoi_start > args.hoi_end:
        raise ValueError("CPR_06 covers chapters 1..70 (70-chapter Jin Shengtan edition).")

    print(f"Loading aligned pairs from: {args.cpr_dir}")
    all_pairs = load_aligned_pairs(args.cpr_dir)
    print(f"Verified 100% Han exact match across {len(all_pairs):,} GIU pairs.")

    by_hoi: dict[int, list[dict]] = {}
    for p in all_pairs:
        if args.hoi_start <= p["hoi_num"] <= args.hoi_end:
            by_hoi.setdefault(p["hoi_num"], []).append(p)

    chapters_dir = args.out_dir / "chapters"
    chunks_dir = args.out_dir / "chunks"
    viet_clean_dir = args.cpr_dir / "03_text_sach" / "Viet"

    all_chunks_vi: list[dict] = []
    all_chunks_bi: list[dict] = []
    per_chapter_stats: list[dict] = []

    for hoi_num in range(args.hoi_start, args.hoi_end + 1):
        pairs = by_hoi.get(hoi_num, [])
        if not pairs:
            raise RuntimeError(f"No aligned pairs found for Hồi {hoi_num}!")
        title_vi = extract_chapter_title(viet_clean_dir / f"Hoi_{hoi_num:03d}.txt", hoi_num)

        chapter_record = {
            "hoi_num": hoi_num,
            "title_vi": title_vi,
            "num_pairs": len(pairs),
            "word_count_vi": sum(len(p["text_vi"].split()) for p in pairs),
            "char_count_src": sum(len(p["text_src"]) for p in pairs),
            "pairs": [
                {
                    "pair_idx": i,
                    "ma_cap": p["ma_cap"],
                    "text_vi": p["text_vi"],
                    "text_src": p["text_src"],
                    "nhan_loi": p["nhan_loi"],
                }
                for i, p in enumerate(pairs)
            ],
        }
        write_jsonl(chapters_dir / f"hoi_{hoi_num:02d}.jsonl", [chapter_record])

        c_vi, c_bi = chunk_chapter_pairs(
            hoi_num=hoi_num,
            chapter_title=title_vi,
            pairs=pairs,
            target_words=args.target_words,
            overlap_pairs=args.overlap_pairs,
        )
        all_chunks_vi.extend(c_vi)
        all_chunks_bi.extend(c_bi)
        per_chapter_stats.append(
            {
                "hoi_num": hoi_num,
                "title_vi": title_vi,
                "num_pairs": len(pairs),
                "num_chunks": len(c_vi),
                "word_count_vi": chapter_record["word_count_vi"],
                "char_count_src": chapter_record["char_count_src"],
                "qc_flagged_pairs": sum(1 for p in pairs if p.get("nhan_loi")),
            }
        )

    write_jsonl(chunks_dir / "chunks_vi.jsonl", all_chunks_vi)
    write_jsonl(chunks_dir / "chunks_bilingual.jsonl", all_chunks_bi)

    word_counts = [c["word_count_vi"] for c in all_chunks_vi]
    shard_stats = {}
    for member, (s, e) in MEMBER_SHARDS.items():
        subset = [c for c in per_chapter_stats if s <= c["hoi_num"] <= e]
        shard_stats[member] = {
            "hoi_range": f"{s}-{e}",
            "num_chapters": len(subset),
            "num_pairs": sum(c["num_pairs"] for c in subset),
            "num_chunks": sum(c["num_chunks"] for c in subset),
            "word_count_vi": sum(c["word_count_vi"] for c in subset),
        }

    stats = {
        "edition": "Thủy Hử (70-chapter Jin Shengtan edition, CPR_06 v3)",
        "hoi_start": args.hoi_start,
        "hoi_end": args.hoi_end,
        "num_chapters": len(per_chapter_stats),
        "total_aligned_pairs": sum(c["num_pairs"] for c in per_chapter_stats),
        "total_chunks": len(all_chunks_vi),
        "total_words_vi": sum(c["word_count_vi"] for c in per_chapter_stats),
        "total_chars_src": sum(c["char_count_src"] for c in per_chapter_stats),
        "avg_words_per_chunk": round(sum(word_counts) / len(word_counts), 1) if word_counts else 0,
        "min_words_per_chunk": min(word_counts) if word_counts else 0,
        "max_words_per_chunk": max(word_counts) if word_counts else 0,
        "target_words": args.target_words,
        "overlap_pairs": args.overlap_pairs,
        "qc_flagged_pairs_in_range": sum(c["qc_flagged_pairs"] for c in per_chapter_stats),
        "member_shards": shard_stats,
        "chapters": per_chapter_stats,
    }
    stats_path = chunks_dir / "corpus_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Done! {stats['num_chapters']} chapters (Hồi {args.hoi_start}–{args.hoi_end}), "
        f"{stats['total_aligned_pairs']:,} pairs, {stats['total_chunks']:,} chunks "
        f"(avg {stats['avg_words_per_chunk']} words/chunk, min {stats['min_words_per_chunk']}, max {stats['max_words_per_chunk']})."
    )
    for m, s in shard_stats.items():
        if s["num_chapters"] > 0:
            print(f"  {m} (Hồi {s['hoi_range']}): {s['num_chapters']} ch, {s['num_chunks']} chunks, {s['word_count_vi']:,} words")


if __name__ == "__main__":
    main()
