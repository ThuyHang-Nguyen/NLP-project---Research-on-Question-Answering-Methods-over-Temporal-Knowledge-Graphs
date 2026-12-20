"""Offline Knowledge Graph Triplet Extractor (combined coref + locked 12-relation extraction).

Supports sharded parallel execution across team members (--hoi_start / --hoi_end),
per-chunk checkpoint/resume, optional bilingual Han-Viet prompting (--bilingual),
and robust JSON extraction/logging to failed_chunks.jsonl.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from constants import (
    DEFAULT_HOI_END,
    DEFAULT_HOI_START,
    RELATION_DESCRIPTIONS_VI,
    VALID_RELATIONS,
)
from llm_client import LLMClient
from utils import append_jsonl, extract_json_payload, read_jsonl

SYSTEM_PROMPT = (
    "triplet_extractor: Bạn là hệ thống trích xuất đồ thị tri thức (Knowledge Graph) cho tiểu thuyết Thủy Hử. "
    "CHỈ trả về JSON array thuần hợp lệ, không giải thích, không thêm văn bản ngoài JSON."
)


def build_extraction_prompt(chunk: dict[str, Any], use_bilingual: bool = False) -> str:
    rel_block = "\n".join(f"- {r}: {RELATION_DESCRIPTIONS_VI[r]}" for r in VALID_RELATIONS)
    prev_tail = chunk.get("prev_tail", "").strip()
    prev_block = (
        f"NGỮ CẢNH ĐUÔI ĐOẠN TRƯỚC (CHỈ dùng để giải đại từ như hắn/ông/nàng/bọn họ, KHÔNG trích sự kiện từ mục này):\n"
        f"{prev_tail}\n"
        if prev_tail
        else "NGỮ CẢNH ĐUÔI ĐOẠN TRƯỚC: (Không có - đầu hồi)\n"
    )
    src_block = ""
    if use_bilingual and chunk.get("text_src"):
        src_block = (
            "\n=== BẢN HÁN ĐỐI CHIẾU (chỉ tham khảo để phân biệt đúng tên riêng/chức danh cổ văn) ===\n"
            f"{chunk['text_src'][:1800]}\n"
        )

    return (
        f"HỒI: {chunk['hoi_num']}\n"
        f"CHUNK_ID: {chunk['chunk_id']}\n"
        f"12 NHÃN QUAN HỆ KHÓA CHẶT (tuyệt đối KHÔNG tự tạo nhãn ngoài danh sách):\n{rel_block}\n\n"
        f"{prev_block}\n"
        f"=== ĐOẠN VĂN CHÍNH ===\n{chunk['text_vi']}\n"
        f"{src_block}\n"
        "=== YÊU CẦU ĐẦU RA ===\n"
        "Trích xuất 5–10 triplet quan trọng nhất từ ĐOẠN VĂN CHÍNH dưới dạng JSON array thuần:\n"
        '[{"head": "Tên thực thể", "relation": "một_trong_12_nhãn", "tail": "Tên thực thể", '
        '"qualifiers": {"hoi": '
        f"{chunk['hoi_num']}"
        ', "the_luc": "tên phe nếu rõ hoặc chuỗi rỗng", "giai_doan": "ngắn gọn"}, "confidence": 0.9}]\n'
        "Quy tắc:\n"
        "1. Giải đại từ nhân xưng (hắn, y, lão, chàng, họ) thành tên riêng rõ ràng dựa vào ngữ cảnh.\n"
        "2. Giữ tên nhân vật/địa danh nhất quán theo bản dịch tiếng Việt.\n"
        "3. relation BẮT BUỘC thuộc đúng 12 nhãn trên.\n"
        "4. KHÔNG bọc giải thích ngoài JSON array."
    )


def normalize_triplet_item(item: Any, chunk: dict[str, Any], seq_idx: int) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    head = str(item.get("head", "")).strip()
    relation = str(item.get("relation", "")).strip()
    tail = str(item.get("tail", "")).strip()
    if not head or not relation or not tail:
        return None
    quals = item.get("qualifiers") if isinstance(item.get("qualifiers"), dict) else {}
    hoi_num = quals.get("hoi", chunk["hoi_num"])
    try:
        hoi_num = int(hoi_num)
    except Exception:
        hoi_num = int(chunk["hoi_num"])
    conf = item.get("confidence", 0.85)
    try:
        conf = max(0.0, min(1.0, float(conf)))
    except Exception:
        conf = 0.85

    return {
        "triplet_id": f"h{chunk['hoi_num']}_t{seq_idx:04d}",
        "head": head,
        "relation": relation,
        "tail": tail,
        "qualifiers": {
            "hoi": hoi_num,
            "the_luc": str(quals.get("the_luc", "")).strip(),
            "giai_doan": str(quals.get("giai_doan", f"hoi_{hoi_num}")).strip(),
        },
        "confidence": round(conf, 3),
        "source_chunk_id": chunk["chunk_id"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract raw KG triplets from Thủy Hử chunks.")
    parser.add_argument("--input", type=Path, default=Path("data/chunks/chunks_vi.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/triplets/shard_raw.jsonl"))
    parser.add_argument("--failed_log", type=Path, default=Path("data/triplets/failed_chunks.jsonl"))
    parser.add_argument("--hoi_start", type=int, default=DEFAULT_HOI_START)
    parser.add_argument("--hoi_end", type=int, default=DEFAULT_HOI_END)
    parser.add_argument("--bilingual", action="store_true", help="Include aligned Chinese text_src in prompt")
    parser.add_argument("--backend", type=str, default="hf_local")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_new_tokens", type=int, default=1400)
    parser.add_argument("--max_chunks", type=int, default=0, help="Limit number of chunks (0 = all)")
    parser.add_argument("--only_chunk_ids", type=str, default="", help="Optional comma-separated chunk_ids")
    parser.add_argument("--cache_dir", type=Path, default=Path("data/cache/llm_cache"))
    parser.add_argument("--no_4bit", action="store_true")
    args = parser.parse_args()

    chunks = read_jsonl(args.input)
    if args.only_chunk_ids.strip():
        wanted = {c.strip() for c in args.only_chunk_ids.split(",") if c.strip()}
        chunks = [c for c in chunks if c["chunk_id"] in wanted]
    else:
        chunks = [c for c in chunks if args.hoi_start <= int(c["hoi_num"]) <= args.hoi_end]

    if args.max_chunks > 0:
        chunks = chunks[: args.max_chunks]

    # Resume support: load already-extracted chunk_ids and next triplet sequence per chapter
    existing = read_jsonl(args.output)
    done_chunk_ids = {t.get("source_chunk_id") for t in existing if t.get("source_chunk_id")}
    seq_by_hoi: dict[int, int] = {}
    for t in existing:
        cid = t.get("source_chunk_id", "")
        if cid.startswith("h") and "_c" in cid:
            h = int(cid.split("_")[0][1:])
            seq_by_hoi[h] = seq_by_hoi.get(h, 0) + 1

    pending = [c for c in chunks if c["chunk_id"] not in done_chunk_ids]
    print(
        f"KG Builder: {len(chunks)} target chunks, {len(done_chunk_ids)} already processed, "
        f"{len(pending)} pending (backend={args.backend}, bilingual={args.bilingual})."
    )
    if not pending:
        return

    llm = LLMClient(
        backend=args.backend,
        model=args.model,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        cache_dir=args.cache_dir,
        load_in_4bit=not args.no_4bit,
    )

    total_new = 0
    total_failed = 0
    total_ptok = 0
    total_ctok = 0

    for chunk in tqdm(pending, desc="Extracting triplets"):
        prompt = build_extraction_prompt(chunk, use_bilingual=args.bilingual)
        hoi = int(chunk["hoi_num"])
        try:
            resp = llm.generate(prompt, system_prompt=SYSTEM_PROMPT, max_new_tokens=args.max_new_tokens)
            total_ptok += resp["prompt_tokens"]
            total_ctok += resp["completion_tokens"]
            parsed = extract_json_payload(resp["text"], expect="array")
            valid_items: list[dict[str, Any]] = []
            for raw_item in parsed:
                next_seq = seq_by_hoi.get(hoi, 0) + 1
                norm = normalize_triplet_item(raw_item, chunk, next_seq)
                if norm is not None:
                    seq_by_hoi[hoi] = next_seq
                    valid_items.append(norm)
            if not valid_items:
                raise ValueError("Parsed JSON array contained 0 valid triplets.")
            for row in valid_items:
                append_jsonl(args.output, row)
            total_new += len(valid_items)
        except Exception as exc:
            total_failed += 1
            append_jsonl(
                args.failed_log,
                {
                    "chunk_id": chunk["chunk_id"],
                    "hoi_num": hoi,
                    "error": str(exc),
                },
            )

    summary = {
        "chunks_processed": len(pending),
        "chunks_failed": total_failed,
        "triplets_extracted": total_new,
        "total_prompt_tokens": total_ptok,
        "total_completion_tokens": total_ctok,
    }
    print("Extraction summary:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
