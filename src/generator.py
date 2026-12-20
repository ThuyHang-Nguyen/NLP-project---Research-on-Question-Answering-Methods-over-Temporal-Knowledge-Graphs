"""Shared answer generator and unified run_irag_query() entrypoint.

All baselines (B0, B1, B2) and M1 / ablations call generate_answer() with the exact
same LLM backbone, temperature, and grounding instructions for fair comparison.
"""

from __future__ import annotations

from typing import Any

from irag_retriever import IRAGRetriever
from kg_store import KGStore, triplet_to_text
from llm_client import LLMClient

RAG_SYSTEM_PROMPT = (
    "Bạn là chuyên gia phân tích văn bản Thủy Hử (bản 70 hồi CPR_06). "
    "TUYỆT ĐỐI chỉ trả lời dựa trên ngữ cảnh được cung cấp, KHÔNG sử dụng trí nhớ ngoài. "
    "Trả lời ngắn gọn, chính xác tên nhân vật/địa danh theo bản dịch và trích dẫn [chunk_id] đã dùng."
)

NORAG_SYSTEM_PROMPT = (
    "Bạn là trợ lý hỏi đáp về tiểu thuyết Thủy Hử. Trả lời ngắn gọn, chính xác tên nhân vật/địa danh."
)


def format_context(
    selected_triplets: list[dict[str, Any]],
    selected_chunks: list[dict[str, Any]],
    use_bilingual: bool = False,
) -> str:
    parts: list[str] = []
    if selected_triplets:
        t_lines = [f"- [{t.get('triplet_id', '')}] {triplet_to_text(t)} (nguồn: {t.get('source_chunk_id', '')})" for t in selected_triplets]
        parts.append("CÁC QUAN HỆ TRI THỨC (TRIPLETS):\n" + "\n".join(t_lines))

    if selected_chunks:
        c_blocks: list[str] = []
        for c in selected_chunks:
            block = f"[{c['chunk_id']}] (Hồi {c['hoi_num']}):\n{c['text_vi']}"
            if use_bilingual and c.get("text_src"):
                block += f"\n(Nguyên văn Hán đối chiếu): {c['text_src'][:600]}"
            c_blocks.append(block)
        parts.append("CÁC ĐOẠN VĂN BẢN GỐC:\n" + "\n\n".join(c_blocks))

    return "\n\n".join(parts)


def generate_answer(
    question: str,
    selected_triplets: list[dict[str, Any]],
    selected_chunks: list[dict[str, Any]],
    llm: LLMClient,
    use_bilingual: bool = False,
    mode: str = "rag",
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    """Generate final answer using shared prompt contract across B0/B1/B2/M1."""
    if mode == "norag" or (not selected_triplets and not selected_chunks):
        prompt = (
            "CHÚ Ý: Không có ngữ cảnh truy hồi.\n"
            f"CÂU HỎI: {question}\n"
            "Hãy trả lời ngắn gọn, chính xác nhất có thể."
        )
        return llm.generate(prompt, system_prompt=NORAG_SYSTEM_PROMPT, max_new_tokens=max_new_tokens)

    context = format_context(selected_triplets, selected_chunks, use_bilingual=use_bilingual)
    prompt = (
        f"NGỮ CẢNH:\n{context}\n\n"
        f"CÂU HỎI: {question}\n\n"
        "YÊU CẦU:\n"
        "- Chỉ dựa vào NGỮ CẢNH trên, không suy diễn ngoài văn bản.\n"
        "- Nêu rõ tên riêng và sự kiện trả lời trực tiếp câu hỏi trong 1–3 câu ngắn gọn.\n"
        "- Đính kèm mã đoạn nguồn dạng [hXX_cYYY] ở cuối câu trả lời."
    )
    return llm.generate(prompt, system_prompt=RAG_SYSTEM_PROMPT, max_new_tokens=max_new_tokens)


def run_irag_query(
    question: str,
    config: dict[str, Any],
    store: KGStore,
    llm: LLMClient,
    use_ici_llm: bool = True,
) -> dict[str, Any]:
    """Execute full Triplet iRAG pipeline honoring all ablation flags in config."""
    retriever = IRAGRetriever(store=store, llm=llm)
    ret = retriever.retrieve(
        question=question,
        max_hops=int(config.get("max_hops", 2)),
        top_k_triplets=int(config.get("top_k_triplets", 15)),
        top_k_chunks=int(config.get("top_k_chunks", 6)),
        max_context_tokens=int(config.get("max_context_tokens", 2400)),
        use_aliases=bool(config.get("use_aliases", True)),
        use_inverse=bool(config.get("use_inverse", True)),
        use_bilingual=bool(config.get("use_bilingual", False)),
        early_stop=bool(config.get("early_stop", True)),
        search_mode=str(config.get("search_mode", "greedy")),
        use_ici_llm=use_ici_llm,
    )
    gen = generate_answer(
        question=question,
        selected_triplets=ret["selected_triplets"],
        selected_chunks=ret["selected_chunks"],
        llm=llm,
        use_bilingual=bool(config.get("use_bilingual", False)),
        mode="rag",
        max_new_tokens=int(config.get("max_new_tokens", 384)),
    )
    return {
        "predicted_answer": gen["text"],
        "retrieved_chunk_ids": [c["chunk_id"] for c in ret["selected_chunks"]],
        "retrieved_triplets": [
            [t["head"], t["relation"], t["tail"]] for t in ret["selected_triplets"]
        ],
        "num_hops": ret["num_hops"],
        "prompt_tokens": ret["prompt_tokens"] + gen["prompt_tokens"],
        "completion_tokens": ret["completion_tokens"] + gen["completion_tokens"],
        "latency_s": round(ret["latency_s"] + gen["latency_s"], 4),
        "ici_trace": ret["trace"],
        "error_msg": None,
    }
