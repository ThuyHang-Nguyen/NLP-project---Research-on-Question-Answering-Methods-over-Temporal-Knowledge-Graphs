"""Generate clean, valid Google Colab notebooks for Thủy Hử Triplet iRAG (CPR_06)."""

from __future__ import annotations

import json
from pathlib import Path


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def build_notebook(cells: list[dict]) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "notebooks"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Notebook 1: End-to-End Google Colab T4 / API Runner
    # ------------------------------------------------------------------
    nb1_cells = [
        md_cell(
            """
# ⚔️ Thủy Hử Triplet iRAG (CIRAG) — Google Colab End-to-End Pipeline

Notebook chạy toàn bộ đồ án trên **Google Colab T4 (miễn phí/Pro)** hoặc **API ngoài (Gemini / OpenAI / DeepSeek / OpenRouter)** cho dữ liệu **`CPR_06` — Thủy Hử (bản 70 hồi Kim Thánh Thán)**, dải **Hồi 39–70** (32 hồi, 455 chunk Việt & song ngữ Hán–Việt).

> **Lưu ý:** Toàn bộ kết quả extraction, cache LLM, embeddings và `results/*.jsonl` đều được checkpoint trực tiếp lên **Google Drive** để nếu Colab ngắt kết nối vẫn chạy tiếp (resume) không mất tiến độ.
            """
        ),
        code_cell(
            """
# Cell 1: Kiểm tra GPU & mount Google Drive
!nvidia-smi || echo "Running on CPU (dùng API backend hoặc test nhanh)"

from google.colab import drive
drive.mount('/content/drive')

import os
from pathlib import Path

# 👉 SỬA ĐƯỜNG DẪN NÀY cho khớp thư mục bạn upload lên Google Drive:
DRIVE_ROOT = Path('/content/drive/MyDrive/thuyhu_project')
PROJECT_DIR = DRIVE_ROOT / 'thuyhu_irag'   # chứa src/, configs/, data/, notebooks/
CPR_06_DIR  = DRIVE_ROOT / 'CPR_06'        # dataset gốc CPR_06 (chỉ cần nếu muốn chạy lại prepare_corpus.py)

assert PROJECT_DIR.exists(), f'Không thấy {PROJECT_DIR} — hãy upload thư mục thuyhu_irag lên Drive!'
os.chdir(PROJECT_DIR)
print('Working directory:', os.getcwd())
!ls -la
            """
        ),
        code_cell(
            """
# Cell 2: Cài đặt thư viện (Colab T4 + BGE-M3 + 4-bit Qwen2.5-7B)
!pip -q install -U pyyaml tqdm numpy pandas scikit-learn matplotlib seaborn rank-bm25 python-dotenv requests openpyxl
!pip -q install -U transformers accelerate bitsandbytes sentence-transformers faiss-cpu
!pip -q install -U google-genai openai underthesea
print('Cài đặt hoàn tất!')
            """
        ),
        code_cell(
            """
# Cell 3: Cấu hình chạy (chọn Colab T4 local 4-bit HOẶC API ngoài)
import os, getpass

# === CHỌN BACKEND ===
# 'hf_local'      : chạy Qwen2.5-7B-Instruct lượng tử hóa 4-bit trực tiếp trên GPU Colab T4 (không tốn tiền API)
# 'gemini'        : gọi Google Gemini API (nhanh, dùng GEMINI_API_KEY)
# 'deepseek'      : gọi DeepSeek API (rẻ, dùng DEEPSEEK_API_KEY)
# 'openrouter'    : gọi OpenRouter API (dùng OPENROUTER_API_KEY)
# 'openai_compat' : gọi OpenAI / vLLM endpoint (dùng OPENAI_API_KEY)
BACKEND = 'hf_local'
LLM_MODEL = 'Qwen/Qwen2.5-7B-Instruct'  # nếu dùng gemini: 'gemini-2.5-flash' | deepseek: 'deepseek-chat'
DENSE_MODEL = 'BAAI/bge-m3'

# === CHIA SHARD CHO 4 THÀNH VIÊN (đặt 39..70 nếu chạy 1 mình hết 32 hồi) ===
HOI_START = 39   # TV1:39 | TV2:47 | TV3:55 | TV4:63
HOI_END   = 70   # TV1:46 | TV2:54 | TV3:62 | TV4:70
SHARD_NAME = f'shard_h{HOI_START}_{HOI_END}'

# === CHẾ ĐỘ TEST NHANH (Gate 1): True = chỉ chạy 15 chunk đầu Hồi 39 để duyệt prompt ===
TEST_MODE = False
USE_BILINGUAL_EXTRACTION = False  # True nếu muốn đưa thêm bản Hán đối chiếu khi trích KG

# Thiết lập API key an toàn (chỉ hỏi nếu chọn backend API, KHÔNG hardcode key vào notebook!)
def _set_secret(env_name: str):
    if os.environ.get(env_name):
        return
    try:
        from google.colab import userdata
        val = userdata.get(env_name)
        if val:
            os.environ[env_name] = val
            return
    except Exception:
        pass
    os.environ[env_name] = getpass.getpass(f'Nhập {env_name}: ')

if BACKEND == 'gemini':
    _set_secret('GEMINI_API_KEY')
elif BACKEND == 'deepseek':
    _set_secret('DEEPSEEK_API_KEY')
elif BACKEND == 'openrouter':
    _set_secret('OPENROUTER_API_KEY')
elif BACKEND == 'openai_compat':
    _set_secret('OPENAI_API_KEY')

print(f'Config ready: BACKEND={BACKEND}, MODEL={LLM_MODEL}, HOI={HOI_START}-{HOI_END}, TEST_MODE={TEST_MODE}')
            """
        ),
        md_cell("## Bước 1: Tiền xử lý `CPR_06` (nếu chưa có sẵn `data/chunks/chunks_vi.jsonl`)"),
        code_cell(
            """
# Cell 4: Kiểm tra (hoặc tạo lại) chunks Việt & song ngữ Hán-Việt
from pathlib import Path
import json

chunks_vi = Path('data/chunks/chunks_vi.jsonl')
chunks_bi = Path('data/chunks/chunks_bilingual.jsonl')

if not chunks_vi.exists() or not chunks_bi.exists():
    assert CPR_06_DIR.exists(), f'Cần có thư mục {CPR_06_DIR} để chạy prepare_corpus.py'
    !python src/prepare_corpus.py --cpr_dir "{CPR_06_DIR}" --out_dir data --hoi_start 39 --hoi_end 70 --target_words 450 --overlap_pairs 1

stats = json.loads(Path('data/chunks/corpus_stats.json').read_text(encoding='utf-8'))
print(f"Đã sẵn sàng: {stats['num_chapters']} hồi | {stats['total_aligned_pairs']:,} cặp Hán-Việt | {stats['total_chunks']} chunks (TB {stats['avg_words_per_chunk']} từ/chunk)")
            """
        ),
        md_cell("## Bước 2: Trích xuất KG Triplet offline (`src/kg_builder.py` — có checkpoint/resume)"),
        code_cell(
            """
# Cell 5: Chạy kg_builder.py trên dải hồi đã chọn (tự lưu checkpoint sau mỗi chunk)
input_chunks = 'data/chunks/chunks_bilingual.jsonl' if USE_BILINGUAL_EXTRACTION else 'data/chunks/chunks_vi.jsonl'
shard_out = f'data/triplets/{SHARD_NAME}.jsonl'
max_chunks_flag = '--max_chunks 15' if TEST_MODE else ''
bi_flag = '--bilingual' if USE_BILINGUAL_EXTRACTION else ''

!python src/kg_builder.py \
    --input {input_chunks} \
    --output {shard_out} \
    --failed_log data/triplets/failed_chunks.jsonl \
    --hoi_start {HOI_START} \
    --hoi_end {HOI_END} \
    --backend {BACKEND} \
    --model "{LLM_MODEL}" \
    --cache_dir data/cache/llm_cache \
    {max_chunks_flag} \
    {bi_flag}

!wc -l {shard_out}
!head -n 3 {shard_out}
            """
        ),
        md_cell("## Bước 3: Gộp shard, đề xuất cụm alias & Tinh chỉnh KG 4 bước (`src/refiner.py`)"),
        code_cell(
            """
# Cell 6: Chạy refiner.py (gộp mọi file shard_*.jsonl trong data/triplets/)
!python src/refiner.py \
    --inputs "data/triplets/shard_*.jsonl" \
    --aliases data/aliases.json \
    --raw_out data/triplets/triplets_raw.jsonl \
    --refined_out data/triplets/triplets_refined.jsonl \
    --clusters_csv data/triplets/alias_clusters_review.csv \
    --stats_out data/triplets/refiner_stats.json \
    --use_embeddings

print('--- Gợi ý alias để nhóm rà nhanh (top 10 dòng) ---')
!head -n 11 data/triplets/alias_clusters_review.csv
            """
        ),
        md_cell(
            """
## Bước 4: Dựng & cache chỉ mục BGE-M3 + BM25, **rồi giải phóng VRAM trước khi nạp LLM 7B!**
            """
        ),
        code_cell(
            """
# Cell 7: Build & cache BGE-M3 embeddings cho cả chunks và triplets (raw + refined)
import sys, gc, torch
sys.path.insert(0, 'src')
from kg_store import KGStore

for label, tpath in [
    ('refined', 'data/triplets/triplets_refined.jsonl'),
    ('raw', 'data/triplets/triplets_raw.jsonl'),
]:
    if Path(tpath).exists():
        print(f'Caching BGE-M3 embeddings for {label} KG...')
        st = KGStore(
            chunks_path='data/chunks/chunks_vi.jsonl',
            triplets_path=tpath,
            aliases_path='data/aliases.json',
            cache_dir='data/cache',
            dense_model=DENSE_MODEL,
            preload_dense_only=True,
        )
        st.release_dense_model()
        del st

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print('Đã cache xong embeddings & giải phóng VRAM GPU!')
            """
        ),
        md_cell("## Bước 5: Kiểm định QA dataset (`scripts/validate_dataset.py`)"),
        code_cell(
            """
# Cell 8: Kiểm định QA (dùng sample_10.jsonl để test, hoặc thay bằng data/qa/draft_tv*.jsonl khi đủ 120-140 câu)
QA_INPUT = 'data/qa/sample_10.jsonl'   # 👉 Đổi sang 'data/qa/qa_test.jsonl' khi chạy thực nghiệm chính

!python scripts/validate_dataset.py \
    --input "{QA_INPUT}" \
    --chunks data/chunks/chunks_vi.jsonl \
    --aliases data/aliases.json \
    --hoi_start 39 --hoi_end 70 \
    --report_out results/qa_validation_report.json
            """
        ),
        md_cell(
            """
## Bước 6: Chạy toàn bộ ma trận thực nghiệm (B0, B1, B2, M1 + Ablations)
`run_experiments.py` nạp model LLM & `KGStore` **một lần duy nhất** rồi chạy lần lượt mọi YAML config (có resume theo từng `id`).
            """
        ),
        code_cell(
            """
# Cell 9: Chạy Baselines + M1 + Ablation Matrix
CONFIGS = [
    'configs/b0_norag.yaml',
    'configs/b1_denserag.yaml',
    'configs/b2_oneshot_triplet.yaml',
    'configs/m1_irag_full.yaml',
    'configs/abl_no_aliases.yaml',
    'configs/abl_no_inverse.yaml',
    'configs/abl_no_refiner.yaml',
    'configs/abl_max_hops_1.yaml',
    'configs/abl_max_hops_2.yaml',
    'configs/abl_max_hops_3.yaml',
    'configs/abl_bilingual_src.yaml',
]
cfg_args = ' '.join(CONFIGS)

!python src/run_experiments.py \
    --configs {cfg_args} \
    --qa "{QA_INPUT}" \
    --out_dir results \
    --backend {BACKEND} \
    --model "{LLM_MODEL}" \
    --dense_model "{DENSE_MODEL}" \
    --cache_dir data/cache
            """
        ),
        md_cell("## Bước 7: Tính độ đo tự động, LLM-as-a-Judge & xuất phiếu chấm tay (44 câu)"),
        code_cell(
            """
# Cell 10: Metrics + LLM-as-a-Judge
!python src/metrics.py \
    --results "results/*.jsonl" \
    --qa "{QA_INPUT}" \
    --aliases data/aliases.json \
    --out results/metrics_summary.json

!python src/llm_judge.py \
    --results results/m1_irag_full.jsonl \
    --qa "{QA_INPUT}" \
    --chunks data/chunks/chunks_vi.jsonl \
    --out results/judge_m1.jsonl \
    --export_human_sheet results/human_eval_sheet.csv \
    --backend {BACKEND} \
    --model "{LLM_MODEL}" \
    --cache_dir data/cache/llm_cache
            """
        ),
        md_cell("## Bước 8: Error Analysis, Case Study Pairs, bảng LaTeX & 3 biểu đồ PDF chuẩn ACL"),
        code_cell(
            """
# Cell 11: Xuất error_cases_m1.csv, case_study_pairs.csv, LaTeX tables & PDF figures
!python src/error_analysis.py \
    --m1 results/m1_irag_full.jsonl \
    --b1 results/b1_denserag.jsonl \
    --qa "{QA_INPUT}" \
    --chunks data/chunks/chunks_vi.jsonl \
    --out_errors results/error_cases_m1.csv \
    --out_cases results/case_study_pairs.csv

!python src/export_tables.py \
    --metrics results/metrics_summary.json \
    --error_csv results/error_cases_m1.csv \
    --out_dir results

print('--- Bảng LaTeX chính (main_results.tex) ---')
!cat results/tables/main_results.tex
print('--- Các file hình vector PDF ---')
!ls -lh results/figs/
            """
        ),
        md_cell("## Bước 9: Rà sạch bảo mật & đóng gói nộp Google Drive (Mục 9 báo cáo ACL)"),
        code_cell(
            """
# Cell 12: Kiểm tra KHÔNG dính .env / API key trước khi nén zip nộp bài
import zipfile, os
from pathlib import Path

assert not Path('.env').exists(), 'CẢNH BÁO: phát hiện file .env — hãy xóa hoặc không nén vào gói nộp!'
forbidden_hits = []
for p in Path('.').rglob('*'):
    if p.is_file() and p.suffix in ('.py', '.yaml', '.json', '.md') and 'cache' not in str(p):
        txt = p.read_text(encoding='utf-8', errors='ignore')
        if 'AIza' in txt or 'sk-' in txt:
            forbidden_hits.append(str(p))
print('API key leak scan hits:', forbidden_hits)

zip_out = DRIVE_ROOT / 'thuyhu_irag_submission.zip'
with zipfile.ZipFile(zip_out, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in Path('.').rglob('*'):
        if p.is_file() and '.env' not in p.name and '__pycache__' not in str(p) and 'llm_cache' not in str(p):
            zf.write(p, arcname=str(Path('thuyhu_irag') / p))
print(f'Đã đóng gói sạch tại: {zip_out} ({zip_out.stat().st_size / 1e6:.2f} MB)')
            """
        ),
    ]

    # ------------------------------------------------------------------
    # Notebook 2: Standalone Analysis, Cohen's Kappa & ACL Plots (TV4)
    # ------------------------------------------------------------------
    nb2_cells = [
        md_cell(
            """
# 📊 Thủy Hử iRAG — Analysis, Agreement & ACL Plots Notebook (TV4)

Notebook độc lập để phân tích định lượng/định tính, tính **Cohen's Kappa** giữa người và LLM-as-a-Judge, xem bảng LaTeX và biểu đồ PDF chuẩn ACL Short Paper sau khi đã chạy xong thực nghiệm.
            """
        ),
        code_cell(
            """
from google.colab import drive
drive.mount('/content/drive')

import os, json
from pathlib import Path

PROJECT_DIR = Path('/content/drive/MyDrive/thuyhu_project/thuyhu_irag')
os.chdir(PROJECT_DIR)
!ls -la results/
            """
        ),
        code_cell(
            """
# Cell 2: Tính lại metrics, bảng LaTeX & 3 biểu đồ PDF (sau khi TV1-TV4 điền xong error_category!)
QA_INPUT = 'data/qa/sample_10.jsonl'  # 👉 đổi sang data/qa/qa_test.jsonl

!python src/metrics.py --results "results/*.jsonl" --qa "{QA_INPUT}" --aliases data/aliases.json --out results/metrics_summary.json
!python src/export_tables.py --metrics results/metrics_summary.json --error_csv results/error_cases_m1.csv --out_dir results
            """
        ),
        code_cell(
            """
# Cell 3: Tính độ đồng thuận giữa người và LLM-as-a-Judge (Cohen's Kappa)
!python src/llm_judge.py \
    --results results/m1_irag_full.jsonl \
    --out results/judge_m1.jsonl \
    --compute_agreement results/human_eval_sheet.csv
            """
        ),
        code_cell(
            """
# Cell 4: Xem bảng kết quả chính & phân tách theo hop_type
import pandas as pd, json
summary = json.loads(Path('results/metrics_summary.json').read_text(encoding='utf-8'))
rows = []
for exp, data in summary.items():
    o = data['overall']
    rows.append({'exp': exp, **{k: o.get(k) for k in ['n','em','f1','chunk_recall','triplet_recall','avg_tokens','avg_hops','avg_latency_s']}})
df_main = pd.DataFrame(rows)
display(df_main)

print('\\n--- main_results.tex ---')
print(Path('results/tables/main_results.tex').read_text(encoding='utf-8'))
print('--- ablation_results.tex ---')
print(Path('results/tables/ablation_results.tex').read_text(encoding='utf-8'))
            """
        ),
        code_cell(
            """
# Cell 5: Xem nhanh Case Study Pairs (B1 sai M1 đúng vs M1 sai B1 đúng)
import pandas as pd
from pathlib import Path
cp = Path('results/case_study_pairs.csv')
if cp.exists():
    df_cases = pd.read_csv(cp)
    print(df_cases['pair_type'].value_counts())
    display(df_cases.head(10))
else:
    print('Chưa có results/case_study_pairs.csv')
            """
        ),
    ]

    nb1_path = out_dir / "01_ThuyHu_iRAG_Colab_EndToEnd.ipynb"
    nb2_path = out_dir / "02_Analysis_Plots_Colab.ipynb"
    nb1_path.write_text(json.dumps(build_notebook(nb1_cells), ensure_ascii=False, indent=2), encoding="utf-8")
    nb2_path.write_text(json.dumps(build_notebook(nb2_cells), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {nb1_path} and {nb2_path}")


if __name__ == "__main__":
    main()
