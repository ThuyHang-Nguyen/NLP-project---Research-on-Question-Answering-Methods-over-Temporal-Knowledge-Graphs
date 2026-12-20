# Thủy Hử Triplet iRAG (`CPR_06`, Hồi 39–70)

Dự án cài đặt hoàn chỉnh pipeline **Triplet iRAG (CIRAG)** cho tiểu thuyết cổ điển ***Thủy Hử*** (dữ liệu song ngữ Hán–Việt **`CPR_06`**, bản 70 hồi Kim Thánh Thán), bám sát yêu cầu của `LM-code_requirements.pdf` và kế hoạch trong `1.docx`.

> **Lưu ý quan trọng về phạm vi hồi:** Bộ dữ liệu `CPR_06` là bản **70 hồi** (`Hoi_001.txt` .. `Hoi_070.txt`, trong đó **Hồi 70 là hồi kết**, không có Hồi 71). Vì vậy pipeline mặc định chạy dải **Hồi 39–70 (32 hồi)**, chia đều 8 hồi/người cho 4 thành viên (TV1: 39–46, TV2: 47–54, TV3: 55–62, TV4: 63–70). Mọi script đều nhận cờ `--hoi_start` / `--hoi_end` để đổi linh hoạt.

## 1. Dữ liệu đã tiền xử lý (`data/`)

- **32 hồi (Hồi 39–70)** trích từ `CPR_06/04_dong_hang/THUY_HU_parallel_v3.tsv` và ánh xạ hồi xác thực 100% qua `ho_so_toan_70_hoi_CPR_06_v2.csv` (4.160/4.160 cặp Hán khớp chính xác tuyệt đối).
- **455 chunks** đồng bộ 100% `chunk_id` giữa bản Việt và bản song ngữ Hán–Việt (trung bình **460,9 từ/chunk**, overlap 1 cặp, kèm `prev_tail` để giải đại từ):
  - `data/chunks/chunks_vi.jsonl` (vi-only)
  - `data/chunks/chunks_bilingual.jsonl` (kèm `text_src` bản Hán Phồn/Giản đối chiếu cho ablation song ngữ)
  - `data/chunks/corpus_stats.json` (thống kê chi tiết từng hồi & shard TV1–TV4)
- **Từ điển chuẩn hóa nhân vật/thế lực/địa danh:** `data/aliases.json` (100+ mục có tên chính, biệt hiệu/tước hiệu/tên gọi cũ, `entity_type`, và `han_name`).
- **Bộ QA mầm đã xác thực với text thật:** `data/qa/sample_10.jsonl` (5 `2-hop-bridge`, 3 `3-hop-bridge`, 2 `comparison`).

| Thành viên | Dải hồi | Số hồi | Số chunk | Số từ tiếng Việt |
|---|---|---:|---:|---:|
| TV1 | Hồi 39–46 | 8 | 128 | 52.287 |
| TV2 | Hồi 47–54 | 8 | 109 | 45.316 |
| TV3 | Hồi 55–62 | 8 | 120 | 49.139 |
| TV4 | Hồi 63–70 | 8 | 98 | 39.651 |
| **Tổng** | **Hồi 39–70** | **32** | **455** | **186.393** |

## 2. Cấu trúc mã nguồn

```text
thuyhu_irag/
├── configs/                # base, b0_norag, b1_denserag, b2_oneshot_triplet, m1_irag_full, abl_*
├── data/
│   ├── chapters/           # hoi_39.jsonl ... hoi_70.jsonl
│   ├── chunks/             # chunks_vi.jsonl, chunks_bilingual.jsonl, corpus_stats.json
│   ├── qa/                 # sample_10.jsonl (+ nơi đặt draft_tv*.jsonl -> qa_dev/test.jsonl)
│   ├── triplets/           # shard_*.jsonl -> triplets_raw.jsonl, triplets_refined.jsonl
│   └── aliases.json        # Chuẩn hóa tên thật – ngoại hiệu – tước hiệu – địa danh
├── notebooks/
│   ├── 01_ThuyHu_iRAG_Colab_EndToEnd.ipynb   # Notebook chạy 1-click trên Colab T4 / API
│   └── 02_Analysis_Plots_Colab.ipynb         # Notebook phân tích, Cohen's Kappa & PDF plots
├── scripts/
│   ├── validate_dataset.py # Kiểm định schema, chunk_id, trùng lặp, B0 leakage & chia dev/test
│   ├── build_notebooks.py  # Script sinh lại 2 file notebook
│   └── smoke_test.py       # Kiểm thử toàn pipeline offline bằng mock backend
├── src/
│   ├── constants.py        # 12 nhãn relation khóa chặt, INVERSE_RELATION_MAP, ERROR_TAXONOMY
│   ├── utils.py            # I/O JSONL, YAML config, chuẩn hóa/tách từ tiếng Việt, JSON repair
│   ├── prepare_corpus.py   # Tiền xử lý CPR_06 -> chapters/ & chunks/
│   ├── llm_client.py       # Wrapper thống nhất (hf_local 4-bit / gemini / deepseek / openai / mock) + SHA-256 cache
│   ├── kg_builder.py       # Trích xuất triplet offline (coref + 12 nhãn + checkpoint/resume)
│   ├── refiner.py          # Gộp shard, CSV cụm alias, tinh chỉnh 4 bước giữ temporal state
│   ├── kg_store.py         # Hybrid BGE-M3 (+FAISS) + BM25 + RRF + đồ thị thuận/nghịch (r^-1)
│   ├── irag_retriever.py   # Vòng lặp ICI (Construction-Integration), early_stop, cross-tier link
│   ├── generator.py        # Hàm generate_answer() dùng chung + run_irag_query()
│   ├── baselines.py        # B0_NoRAG, B1_DenseRAG, B2_OneShotTriplet
│   ├── run_experiments.py  # Runner ma trận thực nghiệm có resume theo id
│   ├── metrics.py          # EM, Token-F1, Support Chunk Recall/F1, Triplet Recall theo hop_type
│   ├── llm_judge.py        # Ragas-style 3 tiêu chí (strict faithfulness) + phiếu chấm tay & Kappa
│   ├── error_analysis.py   # Xuất error_cases_m1.csv (7 nhãn) & case_study_pairs.csv
│   └── export_tables.py    # Tự động xuất bảng LaTeX ACL & 3 biểu đồ vector .pdf
├── .env.example
├── .gitignore
└── requirements.txt
```

## 3. Chạy trên Google Colab (Khuyến nghị)

1. Upload thư mục `thuyhu_irag/` lên Google Drive tại `MyDrive/thuyhu_project/thuyhu_irag/` (không bắt buộc upload `CPR_06/` nếu chỉ dùng dữ liệu đã xử lý sẵn trong `data/chunks/`).
2. Mở `notebooks/01_ThuyHu_iRAG_Colab_EndToEnd.ipynb` bằng Google Colab → chọn **Runtime → Change runtime type → T4 GPU**.
3. Ở **Cell 3**, chọn:
   - `BACKEND = 'hf_local'` (`Qwen/Qwen2.5-7B-Instruct` lượng tử hóa 4-bit NF4, chạy miễn phí trên T4), **hoặc**
   - `BACKEND = 'gemini'` / `'deepseek'` / `'openrouter'` / `'openai_compat'` (nhập key qua Colab Secrets hoặc `getpass`, tuyệt đối không hardcode vào code).
4. Chạy lần lượt từ Cell 1 → Cell 12. Nếu Colab ngắt kết nối giữa chừng, chạy lại đúng cell đó — `kg_builder.py`, `llm_client.py` cache và `run_experiments.py` đều tự **resume** không làm lại phần đã xong.
5. Cell 12 tự động kiểm tra rò rỉ API key và đóng gói `thuyhu_irag_submission.zip` trên Drive để gắn link vào Mục 9 báo cáo ACL Short Paper.

## 4. Ma trận thực nghiệm & Ablation

- **Main:** `b0_norag`, `b1_denserag`, `b2_oneshot_triplet`, `m1_irag_full`
- **Ablation bắt buộc:** `abl_no_aliases`, `abl_no_inverse`, `abl_max_hops_1`, `abl_max_hops_2`, `abl_max_hops_3`
- **Ablation mở rộng:** `abl_no_refiner`, `abl_bilingual_src`

## 5. Kiểm thử nhanh offline trên máy local

```bash
python scripts/smoke_test.py
```

Chạy kiểm tra toàn bộ pipeline (preprocessing, validation, mock KG extraction, 4-stage refiner, unit assertions cho `r^-1` / `aliases` / `early_stop`, chạy thử toàn bộ configs, metrics, judge + Cohen's Kappa, error analysis, LaTeX tables, 3 biểu đồ PDF, và xác thực JSON/syntax cả 2 notebooks).
