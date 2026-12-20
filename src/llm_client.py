"""Unified LLM client with SHA-256 disk caching, retries, and Colab T4 / API / Mock backends.

Supported backends:
  - hf_local:      HuggingFace transformers with optional 4-bit NF4 quantization (Colab T4 ready)
  - openai_compat: OpenAI, DeepSeek, OpenRouter, Groq, vLLM, etc.
  - gemini:        Google Gemini via google-genai SDK
  - mock:          Deterministic offline mock LLM for smoke testing (no GPU or API key required)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from constants import VALID_RELATIONS
from utils import estimate_tokens, extract_mentioned_hois

load_dotenv()


class LLMClient:
    """Unified wrapper returning {text, prompt_tokens, completion_tokens, latency_s, cached}."""

    def __init__(
        self,
        backend: str = "hf_local",
        model: str = "Qwen/Qwen2.5-7B-Instruct",
        temperature: float = 0.0,
        max_new_tokens: int = 384,
        cache_dir: str | Path = "data/cache/llm_cache",
        use_cache: bool = True,
        max_retries: int = 4,
        base_url: str | None = None,
        load_in_4bit: bool = True,
    ) -> None:
        self.backend = backend.lower().strip()
        self.model = model
        self.temperature = float(temperature)
        self.max_new_tokens = int(max_new_tokens)
        self.cache_dir = Path(cache_dir)
        self.use_cache = bool(use_cache)
        self.max_retries = int(max_retries)
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL") or None
        self.load_in_4bit = bool(load_in_4bit)

        self._hf_model = None
        self._hf_tokenizer = None
        self._openai_client = None
        self._gemini_client = None

        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, system_prompt: str, user_prompt: str, max_new_tokens: int) -> Path:
        payload = json.dumps(
            {
                "backend": self.backend,
                "model": self.model,
                "temperature": self.temperature,
                "max_new_tokens": max_new_tokens,
                "system": system_prompt,
                "user": user_prompt,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self.cache_dir / digest[:2] / f"{digest}.json"

    def generate(
        self,
        user_prompt: str,
        system_prompt: str = "Bạn là trợ lý phân tích văn học cổ điển chính xác và trung thực.",
        max_new_tokens: int | None = None,
    ) -> dict[str, Any]:
        mnt = int(max_new_tokens or self.max_new_tokens)
        if self.use_cache and self.backend != "mock":
            cpath = self._cache_path(system_prompt, user_prompt, mnt)
            if cpath.exists():
                data = json.loads(cpath.read_text(encoding="utf-8"))
                data["cached"] = True
                data["latency_s"] = 0.0
                return data

        t0 = time.perf_counter()
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                if self.backend == "mock":
                    res = self._call_mock(system_prompt, user_prompt)
                elif self.backend == "hf_local":
                    res = self._call_hf_local(system_prompt, user_prompt, mnt)
                elif self.backend in ("openai_compat", "openai", "deepseek", "openrouter"):
                    res = self._call_openai_compat(system_prompt, user_prompt, mnt)
                elif self.backend == "gemini":
                    res = self._call_gemini(system_prompt, user_prompt, mnt)
                else:
                    raise ValueError(f"Unsupported LLM backend: {self.backend!r}")
                break
            except Exception as exc:
                last_err = exc
                if self.backend in ("mock", "hf_local") or attempt == self.max_retries - 1:
                    raise
                sleep_s = min(30.0, 2.0 ** (attempt + 1))
                time.sleep(sleep_s)
        else:  # pragma: no cover
            raise RuntimeError(f"LLM failed after {self.max_retries} attempts: {last_err}")

        elapsed = round(time.perf_counter() - t0, 4)
        out = {
            "text": res["text"].strip(),
            "prompt_tokens": int(res.get("prompt_tokens", estimate_tokens(system_prompt + " " + user_prompt))),
            "completion_tokens": int(res.get("completion_tokens", estimate_tokens(res["text"]))),
            "latency_s": elapsed,
            "cached": False,
        }
        if self.use_cache and self.backend != "mock":
            cpath = self._cache_path(system_prompt, user_prompt, mnt)
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        return out

    # ------------------------------------------------------------------
    # Backend 1: HuggingFace local (Google Colab T4 4-bit NF4)
    # ------------------------------------------------------------------
    def _ensure_hf_loaded(self) -> None:
        if self._hf_model is not None and self._hf_tokenizer is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        hf_token = os.getenv("HF_TOKEN") or None
        if not hf_token:
            os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        self._hf_tokenizer = AutoTokenizer.from_pretrained(self.model, token=hf_token, trust_remote_code=True)
        if self._hf_tokenizer.pad_token_id is None:
            self._hf_tokenizer.pad_token = self._hf_tokenizer.eos_token

        kwargs: dict[str, Any] = {
            "device_map": "auto",
            "token": hf_token,
            "trust_remote_code": True,
        }
        if self.load_in_4bit and torch.cuda.is_available():
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

        self._hf_model = AutoModelForCausalLM.from_pretrained(self.model, **kwargs)
        self._hf_model.eval()

    def unload(self) -> None:
        """Free GPU VRAM if switching between HF models."""
        if self._hf_model is not None:
            del self._hf_model
            self._hf_model = None
        if self._hf_tokenizer is not None:
            del self._hf_tokenizer
            self._hf_tokenizer = None
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _call_hf_local(self, system_prompt: str, user_prompt: str, max_new_tokens: int) -> dict[str, Any]:
        import torch

        self._ensure_hf_loaded()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        rendered = self._hf_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._hf_tokenizer(rendered, return_tensors="pt").to(self._hf_model.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self._hf_tokenizer.pad_token_id,
            "eos_token_id": self._hf_tokenizer.eos_token_id,
        }
        if self.temperature > 0.0:
            gen_kwargs.update({"do_sample": True, "temperature": self.temperature, "top_p": 0.9})
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            output_ids = self._hf_model.generate(**inputs, **gen_kwargs)

        new_ids = output_ids[0][prompt_tokens:]
        text = self._hf_tokenizer.decode(new_ids, skip_special_tokens=True)
        return {
            "text": text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": int(new_ids.shape[0]),
        }

    # ------------------------------------------------------------------
    # Backend 2: OpenAI-compatible API (OpenAI / DeepSeek / OpenRouter)
    # ------------------------------------------------------------------
    def _call_openai_compat(self, system_prompt: str, user_prompt: str, max_new_tokens: int) -> dict[str, Any]:
        if self._openai_client is None:
            from openai import OpenAI

            if self.backend == "deepseek":
                api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
                base_url = self.base_url or "https://api.deepseek.com"
            elif self.backend == "openrouter":
                api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
                base_url = self.base_url or "https://openrouter.ai/api/v1"
            else:
                api_key = os.getenv("OPENAI_API_KEY")
                base_url = self.base_url
            if not api_key:
                raise RuntimeError(f"Missing API key for backend={self.backend!r}. Check .env.")
            self._openai_client = OpenAI(api_key=api_key, base_url=base_url)

        resp = self._openai_client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=max_new_tokens,
        )
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        return {
            "text": text,
            "prompt_tokens": getattr(usage, "prompt_tokens", estimate_tokens(system_prompt + user_prompt)),
            "completion_tokens": getattr(usage, "completion_tokens", estimate_tokens(text)),
        }

    # ------------------------------------------------------------------
    # Backend 3: Google Gemini (google-genai SDK)
    # ------------------------------------------------------------------
    def _call_gemini(self, system_prompt: str, user_prompt: str, max_new_tokens: int) -> dict[str, Any]:
        if self._gemini_client is None:
            from google import genai

            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError("Missing GEMINI_API_KEY / GOOGLE_API_KEY. Check .env.")
            self._gemini_client = genai.Client(api_key=api_key)

        from google.genai import types

        cfg = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self.temperature,
            max_output_tokens=max_new_tokens,
        )
        resp = self._gemini_client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=cfg,
        )
        text = resp.text or ""
        usage = getattr(resp, "usage_metadata", None)
        p_tok = getattr(usage, "prompt_token_count", None) if usage else None
        c_tok = getattr(usage, "candidates_token_count", None) if usage else None
        return {
            "text": text,
            "prompt_tokens": p_tok if p_tok is not None else estimate_tokens(system_prompt + user_prompt),
            "completion_tokens": c_tok if c_tok is not None else estimate_tokens(text),
        }

    # ------------------------------------------------------------------
    # Backend 4: Deterministic offline MockLLM for smoke tests
    # ------------------------------------------------------------------
    def _call_mock(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        sp_low = system_prompt.lower()
        up = user_prompt

        # Task 1: KG Triplet Extraction
        if "triplet_extractor" in sp_low or "chỉ trả về json array" in sp_low:
            text = self._mock_extract_triplets(up)
        # Task 2: ICI Integration step
        elif "ici_integrator" in sp_low or "đánh giá bằng chứng triplet" in sp_low:
            text = self._mock_ici_integrate(up)
        # Task 3: LLM-as-a-Judge
        elif "ragas_judge" in sp_low or "context_precision" in up:
            text = self._mock_judge(up)
        # Task 4: Answer generation (B0 / B1 / B2 / M1)
        else:
            text = self._mock_answer(up)

        return {
            "text": text,
            "prompt_tokens": estimate_tokens(system_prompt + " " + user_prompt),
            "completion_tokens": estimate_tokens(text),
        }

    def _mock_extract_triplets(self, prompt: str) -> str:
        known_entities = [
            "Tống Giang", "Tống Công Minh", "Cập Thời Vũ",
            "Ngô Dụng", "Trí Đa Tinh", "Tiều Cái", "Lý Quỳ", "Hắc Toàn Phong",
            "Đới Tung", "Công Tôn Thắng", "Lâm Xung", "Hoa Vinh", "Lư Tuấn Nghĩa",
            "Ngọc Kỳ Lân", "Yến Thanh", "Trương Thuận", "Thạch Tú", "Dương Hùng",
            "Thời Thiên", "Sài Tiến", "Hô Diên Chước", "Quan Thắng", "Từ Ninh",
            "Tôn Lập", "Sách Siêu", "Đổng Bình", "Trương Thanh", "Hoàng Văn Bính",
            "Cao Liêm", "Sử Văn Cung", "Lương Trung Thư", "Lý Ứng", "Đỗ Hưng",
            "Hổ Tam Nương", "Chúc Triều Phụng", "Chúc Bưu", "La Chân Nhân",
            "Lương Sơn Bạc", "Chúc Gia Trang", "Tăng Đầu Thị", "Đại Danh Phủ",
            "Giang Châu", "Cao Đường Châu", "Vô Vi Quán", "Đông Bình Phủ", "Đông Xương Phủ",
            "Kim Sa Độ", "Thúy Vân Lâu", "Thanh Châu", "Lăng Châu",
        ]
        hoi_m = re.search(r"HỒI:\s*(\d+)", prompt)
        hoi = int(hoi_m.group(1)) if hoi_m else 39
        main_m = re.search(r"ĐOẠN VĂN CHÍNH:\s*([\s\S]*?)(?:\n===|$)", prompt)
        main_text = main_m.group(1) if main_m else prompt

        found = [e for e in known_entities if e in main_text]
        triplets: list[dict[str, Any]] = []
        if len(found) >= 2:
            for i in range(min(len(found) - 1, 5)):
                h, t = found[i], found[i + 1]
                rel = "lien_minh_voi"
                if any(k in main_text.lower() for k in ("bắt", "giết", "đánh chết", "chém")):
                    rel = "phan_boi_hoac_giet_bat"
                elif any(k in main_text.lower() for k in ("sai ", "cử ", "lệnh")):
                    rel = "sai_su_hoac_giao_nhiem_vu"
                elif any(k in main_text.lower() for k in ("mưu", "kế", "lừa", "giả")):
                    rel = "dung_ke_voi"
                elif any(k in main_text.lower() for k in ("cứu", "thu nạp", "chiêu hàng")):
                    rel = "cuu_giup_hoac_thu_nap"
                elif any(k in t for k in ("Trang", "Châu", "Phủ", "Quán", "Độ", "Lâu", "Thị")):
                    rel = "dien_ra_tai"
                elif t == "Lương Sơn Bạc":
                    rel = "thuoc_the_luc"
                triplets.append(
                    {
                        "head": h,
                        "relation": rel if rel in VALID_RELATIONS else "xuat_hien_trong_hoi",
                        "tail": t,
                        "qualifiers": {"hoi": hoi, "the_luc": "Lương Sơn Bạc" if "Lương Sơn" in main_text else "", "giai_doan": f"hoi_{hoi}"},
                        "confidence": 0.85,
                    }
                )
        elif found:
            triplets.append(
                {
                    "head": found[0],
                    "relation": "xuat_hien_trong_hoi",
                    "tail": f"Hồi {hoi}",
                    "qualifiers": {"hoi": hoi, "the_luc": "", "giai_doan": f"hoi_{hoi}"},
                    "confidence": 0.8,
                }
            )
        # Emit one intentional raw/alias/drift item in mock mode so refiner tests are meaningful
        if found and hoi in (39, 40):
            triplets.append(
                {
                    "head": "Cập Thời Vũ",
                    "relation": "thuoc_nuoc",
                    "tail": "Lương Sơn",
                    "qualifiers": {"hoi": hoi, "the_luc": "Lương Sơn", "giai_doan": f"hoi_{hoi}"},
                    "confidence": 0.78,
                }
            )
        return json.dumps(triplets, ensure_ascii=False)

    def _mock_ici_integrate(self, prompt: str) -> str:
        tids = re.findall(r"\[(h\d+_t\d+)\]", prompt)
        selected = tids[: min(4, len(tids))]
        hop_m = re.search(r"BƯỚC HIỆN TẠI:\s*(\d+)\s*/\s*(\d+)", prompt)
        cur_hop = int(hop_m.group(1)) if hop_m else 1
        max_hops = int(hop_m.group(2)) if hop_m else 2
        q_m = re.search(r"CÂU HỎI GỐC:\s*(.+)", prompt)
        orig_q = q_m.group(1).strip() if q_m else ""
        # Early stop on hop 1 only if prompt explicitly mentions 2-hop marker is resolved or >= 4 tids and question asks single chapter
        hois = extract_mentioned_hois(orig_q)
        sufficient = (cur_hop >= max_hops) or (len(hois) <= 1 and len(selected) >= 3)
        sub_query = "" if sufficient else f"Tìm mắt xích tiếp theo liên quan đến: {orig_q[:90]}"
        return json.dumps(
            {
                "selected_triplet_ids": selected,
                "sufficient": sufficient,
                "sub_query": sub_query,
                "reason": "Mock integration decision",
            },
            ensure_ascii=False,
        )

    def _mock_judge(self, prompt: str) -> str:
        ctx_m = re.search(r"NGỮ CẢNH:\s*([\s\S]*?)\nCÂU TRẢ LỜI:", prompt)
        ans_m = re.search(r"CÂU TRẢ LỜI:\s*([\s\S]*?)\nĐÁP ÁN CHUẨN:", prompt)
        gold_m = re.search(r"ĐÁP ÁN CHUẨN:\s*([\s\S]*?)(?:\nYÊU CẦU|$)", prompt)
        ctx = (ctx_m.group(1) if ctx_m else "").lower()
        ans = (ans_m.group(1) if ans_m else "").lower()
        gold = (gold_m.group(1) if gold_m else "").lower()
        g_toks = {w for w in re.findall(r"\w+", gold) if len(w) > 2}
        c_toks = set(re.findall(r"\w+", ctx))
        a_toks = set(re.findall(r"\w+", ans))
        c_rec = len(g_toks & c_toks) / len(g_toks) if g_toks else 0.5
        faith = len(a_toks & c_toks) / max(1, len(a_toks)) if ctx.strip() else 0.0
        c_prec = min(1.0, c_rec + 0.1) if ctx.strip() else 0.0
        return json.dumps(
            {
                "context_precision": round(min(1.0, c_prec), 3),
                "context_recall": round(min(1.0, c_rec), 3),
                "faithfulness": round(min(1.0, faith), 3),
                "judge_reason": "Mock token-overlap evaluation against retrieved context.",
            },
            ensure_ascii=False,
        )

    def _mock_answer(self, prompt: str) -> str:
        if "không có ngữ cảnh" in prompt.lower():
            return "Không đủ thông tin từ ngữ cảnh để trả lời chắc chắn."
        cids = re.findall(r"\[(h\d+_c\d+)\]", prompt)
        unique_cids = list(dict.fromkeys(cids))[:3]
        # Extract one concise relevant sentence from provided chunks matching query terms
        q_m = re.search(r"CÂU HỎI:\s*(.+)", prompt)
        q_words = set(re.findall(r"\w+", (q_m.group(1) if q_m else "").lower()))
        body_lines = [l.strip() for l in prompt.splitlines() if len(l.strip()) > 30 and not l.startswith("CÂU HỎI")]
        best_line = ""
        best_overlap = -1
        for line in body_lines:
            ov = len(q_words & set(re.findall(r"\w+", line.lower())))
            if ov > best_overlap:
                best_overlap = ov
                best_line = line
        snippet = best_line[:180] if best_line else "Dựa trên ngữ cảnh được cung cấp."
        cite = ", ".join(unique_cids) if unique_cids else "none"
        return f"{snippet} (Nguồn: {cite})"
