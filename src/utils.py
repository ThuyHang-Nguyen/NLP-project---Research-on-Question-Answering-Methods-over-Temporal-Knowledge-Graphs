"""Shared I/O, YAML config loading, Vietnamese normalization, and JSON extraction utilities."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

_UNDERTHESEA_TOKENIZE = None
_UNDERTHESEA_TRIED = False


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path | str, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path | str, row: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_yaml_config(config_path: Path | str) -> dict[str, Any]:
    if yaml is None:
        raise ImportError("PyYAML is required to load config files. Install with: pip install pyyaml")
    p = Path(config_path)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    base_name = cfg.pop("base", None)
    if base_name:
        base_path = p.parent / base_name
        base_cfg = load_yaml_config(base_path)
        merged = {**base_cfg, **cfg}
        return merged
    return cfg


def normalize_vn(text: str) -> str:
    """Normalize Vietnamese text for EM/F1 comparison and alias matching."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text)).lower()
    # Common Sino-Vietnamese spelling variants found in classical translations
    s = s.replace("oà", "òa").replace("oá", "óa").replace("oả", "ỏa").replace("oã", "õa").replace("oạ", "ọa")
    s = s.replace("uỳ", "ùy").replace("uý", "úy").replace("uỷ", "ủy").replace("uỹ", "ũy").replace("uỵ", "ụy")
    s = s.replace("qui", "quy").replace("sái", "sái").replace("hỗ gia", "hổ gia")
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokenize_vn(text: str, use_underthesea: bool = False) -> list[str]:
    """Consistent Vietnamese tokenizer used identically across retrieval, EM/F1, and BM25."""
    global _UNDERTHESEA_TOKENIZE, _UNDERTHESEA_TRIED
    norm = normalize_vn(text)
    if not norm:
        return []
    if use_underthesea:
        if not _UNDERTHESEA_TRIED:
            _UNDERTHESEA_TRIED = True
            try:
                from underthesea import word_tokenize as _wt  # type: ignore

                _UNDERTHESEA_TOKENIZE = _wt
            except Exception:
                _UNDERTHESEA_TOKENIZE = None
        if _UNDERTHESEA_TOKENIZE is not None:
            try:
                toks = _UNDERTHESEA_TOKENIZE(norm, format="text").split()
                return [t for t in toks if t]
            except Exception:
                pass
    return norm.split()


def estimate_tokens(text: str) -> int:
    """Approximate token count for Vietnamese/mixed text (~1.35 tokens per whitespace word)."""
    if not text:
        return 0
    return int(len(text.split()) * 1.35) + 1


def extract_json_payload(raw_text: str, expect: str = "any") -> Any:
    """Extract and lightly repair JSON array/object from LLM text output."""
    if not raw_text:
        raise ValueError("Empty LLM response")
    text = raw_text.strip()
    # Strip markdown code fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    candidates: list[str] = [text]
    if expect in ("array", "any"):
        s, e = text.find("["), text.rfind("]")
        if s != -1 and e > s:
            candidates.append(text[s : e + 1])
    if expect in ("object", "any"):
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e > s:
            candidates.append(text[s : e + 1])

    last_err: Exception | None = None
    for cand in candidates:
        for variant in (cand, re.sub(r",\s*([\]}])", r"\1", cand)):
            try:
                parsed = json.loads(variant)
                if expect == "array" and not isinstance(parsed, list):
                    continue
                if expect == "object" and not isinstance(parsed, dict):
                    continue
                return parsed
            except Exception as exc:
                last_err = exc

    # Salvage complete {...} objects from a truncated JSON array (e.g., hit max_new_tokens)
    if expect == "array":
        arr_start = text.find("[")
        if arr_start != -1:
            body = text[arr_start:]
            # Trim after last complete object closing brace
            last_brace = body.rfind("}")
            while last_brace > 0:
                repaired = re.sub(r",\s*$", "", body[: last_brace + 1]) + "]"
                try:
                    parsed = json.loads(repaired)
                    if isinstance(parsed, list) and parsed:
                        return parsed
                except Exception:
                    pass
                last_brace = body.rfind("}", 0, last_brace)

    raise ValueError(f"Could not parse valid JSON ({expect}) from LLM output: {last_err}")


def load_alias_map(aliases_path: Path | str) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Load aliases.json and return (normalized_alias -> canonical, raw_entries)."""
    p = Path(aliases_path)
    if not p.exists():
        return {}, []
    entries = json.loads(p.read_text(encoding="utf-8"))
    alias_to_canonical: dict[str, str] = {}
    for entry in entries:
        canon = entry["canonical"].strip()
        alias_to_canonical[normalize_vn(canon)] = canon
        for alias in entry.get("aliases", []):
            norm_a = normalize_vn(alias)
            if norm_a:
                alias_to_canonical[norm_a] = canon
        han_name = entry.get("han_name", "").strip()
        if han_name:
            alias_to_canonical[han_name] = canon
    return alias_to_canonical, entries


def resolve_entity(name: str, alias_map: dict[str, str], use_aliases: bool = True) -> str:
    """Resolve an entity surface form to its canonical name when use_aliases=True."""
    cleaned = unicodedata.normalize("NFC", (name or "")).strip()
    if not cleaned or not use_aliases or not alias_map:
        return cleaned
    norm = normalize_vn(cleaned)
    if norm in alias_map:
        return alias_to_canonical_lookup(norm, alias_map)
    if cleaned in alias_map:
        return alias_map[cleaned]
    return cleaned


def alias_to_canonical_lookup(norm: str, alias_map: dict[str, str]) -> str:
    return alias_map[norm]


def extract_mentioned_hois(text: str) -> list[int]:
    """Extract explicit chapter references like 'Hồi 39', 'hồi 45-49', 'Hồi 60'."""
    hois: set[int] = set()
    for m in re.finditer(r"hồi\s+(\d{1,2})(?:\s*[-–]\s*(\d{1,2}))?", text or "", flags=re.IGNORECASE):
        start = int(m.group(1))
        if m.group(2):
            end = int(m.group(2))
            for h in range(min(start, end), max(start, end) + 1):
                if 1 <= h <= 70:
                    hois.add(h)
        elif 1 <= start <= 70:
            hois.add(start)
    return sorted(hois)
