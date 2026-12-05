# -*- coding: utf-8 -*-
"""NOT_DECLARED: câu hỏi nhắm một chất, nhóm chức năng hoặc dị nguyên trong KB mà nhãn không kê khai.

"Không tìm thấy" khác "an toàn": nhãn chỉ không ghi đối tượng được hỏi, chưa chứng minh gì về sản phẩm.
Bộ đánh giá v1.2 gán các câu này CAUTION (label_v5 = NOT_DECLARED, quy tắc R1 trong
scripts_research/apply_label_rules.py).

Module này tổng quát hóa theo dữ liệu cơ sở tri thức (KB-driven):
  1. Nhóm nguy cơ chuyên biệt từ `knowledge_base/label_absence_families.json` (NSS, ASPARTAME, PHOSPHATE, MCCANN, CAFFEINE).
  2. Toàn bộ 400 phụ gia và các nhóm chức năng phụ gia tự động trích từ `additive_registry.json` + `additives_standard.json`.
  3. Toàn bộ 21 nhóm dị nguyên từ `allergen_groups.json`.
"""
from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from modules.additive_linker import link_additive_mentions, normalize_text

KB_DIR = Path(__file__).resolve().parents[1] / "knowledge_base"
DEFAULT_FAMILIES_PATH = KB_DIR / "label_absence_families.json"
DEFAULT_REGISTRY_PATH = KB_DIR / "additive_registry.json"
DEFAULT_STANDARD_PATH = KB_DIR / "additives_standard.json"
DEFAULT_ALLERGENS_PATH = KB_DIR / "allergen_groups.json"

_QUOTED = re.compile(r"""(['"“”‘’]).*?\1""", re.S)
_CODE_BASE = re.compile(r"\d+")

# Mẫu câu hỏi kiểm tra sự hiện diện/kê khai trên nhãn (phân biệt với câu hỏi kiến thức chung kiểu "INS 330 có an toàn không?")
_PRESENCE_Q = re.compile(
    r"có\s+(?:chứa|dùng|sử\s+dụng|mặt|kê\s+khai|ghi|thành\s+phần)|"
    r"nhãn\s+có|thành\s+phần\s+có|trong\s+thành\s+phần\s+có",
    re.I,
)
_ALLERGEN_INTENT_Q = re.compile(r"dị\s*ứng|dị\s*nguyên|allerg|nên\s+tránh|phải\s+kiêng", re.I)


def _fold_nfc(text: object) -> str:
    return unicodedata.normalize("NFC", str(text or "")).casefold()


def _strip_product_quotes(question: str) -> str:
    return _QUOTED.sub(" ", str(question or ""))


@lru_cache(maxsize=2)
def _load_config(path: str | Path = DEFAULT_FAMILIES_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _family_bases(key: str) -> set[str]:
    for entry in _load_config().get("families", []):
        if entry.get("key") == key:
            return set(entry.get("ins_bases") or [])
    return set()


@lru_cache(maxsize=1)
def _compiled_families() -> list[tuple[str, re.Pattern, set[str], re.Pattern]]:
    out = []
    for entry in _load_config().get("families", []):
        out.append((
            entry["key"],
            re.compile(entry["question_pattern"], re.I),
            set(entry.get("ins_bases") or []),
            re.compile(entry["label_pattern"], re.I),
        ))
    return out


def _base(code: str) -> str:
    m = _CODE_BASE.search(str(code or ""))
    return m.group(0) if m else ""


@lru_cache(maxsize=1)
def _kb_additive_index() -> tuple[dict[str, set[str]], list[tuple[str, str, set[str], set[str]]]]:
    """Dựng tự động từ KB (400 mã registry + additives_standard):
      - by_base: mã INS gốc -> tập tên/đồng nghĩa đã chuẩn hóa để dò trên nhãn
      - functional_groups: danh sách (key, cụm tên nhóm chức năng chuẩn hóa, tập mã INS gốc, tập tên/đồng nghĩa)
    """
    by_base: dict[str, set[str]] = {}
    func_bases: dict[str, set[str]] = {}
    func_aliases: dict[str, set[str]] = {}
    func_display: dict[str, str] = {}

    records = []
    for path in (DEFAULT_REGISTRY_PATH, DEFAULT_STANDARD_PATH):
        if path.is_file():
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    records.extend(data)

    for rec in records:
        b = _base(rec.get("ins_code") or rec.get("ins_key") or "")
        raw_names = []
        for field in ("canonical_name", "canonical_name_vi", "canonical_name_en"):
            if rec.get(field):
                raw_names.append(str(rec[field]))
        for field in ("aliases", "common_names", "synonyms"):
            val = rec.get(field)
            if isinstance(val, list):
                raw_names.extend(str(x) for x in val if x)
            elif isinstance(val, str) and val.strip():
                raw_names.extend(p.strip() for p in re.split(r"[;,]", val) if p.strip())

        norm_names = {normalize_text(n) for n in raw_names if len(normalize_text(n)) >= 4}
        if b:
            by_base.setdefault(b, set()).update(norm_names)

        func_str = str(rec.get("function") or "")
        # Tách các nhóm chức năng tiếng Việt từ trường `function` của KB (bỏ phần tiếng Anh trong ngoặc)
        func_clean = re.sub(r"\([^)]*\)", "", func_str)
        for part in re.split(r"[,;/]", func_clean):
            term = _fold_nfc(part).strip()
            norm_term = normalize_text(term)
            if not norm_term or len(norm_term) < 6:
                continue
            if not (norm_term.startswith("chat ") or norm_term.startswith("pham mau")):
                continue
            func_display.setdefault(norm_term, term)
            if b:
                func_bases.setdefault(norm_term, set()).add(b)
            func_aliases.setdefault(norm_term, set()).update(norm_names)

    # Sắp xếp cụm chức năng dài trước (vd "chất tạo ngọt tổng hợp" trước "chất tạo ngọt")
    functional_groups = [
        (f"KB_FUNC:{func_display[nt].upper()}", nt, func_bases.get(nt, set()), func_aliases.get(nt, set()))
        for nt in sorted(func_display, key=len, reverse=True)
    ]
    return by_base, functional_groups


@lru_cache(maxsize=1)
def _kb_allergen_index() -> list[tuple[str, list[str]]]:
    """Nạp tự động các nhóm dị nguyên đang bật sàng lọc từ `knowledge_base/allergen_groups.json`."""
    if not DEFAULT_ALLERGENS_PATH.is_file():
        return []
    with open(DEFAULT_ALLERGENS_PATH, encoding="utf-8") as f:
        groups = json.load(f)
    out = []
    for g in groups if isinstance(groups, list) else []:
        if not g.get("enabled_for_allergen_screening", True):
            continue
        gid = str(g.get("id") or "").strip().upper()
        kws = [normalize_text(k) for k in (g.get("keywords") or []) if normalize_text(k)]
        if gid and kws:
            out.append((gid, sorted(set(kws), key=len, reverse=True)))
    return out


def _has_norm_term(norm_haystack: str, norm_term: str) -> bool:
    if not norm_haystack or not norm_term:
        return False
    return bool(re.search(r"(?<![a-z0-9])" + re.escape(norm_term) + r"(?![a-z0-9])", norm_haystack))


NSS_BASES = _family_bases("NSS")
PHOS_BASES = _family_bases("PHOSPHATE")
MCCANN_BASES = _family_bases("MCCANN")
ASPARTAME_BASES = _family_bases("ASPARTAME")
FLAGGED_BASES = set(_load_config().get("flagged_bases") or [])
_PERMISSION_Q = re.compile(_load_config().get("permission_question_pattern", ""), re.I)


def question_family(question: str):
    """Nhóm chất chuyên biệt mà câu hỏi nhắm tới (None nếu không thuộc danh mục chuyên biệt)."""
    q = str(question or "")
    for key, pat, bases, name_pat in _compiled_families():
        if pat.search(q):
            return key, bases, name_pat
    return None


def _declared_bases(linked_results, all_mentions):
    found = set()
    for item in linked_results or []:
        b = _base((item.get("matched_entity") or {}).get("ins_code"))
        if b:
            found.add(b)
    texts = [str(i.get("raw_mention", "")) for i in (linked_results or [])]
    texts += [str(m.get("raw_mention", m.get("text", ""))) if isinstance(m, dict) else str(m) for m in (all_mentions or [])]
    blob = " ".join(texts)
    # chỉ mã có tiền tố INS/E: số trần ("110 kcal", "171 mg") không phải mã phụ gia
    for code in re.findall(r"(?<![A-Za-z])(?:INS|E)\s*-?\s*(\d{3,4})", blob, re.I):
        found.add(code)
    return found, blob


def _kb_generalized_absence(question: str, declared: set[str], blob: str) -> dict | None:
    """Tổng quát hóa NOT_DECLARED trên toàn bộ dữ liệu KB khi câu hỏi kiểm tra sự hiện diện trên nhãn."""
    q_clean = _strip_product_quotes(question)
    if _PERMISSION_Q.search(q_clean):
        return None

    is_presence = bool(_PRESENCE_Q.search(q_clean))
    is_allergen_q = bool(_ALLERGEN_INTENT_Q.search(q_clean))
    if not is_presence and not is_allergen_q:
        return None

    norm_q = normalize_text(q_clean)
    norm_blob = normalize_text(blob)
    by_base, functional_groups = _kb_additive_index()

    if is_presence:
        # 1) Câu hỏi nêu đích danh phụ gia cụ thể trong KB (theo mã INS/E hoặc tên/đồng nghĩa)
        q_mentions = link_additive_mentions(q_clean)
        if q_mentions:
            queried_bases = set()
            queried_aliases = set()
            first_code = ""
            for m in q_mentions:
                ent = m.get("matched_entity") or {}
                ins_code = str(ent.get("ins_code") or "").strip()
                b = _base(ins_code)
                if b:
                    if not first_code:
                        first_code = ins_code
                    queried_bases.add(b)
                    queried_aliases.update(by_base.get(b, set()))
                alias_norm = normalize_text(m.get("matched_alias") or "")
                if len(alias_norm) >= 4:
                    queried_aliases.add(alias_norm)

            if queried_bases:
                present = bool(declared & queried_bases) or any(
                    _has_norm_term(norm_blob, al) for al in queried_aliases
                )
                if not present:
                    return {"kind": "not_declared", "family": f"KB_ADDITIVE:{first_code}"}
                return None

        # 2) Câu hỏi nhắm tới một nhóm chức năng phụ gia trong KB (vd: chất bảo quản, chất điều vị, chất nhũ hóa...)
        for fkey, norm_func_term, fbases, faliases in functional_groups:
            if _has_norm_term(norm_q, norm_func_term):
                present = (
                    bool(declared & fbases)
                    or _has_norm_term(norm_blob, norm_func_term)
                    or any(_has_norm_term(norm_blob, al) for al in faliases)
                )
                if not present:
                    return {"kind": "not_declared", "family": fkey}
                return None

    # 3) Câu hỏi kiểm tra dị nguyên trong 21 nhóm của `allergen_groups.json`
    if is_allergen_q:
        matched_groups = []
        for gid, kws in _kb_allergen_index():
            if any(_has_norm_term(norm_q, kw) for kw in kws):
                matched_groups.append((gid, kws))
        if matched_groups:
            any_present = any(
                _has_norm_term(norm_blob, kw)
                for _gid, kws in matched_groups
                for kw in kws
            )
            if not any_present:
                gids = ",".join(gid for gid, _ in matched_groups)
                return {"kind": "not_declared", "family": f"KB_ALLERGEN:{gids}"}

    return None


def assess(question: str, linked_results, all_mentions=None) -> dict | None:
    """Trả {'kind': 'not_declared'|'flagged', 'family': ...} hoặc None.

    not_declared: câu hỏi nhắm một chất / nhóm chất / dị nguyên trong KB mà nhãn KHÔNG kê khai.
    flagged: nhãn kê khai chất thuộc nhóm nguy cơ chuyên biệt, hoặc chất có cảnh báo của cơ quan thẩm quyền (FLAGGED_BASES).
    """
    declared, blob = _declared_bases(linked_results, all_mentions)
    fam = question_family(question)
    if fam:
        key, bases, name_pat = fam
        if declared & bases or name_pat.search(blob):
            return {"kind": "flagged", "family": key}
        return {"kind": "not_declared", "family": key}

    kb_abs = _kb_generalized_absence(question, declared, blob)
    if kb_abs is not None:
        return kb_abs

    if not _PERMISSION_Q.search(str(question or "")) and declared & FLAGGED_BASES:
        return {"kind": "flagged", "family": "FLAGGED_ADDITIVE"}
    return None


def allergen_not_declared(user_allergies) -> bool:
    """Người dùng hỏi một dị nguyên (đã biết ở nhánh gọi: không có khớp trực tiếp, không có PAL)."""
    return bool(user_allergies)
