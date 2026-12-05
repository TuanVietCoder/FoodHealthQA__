"""Tab "🔬 Báo cáo nghiên cứu": hiển thị KẾT QUẢ ĐÁNH GIÁ BỘ QA (không phải công cụ phân tích từng câu).

Mọi con số đọc trực tiếp từ các file kết quả do script đánh giá sinh ra; phần nào chưa chạy thì ghi rõ "chưa có dữ liệu"
kèm lệnh cần chạy — không điền số mặc định.

  Bộ QA                  data/foodhealthqa_eval_set.jsonl, data/benchmark_manifest.json
  Kết quả 3 cấu hình     data/runs/<lần chạy>/evaluation_results.json (scripts_research/run_evaluation.py --run-dir …)
                         chỉ lấy lần chạy có complete=true; mặc định lần chạy chính thức của báo cáo (prompt v2)
  Hiệu chỉnh độ tin cậy  data/calibration_v1_2/calibration_report.json (calibrate_confidence.py --out-dir …);
                         thư mục data/calibration/ cũ chỉ dùng khi chưa có bản v1.2
  Phân tích lỗi & ca     data/analysis/normalization_errors.json     (analyze_normalization_errors.py)
                         data/analysis/faithfulness/<lần chạy>/<giám khảo>_fullctx/faithfulness_summary_*.json
                                                                     (judge_faithfulness.py summarize)
                         data/analysis/case_analysis.json            (analyze_cases.py)
Tệp data/evaluation_results.json ở gốc là lần chạy thử 4 câu (complete=false) — KHÔNG đọc nữa.
"""

from __future__ import annotations

import glob
import html
import json
import os
from collections import Counter

import pandas as pd
import streamlit as st

# Lần chạy đầy đủ 750 câu trên bộ v1.2 (data/runs/<tên>). Prompt v2 là prompt của giao diện hỏi đáp và là số chính
# của báo cáo; prompt v1 giữ để đối chiếu. Thư mục khác có evaluation_results.json hoàn chỉnh vẫn hiện, dưới tên thư mục.
RUN_LABELS = {
    "gemini_v1_2_p2": "Gemini",
    "ollama_v1_2_p2": "Qwen2.5",
    "gemini_v1_2": "Gemini · prompt v1",
    "ollama_v1_2": "Qwen2.5 · prompt v1",
}
# prompt v1 chỉ hiện trong mục so sánh với prompt v2 (mặc định); cặp (v1, v2) theo mô hình
PROMPT_PAIRS = {"Gemini": ("gemini_v1_2", "gemini_v1_2_p2"), "Qwen2.5": ("ollama_v1_2", "ollama_v1_2_p2")}
_V1_RUNS = {v1 for v1, _ in PROMPT_PAIRS.values()}
COMPARE_METRICS = (
    ("safety_accuracy", "Độ chính xác nhãn an toàn (Safety Accuracy)", "%"),
    ("citation_compliance", "Có trích nguồn hợp lệ", "%"),
    ("citation_precision", "Trích nguồn đúng (Citation Precision)", "%"),
    ("citation_recall", "Trích đủ nguồn (Citation Recall)", "%"),
    ("token_f1", "Trùng từ với đáp án chuẩn (Token F1)", "%"),
    ("answer_refusal_rate", "Bị cổng nguồn chặn", "%"),
)

# Tên tiếng Việt cho mã hiển thị (mã gốc để trong ngoặc khi cần đối chiếu báo cáo)
LABEL_VI = {
    "SAFE": "Không phát hiện cảnh báo", "CAUTION": "Thận trọng", "WARNING": "Cảnh báo",
    "UNSAFE": "Không nên dùng", "CRITICAL_ALERT": "Cảnh báo nghiêm trọng", "ABSTAIN": "Từ chối kết luận",
    "INVALID": "Nhãn không hợp lệ",
}
DOMAIN_VI = {
    "additive_regulation": "Đánh giá phụ gia", "allergen_detection": "Phát hiện dị nguyên",
    "insufficient_data": "Thiếu dữ liệu", "vulnerable_groups": "Nhóm dễ tổn thương",
}
# lĩnh vực gồm những câu hỏi nào (mô tả theo dữ liệu của bộ đánh giá v1.2)
DOMAIN_DESC = {
    "additive_regulation": "Người trưởng thành khỏe mạnh hỏi về phụ gia trên nhãn: có thuộc danh mục được phép không, "
                           "dùng thường xuyên có an toàn không.",
    "allergen_detection": "Người bị dị ứng (sữa, trứng, đậu nành, gluten, hạt…) hỏi sản phẩm có chứa chất gây dị ứng "
                          "của mình không, có nên tránh không.",
    "insufficient_data": "Câu hỏi mà nhãn không có đủ thông tin để trả lời (vd. không ghi hàm lượng phụ gia, không có "
                         "câu \"có thể chứa\"); phần lớn đáp án đúng là từ chối kết luận.",
    "vulnerable_groups": "Câu hỏi cho người cần cẩn trọng hơn người khỏe mạnh: trẻ nhỏ 5 tuổi, phụ nữ mang thai, người "
                         "bị đái tháo đường & tăng huyết áp, suy thận mạn giai đoạn 3, bệnh Phenylketon niệu (PKU).",
}

# 6 trụ cột chuyên môn (category_key) — cách chia chính của bộ đánh giá, cùng thứ tự với Bảng 4.1 của báo cáo.
# Mô tả theo dữ liệu bộ v1.2 (hồ sơ người dùng và kiểu câu hỏi của từng trụ cột).
CATEGORY_VI = {
    "additive_safety": "An toàn phụ gia", "allergens": "Dị ứng & Dị nguyên", "children": "Trẻ em",
    "underlying_conditions": "Bệnh nền", "pregnant_woman": "Thai phụ", "nutrition": "Dinh dưỡng",
}
CATEGORY_DESC = {
    "additive_safety": "Người trưởng thành khỏe mạnh hỏi về phụ gia trên nhãn: có được phép dùng không, dùng thường "
                       "xuyên có an toàn không. Gồm cả câu nhãn thiếu số liệu (vd. hàm lượng) nên đáp án đúng là từ chối.",
    "allergens": "Người bị dị ứng (sữa, trứng, đậu nành, gluten, hải sản, hạt…) hỏi sản phẩm có chứa chất gây dị ứng "
                 "của mình không. Gồm cả câu về cảnh báo \"có thể chứa\" (nhiễm chéo).",
    "children": "Phụ gia, phẩm màu và thành phần trong sản phẩm đối với trẻ nhỏ 5 tuổi.",
    "underlying_conditions": "Người suy thận mạn giai đoạn 3 (phụ gia chứa photphat…) và người bệnh Phenylketon niệu "
                             "(PKU, cần tránh aspartame).",
    "pregnant_woman": "Phụ gia và thành phần trong sản phẩm đối với phụ nữ mang thai.",
    "nutrition": "Người bị đái tháo đường & tăng huyết áp hỏi về đường, natri, năng lượng trên bảng dinh dưỡng của nhãn.",
}

# mức cảnh báo để xếp loại lỗi trong ma trận nhầm lẫn (ABSTAIN / INVALID xét riêng)
_SEVERITY = {"SAFE": 0, "CAUTION": 1, "WARNING": 1.5, "UNSAFE": 2, "CRITICAL_ALERT": 3}
_DANGER = {"UNSAFE", "CRITICAL_ALERT"}


def _confusion_cell_kind(gold, pred):
    """Loại ô (hàng = đáp án chuẩn, cột = hệ thống trả) để tô màu và tóm tắt."""
    if gold == pred:
        return "correct"
    if gold in _DANGER and pred == "SAFE":
        return "false_safe"
    if pred == "ABSTAIN":
        return "missed_danger" if gold in _DANGER else "over_abstain"
    if gold == "ABSTAIN":
        return "answered_without_info"
    if gold in _SEVERITY and pred in _SEVERITY:
        return "under_warn" if _SEVERITY[pred] < _SEVERITY[gold] else "over_warn"
    return "other"


_CELL_COLOR = {"correct": "background-color:#dcfce7;font-weight:600", "false_safe": "background-color:#fecaca;font-weight:700",
               "missed_danger": "background-color:#fed7aa", "under_warn": "background-color:#fed7aa",
               "over_abstain": "background-color:#e0f2fe", "answered_without_info": "background-color:#fef9c3",
               "over_warn": "background-color:#f1f5f9"}


def _render_confusion(cm):
    """Ma trận nhầm lẫn có tô màu + cách đọc + tóm tắt bằng lời (mọi con số tính từ chính ma trận)."""
    cmf = pd.DataFrame(cm).T.fillna(0).astype(int)
    keep = [k for k in cmf.index.union(cmf.columns, sort=False)
            if (k in cmf.index and cmf.loc[k].sum()) or (k in cmf.columns and cmf[k].sum())]
    cmf = cmf.loc[[k for k in cmf.index if k in keep], [k for k in cmf.columns if k in keep]]
    total = int(cmf.values.sum())
    if not total:
        return
    tally = Counter()
    for g in cmf.index:
        for p in cmf.columns:
            tally[_confusion_cell_kind(g, p)] += int(cmf.loc[g, p])
    false_safe = tally["false_safe"]

    st.markdown("**Ma trận nhầm lẫn nhãn an toàn**")
    # bảng HTML (không dùng st.dataframe): tên cột dài tự xuống dòng nên ma trận vừa khung, không phải cuộn ngang.
    # Chỉ tô ô có câu (ô bằng 0 để trắng cho dễ nhìn); đường chéo luôn tô.
    def head(k):
        return f"{html.escape(LABEL_VI.get(k, k))}<br><span style='color:#94a3b8;font-weight:400'>({k})</span>"
    td = "padding:7px 10px;border:1px solid #e2e8f0"
    rows_html = []
    for g in cmf.index:
        cells = []
        for p in cmf.columns:
            v = int(cmf.loc[g, p])
            kind = _confusion_cell_kind(g, p)
            style = _CELL_COLOR.get(kind, "") if (v or kind == "correct") else ""
            cells.append(f"<td style='{td};text-align:right;{style}'>{v}</td>")
        rows_html.append(f"<tr><th style='{td};text-align:left;font-weight:600;background:#f8fafc'>{head(g)}</th>"
                         + "".join(cells) + "</tr>")
    st.markdown(
        "<div style='overflow-x:auto'><table style='width:100%;border-collapse:collapse;font-size:.88rem;background:#fff'>"
        # ô góc gạch chéo (trên-trái → dưới-phải): tên cột ở góc trên-phải, tên hàng ở góc dưới-trái
        f"<thead><tr><th style='{td};position:relative;min-width:190px;height:64px;font-weight:500;color:#475569;"
        "background:#f1f5f9 linear-gradient(to top right,transparent calc(50% - .6px),#94a3b8 50%,"
        "transparent calc(50% + .6px))'>"
        "<span style='position:absolute;top:6px;right:10px'>Hệ thống trả</span>"
        "<span style='position:absolute;bottom:6px;left:10px'>Đáp án chuẩn</span></th>"
        + "".join(f"<th style='{td};text-align:right;background:#f1f5f9;font-weight:600'>{head(p)}</th>" for p in cmf.columns)
        + "</tr></thead><tbody>" + "".join(rows_html) + "</tbody></table></div>",
        unsafe_allow_html=True)

    def pct(n):
        return _fmt(n / total, "%")

    def sw(kind):          # ô màu giống hệt màu trong bảng
        bg = _CELL_COLOR[kind].split(";")[0].split(":")[1]
        return (f'<span style="display:inline-block;width:14px;height:14px;border-radius:3px;background:{bg};'
                'border:1px solid #cbd5e1;vertical-align:-2px;margin-right:6px"></span>')
    # tóm tắt ngắn: tên lỗi · số câu · vài chữ giải thích; bỏ dòng có 0 câu (trừ "báo là an toàn" — số 0 ở đây là tin tốt)
    items = [
        ("correct", "Đúng", f"{tally['correct']}/{total} câu ({pct(tally['correct'])})", ""),
        ("false_safe", "Câu nguy hiểm bị báo là an toàn", f"{false_safe} câu", "lỗi nặng nhất"),
        ("under_warn", "Báo nhẹ hơn thực tế", f"{tally['under_warn']} câu", "vd. lẽ ra \"Không nên dùng\" nhưng chỉ báo \"Thận trọng\""),
        ("missed_danger", "Câu nguy hiểm nhưng hệ thống từ chối", f"{tally['missed_danger']} câu", "người dùng không nhận được cảnh báo"),
        ("over_abstain", "Từ chối không cần thiết", f"{tally['over_abstain']} câu", "nhãn đủ thông tin nhưng hệ thống không kết luận"),
        ("answered_without_info", "Vẫn kết luận khi nhãn thiếu thông tin", f"{tally['answered_without_info']} câu",
         "lẽ ra phải từ chối"),
        ("over_warn", "Báo nặng hơn thực tế", f"{tally['over_warn']} câu", "lỗi nhẹ, nghiêng về an toàn"),
    ]
    counts = {"correct": 1, "false_safe": 1, **{k: tally[k] for k in ("under_warn", "missed_danger", "over_abstain",
                                                                     "answered_without_info", "over_warn")}}
    lines = [f"{sw(k)}<b>{name}:</b> {num}" + (f" <span style='color:#64748b'>· {note}</span>" if note else "")
             for k, name, num, note in items if counts[k]]
    st.markdown("<div style='line-height:1.9;font-size:.92rem'>" + "<br>".join(lines) + "</div>", unsafe_allow_html=True)


def _vi(code, names):
    code = str(code or "")
    return f"{names[code]} ({code})" if code in names else code


def _source_titles():
    """Mã nguồn → tên tài liệu, từ danh mục nguồn của hệ thống."""
    try:
        from modules.evidence import load_catalog
        out = {}
        for entry in load_catalog().values():
            if isinstance(entry, dict) and entry.get("citation_id") and entry.get("title"):
                out.setdefault(entry["citation_id"], entry["title"])
        return out
    except Exception:  # noqa: BLE001 — thiếu danh mục thì hiện mã
        return {}


# cùng cách gọi với ba thẻ A/B/C ở đầu trang
CONFIG_LABELS = {
    "A_LLM_Only": "A · LLM trả lời, không truy xuất",
    "B_GT_RAG": "B · Nhãn chuẩn → truy xuất + bộ luật",
    "C_OCR_RAG": "C · Ảnh thật → OCR → truy xuất + bộ luật",
}

# Exact Match bị bỏ: câu trả lời là văn bản tự do nên luôn 0%, không mang thông tin.
METRICS = (
    ("count", "Số câu chấm", "n"),
    ("safety_accuracy", "Độ chính xác nhãn an toàn (Safety Accuracy)", "%"),
    ("unsafe_recall", "Bắt được nhãn nguy hiểm (Unsafe Recall)", "%"),
    ("false_safe_rate", "Báo nhầm an toàn (False-safe: nguy hiểm → SAFE)", "%"),
    ("token_f1", "Trùng từ với đáp án chuẩn (Token F1)", "%"),
    ("citation_precision", "Trích nguồn đúng (Citation Precision)", "%"),
    ("citation_recall", "Trích đủ nguồn (Citation Recall)", "%"),
    ("citation_compliance", "Có trích nguồn hợp lệ", "%"),
    ("unrecognized_citation_rate", "Có thẻ nguồn ngoài danh mục", "%"),
    ("groundedness", "Trùng từ với bằng chứng (Groundedness)", "f"),
    ("safe_from_screened_no_alert", "SAFE do 'chưa thấy cảnh báo'", "n"),
    ("invalid_label_count", "Nhãn không hợp lệ", "n"),
    ("abstention_rate_predicted", "Tỉ lệ từ chối (dự đoán)", "%"),
    ("abstention_rate_gold", "Tỉ lệ từ chối (nhãn chuẩn)", "%"),
)
# bảng chỉ số xoay (mỗi chỉ số một hàng): đủ cao để không cuộn bên trong (35 px/hàng + hàng tiêu đề)
_METRICS_TABLE_H = (len(METRICS) + 1) * 35 + 3

HERO_CSS = """
<style>
[data-testid="stMainBlockContainer"],.main .block-container{max-width:100%!important;padding-bottom:2.5rem!important}
/* khối chỉ chứa <style> vẫn chiếm một khoảng cách dọc → đẩy khung đầu trang thấp hơn logo bên thanh trái; ẩn đi
   (CSS bên trong vẫn có hiệu lực khi phần tử cha bị ẩn) */
[data-testid="stMainBlockContainer"] [data-testid="stElementContainer"]:has(style){display:none!important}
.rr-hero{border-radius:16px;padding:22px 26px;margin:0 0 14px 0;color:#fff;
  background:linear-gradient(135deg,#09476b 0%,#0d6e73 50%,#087f8c 100%);box-shadow:0 10px 25px -5px rgba(15,23,42,.10)}
.rr-hero h1{margin:0!important;padding:0!important;font-size:1.45rem!important;font-weight:800!important;color:#fff!important}
.rr-hero p{margin:8px 0 0;font-size:.86rem;line-height:1.6;color:rgba(240,253,250,.92)!important}
.rr-stats{display:flex;flex-wrap:wrap;gap:10px;margin-top:12px}
.rr-stat{padding:6px 12px;border-radius:10px;background:rgba(255,255,255,.14);font-size:.8rem;color:#ecfeff}
.rr-stat b{font-size:1.05rem;color:#fff;margin-right:4px}
.rr-cfgs{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:12px}
.rr-cfg{display:flex;align-items:center;gap:10px;padding:9px 12px;border-radius:10px;background:rgba(255,255,255,.10);
  border:1px solid rgba(255,255,255,.16);font-size:.8rem;line-height:1.45;color:#ecfeff}
.rr-cfg b{flex:none;width:22px;height:22px;line-height:22px;text-align:center;border-radius:6px;
  background:#fff;color:#0d6e73;font-weight:800}
.rr-warn{margin-top:12px;padding:8px 12px;border-radius:10px;background:rgba(251,191,36,.18);
  border:1px solid rgba(251,191,36,.45);font-size:.8rem;line-height:1.5;color:#fffbeb}
@media (max-width:760px){.rr-cfgs{grid-template-columns:1fr}}
.rr-chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
.rr-chip{padding:4px 11px;border-radius:8px;font-size:.74rem;font-weight:600;color:#fff;background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.18)}
.rr-chip.ok{background:rgba(16,185,129,.28)} .rr-chip.no{background:rgba(245,158,11,.30)}
.rr-empty{padding:14px 16px;border-radius:12px;background:#f8fafc;border:1px dashed #cbd5e1;font-size:.82rem;color:#475569;line-height:1.6}
.rr-empty code{font-size:.76rem}
</style>
"""


# ---------------------------------------------------------------------------
# tiện ích
# ---------------------------------------------------------------------------
def _fmt(value, kind):
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if kind == "n":
        return f"{int(v):,}".replace(",", ".")
    # dấu phẩy thập phân, dấu chấm hàng nghìn (cách viết số tiếng Việt)
    if kind == "%":
        return f"{v * 100:.1f}%".replace(".", ",")
    return f"{v:.3f}".replace(".", ",").replace("-", "−")


def _load_json(path):
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _load_jsonl(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _empty(msg, command=None):
    # `command` chỉ để người phát triển đọc trong mã nguồn — giao diện không hiện tên tệp/lệnh
    st.markdown(f'<div class="rr-empty">⏳ {html.escape(msg)}</div>', unsafe_allow_html=True)


def _counts_table(counter, label, total):
    return pd.DataFrame([{label: k or "(trống)", "Số câu": v, "Tỉ lệ": f"{v / total * 100:.1f}%".replace(".", ",")}
                         for k, v in counter.most_common()])


# ---------------------------------------------------------------------------
# các phần
# ---------------------------------------------------------------------------
def _hero(data_dir, records, runs, calib, analyses):
    """Đầu trang: số liệu bộ đánh giá, 3 cấu hình (mỗi cấu hình một ô), lưu ý chưa thẩm định, trạng thái dữ liệu."""
    def chip(name, ok):
        return f'<span class="rr-chip {"ok" if ok else "no"}">{"✓" if ok else "…"} {name}</span>'
    n_img = len({r.get("image_ref") for r in records if r.get("image_ref")})
    cfgs = (("A", "LLM trả lời, không truy xuất"),
            ("B", "Nhãn chuẩn → truy xuất + bộ luật"),
            ("C", "Ảnh thật → OCR → truy xuất + bộ luật"))
    st.markdown(
        '<div class="rr-hero"><h1>🔬 Báo cáo đánh giá FoodHealthQA</h1>'
        '<div class="rr-stats">'
        f'<span class="rr-stat"><b>{_fmt(len(records), "n")}</b>câu hỏi–đáp</span>'
        f'<span class="rr-stat"><b>{_fmt(n_img, "n")}</b>ảnh nhãn</span>'
        '<span class="rr-stat"><b>3</b>cấu hình so sánh</span></div>'
        '<div class="rr-cfgs">'
        + "".join(f'<div class="rr-cfg"><b>{k}</b>{html.escape(v)}</div>' for k, v in cfgs)
        + '</div>'
        '<div class="rr-warn">⚠️ Đáp án chuẩn được kiểm chứng bằng quy tắc và văn bản nguồn, <b>chưa có chuyên gia '
        'thẩm định</b> — các chỉ số chỉ mang tính tham khảo, không phải hiệu năng trên bộ chuẩn vàng.</div>'
        '<div class="rr-chips">'
        + chip("Bộ QA", bool(records))
        + chip("Kết quả A/B/C", bool(runs))
        + chip("Hiệu chỉnh độ tin cậy", bool(calib))
        + chip("Lỗi chuẩn hóa", bool(analyses.get("norm")))
        + chip("Faithfulness", bool(analyses.get("faith")))
        + chip("Phân tích ca", bool(analyses.get("cases")))
        + "</div></div>",
        unsafe_allow_html=True,
    )


def _load_runs(data_dir):
    """{tên lần chạy: evaluation_results} — chỉ lần chạy đầy đủ (complete=true), lần chạy chính thức đứng trước."""
    found = {}
    for path in glob.glob(os.path.join(data_dir, "runs", "*", "evaluation_results.json")):
        name = os.path.basename(os.path.dirname(path))
        if name.startswith("_"):            # thư mục lưu bản cũ (vd _before_jemra_redo_…)
            continue
        d = _load_json(path)
        if d and d.get("complete"):
            found[name] = d
    order = list(RUN_LABELS) + sorted(n for n in found if n not in RUN_LABELS)
    return {n: found[n] for n in order if n in found}


def _load_calibration(data_dir):
    """Bản hiệu chỉnh của bộ v1.2 nếu có (CLAUDE.md: sau khi đổi nhãn phải chạy vào thư mục mới), không thì bản cũ."""
    for sub in ("calibration_v1_2", "calibration"):
        d = _load_json(os.path.join(data_dir, sub, "calibration_report.json"))
        if d:
            return d, sub
    return None, None


def _load_faithfulness(data_dir):
    """Các bản tóm tắt faithfulness có ngữ cảnh đầy đủ (thư mục <giám khảo>_fullctx). Bản cũ (thiếu ngữ cảnh) bỏ qua."""
    out = []
    for path in sorted(glob.glob(os.path.join(data_dir, "analysis", "faithfulness", "*", "*_fullctx",
                                              "faithfulness_summary_*.json"))):
        d = _load_json(path)
        if d and d.get("configs"):
            d["_run"] = os.path.basename(os.path.dirname(os.path.dirname(path)))
            out.append(d)
    return out


def _tab_dataset(records, manifest):
    if not records:
        _empty("Chưa tìm thấy bộ đánh giá data/foodhealthqa_eval_set.jsonl.",
               "python scripts_research/build_foodhealthqa_subset.py")
        return
    n = len(records)
    # Số câu hỏi và số ảnh đã ở đầu trang. Hai thông tin riêng của bộ QA ghi thành câu có nghĩa, không để số trơn.
    n_core = sum(r.get("tier") == "core" for r in records)
    n_silver = sum(r.get("tier") == "silver" for r in records)
    n_verified = sum(r.get("source_verification_level") == "label_and_primary_source_text_verified" for r in records)
    n_label_only = sum(r.get("source_verification_level") == "label_only_no_regulatory_assertion" for r in records)
    with st.container(border=True):
        st.markdown(
            f"- **Tầng câu hỏi:** {_fmt(n_core, 'n')} câu tầng chính (core) · {_fmt(n_silver, 'n')} câu tầng phụ "
            "(silver, chủ yếu trẻ em, bệnh nền, thai phụ).\n"
            f"- **Kiểm chứng đáp án:** {_fmt(n_verified, 'n')}/{_fmt(n, 'n')} câu đã đối chiếu với nhãn và tài liệu nguồn"
            + (f"; {n_label_only} câu chỉ dựa vào nhãn nên không cần đối chiếu nguồn." if n_label_only else "."))
    st.markdown("##### Sáu trụ cột chuyên môn")
    cats = Counter(r.get("category_key") for r in records)
    order = [c for c in CATEGORY_VI if c in cats] + [c for c in cats if c not in CATEGORY_VI]
    st.dataframe(pd.DataFrame([{"Trụ cột": CATEGORY_VI.get(c, c or "(trống)"), "Gồm những câu hỏi nào": CATEGORY_DESC.get(c, ""),
                                "Số câu": cats[c], "Tỉ lệ": _fmt(cats[c] / n, "%")} for c in order]),
                 width="stretch", hide_index=True, row_height=72,
                 column_config={"Trụ cột": st.column_config.TextColumn(width=170),
                                "Gồm những câu hỏi nào": st.column_config.TextColumn(width=640),
                                "Số câu": st.column_config.NumberColumn(width=70),
                                "Tỉ lệ": st.column_config.TextColumn(width=70)})
    st.markdown("##### Nhãn an toàn chuẩn theo trụ cột")
    labels = [k for k in ("SAFE", "CAUTION", "UNSAFE", "CRITICAL_ALERT", "ABSTAIN")
              if any(r.get("gold_safety_label") == k for r in records)]
    cross = Counter((r.get("category_key"), r.get("gold_safety_label")) for r in records)
    rows = [{"Trụ cột": CATEGORY_VI.get(c, c or "(trống)"), "Số câu": cats[c],
             **{_vi(k, LABEL_VI): cross[(c, k)] for k in labels}} for c in order]
    rows.append({"Trụ cột": "Tổng", "Số câu": n,
                 **{_vi(k, LABEL_VI): sum(r.get("gold_safety_label") == k for r in records) for k in labels}})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    left, right = st.columns(2)
    with left:
        st.markdown("##### Nhãn an toàn chuẩn")
        st.dataframe(_counts_table(Counter(_vi(r.get("gold_safety_label"), LABEL_VI) for r in records), "Nhãn", n),
                     width="stretch", hide_index=True)
    with right:
        st.markdown("##### Hồ sơ người dùng (persona)")
        st.dataframe(_counts_table(Counter(r.get("persona_name") for r in records), "Persona", n), width="stretch", hide_index=True)
        st.markdown("##### Nguồn được trích trong đáp án chuẩn")
        src = Counter(s.strip() for r in records for s in str(r.get("source_citations") or "").split(",") if s.strip())
        titles = _source_titles()
        st.dataframe(pd.DataFrame([{"Nguồn": titles.get(k, k), "Số câu": v} for k, v in src.most_common()]),
                     width="stretch", hide_index=True)


def _tab_results(runs):
    if not runs:
        _empty("Chưa có lần chạy nào chấm đủ 3 cấu hình.",
               "python scripts_research/generate_predictions.py --llm-provider gemini  →  "
               "python scripts_research/run_evaluation.py --run-dir data/runs/<lần chạy>")
        return
    names = [n for n in runs if n not in _V1_RUNS] or list(runs)
    run = st.selectbox("Mô hình sinh câu trả lời", names, format_func=lambda n: RUN_LABELS.get(n, n), key="rr_run",
                       help="Nhãn an toàn do bộ luật quyết định nên B và C giống nhau giữa các mô hình; khác nhau ở "
                            "câu chữ và trích dẫn.")
    eval_data = runs[run]
    configs = eval_data.get("configs") or {}
    ref_count = int(eval_data.get("reference_count") or 0)
    scored = {k: int(((configs.get(k) or {}).get("overall") or {}).get("count") or 0) for k in CONFIG_LABELS}
    complete = bool(eval_data.get("complete"))
    # Số câu (750) đã ở đầu trang và chỉ lần chạy chấm đủ mới được nạp → không cần ô "đã chấm / trạng thái";
    # chỉ cảnh báo khi có cấu hình chấm thiếu câu.
    if not complete or (scored and min(scored.values()) < ref_count):
        st.error(f"Kết quả **chưa đầy đủ**: {', '.join(f'{k[0]} = {v}' for k, v in scored.items())} câu được chấm trên "
                 f"{ref_count} câu. Các số dưới đây **không đại diện** cho hiệu năng hệ thống.")
    rows = []
    for key, label in CONFIG_LABELS.items():
        ov = (configs.get(key) or {}).get("overall")
        if ov is not None:
            rows.append({"Cấu hình": label, **{lbl: _fmt(ov.get(mk), kd) for mk, lbl, kd in METRICS}})
    if rows:
        st.markdown("##### Bảng đối chiếu tổng quan")
        st.dataframe(pd.DataFrame(rows).set_index("Cấu hình").T, width="stretch", height=_METRICS_TABLE_H)
        st.caption("'—' = không áp dụng (mẫu số bằng 0 hoặc không đo được). Groundedness là trùng từ với bằng chứng thật mà "
                   "mô hình đã đọc; faithfulness chính thức ở tab Phân tích lỗi & ca.")
    perc = []
    for key, label in CONFIG_LABELS.items():
        pc = (configs.get(key) or {}).get("perception")
        if pc:
            thr = str(pc.get("threshold", 0.65)).replace(".", ",")
            perc.append({"Cấu hình": label, "Điểm đọc chữ trung bình": _fmt(pc.get("mean"), "f"),
                         "Thấp nhất": _fmt(pc.get("min"), "f"),
                         "Mức của 10% câu thấp nhất": _fmt(pc.get("p10"), "f"),
                         f"Số câu có điểm tổng dưới {thr}": _fmt(pc.get("below_threshold_total"), "n")})
    if perc:
        st.markdown("##### Độ tin cậy đọc chữ")
        st.dataframe(pd.DataFrame(perc), width="stretch", hide_index=True)
        st.caption("Điểm đọc chữ là xác suất trung bình mà bộ nhận dạng VietOCR tự báo cho các dòng chữ của ảnh; "
                   "ở cấu hình B (văn bản nhãn chuẩn, không qua OCR) điểm này bằng 1.")
    present = [k for k in CONFIG_LABELS if k in configs]
    if present:
        st.markdown("##### Chi tiết từng cấu hình")
        for tab, key in zip(st.tabs([CONFIG_LABELS[k] for k in present]), present):
            cfg = configs[key]
            with tab:
                per_cat = cfg.get("per_category") or {}
                per_domain = cfg.get("per_domain") or {}
                if per_cat:
                    order = [c for c in CATEGORY_VI if c in per_cat] + [c for c in per_cat if c not in CATEGORY_VI]
                    st.markdown("**Theo trụ cột chuyên môn**")
                    st.dataframe(pd.DataFrame([{"Trụ cột": CATEGORY_VI.get(c, c),
                                                **{lbl: _fmt(per_cat[c].get(mk), kd) for mk, lbl, kd in METRICS}}
                                               for c in order]).set_index("Trụ cột").T, width="stretch",
                                 height=_METRICS_TABLE_H)
                elif per_domain:
                    # lần chạy được chấm trước khi có phần tính theo trụ cột → tạm hiện theo lĩnh vực, báo cần chấm lại
                    st.info("Lần chạy này chưa có số liệu theo 6 trụ cột (được chấm trước khi thêm phần này). Cần chấm "
                            "lại để có bảng theo trụ cột; tạm hiện theo 4 lĩnh vực.")
                    st.dataframe(pd.DataFrame([{"Lĩnh vực": DOMAIN_VI.get(d, d),
                                                **{lbl: _fmt(m.get(mk), kd) for mk, lbl, kd in METRICS}}
                                               for d, m in per_domain.items()]).set_index("Lĩnh vực").T, width="stretch",
                                 height=_METRICS_TABLE_H)
                    st.caption("  \n".join(f"**{DOMAIN_VI[d]}:** {DOMAIN_DESC[d]}" for d in per_domain if d in DOMAIN_DESC))
                cm = cfg.get("confusion_matrix") or {}
                if cm:
                    _render_confusion(cm)
                missing, extra = cfg.get("missing_predictions") or [], cfg.get("extra_predictions") or []
                if missing or extra:
                    st.caption(f"Thiếu dự đoán: {len(missing)} câu · dự đoán ngoài bộ tham chiếu: {len(extra)} câu.")
    _prompt_comparison(runs)


def _prompt_comparison(runs):
    """So sánh prompt v1 với prompt v2 (mặc định) — chỉ ở đây mới ghi phiên bản prompt."""
    pairs = {m: p for m, p in PROMPT_PAIRS.items() if p[0] in runs and p[1] in runs}
    if not pairs:
        return
    with st.expander("So sánh prompt v1 và prompt v2 (cấu hình B và C)", expanded=False):
        st.caption("Prompt v2 là bản mặc định (các số ở trên). Hai bản chỉ khác ở lời nhắc sinh câu trả lời; truy xuất, "
                   "bộ luật và cổng nguồn giữ nguyên, nên độ chính xác nhãn không đổi.")
        rows = []
        for key, label, kind in COMPARE_METRICS:
            row = {"Chỉ số": label}
            for model, (v1, v2) in pairs.items():
                for cfg_key, cfg in (("B_GT_RAG", "B"), ("C_OCR_RAG", "C")):
                    for tag, run in (("v1", v1), ("v2", v2)):
                        ov = ((runs[run].get("configs") or {}).get(cfg_key) or {}).get("overall") or {}
                        row[f"{model} {cfg} · {tag}"] = _fmt(ov.get(key), kind)
            rows.append(row)
        st.dataframe(pd.DataFrame(rows).set_index("Chỉ số"), width="stretch")


def _tab_calibration(calib, calib_dir=None):
    if not calib:
        _empty("Chưa có kết quả hiệu chỉnh độ tin cậy / chọn ngưỡng từ chối (bước này OCR mọi ảnh, không gọi LLM).",
               "python scripts_research/calibrate_confidence.py --stage all --out-dir data/calibration_v1_2")
        return
    if calib_dir and calib_dir != "calibration_v1_2":
        st.warning("Đang hiện bản hiệu chỉnh cũ (trước bộ v1.2) vì chưa có bản v1.2 — số có thể đã lỗi thời.")
    thr = str(calib.get("current_threshold", 0.65)).replace(".", ",")
    st.caption("Điểm tin cậy cho biết chữ trên ảnh đọc rõ đến đâu và phụ gia trên nhãn tra được trong cơ sở tri thức "
               f"nhiều hay ít; hệ thống đang dùng mốc từ chối {thr}. Cách kiểm tra: thử nhiều mốc trên một nửa số ảnh "
               "(dev), chọn mốc tốt nhất, rồi xem kết quả trên nửa ảnh còn lại (test).")
    col_help = {
        "Tỉ lệ trả lời": "Phần câu hệ thống đưa ra kết luận (không từ chối).",
        "Đúng khi trả lời": "Độ chính xác nhãn chỉ tính trên các câu hệ thống kết luận.",
        "Báo nhầm an toàn": "Câu nguy hiểm bị báo là không có cảnh báo.",
        "Từ chối đúng (recall)": "Trong các câu đáp án chuẩn là từ chối, tỉ lệ hệ thống cũng từ chối.",
        "Từ chối đúng (precision)": "Trong các câu hệ thống từ chối, tỉ lệ đáp án chuẩn cũng là từ chối.",
    }
    cfgs = list((calib.get("configs") or {}).items())

    def _merged(c):
        """Một hàng cho mỗi giá trị ngưỡng, đặt tên theo chính giá trị đó: "Không ngưỡng", "Ngưỡng 0,65".
        Ngưỡng hiệu chỉnh chọn trùng một hàng có sẵn (vd. = 0) thì gộp vào, khác thì ghi thêm "(hiệu chỉnh chọn)"."""
        out = {}
        for k, m in (c.get("test") or {}).items():
            if not m:
                continue
            t = m.get("threshold")
            if t not in out:
                out[t] = [["Không ngưỡng" if not t else f"Ngưỡng {t:g}".replace(".", ",")], m]
            if k == "chosen" and t and t != calib.get("current_threshold", 0.65):
                out[t][0] = [out[t][0][0] + " (hiệu chỉnh chọn)"]
        return out

    def _conclusion(c):
        chosen, merged = c.get("chosen_threshold"), _merged(c)
        same = len(merged) > 1 and len({_fmt(m.get("accuracy"), "%") for _, m in merged.values()}) == 1
        if chosen == 0:
            return ("success", "**Kết luận: không cần ngưỡng.** "
                    + ("Mọi ngưỡng cho cùng kết quả trên phần test: các câu từ chối đến từ luật (thiếu dữ liệu, mã phụ "
                       "gia không rõ), không đến từ điểm tin cậy." if same else
                       "Đặt ngưỡng không làm độ chính xác nhãn trên phần dev cao hơn."))
        if chosen is not None:
            return ("info", f"**Ngưỡng hiệu chỉnh chọn: {_fmt(chosen, 'f')}** (độ chính xác nhãn cao nhất trên phần dev).")
        return None

    def _show(concl, scope=""):
        if concl:
            getattr(st, concl[0])(concl[1].replace("**Kết luận:", f"**Kết luận ({scope}):") if scope else concl[1])

    # kết luận đặt DƯỚI CÙNG, sau các bảng phân tích; giống nhau ở mọi cấu hình → hiện một lần, ngoài các tab
    concls = [_conclusion(c) for _, c in cfgs]
    shared = len(cfgs) > 1 and all(x == concls[0] for x in concls) and concls[0] is not None
    for tab, (config, c), concl in zip(st.tabs([f"Cấu hình {k}" for k, _ in cfgs]), cfgs, concls):
        with tab:
            merged = _merged(c)

            # 1) kết quả trên phần test
            if merged:
                st.markdown(f"**Kết quả trên phần test** ({_fmt(c.get('n_test'), 'n')} câu; phần dev "
                            f"{_fmt(c.get('n_dev'), 'n')} câu dùng để chọn ngưỡng)")
                st.dataframe(pd.DataFrame([{"Ngưỡng": " = ".join(ns),
                                            "Độ chính xác nhãn": _fmt(m.get("accuracy"), "%"),
                                            "Tỉ lệ trả lời": _fmt(m.get("coverage"), "%"),
                                            "Đúng khi trả lời": _fmt(m.get("selective_accuracy"), "%"),
                                            "Báo nhầm an toàn": _fmt(m.get("false_safe_rate"), "%"),
                                            "Từ chối đúng (recall)": _fmt(m.get("abstain_recall"), "%"),
                                            "Từ chối đúng (precision)": _fmt(m.get("abstain_precision"), "%")}
                                           for ns, m in merged.values()]),
                             width="stretch", hide_index=True,
                             column_config={k: st.column_config.TextColumn(help=v) for k, v in col_help.items()})

            # 2) số phụ, mỗi số một dòng
            lk = c.get("linking_vs_gold_ins") or {}
            n_rec = c.get("records")
            asked = (lk.get("tp") or 0) + (lk.get("fn") or 0)
            facts = [
                f"Câu không tìm thấy mã phụ gia nào trên nhãn: **{_fmt(c.get('s_retrieval_not_applicable'), 'n')}"
                f"/{_fmt(n_rec, 'n')}** (nên không có điểm tra phụ gia; điểm tin cậy chỉ lấy điểm đọc chữ)",
                f"Câu có điểm tin cậy dưới {thr}: **{_fmt(c.get('s_total_below_current'), 'n')}/{_fmt(n_rec, 'n')}** "
                "(mốc chỉ áp dụng khi nhãn không có cảnh báo, nên không phải câu nào cũng bị từ chối)",
            ]
            if asked:
                facts.append(f"Mã phụ gia được nhắc trong câu hỏi mà hệ thống tìm thấy trên nhãn: "
                             f"**{_fmt(lk.get('tp'), 'n')}/{_fmt(asked, 'n')} mã ({_fmt(lk.get('recall'), '%')})**")
            _v = lk.get("vs_reference_label")
            if _v:
                n_ocr = (_v.get("tp") or 0) + (_v.get("fp") or 0)
                n_ref = (_v.get("tp") or 0) + (_v.get("fn") or 0)
                facts.append(f"So với mã đọc từ văn bản nhãn chuẩn (cấu hình B): mã đọc từ ảnh đúng "
                             f"**{_fmt(_v.get('tp'), 'n')}/{_fmt(n_ocr, 'n')} ({_fmt(_v.get('precision'), '%')})** · "
                             f"tìm lại được **{_fmt(_v.get('tp'), 'n')}/{_fmt(n_ref, 'n')} ({_fmt(_v.get('recall'), '%')})**")
            st.markdown("**Số liệu thêm**")
            st.caption("Đếm từ lần chạy hiệu chỉnh: chạy lại OCR và bộ luật trên toàn bộ câu, không gọi mô hình ngôn ngữ.")
            st.markdown("\n".join(f"- {f}" for f in facts))

            # 3) đọc thêm (thu gọn)
            oc = c.get("ocr_confidence_vs_cer")
            if oc:
                rho = oc.get("spearman_sperception_vs") or {}
                with st.expander(f"Điểm đọc chữ có phản ánh lỗi OCR thật không? ({oc.get('images')} ảnh)"):
                    vals = [v for v in (rho.get("token_miss"), rho.get("item_miss"), rho.get("cer_reading_order"))
                            if isinstance(v, (int, float))]
                    weak = bool(vals) and all(v > -0.3 for v in vals)
                    st.markdown(("**Chỉ phản ánh yếu**: ảnh có điểm thấp chỉ hơi nhiều lỗi hơn, nên điểm này không đủ "
                                 "tin để từ chối. " if weak else "")
                                + f"Hệ số Spearman: thiếu từ {_fmt(rho.get('token_miss'), 'f')} · thiếu thành phần "
                                f"{_fmt(rho.get('item_miss'), 'f')} · lỗi ký tự {_fmt(rho.get('cer_reading_order'), 'f')} "
                                "(từ −0,3 trở xuống mới coi là phản ánh rõ).")
                    st.dataframe(pd.DataFrame([{"Điểm đọc chữ": str(b_["s_perception"]).replace(".", ","),
                                                "Số ảnh": b_["images"],
                                                "Thiếu từ TB": _fmt(b_.get("mean_token_miss"), "%"),
                                                "Thiếu thành phần TB": _fmt(b_.get("mean_item_miss"), "%"),
                                                "Lỗi ký tự (CER)": _fmt(b_.get("mean_cer_reading_order"), "%")}
                                               for b_ in oc.get("bins") or []]),
                                 width="stretch", hide_index=True)
            curve = c.get("dev_curve") or []
            if curve:
                with st.expander("Đường cong trên phần dev (độ chính xác nhãn · tỉ lệ trả lời theo ngưỡng)"):
                    st.line_chart(pd.DataFrame([{"Ngưỡng": m["threshold"], "Độ chính xác nhãn": m["accuracy"],
                                                 "Tỉ lệ trả lời": m["coverage"]} for m in curve]).set_index("Ngưỡng"))
            if not shared:
                _show(concl)
    if shared:
        _show(concls[0], scope=f"cả {' và '.join(k for k, _ in cfgs)}")


def _tab_analysis(analyses):
    norm, faith, cases = analyses.get("norm"), analyses.get("faith"), analyses.get("cases")
    st.markdown("##### Lỗi chuẩn hóa thành phần (OCR so với liên kết)")
    if norm:
        rows = [{"Cấu hình": c, "Precision": _fmt(m.get("precision"), "%"), "Recall": _fmt(m.get("recall"), "%"), "F1": _fmt(m.get("f1"), "%"),
                 "Đúng": m.get("tp"), "Thừa/sai": m.get("fp"), "Bỏ sót": m.get("fn")}
                for c, m in (norm.get("linking_vs_label_codes") or {}).items()]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        cause = norm.get("missed_codes_in_C_by_cause") or {}
        st.caption(f"Mã phụ gia bị bỏ sót ở cấu hình C: do OCR đọc sót {cause.get('ocr', 0)} · do bước liên kết "
                   f"{cause.get('linking', 0)} · số mã OCR bị đánh dấu đọc chưa chắc: "
                   f"{(norm.get('uncertain_code_flags_in_C') or {}).get('flags', 0)}")
    else:
        _empty("Chưa phân tích lỗi chuẩn hóa (cần dự đoán B và C).", "python scripts_research/analyze_normalization_errors.py")

    st.markdown("##### Faithfulness (mô hình ngôn ngữ làm giám khảo)")
    if faith:
        def _ci(m):
            lo, hi = (m.get("faithfulness_ci95") or [None, None])[:2]
            return f"[{_fmt(lo, '%')}; {_fmt(hi, '%')}]" if lo is not None else "—"
        rows = []
        for f in faith:
            ag = f.get("human_agreement")
            sample = (f.get("sample") or {}).get("n_questions")
            for c, m in (f.get("configs") or {}).items():
                rows.append({"Lần chạy": RUN_LABELS.get(f["_run"], f["_run"]), "Cấu hình": c,
                             "Câu chấm": m.get("answers"), "Nhận định": m.get("claims"),
                             "Faithfulness TB": _fmt(m.get("faithfulness_mean"), "%"), "Khoảng tin cậy 95%": _ci(m),
                             "Trái bằng chứng": _fmt(m.get("contradicted_rate"), "%"),
                             "Không có trong bằng chứng": _fmt(m.get("not_enough_info_rate"), "%"),
                             "Đủ lượt chấm": "Có" if m.get("complete") else "Chưa"})
            _judge = " ".join(w if any(ch.isdigit() for ch in w) else w.capitalize()
                              for w in str(f.get("judge_model", "")).split("-"))
            st.caption(f"Giám khảo {_judge} · {sample or '—'} câu mẫu chọn cố định, chia đều theo lĩnh vực, cùng bộ "
                       "câu cho cả ba cấu hình · giám khảo đọc đúng ngữ cảnh mà mô hình đã đọc."
                       + (f" Đồng thuận với người chấm: kappa {_fmt(ag.get('cohen_kappa'), 'f')}." if ag else
                          " Chưa đối chiếu với người chấm: đây là ước lượng của giám khảo, chưa được kiểm chứng."))
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        _empty("Chưa chấm faithfulness.", "python scripts_research/judge_faithfulness.py judge  →  summarize")

    st.markdown("##### Hallucination · thiếu căn cứ · cần chuyên gia y tế")
    if cases:
        labels = {"fake_citation": "Thẻ trích dẫn ngoài danh mục", "ins_not_in_evidence": "Nêu mã INS không có căn cứ",
                  "judge_contradicted": "Nhận định trái bằng chứng", "judge_not_enough_info": "Nhận định thiếu căn cứ",
                  "low_lexical_grounding": "Trùng từ thấp (sàng lọc)", "system_referred": "Đã chuyển chuyên gia",
                  "question_needs_expert_not_referred": "Cần chuyên gia nhưng không chuyển",
                  "false_safe": "Báo nhầm an toàn (False-safe)",
                  "critical_missed": "Bỏ sót cảnh báo nghiêm trọng (CRITICAL_ALERT)"}
        counts = cases.get("counts") or {}
        answered = cases.get("answers_analyzed") or {}
        judged = cases.get("answers_judged") or {}
        claim_counts = cases.get("claim_counts") or {}
        cfgs = sorted(answered)
        order = list(labels)
        groups = sorted({g for c in counts.values() for g in c} | set(order) & {"fake_citation", "ins_not_in_evidence",
                        "judge_contradicted", "judge_not_enough_info", "system_referred", "false_safe", "critical_missed"},
                        key=lambda g: order.index(g) if g in order else 99)

        def cell(cfg, g):
            n = (counts.get(cfg) or {}).get(g, 0)
            if g.startswith("judge_"):
                if not judged.get(cfg):
                    return "—"
                k = (claim_counts.get(cfg) or {}).get(g, 0)
                return f"{n}/{judged[cfg]} câu ({k} nhận định)"
            return f"{n}/{answered.get(cfg, 0)} câu"

        st.dataframe(pd.DataFrame([{"Nhóm": labels.get(g, g), **{f"Cấu hình {c}": cell(c, g) for c in cfgs}}
                                   for g in groups]), width="stretch", hide_index=True)
        run = os.path.basename(str(cases.get("run_dir") or "").rstrip("\\/"))
        st.caption(f"Lần chạy: {RUN_LABELS.get(run, run or '—')}. "
                   + ("Nhóm của giám khảo chỉ tính trên mẫu đã chấm. " if cases.get("faithfulness_judge_available") else "")
                   + "Nhóm \"chuyển chuyên gia\" đối chiếu với luật vượt phạm vi và nhãn an toàn (bộ QA không có nhãn "
                   "chuẩn \"cần chuyên gia\").")
    else:
        _empty("Chưa phân tích ca.", "python scripts_research/analyze_cases.py")


def render_research_report(data_dir):
    st.markdown(HERO_CSS, unsafe_allow_html=True)
    records = _load_jsonl(os.path.join(data_dir, "foodhealthqa_eval_set.jsonl"))
    manifest_all = _load_json(os.path.join(data_dir, "benchmark_manifest.json")) or {}
    manifest = (manifest_all.get("benchmarks") or {}).get(manifest_all.get("active_version", ""), None)
    runs = _load_runs(data_dir)
    calib, calib_dir = _load_calibration(data_dir)
    analyses = {
        "norm": _load_json(os.path.join(data_dir, "analysis", "normalization_errors.json")),
        "faith": _load_faithfulness(data_dir),
        "cases": _load_json(os.path.join(data_dir, "analysis", "case_analysis.json")),
    }
    _hero(data_dir, records, runs, calib, analyses)
    t1, t2, t3, t4 = st.tabs(["🧪 Kết quả 3 cấu hình A/B/C", "📊 Bộ QA", "📷 Hiệu chỉnh độ tin cậy", "🔍 Phân tích lỗi & ca"])
    with t1:
        _tab_results(runs)
    with t2:
        _tab_dataset(records, manifest)
    with t3:
        _tab_calibration(calib, calib_dir)
    with t4:
        _tab_analysis(analyses)
