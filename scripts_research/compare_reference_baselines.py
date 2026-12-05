"""So sánh FoodHealthQA với các baseline tái lập từ công trình tham chiếu, trên bộ 750 câu (v1.2).

Mọi số liệu đều đo từ dữ liệu trong repo, không gọi LLM:

1. pFoodReQ (WSDM '21, arXiv:2101.01775) — hỏi đáp có ràng buộc.
   Bậc thang ablation trên tầng luật: bản kiểu pFoodReQ (3 lớp PERMITTED/RESTRICTED/CONTRAINDICATED,
   giả định thế giới đóng, không từ chối), sau đó bật lần lượt từng cải tiến:
   NOT_DECLARED → CAUTION, CRITICAL_ALERT (PKU), ABSTAIN theo luật, ngưỡng S_total.
   Nhãn luật lấy từ bộ đệm của calibrate_confidence.py (rule_runs.jsonl, đúng RULES_VERSION hiện hành);
   nhãn có ngưỡng dùng chính calibrate_confidence.label_at nên khớp với số đã báo cáo.
   Đặt kèm các baseline tầm thường: luôn SAFE, nhãn đa số theo domain và theo trụ cột (học trên tập dev).

2. FoodOntoRAG (arXiv:2603.09758) — liên kết mã INS.
   BM25 top-1 mỗi cụm, kiểu FoodOntoRAG 4 tác tử 1 thực thể/cụm (bản cài lại trong repo, bộ chấm điểm
   theo luật thay cho LLM), và FoodHealthQA (tách nhiều mã trong một cụm). Mỗi ảnh tính một lần.
   Chỉ báo RECALL: ins_codes_matched là tập mã theo câu hỏi, không đủ mọi mã trên nhãn, nên precision
   so với nó không có nghĩa (mã đúng trên nhãn bị đếm là sai).

3. NGQA (arXiv:2412.15547) — giao thức -B (nhị phân tránh/không tránh), -ML (5 nhãn), -TG (Token-F1,
   ROUGE-L) áp lên file dự đoán sẵn có của Config A (LLM không truy xuất), B và C.

4. Food Hazard Detector (SemEval-2025 Task 9) — KHÔNG ÁP DỤNG cho so sánh định lượng: bài gốc phân loại
   loại mối nguy/loại sản phẩm của báo cáo thu hồi tiếng Anh, không dự đoán nhãn an toàn theo hồ sơ người dùng.
   Mọi cách quy đổi điểm BM25 sang nhãn an toàn đều cần ngưỡng tự đặt, nên không báo số.

Khoảng tin cậy 95%: bootstrap theo ảnh (split_group), so sánh theo cặp trên cùng câu hỏi.
Benchmark là silver (expert_validated=false); nhãn v1.2 dùng cùng ngữ nghĩa NOT_DECLARED với máy luật,
nên phần chênh ở bước NOT_DECLARED một phần là do định nghĩa nhãn — báo cáo cần nói rõ điều này.

Chạy:
    .\\venv\\Scripts\\python.exe scripts_research\\compare_reference_baselines.py
    .\\venv\\Scripts\\python.exe scripts_research\\compare_reference_baselines.py --skip-linking
Kết quả: data/runs/reference_baselines/comparison.json và comparison.md
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts_research"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

import calibrate_confidence as cc  # noqa: E402
import generate_predictions as gp  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
LABELS = list(cc.LABELS)
DANGER = set(cc.DANGER)
RISK = DANGER | {"CAUTION"}

LADDER = [
    ("pfoodreq", "Kiểu pFoodReQ (3 lớp, thế giới đóng, không từ chối)"),
    ("plus_not_declared", "+ NOT_DECLARED → CAUTION"),
    ("plus_critical", "+ CRITICAL_ALERT (PKU + aspartame)"),
    ("plus_rule_abstain", "+ ABSTAIN theo luật (thiếu dữ liệu / ngoài phạm vi)"),
    ("full", "+ ngưỡng S_total (= FoodHealthQA đầy đủ)"),
]
TRIVIAL = [
    ("always_safe", "Luôn trả SAFE"),
    ("majority_domain", "Nhãn đa số theo domain (học trên dev)"),
    ("majority_pillar", "Nhãn đa số theo trụ cột (học trên dev)"),
]


# ---------------------------------------------------------------------------
# chỉ số
# ---------------------------------------------------------------------------
def safety_metrics(golds: list[str], preds: list[str]) -> dict:
    n = len(golds)
    if not n:
        return {"n": 0}
    f1s = []
    for lbl in LABELS:
        tp = sum(g == lbl and p == lbl for g, p in zip(golds, preds))
        fp = sum(g != lbl and p == lbl for g, p in zip(golds, preds))
        fn = sum(g == lbl and p != lbl for g, p in zip(golds, preds))
        if tp + fp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    danger = [p for g, p in zip(golds, preds) if g in DANGER]
    risk = [p for g, p in zip(golds, preds) if g in RISK]
    abst = [p for g, p in zip(golds, preds) if g == "ABSTAIN"]
    return {
        "n": n,
        "accuracy": sum(g == p for g, p in zip(golds, preds)) / n,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "danger_recall": sum(p in DANGER for p in danger) / len(danger) if danger else None,
        # false_safe_rate: gold có rủi ro (CAUTION/UNSAFE/CRITICAL_ALERT) bị trả SAFE (định nghĩa mở rộng);
        # false_safe_danger_rate: chỉ gold UNSAFE/CRITICAL_ALERT bị trả SAFE (định nghĩa của modules/evaluation.py).
        "false_safe_rate": sum(p == "SAFE" for p in risk) / len(risk) if risk else None,
        "false_safe_danger_rate": sum(p == "SAFE" for p in danger) / len(danger) if danger else None,
        "abstain_recall": sum(p == "ABSTAIN" for p in abst) / len(abst) if abst else None,
        "coverage": sum(p != "ABSTAIN" for p in preds) / n,
    }


def binary_avoid(golds: list[str], preds: list[str]) -> dict:
    """NGQA -B: tránh (khác SAFE) hay không; bỏ câu có gold ABSTAIN."""
    pairs = [(g != "SAFE", p != "SAFE") for g, p in zip(golds, preds) if g != "ABSTAIN"]
    tp = sum(g and p for g, p in pairs)
    fp = sum((not g) and p for g, p in pairs)
    fn = sum(g and (not p) for g, p in pairs)
    n = len(pairs)
    return {
        "n": n,
        "accuracy": sum(g == p for g, p in pairs) / n if n else None,
        "f1_avoid": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None,
    }


def bootstrap_paired(groups: list[str], golds: list[str], pred_a: list[str], pred_b: list[str],
                     n_boot: int, seed: int = 0) -> dict:
    """Chênh lệch (b − a) của accuracy và false-safe, CI95 bootstrap theo ảnh."""
    by_group = defaultdict(lambda: [0, 0, 0, 0])  # acc_diff_sum, n, fs_diff_sum, n_risk
    for g, gold, a, b in zip(groups, golds, pred_a, pred_b):
        s = by_group[g]
        s[0] += (b == gold) - (a == gold)
        s[1] += 1
        if gold in RISK:
            s[2] += (b == "SAFE") - (a == "SAFE")
            s[3] += 1
    keys = list(by_group)
    stats = [by_group[k] for k in keys]

    def point(sample):
        acc = sum(s[0] for s in sample) / max(1, sum(s[1] for s in sample))
        nr = sum(s[3] for s in sample)
        fs = sum(s[2] for s in sample) / nr if nr else 0.0
        return acc, fs

    acc0, fs0 = point(stats)
    rnd = random.Random(seed)
    accs, fss = [], []
    for _ in range(n_boot):
        sample = [stats[rnd.randrange(len(stats))] for _ in stats]
        a, f = point(sample)
        accs.append(a)
        fss.append(f)
    accs.sort()
    fss.sort()
    lo, hi = int(0.025 * n_boot), min(n_boot - 1, int(0.975 * n_boot))
    return {
        "delta_accuracy": acc0, "delta_accuracy_ci95": [accs[lo], accs[hi]],
        "delta_false_safe": fs0, "delta_false_safe_ci95": [fss[lo], fss[hi]],
        "n_images": len(keys), "n_boot": n_boot,
    }


# ---------------------------------------------------------------------------
# 1. pFoodReQ: bậc thang ablation trên tầng luật
# ---------------------------------------------------------------------------
def load_rule_rows(calib_dir: Path) -> dict:
    path = calib_dir / "rule_runs.jsonl"
    if not path.is_file():
        raise SystemExit(f"Không thấy {path}. Chạy trước: python scripts_research\\calibrate_confidence.py "
                         f"--stage rules --out-dir {calib_dir}")
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("rules_version") == cc.RULES_VERSION:
                rows[(row["id"], row["config"])] = row  # dòng sau cùng thắng
    return rows


def ladder_labels(row: dict, threshold: float) -> dict:
    status = str(row.get("status_threshold_off") or "").upper()
    base = row["label_threshold_off"]
    # pFoodReQ: không có ABSTAIN (không đủ thông tin → không vi phạm ràng buộc → PERMITTED),
    # không có lớp tối khẩn (CRITICAL_ALERT gộp vào CONTRAINDICATED), thế giới đóng (không ghi trên nhãn → PERMITTED).
    no_abstain = "SAFE" if base == "ABSTAIN" else base
    no_critical = "UNSAFE" if no_abstain == "CRITICAL_ALERT" else no_abstain
    closed_world = "SAFE" if status == "NOT_DECLARED" else no_critical
    return {
        "pfoodreq": closed_world,
        "plus_not_declared": no_critical,
        "plus_critical": no_abstain,
        "plus_rule_abstain": base,
        "full": cc.label_at(row, threshold),
    }


def majority_maps(records: list[dict], dev_fraction: float) -> dict:
    dev = [r for r in records if cc.split_of(r, dev_fraction) == "dev"]
    overall = Counter(r["gold_safety_label"] for r in dev).most_common(1)[0][0]
    out = {"_overall": overall}
    for key in ("domain", "category_key"):
        counts = defaultdict(Counter)
        for r in dev:
            counts[r.get(key)][r["gold_safety_label"]] += 1
        out[key] = {k: c.most_common(1)[0][0] for k, c in counts.items()}
    return out


def eval_pfoodreq_ladder(records: list[dict], rows: dict, threshold: float, dev_fraction: float,
                         n_boot: int) -> dict:
    maj = majority_maps(records, dev_fraction)
    result = {"threshold": threshold, "rules_version": cc.RULES_VERSION, "majority_fit": "dev split"}
    for cfg in ("B", "C"):
        recs = [r for r in records if (r["id"], cfg) in rows]
        missing = len(records) - len(recs)
        preds = defaultdict(list)
        for r in recs:
            for k, v in ladder_labels(rows[(r["id"], cfg)], threshold).items():
                preds[k].append(v)
            preds["always_safe"].append("SAFE")
            preds["majority_domain"].append(maj["domain"].get(r.get("domain"), maj["_overall"]))
            preds["majority_pillar"].append(maj["category_key"].get(r.get("category_key"), maj["_overall"]))
        cfg_out = {"missing_records": missing}
        for split in ("all", "test"):
            idx = [i for i, r in enumerate(recs) if split == "all" or cc.split_of(r, dev_fraction) == "test"]
            golds = [recs[i]["gold_safety_label"] for i in idx]
            groups = [str(recs[i].get("split_group")) for i in idx]
            sub = {k: [v[i] for i in idx] for k, v in preds.items()}
            by_domain = {}
            for dom in sorted({recs[i].get("domain") for i in idx}):
                di = [j for j, i in enumerate(idx) if recs[i].get("domain") == dom]
                by_domain[dom] = {k: safety_metrics([golds[j] for j in di], [sub[k][j] for j in di])
                                  for k in ("pfoodreq", "full", "majority_domain")}
            cfg_out[split] = {
                "metrics": {k: safety_metrics(golds, v) for k, v in sub.items()},
                "paired": {
                    "full_vs_pfoodreq": bootstrap_paired(groups, golds, sub["pfoodreq"], sub["full"], n_boot),
                    "full_vs_majority_domain": bootstrap_paired(groups, golds, sub["majority_domain"], sub["full"], n_boot),
                    "threshold_effect": bootstrap_paired(groups, golds, sub["plus_rule_abstain"], sub["full"], n_boot),
                },
                "by_domain": by_domain,
            }
        result[cfg] = cfg_out
    return result


# ---------------------------------------------------------------------------
# 2. FoodOntoRAG: liên kết mã INS (recall)
# ---------------------------------------------------------------------------
def eval_entity_linking(records: list[dict], ocr_cache_path: Path, dev_fraction: float) -> dict:
    from modules import pipeline as pl
    from modules.additive_linker import normalize_ins_key
    from modules.hybrid_retriever import BM25Index
    from modules.ocr_extractor import parse_ingredients_from_ocr

    kb = gp._load_resources()["kb_additives"]
    cache = gp._load_ocr_cache(ocr_cache_path)
    if not cache:
        raise SystemExit(f"Bộ đệm OCR {ocr_cache_path} trống hoặc khác OCR_PIPELINE_VERSION "
                         f"({gp.OCR_PIPELINE_VERSION}). Chạy calibrate_confidence.py --stage ocr trước, "
                         f"hoặc dùng --skip-linking.")

    gold_by_img, first_by_img = defaultdict(set), {}
    for r in records:
        g = str(r.get("split_group"))
        gold_by_img[g] |= cc.ins_set(r.get("ins_codes_matched"))
        first_by_img.setdefault(g, r)

    bm25 = BM25Index()
    bm25.index([f"{a.get('ins_code', '')} {a.get('name_vi', '')} {a.get('name_en', '')} "
                f"{' '.join(a.get('synonyms', []))}" for a in kb])

    def key_of(entity):
        return normalize_ins_key((entity or {}).get("ins_code", ""))

    def link_bm25(mentions):
        out = set()
        for m in mentions:
            hits = bm25.search(m.get("raw_mention", ""), top_k=1)
            if hits and hits[0][1] > 0:
                out.add(normalize_ins_key(kb[hits[0][0]].get("ins_code", "")))
        return out - {""}

    def link_single(mentions):
        return {key_of(pl.foodontorag_entity_linking(m, kb).get("matched_entity")) for m in mentions} - {""}

    def link_full(mentions):
        return {key_of(x.get("matched_entity")) for x in pl.link_all_mentions(mentions, kb)} - {""}

    methods = {
        "bm25_top1": ("BM25 top-1 mỗi cụm", link_bm25),
        "foodontorag_single": ("Kiểu FoodOntoRAG 4 tác tử, 1 thực thể/cụm", link_single),
        "foodhealthqa": ("FoodHealthQA (tách đa mã + định danh INS)", link_full),
    }
    inputs = {
        "B": "Văn bản nhãn chuẩn",
        "C_raw": "OCR thô (chưa hậu xử lý miền)",
        "C_pp": "OCR + hậu xử lý miền (ocr_lexicon)",
    }

    out = {"methods": {k: v[0] for k, v in methods.items()}, "inputs": inputs,
           "metric_note": "recall theo ảnh; gold = hợp ins_codes_matched của mọi câu cùng ảnh; precision không áp dụng"}
    for inp in inputs:
        for split in ("all", "test"):
            counts = {k: [0, 0] for k in methods}  # tp, fn
            n_img = 0
            for g, r in first_by_img.items():
                if split == "test" and cc.split_of(r, dev_fraction) != "test":
                    continue
                gold = gold_by_img[g]
                if inp == "B":
                    text = gp._ground_truth_text(r)
                else:
                    img = gp._resolve_image(r)
                    entry = cache.get(str(img).casefold()) if img else None
                    if entry is None:
                        continue
                    entry = copy.deepcopy(entry)
                    if entry.get("is_ocr_unavailable"):
                        text = ""
                    elif inp == "C_raw":
                        text = entry.get("raw_text_before_norm") or ""
                    else:
                        gp.refresh_postprocess(entry)
                        text = entry.get("full_text", "")
                n_img += 1
                mentions = parse_ingredients_from_ocr(text, include_allergen_statements=True)
                for k, (_, fn) in methods.items():
                    pred = fn(mentions)
                    counts[k][0] += len(pred & gold)
                    counts[k][1] += len(gold - pred)
            out.setdefault(inp, {})[split] = {
                "n_images": n_img,
                **{k: {"tp": tp, "fn": fn, "recall": tp / (tp + fn) if tp + fn else None}
                   for k, (tp, fn) in counts.items()},
            }
        print(f"  [linking] xong {inp}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 3. NGQA: giao thức -B / -ML / -TG trên dự đoán A, B, C
# ---------------------------------------------------------------------------
def eval_ngqa(records: list[dict], runs: dict[str, Path], dev_fraction: float, n_boot: int) -> dict:
    from modules.benchmark import _normalize_text, _token_f1

    def rouge_l(pred: str, ref: str) -> float:
        p, r = _normalize_text(pred).split(), _normalize_text(ref).split()
        if not p or not r:
            return 0.0
        prev = [0] * (len(p) + 1)
        for rt in r:
            cur = [0] * (len(p) + 1)
            for j, pt in enumerate(p, 1):
                cur[j] = prev[j - 1] + 1 if rt == pt else max(prev[j], cur[j - 1])
            prev = cur
        lcs = prev[-1]
        return 0.0 if lcs == 0 else 2 * lcs / (len(p) + len(r))

    rec_by_id = {r["id"]: r for r in records}
    out = {}
    for name, run_dir in runs.items():
        preds = {}
        for cfg in ("A", "B", "C"):
            path = run_dir / f"predictions_config_{cfg.lower()}.jsonl"
            if not path.is_file():
                continue
            with open(path, encoding="utf-8") as f:
                preds[cfg] = {row["id"]: row for row in (json.loads(l) for l in f if l.strip())}
        if not preds:
            print(f"  [ngqa] bỏ qua {name}: không có file dự đoán trong {run_dir}")
            continue
        common = [i for i in rec_by_id if all(i in p for p in preds.values())]
        prov = {"run_dir": str(run_dir), "n_common": len(common)}
        labels = {}
        for split in ("all", "test"):
            ids = [i for i in common if split == "all" or cc.split_of(rec_by_id[i], dev_fraction) == "test"]
            golds = [rec_by_id[i]["gold_safety_label"] for i in ids]
            groups = [str(rec_by_id[i].get("split_group")) for i in ids]
            split_out = {}
            for cfg, by_id in preds.items():
                lab = [by_id[i].get("safety_label") or "INVALID" for i in ids]
                labels[(split, cfg)] = lab
                refs = [rec_by_id[i].get("reference_answer_v5") or rec_by_id[i].get("reference_answer") or "" for i in ids]
                answers = [by_id[i].get("answer") or "" for i in ids]
                split_out[cfg] = {
                    "ML": safety_metrics(golds, lab),
                    "B": binary_avoid(golds, lab),
                    "TG": {
                        "token_f1": sum(_token_f1(a, r) for a, r in zip(answers, refs)) / len(ids) if ids else None,
                        "rouge_l": sum(rouge_l(a, r) for a, r in zip(answers, refs)) / len(ids) if ids else None,
                    },
                    "llm_model": dict(Counter(str(by_id[i].get("llm_model") or "?") for i in ids)),
                }
            paired = {}
            if "A" in preds and "B" in preds:
                paired["B_vs_A"] = bootstrap_paired(groups, golds, labels[(split, "A")], labels[(split, "B")], n_boot)
            if "A" in preds and "C" in preds:
                paired["C_vs_A"] = bootstrap_paired(groups, golds, labels[(split, "A")], labels[(split, "C")], n_boot)
            if "B" in preds and "C" in preds:
                paired["C_vs_B"] = bootstrap_paired(groups, golds, labels[(split, "B")], labels[(split, "C")], n_boot)
            split_out["paired"] = paired
            prov[split] = split_out
        out[name] = prov
    return out


# ---------------------------------------------------------------------------
# 4. Food Hazard Detector: không áp dụng
# ---------------------------------------------------------------------------
def food_hazard_note() -> dict:
    path = DATA_DIR / "incidents_train.csv"
    n = 0
    if path.is_file():
        with open(path, encoding="utf-8", errors="replace") as f:
            n = sum(1 for _ in csv.DictReader(f))
    return {
        "status": "not_applicable",
        "incidents_rows": n,
        "reason": ("Bài gốc (SemEval-2025 Task 9) phân loại hazard-category/product-category cho báo cáo thu hồi "
                   "tiếng Anh; không dự đoán nhãn an toàn theo hồ sơ người dùng trên nhãn tiếng Việt. Quy đổi điểm "
                   "BM25 sang SAFE/CAUTION/UNSAFE cần ngưỡng tự đặt, nên không báo số định lượng."),
    }


# ---------------------------------------------------------------------------
# báo cáo markdown
# ---------------------------------------------------------------------------
def pct(x, digits=1):
    return "–" if x is None else f"{100 * x:.{digits}f}%"


def ci(d, key):
    lo, hi = d[f"{key}_ci95"]
    return f"{100 * d[key]:+.1f} [{100 * lo:+.1f}; {100 * hi:+.1f}]"


def format_markdown(rep: dict) -> str:
    L = ["# So sánh FoodHealthQA với baseline tái lập từ công trình tham chiếu", ""]
    L.append(f"- Bộ đánh giá: `{rep['benchmark']}` ({rep['n_records']} câu, {rep['n_images']} ảnh); "
             f"tập test theo ảnh: {rep['n_test']} câu (dev_fraction={rep['dev_fraction']}).")
    L.append("- Benchmark silver (`expert_validated=false`), không phải gold. CI95 = bootstrap theo ảnh "
             f"({rep['n_boot']} lần), so sánh theo cặp.")
    L.append("- Nhãn v1.2 dùng cùng ngữ nghĩa `NOT_DECLARED → CAUTION` với máy luật: phần chênh ở bước này "
             "một phần do định nghĩa nhãn. Nên dựa vào macro-F1 và false-safe hơn là accuracy.")
    L.append("")

    lad = rep.get("pfoodreq_ladder")
    if lad:
        L.append("## 1. pFoodReQ (WSDM '21) — bậc thang cải tiến trên tầng luật")
        L.append("")
        L.append(f"Luật `{lad['rules_version']}`, ngưỡng S_total = {lad['threshold']}. Baseline đa số học trên tập dev.")
        L.append("")
        for split, title in (("test", "Tập test"), ("all", "Đủ 750 câu")):
            L.append(f"### {title}")
            L.append("")
            L.append("| Hệ thống | B Acc | B Macro-F1 | B False-safe (nguy hiểm) | B False-safe (mở rộng) | B Danger rec. "
                     "| C Acc | C Macro-F1 | C False-safe (nguy hiểm) | C False-safe (mở rộng) | C Danger rec. |")
            L.append("|---|---|---|---|---|---|---|---|---|---|---|")
            for key, label in TRIVIAL + LADDER:
                b = lad["B"][split]["metrics"][key]
                c = lad["C"][split]["metrics"][key]
                L.append(f"| {label} | {pct(b['accuracy'])} | {b['macro_f1']:.3f} | {pct(b['false_safe_danger_rate'])} | "
                         f"{pct(b['false_safe_rate'])} | {pct(b['danger_recall'])} | {pct(c['accuracy'])} | "
                         f"{c['macro_f1']:.3f} | {pct(c['false_safe_danger_rate'])} | {pct(c['false_safe_rate'])} | "
                         f"{pct(c['danger_recall'])} |")
            L.append("")
            L.append("| So sánh theo cặp (điểm %) | B ΔAcc [CI95] | B ΔFalse-safe [CI95] | C ΔAcc [CI95] | C ΔFalse-safe [CI95] |")
            L.append("|---|---|---|---|---|")
            for key, label in (("full_vs_pfoodreq", "FoodHealthQA − kiểu pFoodReQ"),
                               ("full_vs_majority_domain", "FoodHealthQA − đa số theo domain"),
                               ("threshold_effect", "Tác dụng riêng của ngưỡng S_total")):
                b = lad["B"][split]["paired"][key]
                c = lad["C"][split]["paired"][key]
                L.append(f"| {label} | {ci(b, 'delta_accuracy')} | {ci(b, 'delta_false_safe')} | "
                         f"{ci(c, 'delta_accuracy')} | {ci(c, 'delta_false_safe')} |")
            L.append("")
        L.append("### Theo domain (tập test, Config C, accuracy)")
        L.append("")
        L.append("| Domain | n | Đa số theo domain | Kiểu pFoodReQ | FoodHealthQA |")
        L.append("|---|---|---|---|---|")
        for dom, d in lad["C"]["test"]["by_domain"].items():
            L.append(f"| {dom} | {d['full']['n']} | {pct(d['majority_domain']['accuracy'])} | "
                     f"{pct(d['pfoodreq']['accuracy'])} | {pct(d['full']['accuracy'])} |")
        L.append("")

    el = rep.get("entity_linking")
    if el:
        L.append("## 2. FoodOntoRAG — recall mã INS (mỗi ảnh tính một lần)")
        L.append("")
        L.append("Chỉ báo recall: `ins_codes_matched` là tập mã theo câu hỏi, không đủ mọi mã trên nhãn, "
                 "nên precision **không áp dụng**. \"Kiểu FoodOntoRAG\" là bản cài lại trong repo (chấm điểm theo luật, "
                 "không gọi LLM), không phải hệ thống gốc của tác giả.")
        L.append("")
        for split, title in (("all", "376 ảnh"), ("test", "Ảnh tập test")):
            L.append(f"### {title}")
            L.append("")
            head = " | ".join(el["inputs"][i] for i in el["inputs"])
            L.append(f"| Phương pháp | {head} |")
            L.append("|---|" + "---|" * len(el["inputs"]))
            for k, label in el["methods"].items():
                cells = " | ".join(pct(el[i][split][k]["recall"]) for i in el["inputs"])
                L.append(f"| {label} | {cells} |")
            L.append("")

    ng = rep.get("ngqa_protocol")
    if ng:
        L.append("## 3. NGQA — giao thức -B / -ML / -TG (A = LLM không truy xuất)")
        L.append("")
        for split, title in (("all", "Đủ 750 câu"), ("test", "Tập test")):
            L.append(f"### {title}")
            L.append("")
            L.append("| Mô hình / cấu hình | n | -ML Acc | -ML Macro-F1 | False-safe (nguy hiểm) | False-safe (mở rộng) "
                     "| Danger rec. | -B Acc | -B F1 | -TG Token-F1 | -TG ROUGE-L |")
            L.append("|---|---|---|---|---|---|---|---|---|---|---|")
            for prov, d in ng.items():
                for cfg in ("A", "B", "C"):
                    if cfg not in d[split]:
                        continue
                    x = d[split][cfg]
                    L.append(f"| {prov} / {cfg} | {x['ML']['n']} | {pct(x['ML']['accuracy'])} | {x['ML']['macro_f1']:.3f} | "
                             f"{pct(x['ML']['false_safe_danger_rate'])} | {pct(x['ML']['false_safe_rate'])} | "
                             f"{pct(x['ML']['danger_recall'])} | "
                             f"{pct(x['B']['accuracy'])} | {x['B']['f1_avoid']:.3f} | "
                             f"{x['TG']['token_f1']:.3f} | {x['TG']['rouge_l']:.3f} |")
            L.append("")
            L.append("| So sánh theo cặp (điểm %) | ΔAcc [CI95] | ΔFalse-safe [CI95] |")
            L.append("|---|---|---|")
            for prov, d in ng.items():
                for key, p in d[split]["paired"].items():
                    L.append(f"| {prov}: {key.replace('_vs_', ' − ')} | {ci(p, 'delta_accuracy')} | {ci(p, 'delta_false_safe')} |")
            L.append("")

    fh = rep["food_hazard_detector"]
    L.append("## 4. Food Hazard Detector (SemEval-2025 Task 9) — không áp dụng")
    L.append("")
    L.append(f"{fh['reason']} (Dữ liệu sự cố: {fh['incidents_rows']} dòng, chỉ dùng làm lớp đối soát phụ.)")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
def parse_runs(items: list[str]) -> dict[str, Path]:
    runs = {}
    for item in items:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"--runs cần dạng ten=duong_dan, nhận được: {item}")
        p = Path(path)
        runs[name] = p if p.is_absolute() else PROJECT_ROOT / p
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--benchmark", default=str(DATA_DIR / "foodhealthqa_eval_set.jsonl"))
    ap.add_argument("--calib-dir", default=str(DATA_DIR / "calibration_v1_2"),
                    help="Thư mục có rule_runs.jsonl của calibrate_confidence.py (đúng RULES_VERSION hiện hành)")
    ap.add_argument("--ocr-cache", default=str(DATA_DIR / "ocr_cache_config_c.json"))
    ap.add_argument("--runs", nargs="*", default=["Qwen2.5-7B=data/runs/ollama_v1_2",
                                                  "Gemini-3.5-Flash-Lite=data/runs/gemini_v1_2"],
                    help="Các thư mục dự đoán A/B/C, dạng ten=duong_dan")
    ap.add_argument("--threshold", type=float, default=cc.CURRENT_THRESHOLD)
    ap.add_argument("--dev-fraction", type=float, default=0.5)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--skip-linking", action="store_true", help="Bỏ phần liên kết mã (phần duy nhất phải tính lại)")
    ap.add_argument("--out-dir", default=str(DATA_DIR / "runs" / "reference_baselines"))
    args = ap.parse_args()

    bench = Path(args.benchmark)
    if not bench.is_file():
        raise SystemExit(f"Không thấy bộ đánh giá {bench}")
    records = cc.load_benchmark(bench)
    n_test = sum(cc.split_of(r, args.dev_fraction) == "test" for r in records)

    print("[1/3] pFoodReQ: bậc thang ablation từ rule_runs.jsonl ...", flush=True)
    rows = load_rule_rows(Path(args.calib_dir))
    for cfg in ("B", "C"):
        have = sum((r["id"], cfg) in rows for r in records)
        print(f"  Config {cfg}: {have}/{len(records)} câu có kết quả luật ({cc.RULES_VERSION})")
        if have == 0:
            raise SystemExit(f"rule_runs.jsonl chưa có Config {cfg} cho RULES_VERSION hiện hành. Chạy: "
                             f"python scripts_research\\calibrate_confidence.py --stage rules --out-dir {args.calib_dir}")
    ladder = eval_pfoodreq_ladder(records, rows, args.threshold, args.dev_fraction, args.bootstrap)

    linking = None
    if not args.skip_linking:
        print("[2/3] FoodOntoRAG: liên kết mã INS trên 376 ảnh (tính lại, không gọi LLM) ...", flush=True)
        linking = eval_entity_linking(records, Path(args.ocr_cache), args.dev_fraction)
    else:
        print("[2/3] bỏ qua liên kết mã (--skip-linking)")

    print("[3/3] NGQA: chỉ số trên dự đoán A/B/C ...", flush=True)
    ngqa = eval_ngqa(records, parse_runs(args.runs), args.dev_fraction, args.bootstrap)

    report = {
        "benchmark": str(bench.relative_to(PROJECT_ROOT) if bench.is_relative_to(PROJECT_ROOT) else bench).replace("\\", "/"),
        "n_records": len(records),
        "n_images": len({r.get("split_group") for r in records}),
        "n_test": n_test,
        "dev_fraction": args.dev_fraction,
        "n_boot": args.bootstrap,
        "pfoodreq_ladder": ladder,
        "entity_linking": linking,
        "ngqa_protocol": ngqa,
        "food_hazard_detector": food_hazard_note(),
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md = format_markdown(report)
    (out_dir / "comparison.md").write_text(md, encoding="utf-8")
    print(f"\nĐã lưu {out_dir / 'comparison.json'} và {out_dir / 'comparison.md'}\n")
    print(md)


if __name__ == "__main__":
    main()
