"""Chấm liên kết mã INS bằng gold GÁN TAY theo ảnh (data/gold_linking/gold_<người>.csv).

Gold do người đọc toàn văn thành phần và liệt kê mọi phụ gia (sample_linking_gold.py), không phụ thuộc parser hay
linker của hệ thống — thay cho `ins_codes_matched` (sinh từ linker v4, vòng tròn, thiếu mã).

Phương pháp (cùng ảnh, cùng gold; mỗi phương pháp tự tách cụm bằng parse_ingredients_from_ocr rồi liên kết):
  bm25_top1          BM25 top-1 mỗi cụm trên danh mục mã
  foodontorag_rule   kiểu FoodOntoRAG theo luật (pipeline.foodontorag_entity_linking, 1 thực thể/cụm)
  foodontorag_llm    FoodOntoRAG 4 tác tử có LLM, cấu hình bám bài báo (foodontorag_llm_baseline.py) — dùng chung
                     bộ đệm LLM với script đó; thiếu thì gọi LLM (dừng giữa chừng → chạy lại để tiếp)
  foodhealthqa       hệ thống đầy đủ (pipeline.link_all_mentions: định danh tất định + tách nhiều mã/cụm)
Đầu vào: B (văn bản nhãn chuẩn), C_raw (OCR thô), C_pp (OCR + hậu xử lý miền).

Chỉ số theo ảnh, gộp micro: precision, recall, F1 — chặt (khớp cả loại con: 500(ii) ≠ 500) và nới (chỉ khớp mã gốc).
Có trọng số theo tầng (sample_key.json: population_s / sampled_s) để suy ra toàn tập test; kèm số không trọng số.
Recall tách 2 nhóm: mã có SỐ in trên nhãn và mã chỉ ghi TÊN (người gán tra ra mã).
CI95: bootstrap phân tầng theo ảnh; so cặp trên cùng mẫu bootstrap.
Phân tích độ nhạy: bỏ các ảnh người gán đánh dấu không chắc.

File gán: đọc được UTF-8 hoặc ANSI (Excel lưu "CSV" thường là cp1258); anh_id mất số 0 đầu ("7") được bù thành "0007";
nhận cả dạng một dòng/ảnh với mã ngăn bằng ";" lẫn dạng nhiều dòng/ảnh. "0" = ảnh không có phụ gia; "?" bị bỏ qua
(phụ gia không định danh được, không có mã để so).

Chạy:
    # không gọi LLM (3 phương pháp còn lại), nhanh:
    .\\venv\\Scripts\\python.exe scripts_research\\score_linking_gold.py --skip-llm
    # đủ 4 phương pháp:
    $env:GEMINI_MODEL="gemini-3.5-flash-lite"; $env:GEMINI_STRICT_MODEL="1"
    .\\venv\\Scripts\\python.exe scripts_research\\score_linking_gold.py --llm-provider gemini
Kết quả: data/runs/linking_gold/<gold>/ (summary.md, summary.json, errors.csv)
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts_research"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

import calibrate_confidence as cc  # noqa: E402
import foodontorag_llm_baseline as fb  # noqa: E402
import generate_predictions as gp  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
METHODS = {
    "bm25_top1": "BM25 top-1 mỗi cụm",
    "foodontorag_rule": "Kiểu FoodOntoRAG theo luật (1 thực thể/cụm)",
    "foodontorag_llm": "FoodOntoRAG có LLM (cấu hình bài báo)",
    "foodhealthqa": "FoodHealthQA (định danh tất định + tách nhiều mã)",
}
INPUTS = {"B": "Văn bản nhãn chuẩn", "C_raw": "OCR thô", "C_pp": "OCR + hậu xử lý miền"}
PAIRS = [("foodhealthqa", "foodontorag_llm"), ("foodontorag_llm", "foodontorag_rule"),
         ("foodhealthqa", "foodontorag_rule"), ("foodhealthqa", "bm25_top1")]
CODE_OK = re.compile(r"\d{3,4}[a-z]?(?:\((?:i|ii|iii|iv|v|vi|vii|viii|ix|x)\))?", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Gold
# ---------------------------------------------------------------------------
def read_text_any(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1258", "cp1252"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"Không đọc được {path} (thử UTF-8, cp1258, cp1252).")


def load_gold(path: Path, key_images: set[str]) -> tuple[dict, dict, list[str]]:
    from modules.additive_linker import normalize_ins_key

    text, enc = read_text_any(path)
    gold: dict[str, set[str]] = {}
    uncertain: dict[str, bool] = {}
    problems: list[str] = []
    for i, row in enumerate(csv.DictReader(text.splitlines()), 2):
        g = str(row.get("anh_id") or "").strip()
        if not g:
            continue
        g = g.zfill(4)
        gold.setdefault(g, set())
        uncertain[g] = uncertain.get(g, False) or bool(str(row.get("khong_chac") or "").strip())
        for c in str(row.get("gold_ins") or "").replace(",", ";").split(";"):
            c = c.strip()
            if not c or c in ("0", "?"):
                continue
            c = re.sub(r"^(?:ins|e)\s*", "", c, flags=re.IGNORECASE).replace(" ", "")
            if not CODE_OK.fullmatch(c):
                problems.append(f"dòng {i} (ảnh {g}): mã sai định dạng '{c}'")
                continue
            gold[g].add(normalize_ins_key(c))
    missing = key_images - set(gold)
    extra = set(gold) - key_images
    if missing:
        problems.append(f"ảnh trong mẫu nhưng chưa gán: {sorted(missing)}")
    if extra:
        problems.append(f"ảnh không thuộc mẫu (bỏ qua): {sorted(extra)}")
        for g in extra:
            gold.pop(g, None)
    return gold, {"encoding": enc, "uncertain": uncertain}, problems


def base_code(k: str) -> str:
    m = re.match(r"\d{3,4}", k)
    return m.group(0) if m else k


def printed_on_label(code: str, text: str) -> bool:
    b = re.match(r"\d{3,4}[a-z]?", code)
    b = b.group(0) if b else code
    return bool(re.search(rf"(?<![\d,.]){re.escape(b)}(?!\d)", text.casefold()))


# ---------------------------------------------------------------------------
# Chỉ số
# ---------------------------------------------------------------------------
def prf(tp: float, fp: float, fn: float) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"precision": p, "recall": r, "f1": f}


def counts(pred: set[str], gold: set[str], lenient: bool) -> tuple[int, int, int]:
    if lenient:
        pred, gold = {base_code(x) for x in pred}, {base_code(x) for x in gold}
    return len(pred & gold), len(pred - gold), len(gold - pred)


def aggregate(per_img: dict, images: list[str], weights: dict, method: str, lenient: bool) -> dict:
    tp = fp = fn = 0.0
    for g in images:
        a, b, c = per_img[g][method]["lenient" if lenient else "strict"]
        w = weights[g]
        tp, fp, fn = tp + w * a, fp + w * b, fn + w * c
    return prf(tp, fp, fn)


def bootstrap(per_img, images, weights, strata, n_boot, seed=2026):
    by_s = defaultdict(list)
    for g in images:
        by_s[strata[g]].append(g)
    rng = random.Random(seed)
    dist = {m: [] for m in METHODS}
    diffs = {f"{a}-{b}": [] for a, b in PAIRS}
    for _ in range(n_boot):
        sample = [by_s[s][rng.randrange(len(v))] for s, v in by_s.items() for _ in v]
        f1 = {}
        for m in METHODS:
            if all(m in per_img[g] for g in sample):
                f1[m] = aggregate(per_img, sample, weights, m, False)["f1"] or 0.0
                dist[m].append(f1[m])
        for a, b in PAIRS:
            if a in f1 and b in f1:
                diffs[f"{a}-{b}"].append(f1[a] - f1[b])

    def ci(xs):
        if not xs:
            return None
        xs = sorted(xs)
        return [xs[int(0.025 * len(xs))], xs[min(int(0.975 * len(xs)), len(xs) - 1)]]

    return {m: ci(v) for m, v in dist.items()}, {k: ci(v) for k, v in diffs.items()}


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default=str(DATA_DIR / "gold_linking" / "gold_A.csv"))
    ap.add_argument("--sample-key", default=None, help="Mặc định sample_key.json cạnh file gold")
    ap.add_argument("--benchmark", default=str(DATA_DIR / "foodhealthqa_eval_set.jsonl"))
    ap.add_argument("--ocr-cache", default=str(DATA_DIR / "ocr_cache_config_c.json"))
    ap.add_argument("--inputs", nargs="+", default=list(INPUTS), choices=list(INPUTS))
    ap.add_argument("--skip-llm", action="store_true", help="Bỏ phương pháp FoodOntoRAG có LLM")
    ap.add_argument("--llm-provider", choices=["gemini", "ollama"], default=None)
    ap.add_argument("--llm-cache-dir", default=None,
                    help="Mặc định data/runs/foodontorag_llm/<provider> (dùng chung đệm với foodontorag_llm_baseline)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    from modules import llm_keys
    from modules import pipeline as pl
    from modules.additive_linker import normalize_ins_key
    from modules.hybrid_retriever import BM25Index
    from modules.ocr_extractor import parse_ingredients_from_ocr

    gold_path = Path(args.gold)
    key_path = Path(args.sample_key) if args.sample_key else gold_path.parent / "sample_key.json"
    key = json.loads(key_path.read_text(encoding="utf-8"))
    key_images = set(key["images"])
    gold, gmeta, problems = load_gold(gold_path, key_images)
    print(f"Gold: {gold_path} (mã hóa {gmeta['encoding']}) | {len(gold)} ảnh | {sum(map(len, gold.values()))} mã")
    for pr in problems:
        print(f"  ⚠ {pr}")
    images = sorted(gold)
    strata = {g: key["images"][g]["stratum"] for g in images}
    pop, smp = key["stratum_population"], defaultdict(int)
    for g in images:
        smp[strata[g]] += 1
    weights = {g: pop[strata[g]] / smp[strata[g]] for g in images}
    ones = {g: 1.0 for g in images}

    records = cc.load_benchmark(Path(args.benchmark))
    first_by_img = {}
    for r in records:
        first_by_img.setdefault(str(r.get("split_group")), r)
    kb = gp._load_resources()["kb_additives"]
    cache = gp._load_ocr_cache(Path(args.ocr_cache)) if {"C_raw", "C_pp"} & set(args.inputs) else {}
    if {"C_raw", "C_pp"} & set(args.inputs) and not cache:
        ap.error(f"Bộ đệm OCR {args.ocr_cache} trống hoặc khác OCR_PIPELINE_VERSION; chạy calibrate_confidence.py "
                 f"--stage ocr hoặc dùng --inputs B.")

    def key_of(entity):
        return normalize_ins_key((entity or {}).get("ins_code", ""))

    vocab = fb.build_target_vocabulary(kb, "registry")
    bm25 = BM25Index()
    bm25.index([fb.PaperRetriever._doc(a) for a in vocab])

    def link_bm25(ms):
        out = set()
        for m in ms:
            hits = bm25.search(m.get("raw_mention", ""), top_k=1)
            if hits and hits[0][1] > 0:
                out.add(key_of(vocab[hits[0][0]]))
        return out - {""}

    def link_rule(ms):
        return {key_of(pl.foodontorag_entity_linking(m, kb).get("matched_entity")) for m in ms} - {""}

    def link_full(ms):
        return {key_of(x.get("matched_entity")) for x in pl.link_all_mentions(ms, kb)} - {""}

    methods = dict(METHODS)
    agent = llm = None
    if args.skip_llm:
        methods.pop("foodontorag_llm")
    else:
        gp._load_dotenv()
        if args.llm_provider:
            pl.set_llm_provider(args.llm_provider)
        provider = pl.get_llm_provider()
        model_tag = pl.get_ollama_model() if provider == "ollama" else \
            (os.environ.get("GEMINI_MODEL") or "gemini-fallback").strip()
        if provider == "gemini" and not llm_keys.get_pool().keys:
            ap.error("Chưa có khóa Gemini (GEMINI_API_KEYS trong .env) — hoặc dùng --skip-llm")
        if provider == "ollama":
            ok, msg = pl.ollama_status()
            if not ok:
                ap.error(msg)
        llm_keys.set_strict(True)
        cache_dir = Path(args.llm_cache_dir) if args.llm_cache_dir else DATA_DIR / "runs" / "foodontorag_llm" / provider
        cache_dir.mkdir(parents=True, exist_ok=True)
        llm = fb.LLMCache(cache_dir / "llm_cache.jsonl", provider, model_tag, dry_run=False)
        # cấu hình mặc định của foodontorag_llm_baseline (bám bài báo) → dùng chung đệm
        retriever = fb.PaperRetriever(vocab, 15, 15, "bge-m3")
        agent = fb.FoodOntoRAGLLM(retriever, llm, top_k=30, tau_loop=0.70, max_loops=1, n_synonyms=5)
        print(f"LLM: {provider} / {model_tag} | đệm: {cache_dir / 'llm_cache.jsonl'} ({len(llm.data)} câu trả lời)")

    def mentions_for(inp, g):
        r = first_by_img[g]
        if inp == "B":
            text = gp._ground_truth_text(r)
        else:
            img = gp._resolve_image(r)
            entry = cache.get(str(img).casefold()) if img else None
            if entry is None:
                return None
            entry = copy.deepcopy(entry)
            if entry.get("is_ocr_unavailable"):
                text = ""
            elif inp == "C_raw":
                text = entry.get("raw_text_before_norm") or ""
            else:
                gp.refresh_postprocess(entry)
                text = entry.get("full_text", "")
        return parse_ingredients_from_ocr(text, include_allergen_statements=True)

    out_dir = Path(args.out_dir) if args.out_dir else DATA_DIR / "runs" / "linking_gold" / gold_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # recall theo nhóm mã: có số in trên nhãn / chỉ có tên
    label_text = {g: gp._ground_truth_text(first_by_img[g]) for g in images}
    kind = {g: {c: ("printed" if printed_on_label(c, label_text[g]) else "name_only") for c in gold[g]} for g in images}

    results, errors = {}, []
    stopped = None
    try:
        for inp in args.inputs:
            ment = {g: mentions_for(inp, g) for g in images}
            if agent is not None:
                agent.retriever.prefetch([m.get("raw_mention", "") for ms in ment.values() if ms for m in ms])
            per_img = {}
            for idx, g in enumerate(images, 1):
                ms = ment[g]
                if ms is None:
                    continue
                preds = {"bm25_top1": link_bm25(ms), "foodontorag_rule": link_rule(ms), "foodhealthqa": link_full(ms)}
                if agent is not None:
                    preds["foodontorag_llm"] = {key_of(agent.link(m.get("raw_mention", ""))["entity"]) for m in ms} - {""}
                per_img[g] = {}
                for m, pred in preds.items():
                    per_img[g][m] = {"strict": counts(pred, gold[g], False), "lenient": counts(pred, gold[g], True),
                                     "hit": {c: c in pred for c in gold[g]}}
                    fn, fp = sorted(gold[g] - pred), sorted(pred - gold[g])
                    if fn or fp:
                        errors.append({"input": inp, "method": m, "anh_id": g, "bo_sot_FN": ";".join(fn),
                                       "thua_FP": ";".join(fp)})
                if agent is not None and idx % 5 == 0:
                    print(f"  [{inp}] {idx}/{len(images)} ảnh | gọi LLM mới {llm.calls} | đệm {llm.hits}", flush=True)
            imgs = [g for g in images if g in per_img]
            sure = [g for g in imgs if not gmeta["uncertain"].get(g)]
            block = {"n_images": len(imgs), "n_images_certain": len(sure), "methods": {}}
            ci_m, ci_d = bootstrap(per_img, imgs, weights, strata, args.bootstrap)
            for m in methods:
                row = {
                    "weighted": aggregate(per_img, imgs, weights, m, False),
                    "unweighted": aggregate(per_img, imgs, ones, m, False),
                    "weighted_lenient": aggregate(per_img, imgs, weights, m, True),
                    "weighted_certain_only": aggregate(per_img, sure, weights, m, False),
                    "f1_ci95": ci_m.get(m),
                }
                for kd in ("printed", "name_only"):
                    hits = [per_img[g][m]["hit"][c] for g in imgs for c in gold[g] if kind[g][c] == kd]
                    row[f"recall_{kd}"] = {"n": len(hits), "recall": (sum(hits) / len(hits)) if hits else None}
                block["methods"][m] = row
            block["paired_f1"] = {}
            for a, b in PAIRS:
                if a in methods and b in methods:
                    d = block["methods"][a]["weighted"]["f1"] - block["methods"][b]["weighted"]["f1"]
                    block["paired_f1"][f"{a}-{b}"] = {"delta": d, "ci95": ci_d.get(f"{a}-{b}")}
            results[inp] = block
            print(f"  [{inp}] xong {len(imgs)} ảnh", flush=True)
    except (llm_keys.LLMQuotaExhausted, llm_keys.LLMUnavailable) as stop:
        stopped = str(stop)
    except KeyboardInterrupt:
        stopped = "Ctrl+C"
    if stopped:
        print(f"\n⛔ Dừng: {stopped}. Chạy lại đúng lệnh để tiếp tục (câu trả lời LLM đã lưu đệm).")
        return

    n_codes = sum(map(len, gold.values()))
    n_name = sum(1 for g in images for c in gold[g] if kind[g][c] == "name_only")
    summary = {
        "gold": str(gold_path), "gold_encoding": gmeta["encoding"], "gold_problems": problems,
        "n_images": len(images), "n_gold_codes": n_codes, "n_name_only_codes": n_name,
        "n_uncertain_images": sum(1 for g in images if gmeta["uncertain"].get(g)),
        "stratum_population": pop, "stratum_sampled": dict(smp), "methods": methods, "results": results,
        "llm": None if llm is None else {"new_calls": llm.calls, "cache_hits": llm.hits, "json_errors": llm.errors,
                                         "models_used": llm.models_used()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "errors.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["input", "method", "anh_id", "bo_sot_FN", "thua_FP"])
        w.writeheader()
        w.writerows(errors)

    pct = lambda x: "-" if x is None else f"{100 * x:.1f}"  # noqa: E731
    L = ["# Liên kết mã INS — chấm bằng gold gán tay theo ảnh", "",
         f"- Gold: `{gold_path.name}`, {len(images)} ảnh tập test, {n_codes} mã "
         f"({n_codes - n_name} mã có số in trên nhãn, {n_name} mã chỉ ghi tên); "
         f"{summary['n_uncertain_images']} ảnh người gán đánh dấu không chắc. 1 người gán, chưa đo đồng thuận.",
         "- Chỉ số micro theo ảnh, có trọng số theo tầng (suy ra toàn tập test). Chặt: khớp cả loại con.",
         "- CI95: bootstrap phân tầng theo ảnh. Mỗi phương pháp tự tách cụm bằng parser của hệ thống.", ""]
    for inp, block in results.items():
        L += [f"## {INPUTS[inp]} ({inp}) — {block['n_images']} ảnh", "",
              "| Phương pháp | P | R | F1 [CI95] | F1 nới | F1 bỏ ảnh không chắc | R mã in số | R mã chỉ tên |",
              "|---|---|---|---|---|---|---|---|"]
        for m, lab in methods.items():
            r = block["methods"][m]
            w = r["weighted"]
            ci = r["f1_ci95"]
            ci_s = f" [{pct(ci[0])}; {pct(ci[1])}]" if ci else ""
            rp, rn = r["recall_printed"], r["recall_name_only"]
            L.append(f"| {lab} | {pct(w['precision'])} | {pct(w['recall'])} | {pct(w['f1'])}{ci_s} | "
                     f"{pct(r['weighted_lenient']['f1'])} | {pct(r['weighted_certain_only']['f1'])} | "
                     f"{pct(rp['recall'])} (n={rp['n']}) | {pct(rn['recall'])} (n={rn['n']}) |")
        if block["paired_f1"]:
            L += ["", "| So cặp F1 (điểm %) | Δ [CI95] |", "|---|---|"]
            for k, v in block["paired_f1"].items():
                a, b = k.split("-")
                ci = v["ci95"]
                ci_s = f" [{100 * ci[0]:+.1f}; {100 * ci[1]:+.1f}]" if ci else ""
                L.append(f"| {METHODS[a]} − {METHODS[b]} | {100 * v['delta']:+.1f}{ci_s} |")
        L.append("")
    if n_name < 20:
        L.append(f"*Recall nhóm mã chỉ ghi tên có n = {n_name}: quá nhỏ để kết luận, chỉ báo để tham khảo.*")
    md = "\n".join(L)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"\nĐã lưu {out_dir / 'summary.md'}, summary.json, errors.csv (FN/FP từng ảnh)")


if __name__ == "__main__":
    main()
