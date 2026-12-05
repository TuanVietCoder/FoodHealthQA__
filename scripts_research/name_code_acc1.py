"""Acc@1 theo ĐÚNG giao thức FoodOntoRAG: cụm cho sẵn → một mã; bộ test "tên chất → mã INS" với mã bị che.

Ý tưởng: trên nhãn, nhiều phụ gia ghi cả TÊN CHẤT lẫn MÃ, vd "chất bảo quản: Kali sorbat (INS 202)". Lấy tên chất
("Kali sorbat") làm cụm đầu vào, mã in trên nhãn (202) làm đáp án; phương pháp chỉ thấy tên, không thấy mã.
Đáp án đến từ nhãn (không từ linker) → không vòng tròn. Đây đúng bài toán FoodOntoRAG giải (hiểu tên → khái niệm),
khác với đánh giá đầu-cuối P/R/F1 theo ảnh (score_linking_gold.py), nơi 98% mã đã in sẵn bằng số.

Hai bước:
  build  trích cặp (tên, mã) từ văn bản thành phần chuẩn (Config B) → CSV để NGƯỜI DUYỆT: đánh `x` ở `loai_bo` cho
         cặp sai (tên là định lượng / tên thương mại / tên–mã lệch), sửa tên ở `ten_sua` nếu trích chưa đúng.
         Bỏ tên nhóm chức năng ("chất bảo quản", "emulsifier"...) — chỉ giữ tên chất. Chỉ giữ mã có trong danh mục
         đích (additive_registry), vì đích liên kết của mọi phương pháp là danh mục đó (bài báo: FoodOn).
  score  chạy các phương pháp trên tên đã duyệt, báo như Bảng 1 của bài: Acc@1 (cuối), Acc@1 lượt đầu, retry rate,
         synonym rate; có quét τ (--tau-sweep) như bài. Kèm Acc@1 nới (chỉ khớp mã gốc, 160a(i) ~ 160a) và CI95
         bootstrap theo cặp, so cặp FoodHealthQA − FoodOntoRAG-LLM.

Phương pháp:
  bm25_top1        BM25 top-1 trên danh mục đích
  foodontorag_llm  FoodOntoRAG 4 tác tử có LLM, cấu hình bám bài báo (foodontorag_llm_baseline.py; dùng chung đệm LLM)
  foodhealthqa     hệ thống: pipeline.link_all_mentions trên một cụm (định danh tất định trước, rồi 4 bước theo luật)

Mặc định chỉ ảnh tập TEST (dev đã dùng để dựng lexicon/luật). --split all cho nhiều cặp hơn nhưng phải ghi chú.

Chạy:
    .\\venv\\Scripts\\python.exe scripts_research\\name_code_acc1.py build
    #   → duyệt data/gold_linking/name_code/cap_ten_ma.csv (lưu lại dạng CSV UTF-8)
    .\\venv\\Scripts\\python.exe scripts_research\\name_code_acc1.py score --skip-llm
    $env:GEMINI_MODEL="gemini-3.5-flash-lite"; $env:GEMINI_STRICT_MODEL="1"
    .\\venv\\Scripts\\python.exe scripts_research\\name_code_acc1.py score --llm-provider gemini --tau-sweep 0.4 0.5 0.6 0.7 0.8
Kết quả: data/runs/name_code_acc1/<provider|no_llm>/ (summary.md, summary.json, predictions.csv)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from collections import OrderedDict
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
DEFAULT_PAIRS = DATA_DIR / "gold_linking" / "name_code" / "cap_ten_ma.csv"
EXTRACTOR_VERSION = "name_code_extract_v1"

# mã: INS/E tùy chọn + 3–4 chữ số + chữ cái + loại con (i)…; KHÔNG phải định lượng ("319,6 g/kg", "100 %", "528 mg")
CODE_RE = re.compile(
    r"(?<![\w.,/])(?:INS|E)?\s?-?\s?(\d{3,4}[a-z]?)(?:\s?\(\s?(i|ii|iii|iv|v|vi|vii|viii|ix|x)\s?\))?"
    r"(?![\w%])(?![.,]\d)(?!\s*%)(?!\s*(?:mg|g|kg|ml|l|mcg|µg|ug|iu|kcal|kj|h|cfu|ppm)\b)",
    re.IGNORECASE,
)
_CLASS_PHRASES = [
    r"(?:các\s+)?chất\s+(?:điều chỉnh độ (?:acid|axit|axít|chua)|điều chỉnh (?:acid|axit)|điều vị|bảo quản|ổn định|"
    r"nhũ hó?a|nhũ hoá|làm dày|làm dầy|làm đặc|làm đầy|làm rắn chắc|làm rắn|làm bóng|làm ẩm|giữ ẩm|giữ màu|tạo xốp|"
    r"tạo nở|tạo ngọt|tạo màu|tạo gel|tạo đặc|tạo khí|tạo bọt|tạo phức|chống (?:oxy|oxi|ôxy) hó?a|"
    r"chống (?:oxy|oxi|ôxy) hoá|chống đông vón|chống đông|chống hó?a|chống hoá|chống tạo bọt|xử lý bột|độn|"
    r"khí đóng gói|tăng cường|ngọt|màu|béo)(?:\s+dùng cho thực phẩm)?",
    r"phẩm màu|màu thực phẩm|màu",
    r"tổng hợp|tự nhiên|nhân tạo|giống tự nhiên|thực phẩm",
    r"(?:có\s+)?chứa|với|dạng|nhóm\s+[ivx]+|các",
    r"acidity regulators?|emulsifiers?|stabili[sz](?:ers?|ing agents?)|thickeners?|preservatives?|natural|"
    r"artificial|synthetic|colou?rs?|sweeteners?|flavou?r enhancers?|antioxidants?|leavening agents?|"
    r"raising agents?|humectants?|anti-?caking agents?|glazing agents?|firming agents?|contains?|agents?",
]
CLASS_RE = re.compile(r"\b(?:" + "|".join(_CLASS_PHRASES) + r")\b", re.IGNORECASE)
QUALIFIER_RE = re.compile(r"\s*(?:từ|chứa|có chứa|dạng|nguồn gốc|from|contains?)\b", re.IGNORECASE)
PAREN_RE = re.compile(r"\([^()]*\)")

PAIR_COLUMNS = ["id", "ten_chat", "ma_tren_nhan", "ngu_canh", "so_lan", "anh_vi_du", "loai_bo", "ten_sua", "ghi_chu"]


def core_name(text: str) -> str:
    s = CLASS_RE.sub(" ", text)
    s = re.sub(r"\b(?:INS|E)\s*$", "", s.strip(), flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip(" -.,:;()[]")
    s = re.sub(r"^(?:và|and|của|of)\s+|\s+(?:và|and|của|of)$", "", s, flags=re.IGNORECASE)
    return s.strip(" -.,:;()[]")


def name_before_code(text: str, code_start: int) -> str:
    """Tên chất đứng ngay trước mã, trong cùng mục (cắt ở , ; : [ ])."""
    left = text[:code_start]
    left = left[max(left.rfind(c) for c in ",;:[]") + 1:]
    if "(" in left:
        inner = left[left.rfind("(") + 1:]
        if core_name(inner) and not QUALIFIER_RE.match(inner):
            cand = inner  # "phẩm màu (erythrosin (127))" → "erythrosin"
        else:
            cand = left[: left.rfind("(")]  # "Kali sorbat (INS 202)" → "Kali sorbat"
    else:
        cand = left  # "Citric Acids 330"
    prev = None
    while prev != cand:  # bỏ ngoặc phụ đã đóng: "Carrageenan (từ rong biển) " → "Carrageenan"
        prev, cand = cand, PAREN_RE.sub(" ", cand)
    if "(" in cand:
        cand = cand[cand.rfind("(") + 1:]
    return core_name(cand)


def read_csv_any(path: Path) -> list[dict]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1258", "cp1252"):
        try:
            return list(csv.DictReader(raw.decode(enc).splitlines()))
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"Không đọc được {path}")


# ---------------------------------------------------------------------------
def cmd_build(args):
    from modules.additive_linker import is_known_code, normalize_ins_key

    out = Path(args.out)
    if out.exists() and not args.force:
        raise SystemExit(f"Đã có {out} (có thể đã duyệt). Dùng --force để ghi đè.")
    out.parent.mkdir(parents=True, exist_ok=True)

    records = cc.load_benchmark(Path(args.benchmark))
    first = {}
    for r in records:
        first.setdefault(str(r.get("split_group")), r)
    images = sorted(g for g, r in first.items()
                    if args.split == "all" or cc.split_of(r, args.dev_fraction) == args.split)

    pairs: OrderedDict = OrderedDict()
    rejected = {"khong_co_ten_chat": 0, "ma_ngoai_danh_muc": 0}
    for g in images:
        text = gp._ground_truth_text(first[g])
        for m in CODE_RE.finditer(text):
            name = name_before_code(text, m.start())
            if len(re.sub(r"[\W\d_]", "", name)) < 3:
                rejected["khong_co_ten_chat"] += 1
                continue
            code = normalize_ins_key(m.group(1) + (f"({m.group(2)})" if m.group(2) else ""))
            if not is_known_code(code):
                rejected["ma_ngoai_danh_muc"] += 1
                continue
            k = (" ".join(name.casefold().split()), code)
            if k not in pairs:
                s, e = max(0, m.start() - 70), min(len(text), m.end() + 15)
                pairs[k] = {"ten_chat": name, "ma_tren_nhan": code, "ngu_canh": "…" + text[s:e] + "…",
                            "so_lan": 0, "anh_vi_du": g}
            pairs[k]["so_lan"] += 1

    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PAIR_COLUMNS)
        w.writeheader()
        for i, v in enumerate(pairs.values(), 1):
            w.writerow({"id": f"P{i:03d}", **v, "loai_bo": "", "ten_sua": "", "ghi_chu": ""})
    meta = {"extractor_version": EXTRACTOR_VERSION, "split": args.split, "dev_fraction": args.dev_fraction,
            "n_images": len(images), "n_pairs": len(pairs), "rejected_occurrences": rejected}
    out.with_name("cap_ten_ma_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Ảnh ({args.split}): {len(images)} | cặp (tên, mã) duy nhất: {len(pairs)} | bỏ: {rejected}")
    print(f"Duyệt file: {out}")
    print("  - cặp sai (tên là định lượng, tên thương mại, tên–mã lệch, chỉ còn tên nhóm): ghi x ở cột loai_bo")
    print("  - tên trích chưa đúng / thiếu: ghi tên đúng ở cột ten_sua (chép từ cột ngu_canh)")
    print("  - lưu lại bằng Save As → CSV UTF-8")


# ---------------------------------------------------------------------------
def acc(pred: list, gold: list, lenient=False) -> float | None:
    if not gold:
        return None
    if lenient:
        b = lambda k: re.match(r"\d{3,4}", k).group(0) if re.match(r"\d{3,4}", k) else k  # noqa: E731
        return sum(1 for p, g in zip(pred, gold) if p and b(p) == b(g)) / len(gold)
    return sum(1 for p, g in zip(pred, gold) if p == g) / len(gold)


def boot_ci(correct: list[int], n_boot: int, seed=2026):
    rng = random.Random(seed)
    n = len(correct)
    xs = sorted(sum(correct[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [xs[int(0.025 * n_boot)], xs[min(int(0.975 * n_boot), n_boot - 1)]]


def boot_diff(a: list[int], b: list[int], n_boot: int, seed=2026):
    rng = random.Random(seed)
    n = len(a)
    xs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        xs.append(sum(a[i] - b[i] for i in idx) / n)
    xs.sort()
    return [xs[int(0.025 * n_boot)], xs[min(int(0.975 * n_boot), n_boot - 1)]]


def cmd_score(args):
    from modules import llm_keys
    from modules import pipeline as pl
    from modules.additive_linker import normalize_ins_key
    from modules.hybrid_retriever import BM25Index

    path = Path(args.pairs)
    rows = read_csv_any(path)
    items = []
    n_drop = n_edit = 0
    for r in rows:
        if str(r.get("loai_bo") or "").strip():
            n_drop += 1
            continue
        name = str(r.get("ten_sua") or "").strip() or str(r.get("ten_chat") or "").strip()
        n_edit += bool(str(r.get("ten_sua") or "").strip())
        code = normalize_ins_key(str(r.get("ma_tren_nhan") or "").strip())
        if name and code:
            items.append({"id": r.get("id"), "name": name, "gold": code})
    if not items:
        raise SystemExit("Không còn cặp nào để chấm.")
    gold = [it["gold"] for it in items]
    print(f"Cặp: {len(rows)} | loại bỏ khi duyệt: {n_drop} | sửa tên: {n_edit} | chấm: {len(items)}")

    kb = gp._load_resources()["kb_additives"]
    vocab = fb.build_target_vocabulary(kb, "registry")

    def key_of(entity):
        return normalize_ins_key((entity or {}).get("ins_code", ""))

    bm25 = BM25Index()
    bm25.index([fb.PaperRetriever._doc(a) for a in vocab])
    preds: dict[str, list] = {"bm25_top1": [], "foodhealthqa": []}
    for it in items:
        hits = bm25.search(it["name"], top_k=1)
        preds["bm25_top1"].append(key_of(vocab[hits[0][0]]) if hits and hits[0][1] > 0 else "")
        linked = pl.link_all_mentions([{"raw_mention": it["name"], "category": "ingredient"}], kb)
        preds["foodhealthqa"].append(key_of(linked[0].get("matched_entity")) if linked else "")

    labels = {"bm25_top1": "BM25 top-1", "foodontorag_llm": "FoodOntoRAG có LLM (cấu hình bài báo)",
              "foodhealthqa": "FoodHealthQA (định danh tất định + 4 bước theo luật)"}
    sweep_rows = []
    llm = None
    provider = "no_llm"
    if not args.skip_llm:
        gp._load_dotenv()
        if args.llm_provider:
            pl.set_llm_provider(args.llm_provider)
        provider = pl.get_llm_provider()
        model_tag = pl.get_ollama_model() if provider == "ollama" else \
            (os.environ.get("GEMINI_MODEL") or "gemini-fallback").strip()
        if provider == "gemini" and not llm_keys.get_pool().keys:
            raise SystemExit("Chưa có khóa Gemini (GEMINI_API_KEYS) — hoặc dùng --skip-llm")
        if provider == "ollama":
            ok, msg = pl.ollama_status()
            if not ok:
                raise SystemExit(msg)
        llm_keys.set_strict(True)
        cache_dir = DATA_DIR / "runs" / "foodontorag_llm" / provider
        cache_dir.mkdir(parents=True, exist_ok=True)
        llm = fb.LLMCache(cache_dir / "llm_cache.jsonl", provider, model_tag, dry_run=False)
        retriever = fb.PaperRetriever(vocab, 15, 15, "bge-m3")
        retriever.prefetch([it["name"] for it in items])
        taus = sorted(set(args.tau_sweep or []) | {0.70})
        print(f"LLM: {provider} / {model_tag} | τ: {taus} | đệm: {len(llm.data)} câu trả lời")
        try:
            for t in taus:
                agent = fb.FoodOntoRAGLLM(retriever, llm, top_k=30, tau_loop=t, max_loops=1, n_synonyms=5)
                res = [agent.link(it["name"]) for it in items]
                final = [key_of(r["entity"]) for r in res]
                first_ = [key_of(r["first_entity"]) for r in res]
                sweep_rows.append({
                    "tau": t,
                    "acc1_final": acc(final, gold), "acc1_first_pass": acc(first_, gold),
                    "acc1_final_accept_tau": acc([p if r["tau"] >= t else "" for p, r in zip(final, res)], gold),
                    "retry_rate": sum(1 for r in res if r["loops"] > 0) / len(res),
                    "synonym_rate": sum(1 for r in res if r["queries"]) / len(res),
                })
                if abs(t - 0.70) < 1e-9:
                    preds["foodontorag_llm"] = final
                    llm_detail = res
                print(f"  τ={t}: Acc@1 {100 * sweep_rows[-1]['acc1_final']:.1f}% | gọi LLM mới {llm.calls}", flush=True)
        except (llm_keys.LLMQuotaExhausted, llm_keys.LLMUnavailable, KeyboardInterrupt) as stop:
            print(f"\n⛔ Dừng: {stop}. Chạy lại đúng lệnh để tiếp tục (đã lưu đệm).")
            return

    order = [m for m in ("bm25_top1", "foodontorag_llm", "foodhealthqa") if m in preds]
    correct = {m: [int(p == g) for p, g in zip(preds[m], gold)] for m in order}
    res_m = {}
    for m in order:
        res_m[m] = {"acc1": acc(preds[m], gold), "acc1_lenient": acc(preds[m], gold, True),
                    "nil_rate": sum(1 for p in preds[m] if not p) / len(items),
                    "acc1_ci95": boot_ci(correct[m], args.bootstrap)}
    paired = {}
    for a, b in (("foodhealthqa", "foodontorag_llm"), ("foodhealthqa", "bm25_top1"), ("foodontorag_llm", "bm25_top1")):
        if a in correct and b in correct:
            paired[f"{a}-{b}"] = {"delta": res_m[a]["acc1"] - res_m[b]["acc1"],
                                  "ci95": boot_diff(correct[a], correct[b], args.bootstrap)}

    out_dir = Path(args.out_dir) if args.out_dir else DATA_DIR / "runs" / "name_code_acc1" / provider
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.csv", "w", encoding="utf-8-sig", newline="") as f:
        cols = ["id", "ten_chat", "gold"] + order + (["llm_tau", "llm_loops", "llm_queries"] if llm else [])
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i, it in enumerate(items):
            row = {"id": it["id"], "ten_chat": it["name"], "gold": it["gold"], **{m: preds[m][i] for m in order}}
            if llm:
                d = llm_detail[i]
                row.update({"llm_tau": d["tau"], "llm_loops": d["loops"], "llm_queries": " | ".join(d["queries"])})
            w.writerow(row)
    meta_path = path.with_name("cap_ten_ma_meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    summary = {"pairs_file": str(path), "build_meta": meta, "n_pairs_scored": len(items), "n_dropped_review": n_drop,
               "n_renamed_review": n_edit, "methods": {m: labels[m] for m in order}, "results": res_m,
               "paired": paired, "tau_sweep_llm": sweep_rows,
               "llm": None if llm is None else {"new_calls": llm.calls, "cache_hits": llm.hits,
                                                "json_errors": llm.errors, "models_used": llm.models_used()}}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    pct = lambda x: "-" if x is None else f"{100 * x:.1f}"  # noqa: E731
    L = ["# Acc@1 tên chất → mã INS (giao thức FoodOntoRAG, mã bị che)", "",
         f"- {len(items)} cặp (tên, mã) trích từ văn bản nhãn chuẩn, ảnh tập {meta.get('split', '?')}; "
         f"{n_drop} cặp bị loại, {n_edit} tên được sửa khi duyệt tay. Đáp án = mã in trên nhãn.",
         "- Cụm cho sẵn, mỗi cụm một đáp án (như CafeteriaFCD trong bài). Không ra mã = sai.", "",
         "| Phương pháp | Acc@1 [CI95] | Acc@1 nới (mã gốc) | Không ra mã |", "|---|---|---|---|"]
    for m in order:
        r = res_m[m]
        ci = r["acc1_ci95"]
        L.append(f"| {labels[m]} | {pct(r['acc1'])} [{pct(ci[0])}; {pct(ci[1])}] | {pct(r['acc1_lenient'])} | "
                 f"{pct(r['nil_rate'])} |")
    if paired:
        L += ["", "| So cặp (điểm %) | Δ [CI95] |", "|---|---|"]
        for k, v in paired.items():
            a, b = k.split("-")
            L.append(f"| {labels[a]} − {labels[b]} | {100 * v['delta']:+.1f} "
                     f"[{100 * v['ci95'][0]:+.1f}; {100 * v['ci95'][1]:+.1f}] |")
    if sweep_rows:
        L += ["", "## FoodOntoRAG có LLM theo τ (cùng cột với Bảng 1 của bài báo)", "",
              "| τ | Acc@1 (cuối) | Acc@1 lượt đầu | Acc@1 chỉ nhận khi τ ≥ ngưỡng | Retry rate | Synonym rate |",
              "|---|---|---|---|---|---|"]
        for s in sweep_rows:
            L.append(f"| {s['tau']:.1f} | {pct(s['acc1_final'])} | {pct(s['acc1_first_pass'])} | "
                     f"{pct(s['acc1_final_accept_tau'])} | {pct(s['retry_rate'])} | {pct(s['synonym_rate'])} |")
    L += ["", "Không đặt cạnh số của bài báo (CafeteriaFCD 57–60%, tiếng Anh, đích FoodOn): khác dữ liệu và đích."]
    md = "\n".join(L)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"\nĐã lưu {out_dir / 'summary.md'}, summary.json, predictions.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="Trích cặp (tên, mã) để duyệt tay")
    b.add_argument("--benchmark", default=str(DATA_DIR / "foodhealthqa_eval_set.jsonl"))
    b.add_argument("--split", choices=["test", "all"], default="test")
    b.add_argument("--dev-fraction", type=float, default=0.5)
    b.add_argument("--out", default=str(DEFAULT_PAIRS))
    b.add_argument("--force", action="store_true")
    s = sub.add_parser("score", help="Chấm Acc@1 trên cặp đã duyệt")
    s.add_argument("--pairs", default=str(DEFAULT_PAIRS))
    s.add_argument("--skip-llm", action="store_true")
    s.add_argument("--llm-provider", choices=["gemini", "ollama"], default=None)
    s.add_argument("--tau-sweep", type=float, nargs="*", default=None,
                   help="Quét ngưỡng τ như bài báo, vd 0.4 0.5 0.6 0.7 0.8 (0.7 luôn có)")
    s.add_argument("--bootstrap", type=int, default=2000)
    s.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    cmd_build(args) if args.cmd == "build" else cmd_score(args)


if __name__ == "__main__":
    main()
