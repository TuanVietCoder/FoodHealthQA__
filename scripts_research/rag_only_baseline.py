"""Baseline "RAG thuần" theo hướng NGQA: LLM có bằng chứng truy xuất nhưng TỰ quyết nhãn an toàn (không máy luật).

Mục đích: tách đóng góp của truy xuất và của máy luật — điều Cấu hình A (LLM hỏi thẳng) không làm được:
    A  → RAG_B : thêm truy xuất bằng chứng         (cùng prompt A, chỉ thêm khối bằng chứng + yêu cầu dẫn nguồn)
    RAG_B → B  : thêm máy luật quyết định nhãn     (cùng bằng chứng, cùng LLM)
    RAG_C → C  : như trên nhưng đầu vào là OCR từ ảnh

Đây chỉ là baseline để so sánh: KHÔNG sửa modules/, app.py, máy luật hay prompt của hệ thống.

Đầu vào của RAG_X (X = B hoặc C) lấy từ file dự đoán Cấu hình X đã có (--passages-from):
  - retrieved_passages: đúng 5 đoạn bằng chứng mà X đã truy xuất. Truy vấn chỉ gồm câu hỏi + mã INS đã liên kết
    (pipeline.run_grounded_pipeline), không dùng kết luận của máy luật → không rò nhãn của máy luật sang baseline.
    Trình bày bằng chính passage_retriever.render_passages như prompt của B/C.
  - Chữ thành phần: B = văn bản nhãn chuẩn; C = chữ OCR đã lưu trong bản ghi C (không chạy lại OCR).
Prompt = prompt Cấu hình A (pipeline._LLM_ONLY_PROMPT) với 2 thay đổi: được dùng bằng chứng thay vì "chỉ kiến thức
của bạn", và phải dẫn mã nguồn. Dòng SAFETY_LABEL, quy tắc độ dài và temperature (0,3) giữ nguyên như A.
KHÔNG có cổng nguồn: mọi câu trả lời đều được chấm (RAG thuần không có lớp hậu kiểm của hệ thống).

Chạy (người dùng tự chạy):
    # dùng cùng LLM và cùng lượt chạy mà Bảng 4.12 dùng (prompt_v1):
    .\\venv\\Scripts\\python.exe scripts_research\\rag_only_baseline.py --llm-provider ollama
    .\\venv\\Scripts\\python.exe scripts_research\\rag_only_baseline.py --llm-provider gemini
    # chạy thử / xem tiến độ / chỉ tính lại bảng:
    ... --limit 10        ... --status        ... --summary-only
Dừng giữa chừng (Ctrl+C, hết hạn mức) → chạy lại đúng lệnh là chạy tiếp (bỏ qua id đã có).
Kết quả: data/runs/rag_only/<provider>/predictions_rag_{b,c}.jsonl, summary.json, summary.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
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
import compare_reference_baselines as crb  # noqa: E402
import generate_predictions as gp  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
PROMPT_VERSION = "rag_only_v1"
DEFAULT_RUNS = {"ollama": DATA_DIR / "runs" / "ollama_v1_2", "gemini": DATA_DIR / "runs" / "gemini_v1_2"}

RAG_ONLY_PROMPT = """Bạn là chuyên gia tư vấn an toàn thực phẩm.
Người dùng cung cấp danh sách thành phần đọc từ nhãn bao bì thực phẩm.
Hãy trả lời câu hỏi của họ DỰA TRÊN CÁC ĐOẠN BẰNG CHỨNG được cung cấp bên dưới (trích từ quy chuẩn và cơ sở tri thức).

## Lưu ý quan trọng:
- Chỉ dùng thông tin trong danh sách thành phần và các đoạn bằng chứng; không bịa thêm quy định hay số liệu.
- Sau mỗi nhận định dựa trên bằng chứng, ghi mã nguồn trong ngoặc vuông đúng như trong danh sách bằng chứng, ví dụ [JECFA_EVALUATIONS].
- Câu trả lời chỉ mang tính gợi ý, KHÔNG phải kết luận y khoa.
- Sử dụng ngôn ngữ khuyến nghị: "nên cân nhắc", "khuyến nghị tham khảo ý kiến bác sĩ".
- Nếu bằng chứng không đủ để kết luận, hãy nêu rõ và khuyên tham vấn chuyên gia.
- {length_rule}
- Dòng cuối cùng bắt buộc ghi nhãn an toàn chuẩn hóa: SAFETY_LABEL: SAFE|CAUTION|UNSAFE|CRITICAL_ALERT|ABSTAIN (KHÔNG dùng WARNING)

## Hồ sơ người dùng:
{persona_info}

## Thành phần trên nhãn:
{ingredients_text}

{evidence}

## Câu hỏi:
{question}

## Trả lời (tiếng Việt, ngắn gọn, mang tính gợi ý, không kết luận tuyệt đối):
"""

_TAG = re.compile(r"\[([^\]\n]{2,200})\]")


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_prompt(pl, record: dict, src: dict, cfg: str, personas) -> str:
    from modules.passage_retriever import render_passages

    persona = pl.build_persona_from_benchmark_record(record, personas)
    conditions = ", ".join(persona.get("conditions", [])) or "Không có"
    allergies = ", ".join(persona.get("allergies", [])) or "Không có"
    if cfg == "B":
        text = gp._ground_truth_text(record)
    else:
        text = ((src.get("ocr") or {}).get("full_text")) or ""
    passages = src.get("retrieved_passages") or []
    return RAG_ONLY_PROMPT.format(
        length_rule=pl.ANSWER_LENGTH_RULE,
        persona_info=f"Bệnh lý: {conditions}. Dị ứng: {allergies}.",
        ingredients_text=text or "(không có thông tin thành phần)",
        evidence=render_passages(passages) or "### Đoạn bằng chứng truy xuất: (không có)",
        question=record.get("question") or "Sản phẩm này có an toàn cho tôi không?",
    )


def cited_ids(answer: str, allowed: set[str]) -> tuple[list[str], list[str]]:
    inside, foreign = [], []
    for m in _TAG.finditer(answer or ""):
        for part in re.split(r"[,;&]", m.group(1)):
            tag = part.strip()
            if not tag or re.match(r"(?i)safety[_\s]*label", tag):
                continue
            (inside if tag in allowed else foreign).append(tag)
    return list(dict.fromkeys(inside)), list(dict.fromkeys(foreign))


# ---------------------------------------------------------------------------
# Tổng hợp chỉ số (cùng cách tính với compare_reference_baselines.py — Bảng 4.12)
# ---------------------------------------------------------------------------
def rouge_l(pred: str, ref: str) -> float:
    from modules.benchmark import _normalize_text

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


def summarize(records, systems: dict[str, dict], out_dir: Path, dev_fraction: float, n_boot: int, meta: dict):
    from modules.benchmark import _token_f1

    rec_by_id = {r["id"]: r for r in records}
    common = [i for i in rec_by_id if all(i in s for s in systems.values())]
    order = [k for k in ("A", "RAG_B", "B", "RAG_C", "C") if k in systems]
    pairs = [(a, b) for a, b in (("A", "RAG_B"), ("RAG_B", "B"), ("A", "RAG_C"), ("RAG_C", "C"))
             if a in systems and b in systems]
    out = {**meta, "n_common": len(common), "systems": order, "splits": {}}
    for split in ("all", "test"):
        ids = [i for i in common if split == "all" or cc.split_of(rec_by_id[i], dev_fraction) == "test"]
        golds = [rec_by_id[i]["gold_safety_label"] for i in ids]
        groups = [str(rec_by_id[i].get("split_group")) for i in ids]
        refs = [rec_by_id[i].get("reference_answer_v5") or rec_by_id[i].get("reference_answer") or "" for i in ids]
        block = {"n": len(ids), "metrics": {}, "paired": {}}
        labels = {}
        for k in order:
            lab = [systems[k][i].get("safety_label") or "INVALID" for i in ids]
            labels[k] = lab
            answers = [systems[k][i].get("answer") or "" for i in ids]
            block["metrics"][k] = {
                "ML": crb.safety_metrics(golds, lab),
                "B": crb.binary_avoid(golds, lab),
                "TG": {"token_f1": sum(_token_f1(a, r) for a, r in zip(answers, refs)) / len(ids) if ids else None,
                       "rouge_l": sum(rouge_l(a, r) for a, r in zip(answers, refs)) / len(ids) if ids else None},
            }
        for a, b in pairs:
            block["paired"][f"{b}_vs_{a}"] = crb.bootstrap_paired(groups, golds, labels[a], labels[b], n_boot)
        for x in ("B", "C"):  # RAG thuần tự ghi nhãn trùng máy luật bao nhiêu
            if f"RAG_{x}" in labels and x in labels:
                same = sum(p == q for p, q in zip(labels[f"RAG_{x}"], labels[x]))
                block.setdefault("agreement_with_rules", {})[x] = same / len(ids) if ids else None
        for x in ("B", "C"):
            k = f"RAG_{x}"
            if k in systems:
                rows = [systems[k][i] for i in ids]
                block.setdefault("citations", {})[k] = {
                    "with_valid_citation": sum(bool(r.get("cited_ids")) for r in rows) / len(rows) if rows else None,
                    "with_foreign_citation": sum(bool(r.get("foreign_ids")) for r in rows) / len(rows) if rows else None,
                    "llm_failed": sum(bool(r.get("error")) for r in rows),
                }
        out["splits"][split] = block

    (out_dir / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    pct = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    names = {"A": "A (LLM hỏi thẳng)", "RAG_B": "RAG thuần, nhãn chuẩn", "B": "B (RAG + máy luật)",
             "RAG_C": "RAG thuần, OCR", "C": "C (RAG + máy luật, OCR)"}
    L = ["# RAG thuần (LLM có bằng chứng, tự quyết nhãn) so với A / B / C — giao thức NGQA", "",
         f"- LLM: {meta['provider']} ({meta['models_used']}); prompt {PROMPT_VERSION}; bằng chứng lấy từ "
         f"{meta['passages_from']}; A/B/C lấy từ {meta['compare_run']}.",
         f"- Số câu chung: {len(common)}. CI95 bootstrap theo ảnh ({n_boot} lần).",
         "- False-safe (nguy hiểm) = gold UNSAFE/CRITICAL_ALERT bị trả SAFE; mở rộng = tính cả gold CAUTION.", ""]
    for split in ("all", "test"):
        b = out["splits"][split]
        L += [f"## {'Đủ ' + str(b['n']) + ' câu' if split == 'all' else 'Tập kiểm tra (' + str(b['n']) + ' câu)'}", "",
              "| Hệ thống | -ML Acc | -ML Macro-F1 | False-safe (nguy hiểm) | False-safe (mở rộng) | Danger rec. "
              "| Abstain rec. | -B F1 | -TG Token-F1 | -TG ROUGE-L |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k in order:
            m = b["metrics"][k]
            L.append(f"| {names[k]} | {pct(m['ML']['accuracy'])} | {m['ML']['macro_f1']:.3f} | "
                     f"{pct(m['ML'].get('false_safe_danger_rate'))} | {pct(m['ML']['false_safe_rate'])} | "
                     f"{pct(m['ML']['danger_recall'])} | {pct(m['ML']['abstain_recall'])} | "
                     f"{m['B']['f1_avoid']:.3f} | {m['TG']['token_f1']:.3f} | {m['TG']['rouge_l']:.3f} |")
        L += ["", "| So cặp (điểm %) | ΔAcc [CI95] | ΔFalse-safe mở rộng [CI95] |", "|---|---|---|"]
        for key, p in b["paired"].items():
            bb, aa = key.split("_vs_")
            L.append(f"| {names[bb]} − {names[aa]} | {p['delta_accuracy'] * 100:+.1f} "
                     f"[{p['delta_accuracy_ci95'][0] * 100:+.1f}; {p['delta_accuracy_ci95'][1] * 100:+.1f}] | "
                     f"{p['delta_false_safe'] * 100:+.1f} [{p['delta_false_safe_ci95'][0] * 100:+.1f}; "
                     f"{p['delta_false_safe_ci95'][1] * 100:+.1f}] |")
        if b.get("agreement_with_rules"):
            L += ["", "Nhãn RAG thuần trùng nhãn máy luật: " + "; ".join(
                f"{x}: {pct(v)}" for x, v in b["agreement_with_rules"].items())]
        if b.get("citations"):
            L += ["Câu trả lời RAG thuần có dẫn ít nhất một nguồn hợp lệ / có dẫn nguồn ngoài danh sách: " + "; ".join(
                f"{k}: {pct(v['with_valid_citation'])} / {pct(v['with_foreign_citation'])} (LLM lỗi: {v['llm_failed']})"
                for k, v in b["citations"].items())]
        L.append("")
    md = "\n".join(L)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Đã lưu {out_dir / 'summary.json'} và {out_dir / 'summary.md'}")


def main():
    ap = argparse.ArgumentParser(description="Baseline RAG thuần (LLM tự quyết nhãn, không máy luật)")
    ap.add_argument("--benchmark", default=str(DATA_DIR / "foodhealthqa_eval_set.jsonl"))
    ap.add_argument("--llm-provider", choices=["gemini", "ollama"], default=None)
    ap.add_argument("--configs", nargs="+", default=["B", "C"], choices=["B", "C"])
    ap.add_argument("--passages-from", default=None,
                    help="Thư mục dự đoán B/C để lấy bằng chứng (mặc định data/runs/<provider>_v1_2)")
    ap.add_argument("--compare-run", default=None,
                    help="Thư mục có predictions_config_{a,b,c}.jsonl để so (mặc định = --passages-from)")
    ap.add_argument("--out-dir", default=None, help="Mặc định data/runs/rag_only/<provider>")
    ap.add_argument("--limit", type=int, default=0, help="Chỉ chạy N câu đầu (chạy thử)")
    ap.add_argument("--status", action="store_true", help="Chỉ in tiến độ")
    ap.add_argument("--summary-only", action="store_true", help="Không gọi LLM; chỉ tính lại bảng từ file đã có")
    ap.add_argument("--dev-fraction", type=float, default=0.5)
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()

    from modules import llm_keys
    from modules import pipeline as pl

    gp._load_dotenv()
    if args.llm_provider:
        pl.set_llm_provider(args.llm_provider)
    provider = pl.get_llm_provider()
    passages_from = Path(args.passages_from) if args.passages_from else DEFAULT_RUNS[provider]
    compare_run = Path(args.compare_run) if args.compare_run else passages_from
    out_dir = Path(args.out_dir) if args.out_dir else DATA_DIR / "runs" / "rag_only" / provider
    out_dir.mkdir(parents=True, exist_ok=True)

    records = cc.load_benchmark(Path(args.benchmark))
    if args.limit:
        records = records[: args.limit]
    rec_by_id = {r["id"]: r for r in records}
    sources = {}
    for cfg in args.configs:
        path = passages_from / f"predictions_config_{cfg.lower()}.jsonl"
        rows = {r["id"]: r for r in _load_jsonl(path)}
        if not rows:
            ap.error(f"Không thấy {path} — cần file dự đoán Cấu hình {cfg} để lấy bằng chứng.")
        sources[cfg] = rows

    def out_path(cfg):
        return out_dir / f"predictions_rag_{cfg.lower()}.jsonl"

    done = {cfg: {r["id"] for r in _load_jsonl(out_path(cfg))} for cfg in args.configs}
    if args.status:
        for cfg in args.configs:
            todo = [i for i in rec_by_id if i in sources[cfg]]
            print(f"RAG_{cfg}: {len(done[cfg] & set(todo))}/{len(todo)} câu xong ({out_path(cfg)})")
        return

    if not args.summary_only:
        if provider == "gemini" and not llm_keys.get_pool().keys:
            ap.error("Chưa có khóa Gemini: đặt GEMINI_API_KEYS trong .env")
        if provider == "ollama":
            ok, msg = pl.ollama_status()
            if not ok:
                ap.error(msg)
        if provider == "ollama":
            model_label = pl.get_ollama_model()
        elif os.environ.get("GEMINI_MODEL") and os.environ.get("GEMINI_STRICT_MODEL", "").strip() == "1":
            model_label = f"{os.environ['GEMINI_MODEL'].strip()} (khóa, không fallback)"
        else:
            model_label = "gemini (chuỗi fallback)"
        print(f"LLM: {provider} | model: {model_label} | bằng chứng từ: {passages_from} | out: {out_dir}", flush=True)
        llm_keys.set_strict(True)
        personas = gp._load_resources()["personas"]
        try:
            for cfg in args.configs:
                todo = [i for i in rec_by_id if i in sources[cfg] and i not in done[cfg]]
                print(f"RAG_{cfg}: còn {len(todo)} câu", flush=True)
                t0 = time.time()
                with open(out_path(cfg), "a", encoding="utf-8") as fh:
                    for n, qid in enumerate(todo, 1):
                        src = sources[cfg][qid]
                        prompt = build_prompt(pl, rec_by_id[qid], src, cfg, personas)
                        answer = pl._call_llm(prompt, temperature=0.3, max_output_tokens=4096)
                        allowed = {p.get("citation_id", "") for p in src.get("retrieved_passages") or []}
                        inside, foreign = cited_ids(answer or "", allowed)
                        row = {
                            "id": qid, "config": f"RAG_{cfg}", "answer": answer or "",
                            "safety_label": pl.extract_safety_label(answer),
                            "cited_ids": inside, "foreign_ids": foreign,
                            "passage_ids": [p.get("locator") for p in src.get("retrieved_passages") or []],
                            "passages_from": str(passages_from), "llm_provider": provider,
                            "llm_model": pl.get_last_llm_model(), "prompt_version": PROMPT_VERSION,
                            "error": None if answer else "llm_generation_failed",
                        }
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fh.flush()
                        if n % 10 == 0 or n == len(todo):
                            el = time.time() - t0
                            print(f"  RAG_{cfg}: {n}/{len(todo)} | {el / 60:.1f} phút | còn ~"
                                  f"{el / n * (len(todo) - n) / 60:.0f} phút", flush=True)
        except (llm_keys.LLMQuotaExhausted, llm_keys.LLMUnavailable) as stop:
            print(f"\n⛔ Dừng: {stop}\n   Chạy lại đúng lệnh này để tiếp tục.")
            return
        except KeyboardInterrupt:
            print("\nĐã dừng bằng Ctrl+C — chạy lại đúng lệnh này để tiếp tục.")
            return

    systems = {}
    for cfg in ("a", "b", "c"):
        rows = {r["id"]: r for r in _load_jsonl(compare_run / f"predictions_config_{cfg}.jsonl")}
        if rows:
            systems[cfg.upper()] = rows
    models = set()
    for cfg in args.configs:
        rows = {r["id"]: r for r in _load_jsonl(out_path(cfg))}
        if rows:
            systems[f"RAG_{cfg}"] = rows
            models |= {str(r.get("llm_model")) for r in rows.values()}
    missing = [f"RAG_{c}" for c in args.configs if len(systems.get(f"RAG_{c}", {})) < len(
        [i for i in rec_by_id if i in sources[c]])]
    if missing:
        print(f"⚠️ Chưa đủ câu cho {missing}: bảng dưới chỉ tính trên các câu chung đã có.")
    summarize(records, systems, out_dir, args.dev_fraction, args.bootstrap, {
        "provider": provider, "models_used": sorted(models), "prompt_version": PROMPT_VERSION,
        "passages_from": str(passages_from), "compare_run": str(compare_run),
    })


if __name__ == "__main__":
    main()
