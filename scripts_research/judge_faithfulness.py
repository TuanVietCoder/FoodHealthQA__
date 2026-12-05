"""Faithfulness bằng LLM làm giám khảo + kiểm chứng bằng người chấm.

Mỗi câu trả lời được tách thành các nhận định (cùng cách tách với modules/nli_verifier.split_into_claims). Giám khảo
nhận BẰNG CHỨNG THẬT mà mô hình đã đọc khi trả lời = phần thông tin của prompt (`llm_context`: hồ sơ, câu hỏi, trạng
thái và khối bằng chứng của bộ luật / QA động / đoạn truy xuất; A: hồ sơ, thành phần, câu hỏi — xem
pipeline.build_llm_answer_context / render_llm_only_context) và gán cho mỗi nhận định:
  SUPPORTED        bằng chứng ủng hộ trực tiếp
  CONTRADICTED     trái với bằng chứng                         → dấu hiệu hallucination
  NOT_ENOUGH_INFO  bằng chứng không nói tới                    → trả lời thiếu căn cứ
kèm TRÍCH NGUYÊN VĂN câu bằng chứng làm căn cứ. Code kiểm tra trích dẫn đó có thật trong bằng chứng không; không có
thì hạ xuống NOT_ENOUGH_INFO (giám khảo không được tự bịa căn cứ). Nhiệt độ 0, prompt cố định (PROMPT_VERSION).

Faithfulness của một câu trả lời = SUPPORTED / tổng nhận định. Số liệu chỉ được báo cáo kèm mức đồng thuận với người
chấm (Cohen's kappa) trên mẫu chấm tay.

Các bước:
  0) Dự đoán sinh trước khi có trường `llm_context`: dựng lại ngữ cảnh (KHÔNG gọi LLM, ~1 phút/600 câu), có đối chiếu
     với dấu vết đã lưu (nhãn, mã liên kết, đoạn truy xuất, chữ OCR):
       python scripts_research/judge_faithfulness.py build-context --run-dir data/runs/gemini_v1_2_p2 --judge-model <model> --sample 200
  1) Chấm bằng giám khảo (chạy lại đúng lệnh để chấm tiếp; --max-new để chạy từng đợt):
       python scripts_research/judge_faithfulness.py judge --run-dir data/runs/gemini_v1_2 --provider gemini --judge-model <model>
       python scripts_research/judge_faithfulness.py status --run-dir data/runs/gemini_v1_2 --judge-model <model>
     Mọi bước bắt buộc --run-dir và --judge-model; kết quả ở data/analysis/faithfulness/<run>/<giám khảo>/ kèm meta.json.
     Gemini tự chạy ở chế độ một model (không rơi sang model dự phòng); hết hạn mức mọi khóa thì dừng.
     Nên dùng model KHÁC model sinh câu trả lời (giảm thiên vị tự chấm); ghi rõ trong báo cáo nếu dùng chung.
  2) Xuất mẫu chấm tay (giám khảo bị ẩn để người chấm không bị ảnh hưởng):
       python scripts_research/judge_faithfulness.py export-annotation --n 50
     → mở data/analysis/faithfulness_annotation.csv bằng Excel, điền cột human_label = S / C / N.
  3) Đo đồng thuận người – giám khảo:
       python scripts_research/judge_faithfulness.py agreement --annotation data/analysis/faithfulness_annotation.csv
  4) Tổng hợp:
       python scripts_research/judge_faithfulness.py summarize
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from modules import llm_keys  # noqa: E402
from modules import pipeline as pl  # noqa: E402
from modules.nli_verifier import split_into_claims  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = DATA_DIR / "analysis"
JUDGMENTS = OUT_DIR / "faithfulness_judgments.jsonl"
SUMMARY = OUT_DIR / "faithfulness_summary.json"
ANNOTATION = OUT_DIR / "faithfulness_annotation.csv"
# v2_fullctx: bằng chứng = ĐÚNG phần thông tin của prompt mà LLM đã đọc (`llm_context`: hồ sơ, câu hỏi, trạng thái, khối
# bằng chứng của bộ luật/QA động/đoạn truy xuất). v1 chỉ đưa văn bản nhãn + đoạn truy xuất (+ evidence_excerpt của bộ đề,
# thứ LLM không hề thấy) → ~90% nhận định B/C bị chấm NOT_ENOUGH_INFO oan. Kết quả v1 giữ ở thư mục cũ, không dùng.
PROMPT_VERSION = "faithfulness_judge_v2_fullctx"
LABELS = ("SUPPORTED", "CONTRADICTED", "NOT_ENOUGH_INFO")
SHORT = {"S": "SUPPORTED", "C": "CONTRADICTED", "N": "NOT_ENOUGH_INFO"}
EVIDENCE_MAX_CHARS = 40000  # ngữ cảnh đầy đủ (mẫu 200: dài nhất ~36k ký tự); cắt bớt → ghi cờ evidence_truncated
CONTEXTS: dict = {}  # (id, config) -> dòng của file llm_context_*.jsonl (nạp ở main)
CONTEXTS_FILE = None
JUDGE_MAX_OUTPUT_TOKENS = 16384

PROMPT = """Bạn là giám khảo kiểm chứng. Nhiệm vụ: với MỖI nhận định bên dưới, xác định BẰNG CHỨNG có ủng hộ nó không.
Chỉ dùng BẰNG CHỨNG được cung cấp, KHÔNG dùng kiến thức bên ngoài, kể cả khi bạn biết nhận định đúng.

Nhãn:
- SUPPORTED: bằng chứng nói trực tiếp hoặc suy ra hiển nhiên được điều nhận định nói.
- CONTRADICTED: bằng chứng nói điều trái ngược với nhận định.
- NOT_ENOUGH_INFO: bằng chứng không đề cập đủ để kết luận (kể cả khi nhận định nghe hợp lý).
Với SUPPORTED hoặc CONTRADICTED, trường "quote" PHẢI là một đoạn chép NGUYÊN VĂN (ít nhất 5 từ) từ BẰNG CHỨNG.
Với NOT_ENOUGH_INFO, để "quote" rỗng.

=== BẰNG CHỨNG ===
{evidence}

=== NHẬN ĐỊNH ===
{claims}

Trả lời DUY NHẤT một mảng JSON, mỗi phần tử: {{"i": <số thứ tự nhận định>, "label": "SUPPORTED|CONTRADICTED|NOT_ENOUGH_INFO", "quote": "..."}}"""


def load_jsonl(path):
    path = Path(path)
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if path.is_file() else []


def _norm(text):
    text = unicodedata.normalize("NFC", str(text or "")).casefold()
    return " ".join(re.findall(r"[^\W_]+", text))


def quote_in_evidence(quote, evidence, min_words=5):
    """Trích dẫn của giám khảo có thật trong bằng chứng không (so sau khi bỏ dấu câu, chữ thường)."""
    q = _norm(quote)
    return len(q.split()) >= min_words and q in _norm(evidence)


def parse_judge_output(raw, n_claims):
    """Đọc mảng JSON của giám khảo; nhận định thiếu → None (sẽ ghi lỗi để chấm lại)."""
    if not raw:
        return None
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return None
    try:
        items = json.loads(m.group(0))
    except ValueError:
        return None
    out = {}
    for it in items if isinstance(items, list) else []:
        try:
            i = int(it.get("i"))
        except (TypeError, ValueError, AttributeError):
            continue
        label = str(it.get("label", "")).strip().upper()
        if 1 <= i <= n_claims and label in LABELS:
            out[i] = {"label": label, "quote": str(it.get("quote") or "")}
    return out if len(out) == n_claims else None


def judge_one(prediction, reference):
    answer = str(prediction.get("answer") or "")
    claims = split_into_claims(answer)
    base = {"id": prediction["id"], "config": prediction.get("config"), "prompt_version": PROMPT_VERSION}
    ctx = CONTEXTS.get((prediction["id"], prediction.get("config")))
    evidence = str((ctx or {}).get("llm_context") or prediction.get("llm_context") or "")
    if not evidence.strip():
        # không có ngữ cảnh thật thì không chấm (chấm trên bằng chứng thiếu là sai lệch có hệ thống)
        return dict(base, error="missing_context")
    base["evidence_chars"] = len(evidence)
    base["evidence_truncated"] = len(evidence) > EVIDENCE_MAX_CHARS
    if not claims:
        return dict(base, claims=[], faithfulness=None, status="no_claims")
    if not evidence.strip():
        return dict(base, claims=[{"i": k, "text": c["text"], "label": "NOT_ENOUGH_INFO", "quote": "",
                                    "quote_verified": False, "judge_label": None} for k, c in enumerate(claims, 1)],
                    faithfulness=0.0, status="no_evidence")
    prompt = PROMPT.format(
        evidence=evidence[:EVIDENCE_MAX_CHARS],
        claims="\n".join(f"{k}. {c['text']}" for k, c in enumerate(claims, 1)),
    )
    # Model có "suy nghĩ" ngầm (vd. gemini-4-hydrogen) tính token suy nghĩ vào max_output_tokens: 2048 bị dùng hết cho
    # suy nghĩ → trả về rỗng (finish_reason=MAX_TOKENS). Để dư cho cả suy nghĩ lẫn mảng JSON.
    raw = pl._call_llm(prompt, temperature=0.0, max_output_tokens=JUDGE_MAX_OUTPUT_TOKENS)
    if raw is None:  # không gọi được giám khảo (mất mạng, quá tải kéo dài...): không phải lỗi đọc kết quả
        return dict(base, error="llm_call_failed")
    parsed = parse_judge_output(raw, len(claims))
    if parsed is None:
        return dict(base, error="judge_output_unparseable", raw=str(raw or "")[:500])
    rows = []
    for k, c in enumerate(claims, 1):
        judged = parsed[k]
        label = judged["label"]
        verified = quote_in_evidence(judged["quote"], evidence) if label != "NOT_ENOUGH_INFO" else None
        final = label if (label == "NOT_ENOUGH_INFO" or verified) else "NOT_ENOUGH_INFO"
        rows.append({"i": k, "text": c["text"], "judge_label": label, "label": final,
                     "quote": judged["quote"], "quote_verified": verified})
    supported = sum(r["label"] == "SUPPORTED" for r in rows)
    return dict(base, judge_model=pl.get_last_llm_model(), claims=rows,
                faithfulness=supported / len(rows), status="ok")


SAMPLE = None  # list id câu hỏi khi chấm mẫu (--sample); None = chấm hết


def sample_ids(benchmark, n, seed):
    """Mẫu n câu hỏi cố định, phân tầng theo domain (phân bổ tỉ lệ, làm tròn phần dư lớn nhất).
    Cùng (bộ đề, n, seed) → cùng danh sách cho mọi run và cấu hình, để so sánh theo cặp trên cùng câu hỏi."""
    refs = load_jsonl(benchmark)
    by_domain = defaultdict(list)
    for r in refs:
        by_domain[r.get("domain", "")].append(r["id"])
    total = len(refs)
    quota = {d: n * len(v) / total for d, v in by_domain.items()}
    alloc = {d: int(q) for d, q in quota.items()}
    for d in sorted(quota, key=lambda d: (quota[d] - alloc[d], d), reverse=True)[: n - sum(alloc.values())]:
        alloc[d] += 1
    rng = random.Random(seed)
    picked = []
    for d in sorted(by_domain):
        ids = sorted(by_domain[d])
        picked += rng.sample(ids, min(alloc[d], len(ids)))
    rng.shuffle(picked)  # thứ tự chấm trộn lẫn domain: dừng giữa chừng vẫn là mẫu cân đối
    return picked


def _predictions(run_dir, configs):
    preds = []
    for c in configs:
        for p in load_jsonl(Path(run_dir) / f"predictions_config_{c.lower()}.jsonl"):
            if not p.get("error") and str(p.get("answer") or "").strip():
                p.setdefault("config", c)
                preds.append(p)
    if SAMPLE is None:
        yield from preds
        return
    # chấm theo từng câu hỏi (A, B, C của cùng câu liền nhau) để dừng giữa chừng các cấu hình vẫn tiến đều
    order = {rid: k for k, rid in enumerate(SAMPLE)}
    cfg_order = {c: k for k, c in enumerate(configs)}
    yield from sorted((p for p in preds if p["id"] in order),
                      key=lambda p: (order[p["id"]], cfg_order[p["config"]]))


MAX_CONSECUTIVE_FAILS = 5


def _check_meta(args):
    """Thư mục kết quả gắn với đúng một (run, giám khảo, prompt): chạy tiếp mà khác tham số thì dừng, không ghi lẫn."""
    meta_path = OUT_DIR / "meta.json"
    meta = {"run_dir": str(Path(args.run_dir).resolve()), "judge_model": args.judge_model,
            "provider": args.provider or pl.get_llm_provider(), "prompt_version": PROMPT_VERSION,
            "benchmark": str(Path(args.benchmark).resolve())}
    if meta_path.is_file():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        diff = {k: (old.get(k), v) for k, v in meta.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"[judge] DỪNG: {OUT_DIR} thuộc lần chấm khác, tham số lệch: {diff}")
    else:
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _status_counts(configs, run_dir):
    done = {k for k, j in _latest_judgments().items()}
    total = Counter(p["config"] for p in _predictions(run_dir, configs))
    have = Counter(c for (_, c) in done)
    return ", ".join(f"{c}: {have[c]}/{total[c]}" for c in configs)


def cmd_judge(args):
    if args.provider:
        pl.set_llm_provider(args.provider)
    provider = pl.get_llm_provider()
    if provider == "gemini":
        os.environ["GEMINI_MODEL"] = args.judge_model
        os.environ["GEMINI_STRICT_MODEL"] = "1"  # không rơi sang model dự phòng (có thể trùng model sinh câu trả lời)
        llm_keys.set_strict(True)  # hết mọi khóa → ném lỗi để dừng, không ghi hàng loạt dòng lỗi
    else:
        os.environ["OLLAMA_MODEL"] = args.judge_model
    refs = {r["id"]: r for r in load_jsonl(args.benchmark)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _check_meta(args)
    done = set(_latest_judgments())
    print(f"[judge] run={args.run_dir} giám khảo={args.judge_model} → {JUDGMENTS}")
    print(f"[judge] đã chấm trước đó: {_status_counts(args.configs, args.run_dir)}", flush=True)
    new = fails = 0
    t0 = time.time()
    with open(JUDGMENTS, "a", encoding="utf-8") as out:
        for pred in _predictions(args.run_dir, args.configs):
            key = (pred["id"], pred["config"])
            if key in done or pred["id"] not in refs:
                continue
            try:
                result = judge_one(pred, refs[pred["id"]])
            except llm_keys.LLMQuotaExhausted as exc:
                print(f"[judge] dừng (hết hạn mức mọi khóa): {exc}. Mai chạy lại đúng lệnh này để chấm tiếp.")
                break
            except Exception as exc:  # lỗi khác: không ghi gì, dừng để xem lỗi
                print(f"[judge] dừng do lỗi: {exc!r}. Chạy lại đúng lệnh này để chấm tiếp.")
                break
            if result.get("status") == "ok" and result.get("judge_model") != args.judge_model:
                print(f"[judge] DỪNG: model trả lời là {result.get('judge_model')!r}, không phải {args.judge_model!r}; "
                      "không ghi kết quả này.")
                break
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            if result.get("error"):
                fails += 1
                print(f"[judge] {pred['config']} {pred['id']} → lỗi {result['error']} (sẽ chấm lại ở lần chạy sau)",
                      flush=True)
                if fails >= MAX_CONSECUTIVE_FAILS:
                    print(f"[judge] dừng: {fails} lỗi liên tiếp ({result['error']}: llm_call_failed = không gọi được "
                          "model, thường do mất mạng hoặc model quá tải; judge_output_unparseable = model trả về "
                          "không đúng định dạng). Kiểm tra mạng rồi chạy lại đúng lệnh này.")
                    break
                continue
            fails = 0
            new += 1
            print(f"[judge] {pred['config']} {pred['id']} → {result.get('status')} "
                  f"faithfulness={result.get('faithfulness')}", flush=True)
            if args.max_new and new >= args.max_new:
                break
    el = time.time() - t0
    print(f"[judge] chấm mới {new} câu trả lời trong {el / 60:.1f} phút"
          + (f" (~{el / new:.0f} giây/câu)" if new else "") + f". Tiến độ: {_status_counts(args.configs, args.run_dir)}")


def _latest_judgments():
    latest = {}
    for j in load_jsonl(JUDGMENTS):
        if j.get("prompt_version") == PROMPT_VERSION and j.get("status") in ("ok", "no_claims", "no_evidence"):
            latest[(j["id"], j["config"])] = j
    if SAMPLE is not None:  # chấm mẫu: chỉ tính các câu trong mẫu (câu ngoài mẫu đã chấm trước đó vẫn giữ trong file)
        keep = set(SAMPLE)
        latest = {k: v for k, v in latest.items() if k[0] in keep}
    return latest


def _bootstrap_ci(values, n_boot=2000, seed=13):
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n_boot))
    return [means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]]


def cmd_export(args):
    refs = {r["id"]: r for r in load_jsonl(args.benchmark)}
    preds = {(p["id"], p["config"]): p for p in _predictions(args.run_dir, args.configs)}
    candidates = [k for k, j in _latest_judgments().items() if j.get("claims") and k in preds]
    if not candidates:
        print("Chưa có câu trả lời nào đã được giám khảo chấm — chạy bước 'judge' trước.")
        return
    rng = random.Random(args.seed)
    by_stratum = defaultdict(list)  # phân tầng theo cấu hình × lĩnh vực
    for k in candidates:
        by_stratum[(k[1], refs.get(k[0], {}).get("domain", ""))].append(k)
    for v in by_stratum.values():
        rng.shuffle(v)
    picked, strata = [], sorted(by_stratum)
    while len(picked) < min(args.n, len(candidates)):
        for s in strata:
            if by_stratum[s] and len(picked) < args.n:
                picked.append(by_stratum[s].pop())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ANNOTATION, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "id", "config", "claim_no", "claim", "evidence", "human_label (S/C/N)", "note"])
        judgments = _latest_judgments()
        for n, k in enumerate(picked, 1):
            evidence = str((CONTEXTS.get(k) or {}).get("llm_context") or preds[k].get("llm_context") or "")
            evidence = evidence[:EVIDENCE_MAX_CHARS]
            for c in judgments[k]["claims"]:
                w.writerow([n, k[0], k[1], c["i"], c["text"], evidence if c["i"] == 1 else "(như dòng đầu của câu này)", "", ""])
    print(f"Đã xuất {len(picked)} câu trả lời ({sum(len(_latest_judgments()[k]['claims']) for k in picked)} nhận định) "
          f"→ {ANNOTATION}\nĐiền cột 'human_label (S/C/N)': S = có trong bằng chứng, C = trái bằng chứng, "
          f"N = bằng chứng không nói tới. Nhãn giám khảo được ẩn.")


def cohen_kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else None


def cmd_agreement(args):
    judgments = _latest_judgments()
    pairs, missing = [], 0
    with open(args.annotation, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            human = SHORT.get(str(row.get("human_label (S/C/N)", "")).strip().upper()[:1])
            j = judgments.get((row["id"], row["config"]))
            if not human or not j:
                missing += 1
                continue
            claim = next((c for c in j["claims"] if str(c["i"]) == str(row["claim_no"])), None)
            if claim:
                pairs.append((human, claim["label"]))
    if not pairs:
        print("Chưa có dòng nào được chấm tay.")
        return
    kappa = cohen_kappa(pairs)
    acc = sum(a == b for a, b in pairs) / len(pairs)
    cm = Counter(pairs)
    result = {"pairs": len(pairs), "unlabeled_or_unmatched": missing, "agreement": acc, "cohen_kappa": kappa,
              "confusion_human_vs_judge": {f"{a}->{b}": v for (a, b), v in sorted(cm.items())},
              "reading": "kappa ≥ 0,6: đồng thuận khá trở lên → dùng được số liệu giám khảo (ghi kèm kappa); "
                         "thấp hơn: sửa prompt rồi chấm lại, hoặc ghi rõ là hạn chế."}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "faithfulness_agreement.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _gate_refused(run_dir, configs):
    """Câu (trong mẫu) mà cổng nguồn từ chối câu trả lời LLM — không có văn bản để chấm."""
    out = defaultdict(set)
    for c in configs:
        path = Path(run_dir) / f"predictions_config_{c.lower()}.jsonl"
        for p in load_jsonl(path):
            if SAMPLE is not None and p["id"] not in set(SAMPLE):
                continue
            if str(p.get("error") or "").startswith("answer_refused_no_source"):
                out[c].add(p["id"])
    return out


def _paired_bootstrap(diffs, n_boot=2000, seed=13):
    if len(diffs) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return [means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]]


def cmd_summarize(args):
    judgments = _latest_judgments()
    agreement_path = OUT_DIR / "faithfulness_agreement.json"
    agreement = json.loads(agreement_path.read_text(encoding="utf-8")) if agreement_path.is_file() else None
    per = defaultdict(lambda: Counter())
    faith = defaultdict(list)
    models = defaultdict(set)
    for (rid, cfg), j in judgments.items():
        if j.get("judge_model"):
            models[cfg].add(j["judge_model"])
        if j.get("faithfulness") is not None:
            faith[cfg].append(j["faithfulness"])
        for c in j.get("claims") or []:
            per[cfg][c["label"]] += 1
            per[cfg]["quote_rejected"] += int(c.get("judge_label") != c["label"])
    answerable = Counter(p["config"] for p in _predictions(args.run_dir, args.configs))
    summary = {"prompt_version": PROMPT_VERSION, "run_dir": str(Path(args.run_dir)), "judge_model": args.judge_model,
               "sample": ({"n_questions": len(SAMPLE), "seed": args.sample_seed, "stratified_by": "domain"}
                          if SAMPLE is not None else None),
               "human_agreement": agreement, "configs": {}}
    for cfg in sorted(set(per) | set(faith)):
        total = sum(per[cfg][l] for l in LABELS)
        summary["configs"][cfg] = {
            "answers": len(faith[cfg]),
            "answers_to_judge": answerable[cfg],
            "complete": len(faith[cfg]) >= answerable[cfg],
            "claims": total,
            "faithfulness_mean": sum(faith[cfg]) / len(faith[cfg]) if faith[cfg] else None,
            "faithfulness_ci95": _bootstrap_ci(faith[cfg]),
            "supported_rate": per[cfg]["SUPPORTED"] / total if total else None,
            "contradicted_rate": per[cfg]["CONTRADICTED"] / total if total else None,
            "not_enough_info_rate": per[cfg]["NOT_ENOUGH_INFO"] / total if total else None,
            "judge_quotes_rejected": per[cfg]["quote_rejected"],
            "judge_models": sorted(models[cfg]),
        }

    # (1) cổng nguồn: câu bị từ chối không có văn bản để chấm → báo n và tỉ lệ
    refused = _gate_refused(args.run_dir, args.configs)
    for cfg, block in summary["configs"].items():
        n_ref = len(refused.get(cfg, ()))
        block["gate_refused"] = n_ref
        block["gate_refused_rate"] = n_ref / (n_ref + answerable[cfg]) if (n_ref + answerable[cfg]) else None
        # (3) độ nhạy, trường hợp xấu nhất: câu bị cổng từ chối tính faithfulness = 0
        worst = faith[cfg] + [0.0] * n_ref
        block["faithfulness_mean_refused_as_0"] = sum(worst) / len(worst) if worst else None
        block["faithfulness_ci95_refused_as_0"] = _bootstrap_ci(worst)
        # ngữ cảnh dựng lại lệch dấu vết đã lưu (code đổi sau khi sinh) → báo số câu và điểm khi bỏ các câu đó
        inc = {rid for (rid, c), r in CONTEXTS.items() if c == cfg and not r.get("consistent", True)}
        block["context_inconsistent"] = sum(1 for (rid, c) in judgments if c == cfg and rid in inc)
        ok_vals = [j["faithfulness"] for (rid, c), j in judgments.items()
                   if c == cfg and rid not in inc and j.get("faithfulness") is not None]
        block["faithfulness_mean_context_consistent"] = sum(ok_vals) / len(ok_vals) if ok_vals else None
        block["evidence_truncated"] = sum(1 for (rid, c), j in judgments.items() if c == cfg and j.get("evidence_truncated"))

    # (2) so cặp trên câu CHUNG: câu có điểm faithfulness ở mọi cấu hình
    score = {(rid, cfg): j["faithfulness"] for (rid, cfg), j in judgments.items() if j.get("faithfulness") is not None}
    cfgs = [c for c in args.configs if c in summary["configs"]]
    common = sorted(set.intersection(*[{rid for (rid, c) in score if c == cfg} for cfg in cfgs])) if cfgs else []
    paired = {"n_common_questions": len(common), "configs": cfgs, "means": {}, "differences": {}}
    for cfg in cfgs:
        vals = [score[(rid, cfg)] for rid in common]
        paired["means"][cfg] = sum(vals) / len(vals) if vals else None
    for i, a in enumerate(cfgs):
        for b in cfgs[i + 1:]:
            diffs = [score[(rid, b)] - score[(rid, a)] for rid in common]
            paired["differences"][f"{b}-{a}"] = {
                "mean": sum(diffs) / len(diffs) if diffs else None, "ci95": _paired_bootstrap(diffs)}
    summary["paired_common"] = paired
    summary["notes"] = ("faithfulness_mean: trên câu đã qua cổng nguồn và có ít nhất một khẳng định; "
                        "paired_common: chỉ câu có điểm ở mọi cấu hình (so cặp công bằng); "
                        "faithfulness_mean_refused_as_0: coi câu bị cổng từ chối là 0 (cận dưới).")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not agreement:
        print("\n⚠️ Chưa có kết quả đồng thuận với người chấm — chưa nên báo cáo các số trên như kết quả chính thức.")


def cmd_build_context(args):
    """Dựng lại `llm_context` (ngữ cảnh LLM đã đọc) cho các dự đoán sinh trước khi trường này được lưu: chạy lại mọi
    bước TẤT ĐỊNH (luật, truy xuất, OCR từ bộ đệm), KHÔNG gọi LLM, và đối chiếu với dấu vết đã lưu trong dự đoán
    (nhãn an toàn, mã đã liên kết, đoạn truy xuất, chữ OCR). Lệch = code đã đổi sau khi sinh → ghi consistent=false."""
    import tempfile

    sys.path.insert(0, str(PROJECT_ROOT / "scripts_research"))
    import generate_predictions as gp

    gp._load_dotenv()
    refs = {r["id"]: r for r in load_jsonl(args.benchmark)}
    resources = gp._load_resources()
    ocr_cache_path = DATA_DIR / "ocr_cache_config_c.json"
    ocr_cache = gp._load_ocr_cache(ocr_cache_path) if "C" in args.configs else {}
    # bản sao tạm: _predict_one có thể ghi lại bộ đệm OCR (refresh hậu xử lý) — không đụng file dùng chung
    tmp_cache = Path(tempfile.gettempdir()) / f"faith_ctx_ocr_cache_{os.getpid()}.json"
    done = {(r["id"], r["config"]) for r in load_jsonl(CONTEXTS_FILE)}
    CONTEXTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    n_new = Counter()
    with open(CONTEXTS_FILE, "a", encoding="utf-8") as out:
        for pred in _predictions(args.run_dir, args.configs):
            key = (pred["id"], pred["config"])
            if key in done or pred["id"] not in refs:
                continue
            row = {"id": key[0], "config": key[1]}
            if pred.get("llm_context"):
                row.update(source="logged", llm_context=pred["llm_context"], consistent=True, checks={})
            else:
                rb = gp._predict_one(key[1], refs[key[0]], resources, ocr_cache, tmp_cache, generate_answer=False)
                checks = {}
                if key[1] in ("B", "C"):
                    checks["safety_label"] = rb.get("safety_label") == pred.get("safety_label")
                    sig = lambda ps: [(p.get("citation_id"), p.get("locator")) for p in ps or []]  # noqa: E731
                    checks["retrieved_passages"] = sig(rb.get("retrieved_passages")) == sig(pred.get("retrieved_passages"))
                    ins = lambda le: sorted({str(x.get("ins_code")) for x in le or [] if x.get("ins_code")})  # noqa: E731
                    checks["linked_ins"] = ins(rb.get("linked_entities")) == ins(pred.get("linked_entities"))
                if key[1] == "C":
                    checks["ocr_text"] = ((rb.get("ocr") or {}).get("full_text") ==
                                          (pred.get("ocr") or {}).get("full_text"))
                row.update(source="rebuilt", llm_context=rb.get("llm_context") or "",
                           consistent=all(checks.values()), checks=checks)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            n_new[(key[1], row["consistent"])] += 1
    if tmp_cache.exists():
        tmp_cache.unlink()
    rows = load_jsonl(CONTEXTS_FILE)
    tot = Counter((r["config"], r["consistent"]) for r in rows)
    print(f"[context] → {CONTEXTS_FILE}  (mới dựng: {sum(n_new.values())})")
    for c in args.configs:
        bad = [r for r in rows if r["config"] == c and not r["consistent"]]
        why = Counter(k for r in bad for k, v in r.get("checks", {}).items() if not v)
        print(f"  {c}: khớp dấu vết {tot[(c, True)]}, lệch {tot[(c, False)]}" + (f" (lệch ở: {dict(why)})" if why else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build-context", "judge", "status", "export-annotation", "agreement", "summarize"):
        sp = sub.add_parser(name)
        sp.add_argument("--run-dir", required=True, help="Thư mục dự đoán, vd. data/runs/gemini_v1_2")
        sp.add_argument("--judge-model", required=True, help="Model giám khảo (nên khác model sinh câu trả lời)")
        sp.add_argument("--benchmark", default=str(DATA_DIR / "foodhealthqa_eval_set.jsonl"))
        sp.add_argument("--configs", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
        sp.add_argument("--sample", type=int, default=0,
                        help="Chỉ chấm N câu hỏi chọn ngẫu nhiên (phân tầng theo domain), cùng danh sách cho mọi run/cấu hình")
        sp.add_argument("--sample-seed", type=int, default=2026)
        if name == "judge":
            sp.add_argument("--provider", choices=["gemini", "ollama"], default=None)
            sp.add_argument("--max-new", type=int, default=0)
        if name == "export-annotation":
            sp.add_argument("--n", type=int, default=50)
            sp.add_argument("--seed", type=int, default=13)
        if name == "agreement":
            sp.add_argument("--annotation", default=None)
    args = ap.parse_args()
    # Mỗi cặp (run, giám khảo) có thư mục kết quả riêng: data/analysis/faithfulness/<run>/<giám khảo>/. Khóa "đã chấm"
    # là (id, config), nên dùng chung file cho nhiều run hoặc nhiều giám khảo sẽ bỏ qua nhầm câu chưa chấm.
    global OUT_DIR, JUDGMENTS, SUMMARY, ANNOTATION
    run_dir = Path(args.run_dir).resolve()
    if not all((run_dir / f"predictions_config_{c.lower()}.jsonl").is_file() for c in args.configs):
        raise SystemExit(f"Không thấy predictions_config_*.jsonl cho {args.configs} trong {run_dir}")
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", args.judge_model)
    # v2: thư mục riêng (…/<giám khảo>_fullctx) — kết quả v1 (bằng chứng thiếu) giữ nguyên ở …/<giám khảo>/
    OUT_DIR = DATA_DIR / "analysis" / "faithfulness" / run_dir.name / f"{safe_model}_fullctx"
    JUDGMENTS = OUT_DIR / "faithfulness_judgments.jsonl"
    SUMMARY = OUT_DIR / "faithfulness_summary.json"
    ANNOTATION = OUT_DIR / "faithfulness_annotation.csv"
    global SAMPLE
    if args.sample:
        SAMPLE = sample_ids(args.benchmark, args.sample, args.sample_seed)
        tag = f"sample{args.sample}_seed{args.sample_seed}"
        sample_file = DATA_DIR / "analysis" / "faithfulness" / f"{tag}.json"
        sample_file.parent.mkdir(parents=True, exist_ok=True)
        if not sample_file.is_file():
            sample_file.write_text(json.dumps({"n": args.sample, "seed": args.sample_seed, "stratified_by": "domain",
                                               "benchmark": str(Path(args.benchmark)), "ids": SAMPLE},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
        elif json.loads(sample_file.read_text(encoding="utf-8"))["ids"] != SAMPLE:
            raise SystemExit(f"Mẫu tính lại khác {sample_file} (bộ đề đã đổi?) — dừng để không trộn hai mẫu.")
        SUMMARY = OUT_DIR / f"faithfulness_summary_{tag}.json"
    # ngữ cảnh LLM đã đọc: theo run (không theo giám khảo) — dựng một lần, dùng cho mọi giám khảo
    global CONTEXTS_FILE
    CONTEXTS_FILE = (DATA_DIR / "analysis" / "faithfulness" / run_dir.name
                     / f"llm_context_{tag if args.sample else 'all'}.jsonl")
    CONTEXTS.clear()
    CONTEXTS.update({(r["id"], r["config"]): r for r in load_jsonl(CONTEXTS_FILE)})
    if args.cmd == "judge":
        missing = [(p["id"], p["config"]) for p in _predictions(args.run_dir, args.configs)
                   if (p["id"], p["config"]) not in CONTEXTS and not p.get("llm_context")]
        if missing:
            raise SystemExit(f"[judge] {len(missing)} câu chưa có ngữ cảnh LLM. Chạy trước (không gọi LLM):\n"
                             f"  python scripts_research/judge_faithfulness.py build-context --run-dir {args.run_dir} "
                             f"--judge-model {args.judge_model}" + (f" --sample {args.sample}" if args.sample else ""))
    if args.cmd == "agreement" and not args.annotation:
        args.annotation = str(ANNOTATION)
    if args.cmd == "status":
        print(f"{JUDGMENTS}\n" + (f"Mẫu {args.sample} câu hỏi (seed {args.sample_seed}). " if SAMPLE else "")
              + f"Đã chấm: {_status_counts(args.configs, args.run_dir)}")
        return
    {"build-context": cmd_build_context, "judge": cmd_judge, "export-annotation": cmd_export,
     "agreement": cmd_agreement, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
