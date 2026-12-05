"""So sánh tác dụng của PROMPT sinh câu trả lời (answer_prompt_v1 vs answer_prompt_v2) trên Config B/C.

Nhãn an toàn do bộ luật quyết định nên prompt không đổi được nhãn cuối; prompt chỉ ảnh hưởng câu chữ, trích dẫn và
việc LLM có tự ghi đúng nhãn của bộ luật hay không. Script đọc các file dự đoán đã có (không gọi LLM) và báo:
  - chỉ số câu trả lời của modules.evaluation.evaluate_config (trích dẫn, Token-F1, groundedness, từ chối trả lời);
  - llm_label_agreement: tỉ lệ câu LLM tự ghi nhãn trùng nhãn bộ luật (trước khi hậu kiểm ép nhãn);
  - llm_answer_rate: tỉ lệ câu có tên model (LLM thật sự sinh câu trả lời).
Mức dao động tự nhiên giữa hai lần chạy giống hệt nhau lấy từ một cặp chạy lặp (--noise-pair); chênh lệch giữa hai
prompt nhỏ hơn mức này thì không kết luận được.

Chạy:
    .\\venv\\Scripts\\python.exe scripts_research\\compare_prompt_versions.py
Kết quả: data/runs/prompt_versions/comparison.json và comparison.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from modules.evaluation import evaluate_config, is_answer_refusal  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
METRICS = [
    ("safety_accuracy", "Độ đúng nhãn an toàn (cuối cùng)"),
    ("llm_label_agreement", "LLM tự ghi đúng nhãn bộ luật"),
    ("llm_answer_rate", "Tỉ lệ câu do LLM sinh"),
    ("citation_compliance", "Câu trả lời có trích dẫn hợp lệ"),
    ("citation_precision", "Citation precision"),
    ("citation_recall", "Citation recall"),
    ("unrecognized_citation_rate", "Thẻ trích dẫn không nhận diện được"),
    ("token_f1", "Token-F1 so với đáp án mẫu"),
    ("groundedness", "Groundedness (trùng từ với bằng chứng)"),
    ("answer_refusal_rate", "Bị cổng nguồn chặn câu trả lời"),
]


def _load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _good(rec: dict) -> bool:
    # giống compare_providers.py: câu bị cổng nguồn chặn vẫn là dự đoán hợp lệ
    if is_answer_refusal(rec):
        return True
    return not rec.get("error") and bool(str(rec.get("answer", "")).strip())


def _prompt_version(recs: list[dict]) -> str:
    vals = {r.get("prompt_version") or "answer_prompt_v1 (không ghi trường)" for r in recs}
    return ", ".join(sorted(vals))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gold", default=str(DATA_DIR / "foodhealthqa_eval_set.jsonl"))
    ap.add_argument("--runs", nargs="+", default=[
        "Gemini_v1=data/runs/gemini_v1_2",
        "Gemini_v1_lap_lai=data/runs/gemini_v1_2_rep2",
        "Gemini_v2=data/runs/gemini_v1_2_p2",
        "Qwen_v1=data/runs/ollama_v1_2",
        "Qwen_v2=data/runs/ollama_v1_2_p2",
    ], help="ten=thu_muc")
    ap.add_argument("--pairs", nargs="+", default=["Gemini_v2:Gemini_v1", "Qwen_v2:Qwen_v1"],
                    help="Cặp so sánh moi:cu")
    ap.add_argument("--noise-pair", default="Gemini_v1_lap_lai:Gemini_v1",
                    help="Cặp hai lần chạy cùng prompt, dùng làm mức dao động tự nhiên")
    ap.add_argument("--configs", nargs="+", default=["B", "C"])
    ap.add_argument("--out-dir", default=str(DATA_DIR / "runs" / "prompt_versions"))
    args = ap.parse_args()

    refs_all = _load(Path(args.gold))
    if not refs_all:
        raise SystemExit(f"Không thấy bộ đánh giá {args.gold}")
    runs = {}
    for item in args.runs:
        name, _, path = item.partition("=")
        p = Path(path)
        runs[name] = p if p.is_absolute() else PROJECT_ROOT / p

    report = {"gold": args.gold, "runs": {k: str(v) for k, v in runs.items()}, "configs": {}}
    for cfg in args.configs:
        preds = {}
        for name, d in runs.items():
            recs = _load(d / f"predictions_config_{cfg.lower()}.jsonl")
            if not recs:
                raise SystemExit(f"Thiếu {d / f'predictions_config_{cfg.lower()}.jsonl'}")
            preds[name] = {r["id"]: r for r in recs if _good(r)}
        common = set.intersection(*(set(v) for v in preds.values()))
        refs = [r for r in refs_all if r["id"] in common]
        out = {"n_common": len(refs), "runs": {}}
        for name, by_id in preds.items():
            recs = [by_id[r["id"]] for r in refs]
            overall = evaluate_config(refs, recs, f"{name}/{cfg}")["overall"]
            with_llm_label = [r for r in recs if r.get("llm_safety_label")]
            overall["llm_label_agreement"] = (
                sum(r["llm_safety_label"] == r.get("safety_label") for r in with_llm_label) / len(with_llm_label)
                if with_llm_label else None)
            overall["llm_label_n"] = len(with_llm_label)
            overall["llm_answer_rate"] = sum(bool(r.get("llm_model")) for r in recs) / len(recs) if recs else None
            out["runs"][name] = {"prompt_version": _prompt_version(recs),
                                 **{k: overall.get(k) for k, _ in METRICS}, "llm_label_n": overall["llm_label_n"]}
        diffs = {}
        for pair in args.pairs + [args.noise_pair]:
            new, _, old = pair.partition(":")
            if new in out["runs"] and old in out["runs"]:
                diffs[pair] = {k: (None if out["runs"][new][k] is None or out["runs"][old][k] is None
                                   else out["runs"][new][k] - out["runs"][old][k]) for k, _ in METRICS}
        out["diffs"] = diffs
        report["configs"][cfg] = out
        print(f"[{cfg}] xong, {len(refs)} câu chung", flush=True)

    def f(x):
        return "–" if x is None else f"{100 * x:.1f}%"

    def d(x):
        return "–" if x is None else f"{100 * x:+.1f}"

    L = ["# So sánh phiên bản prompt sinh câu trả lời (answer_prompt_v1 vs v2)", "",
         "- Nhãn an toàn cuối cùng do bộ luật quyết định; prompt chỉ ảnh hưởng câu chữ và trích dẫn.",
         f"- Mức dao động tự nhiên: cặp `{args.noise_pair}` (hai lần chạy cùng prompt). Chênh lệch giữa hai prompt "
         "nhỏ hơn mức này thì không kết luận được.", ""]
    for cfg, out in report["configs"].items():
        names = list(out["runs"])
        L += [f"## Config {cfg} ({out['n_common']} câu chung)", "",
              "| Chỉ số | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        L.append("| Phiên bản prompt | " + " | ".join(out["runs"][n]["prompt_version"] for n in names) + " |")
        for k, label in METRICS:
            L.append(f"| {label} | " + " | ".join(f(out["runs"][n][k]) for n in names) + " |")
        L += ["", "| Chênh lệch (điểm %) | " + " | ".join(out["diffs"]) + " |", "|---|" + "---|" * len(out["diffs"])]
        for k, label in METRICS:
            L.append(f"| {label} | " + " | ".join(d(v[k]) for v in out["diffs"].values()) + " |")
        L.append("")
    md = "\n".join(L)
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (od / "comparison.md").write_text(md, encoding="utf-8")
    print(f"\nĐã lưu {od / 'comparison.md'}\n")
    print(md)


if __name__ == "__main__":
    main()
