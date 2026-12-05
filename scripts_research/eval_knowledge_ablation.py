"""
Run Leave-One-Out Knowledge Source Ablation on the 750-question benchmark (rule layer).

Evaluates safety accuracy when excluding each knowledge source in turn using
``modules.ablation.run_knowledge_source_ablation`` (no LLM calls).

Usage:
  python scripts_research/eval_knowledge_ablation.py
  python scripts_research/eval_knowledge_ablation.py --data data/foodhealthqa_eval_set.jsonl --out data/runs/knowledge_source_ablation.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

from modules.ablation import run_knowledge_source_ablation  # noqa: E402
from modules.pipeline import (  # noqa: E402
    load_fndds_nutrition,
    load_food_hazards,
    load_knowledge_base,
    load_openfoodfacts_vietnam,
    load_personas,
)

SOURCES = [
    ("full_kb", []),
    ("no_additives_standard", ["additives_standard"]),
    ("no_food_hazards", ["food_hazards"]),
    ("no_fndds_nutrition", ["fndds_nutrition"]),
    ("no_openfoodfacts", ["openfoodfacts"]),
]


def _load_personas_dict(data_dir: Path) -> dict:
    raw = load_personas(str(data_dir))
    if isinstance(raw, dict):
        return raw
    out = {}
    for item in raw or []:
        if isinstance(item, dict):
            pid = item.get("id") or item.get("persona_id")
            if pid:
                out[pid] = item
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Knowledge Source Ablation (rule layer) on FoodHealthQA")
    parser.add_argument("--data", default=str(ROOT / "data" / "foodhealthqa_eval_set.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "data" / "runs" / "knowledge_source_ablation.json"))
    args = parser.parse_args()

    data_dir = ROOT / "data"
    print("Đang nạp bộ QA và cơ sở tri thức...", flush=True)
    benchmark_rows =[json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    kb_additives = load_knowledge_base(str(data_dir))
    personas_dict = _load_personas_dict(data_dir)
    hazards_list = load_food_hazards(str(data_dir))
    fndds_list = load_fndds_nutrition(str(data_dir))
    off_products = load_openfoodfacts_vietnam(str(data_dir))

    summary = {
        "data": args.data,
        "total_benchmark_rows": len(benchmark_rows),
        "kb_counts": {
            "additives_standard": len(kb_additives),
            "personas": len(personas_dict),
            "food_hazards": len(hazards_list),
            "fndds_nutrition": len(fndds_list),
            "openfoodfacts": len(off_products),
        },
        "runs": {},
    }

    print(f"Đã nạp {len(benchmark_rows)} câu; chạy {len(SOURCES)} cấu hình (tầng luật, không gọi LLM).", flush=True)
    for run_idx, (name, excluded) in enumerate(SOURCES, 1):
        started = time.time()

        def _progress(i, n, _name=name, _run=run_idx, _t0=started):
            if i == 1 or i % 50 == 0 or i == n:
                el = time.time() - _t0
                eta = el / i * (n - i)
                print(f"  [{_run}/{len(SOURCES)} {_name}] {i}/{n} câu · {el:.0f}s · còn ~{eta:.0f}s", flush=True)

        res = run_knowledge_source_ablation(
            benchmark_rows,
            kb_additives,
            personas_dict,
            hazards_list,
            fndds_list,
            off_products,
            excluded_sources=excluded,
            progress=_progress,
        )
        acc = res["safety_accuracy"]
        records = res["detail_records"]
        hazards_hits = sum(1 for r in records if r["hazards_detected_count"] > 0)
        nutri_hits = sum(1 for r in records if r["nutrition_matched"])
        summary["runs"][name] = {
            "excluded_sources": res["excluded_sources"],
            "total_evaluated": res["total_evaluated"],
            "safety_accuracy": round(acc, 4) if acc is not None else None,
            "hazards_detected_records": hazards_hits,
            "nutrition_matched_records": nutri_hits,
        }
        acc_pct = f"{acc * 100:.2f}%" if acc is not None else "N/A"
        print(
            f"{name:24s} | n={res['total_evaluated']} | safety_acc={acc_pct} "
            f"| hazard_hits={hazards_hits} | nutri_hits={nutri_hits}",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote:", out_path)


if __name__ == "__main__":
    main()
