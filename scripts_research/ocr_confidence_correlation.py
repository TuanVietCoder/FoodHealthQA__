"""Điểm tự tin OCR (S_perception) có phản ánh lỗi đọc thật không — tính từ dữ liệu có sẵn, KHÔNG chạy lại OCR.

Đọc rule_runs.jsonl do calibrate_confidence.py --stage rules ghi (mỗi câu, cấu hình B và C). Mỗi ảnh lấy một điểm
(nhiều câu hỏi dùng chung một ảnh), rồi tính tương quan hạng Spearman giữa S_perception và từng loại lỗi:

  token_miss   1 − tỉ lệ từ của danh sách thành phần chuẩn có trong chữ OCR (không phụ thuộc thứ tự đọc)
  item_miss    1 − tỉ lệ thành phần chuẩn đọc được ≥ 80% số từ
  cer          CER phần thành phần so với chữ chuẩn (bị phạt nặng khi OCR đọc sai thứ tự bố cục)
  code_miss    tỉ lệ mã INS liên kết được từ chữ CHUẨN (cấu hình B) mà từ chữ OCR (cấu hình C) không liên kết được;
               chỉ tính ảnh mà chữ chuẩn có ít nhất một mã

Khoảng tin cậy 95% của rho: bootstrap theo ảnh (lấy lại ảnh có hoàn lại), hạt giống cố định → chạy lại ra đúng số cũ.
Đọc kết quả: rho ÂM = điểm thấp đi cùng lỗi cao (điểm có ích); khoảng tin cậy chứa 0 = chưa đủ bằng chứng là có liên hệ.

Chạy:
  venv\\Scripts\\python.exe scripts_research\\ocr_confidence_correlation.py
  venv\\Scripts\\python.exe scripts_research\\ocr_confidence_correlation.py --runs data/calibration_v1_2/rule_runs.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS = PROJECT_ROOT / "data" / "calibration_v1_2" / "rule_runs.jsonl"
BINS = [0.0, 0.80, 0.85, 0.90, 0.95, 1.01]
METRICS = ("token_miss", "item_miss", "cer", "code_miss")


def spearman(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return None

    def ranks(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1  # hạng trung bình cho giá trị trùng
            i = j + 1
        return r

    rx, ry = ranks([p[0] for p in pairs]), ranks([p[1] for p in pairs])
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / (vx * vy) ** 0.5 if vx and vy else None


def bootstrap_ci(xs, ys, reps, seed):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 10:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        rho = spearman([p[0] for p in s], [p[1] for p in s])
        if rho is not None:
            vals.append(rho)
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]


def load_images(runs_path, rules_version=None):
    rows = [json.loads(l) for l in open(runs_path, encoding="utf-8") if l.strip()]
    if not rows:
        raise SystemExit(f"{runs_path} rỗng.")
    version = rules_version or rows[-1].get("rules_version")  # mặc định: phiên bản luật của lần chạy gần nhất
    rows = [r for r in rows if r.get("rules_version") == version]
    rows = list({(r["id"], r["config"]): r for r in rows}.values())  # mỗi (câu, cấu hình) giữ dòng mới nhất
    ref_ins = {r["id"]: set(r.get("linked_ins") or []) for r in rows if r["config"] == "B"}
    images = {}
    for r in rows:
        if r["config"] != "C" or r.get("s_perception") is None or r.get("ingredient_token_recall") is None:
            continue
        key = r.get("image_ref") or r["id"]
        if key in images:
            continue
        gold = ref_ins.get(r["id"])
        images[key] = {
            "image": key,
            "s_perception": float(r["s_perception"]),
            "token_miss": 1 - r["ingredient_token_recall"],
            "item_miss": (1 - r["ingredient_item_recall"]) if r.get("ingredient_item_recall") is not None else None,
            "cer": r.get("ingredient_cer"),
            "code_miss": (len(gold - set(r.get("linked_ins") or [])) / len(gold)) if gold else None,
        }
    return version, list(images.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    ap.add_argument("--rules-version", default=None, help="mặc định: phiên bản luật của dòng cuối trong file")
    ap.add_argument("--reps", type=int, default=2000, help="số lần bootstrap")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", type=Path, default=None, help="ghi kết quả JSON (mặc định: cạnh file --runs)")
    args = ap.parse_args()

    version, imgs = load_images(args.runs, args.rules_version)
    if not imgs:
        raise SystemExit("Không có dòng cấu hình C nào có S_perception và độ phủ thành phần.")
    sp = [r["s_perception"] for r in imgs]
    corr = {}
    for m in METRICS:
        ys = [r[m] for r in imgs]
        corr[m] = {"n_images": sum(y is not None for y in ys), "rho": spearman(sp, ys),
                   "ci95": bootstrap_ci(sp, ys, args.reps, args.seed)}
    bins = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        sel = [r for r in imgs if lo <= r["s_perception"] < hi]
        if not sel:
            continue
        row = {"s_perception": f"[{lo:.2f}, {min(hi, 1.0):.2f})", "images": len(sel)}
        for m in METRICS:
            vals = [r[m] for r in sel if r[m] is not None]
            row[f"mean_{m}"] = sum(vals) / len(vals) if vals else None
        bins.append(row)
    report = {"runs": str(args.runs), "rules_version": version, "images": len(imgs),
              "s_perception_range": [min(sp), max(sp)], "bootstrap": {"reps": args.reps, "seed": args.seed},
              "spearman_sperception_vs": corr, "bins": bins}

    out = args.out or args.runs.with_name("ocr_confidence_correlation.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    fmt = lambda v: "—" if v is None else f"{v:+.2f}"  # noqa: E731
    print(f"{len(imgs)} ảnh · S_perception {min(sp):.2f}–{max(sp):.2f} · luật {version}")
    print("Spearman S_perception ↔ lỗi (âm = điểm thấp đi cùng lỗi cao):")
    for m, c in corr.items():
        ci = c["ci95"]
        print(f"  {m:<10} rho {fmt(c['rho'])}  CI95 [{fmt(ci[0]) if ci else '—'}, {fmt(ci[1]) if ci else '—'}]  "
              f"({c['n_images']} ảnh)")
    print("Lỗi trung bình theo khoảng điểm:")
    for b in bins:
        print(f"  {b['s_perception']:<13} {b['images']:3d} ảnh · " + " · ".join(
            f"{m} {b[f'mean_{m}']:.1%}" if b[f"mean_{m}"] is not None else f"{m} —" for m in METRICS))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
