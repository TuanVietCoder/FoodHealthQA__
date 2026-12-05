"""Lấy mẫu ẢNH để GÁN TAY gold phụ gia (mã INS) trên TOÀN VĂN thành phần của nhãn.

Vì sao gán theo ảnh, không theo cụm do hệ thống cắt:
  - Gold hiện có (`ins_codes_matched`) sinh từ chính bộ liên kết lúc dựng bộ v4 → đo liên kết bằng nó là vòng tròn.
  - Bản v1 của script này lấy mẫu "cụm thành phần" do parse_ingredients_from_ocr (parser của hệ thống) cắt ra:
    đơn vị gán phụ thuộc hệ thống và bị méo (vd "INS 450(i))", "E202)" mất tên nhóm; ngoặc vuông không được hiểu).
  Ở đây người gán đọc toàn văn thành phần và tự liệt kê MỌI phụ gia, mỗi chất một dòng, kèm cụm chữ NGUYÊN VĂN trên
  nhãn. Gold không phụ thuộc parser hay linker.

Từ gold này đo được:
  1. Acc@1 kiểu FoodOntoRAG: mỗi cụm nguyên văn (cùng cụm → tập mã chấp nhận được, như T_i của bài báo) được đưa cho
     từng phương pháp liên kết; đúng nếu mã top-1 thuộc tập gold. Không phụ thuộc parser.
  2. Precision / recall / F1 theo ảnh: tập mã hệ thống ra (B: văn bản chuẩn; C: OCR) so với tập mã gold của ảnh.

Mẫu: ảnh tập TEST (split_of như calibrate_confidence; dev đã dùng để dựng lexicon/luật), phân tầng theo số mã dạng
số xuất hiện trong văn bản (đếm bằng regex, không dùng linker): 0 mã / 1–3 / 4–7 / >= 8.

Đầu ra (mặc định data/gold_linking/):
  gold_<nguoi>.csv         file gán DUY NHẤT: dòng đầu mỗi ảnh có mã ảnh, tên sản phẩm, đường dẫn ảnh, TOÀN VĂN
                           thành phần; mỗi phụ gia một dòng (chèn thêm dòng dưới, chép anh_id, để trống toàn văn)
  sample_key.json          seed, tham số, tầng của từng ảnh, cỡ tổng thể từng tầng (trọng số)
  danh_muc_phu_gia.csv     danh mục mã tham khảo (additive_registry.json — cũng là từ điển của linker; chỉ để tra nhanh)
  HUONG_DAN_GAN_NHAN.md    quy tắc gán + ví dụ

Không ghi đè file gán đã có trừ khi --force.

Chạy:
    .\\venv\\Scripts\\python.exe scripts_research\\sample_linking_gold.py                 # 40 ảnh, 1 người gán
    .\\venv\\Scripts\\python.exe scripts_research\\sample_linking_gold.py --annotators A B
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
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
import generate_predictions as gp  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
SAMPLER_VERSION = "linking_gold_sampler_v2_image_level"

# tầng theo số mã dạng số trong văn bản: (tên, min, max) — quota mặc định cộng lại 40 ảnh
STRATA = [("0_ma", 0, 0), ("1-3_ma", 1, 3), ("4-7_ma", 4, 7), ("8+_ma", 8, 10**6)]
DEFAULT_QUOTAS = {"0_ma": 8, "1-3_ma": 10, "4-7_ma": 12, "8+_ma": 10}

QUANTITY_RE = re.compile(r"\d+(?:[.,]\d+)?\s*(?:%|mg|g|kg|ml|l|kcal|kj|iu|µg|mcg)(?![a-zà-ỹ])", re.IGNORECASE)
CODE_RE = re.compile(r"(?<![\d.,])(?:INS|E)?\s?\d{3,4}[a-z]?(?:\s?\((?:i|ii|iii|iv|v|vi|vii|viii|ix|x)\))?(?![\d.,%])",
                     re.IGNORECASE)

GOLD_COLUMNS = ["anh_id", "ten_san_pham", "anh", "toan_van_thanh_phan",
                "cum_nguyen_van", "gold_ins", "khong_chac", "ghi_chu"]


def count_codes(text: str) -> int:
    return len(CODE_RE.findall(QUANTITY_RE.sub(" ", text or "")))


def stratum_of(n: int) -> str:
    for name, lo, hi in STRATA:
        if lo <= n <= hi:
            return name
    return STRATA[-1][0]


def file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_registry_reference(out_path: Path) -> int:
    reg_path = PROJECT_ROOT / "knowledge_base" / "additive_registry.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    items = reg if isinstance(reg, list) else reg.get("additives", [])
    rows = []
    for a in items:
        names = a.get("aliases") or a.get("synonyms") or a.get("common_names") or []
        if isinstance(names, str):
            names = [names]
        e_nums = a.get("e_numbers") or a.get("e_number") or []
        if isinstance(e_nums, str):
            e_nums = [e_nums]
        rows.append({
            "ins_code": a.get("ins_code", ""),
            "e_number": "; ".join(str(e) for e in e_nums),
            "ten_vi": a.get("canonical_name_vi") or a.get("canonical_name") or a.get("name_vi", ""),
            "ten_en": a.get("canonical_name_en") or a.get("name_en", ""),
            "chuc_nang": a.get("function", ""),
            "ten_khac": "; ".join(str(n) for n in names[:12]),
        })
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ins_code", "e_number", "ten_vi", "ten_en", "chuc_nang", "ten_khac"])
        w.writeheader()
        w.writerows(rows)
    return len(rows)


GUIDE = """# Hướng dẫn gán gold phụ gia theo ảnh

## Làm gì

Chỉ có một file: `gold_<tên>.csv`. Mỗi ảnh có sẵn một dòng đầu chứa **toàn văn thành phần** (cột
`toan_van_thanh_phan`; cần thì mở ảnh ở cột `anh`). Đọc toàn văn, tìm **mọi phụ gia** trên nhãn, ghi **mỗi chất một
dòng**: chất thứ nhất điền ngay trên dòng có sẵn; chất thứ hai trở đi chèn dòng mới ngay bên dưới, chép `anh_id`, để
trống `ten_san_pham`, `anh`, `toan_van_thanh_phan`.

Cột cần điền:

| Cột | Điền gì |
|---|---|
| `anh_id` | Mã ảnh (dòng có sẵn đã điền; dòng chèn thêm thì chép lại) |
| `cum_nguyen_van` | Cụm chữ **chép nguyên văn** từ nhãn nói tới chất đó — gồm tên nhóm và phần trong ngoặc nếu có |
| `gold_ins` | Mã INS của chất đó, một mã mỗi dòng: `330`, `500(ii)`, `160a(i)`. `?` = phụ gia nhưng không xác định được chất |
| `khong_chac` | `x` nếu không chắc |
| `ghi_chu` | Lý do, mâu thuẫn tên–mã, nguồn đã tra |

Ảnh **không có phụ gia nào**: giữ dòng sẵn có, `cum_nguyen_van` để trống, `gold_ins` = `0`.

Một cụm chứa nhiều mã → nhiều dòng, **cùng một `cum_nguyen_van`**, mỗi dòng một mã.

## Ví dụ

Toàn văn: *"Bột mì, đường, chất tạo xốp (INS 503(ii), INS 500(ii)), chất nhũ hóa (INS 322(i)) từ đậu nành, Citric Acids
330, chất chống oxi hóa (hỗn hợp tocopherol), hương liệu tổng hợp, muối"*

| anh_id | toan_van_thanh_phan | cum_nguyen_van | gold_ins | khong_chac | ghi_chu |
|---|---|---|---|---|---|
| 0123 | *Bột mì, đường, chất tạo xốp (…* | chất tạo xốp (INS 503(ii), INS 500(ii)) | 503(ii) | | |
| 0123 | | chất tạo xốp (INS 503(ii), INS 500(ii)) | 500(ii) | | |
| 0123 | | chất nhũ hóa (INS 322(i)) | 322(i) | | |
| 0123 | | Citric Acids 330 | 330 | | |
| 0123 | | chất chống oxi hóa (hỗn hợp tocopherol) | 307b | | tra CXG 36 |
| 0123 | | hương liệu tổng hợp | ? | | không chỉ ra chất |

Không ghi: bột mì, đường, muối (nguyên liệu, không phải phụ gia).

## Quy tắc

1. Phụ gia lồng trong thành phần khác cũng phải ghi, vd "sô-cô-la (đường, bơ ca cao, chất nhũ hóa (INS 322(i)))" →
   dòng `322(i)` với `cum_nguyen_van` = `chất nhũ hóa (INS 322(i))`.
2. Mã E (`E330`) → ghi `330`. Giữ loại con nếu nhãn ghi (`500(ii)`); nhãn không ghi loại con thì không tự thêm.
3. Chỉ có tên chất cụ thể (vd "natri benzoat") → tra mã (`211`). Tên nhóm chung không chỉ ra chất ("chất ổn định",
   "hương liệu") → `?`.
4. Tên và mã mâu thuẫn (vd "Natri carbonat (INS 500(ii))": natri carbonat là 500(i)) → ghi **mã in trên nhãn**, `x`
   ở `khong_chac`, ghi mâu thuẫn vào `ghi_chu`.
5. Vitamin, khoáng chất bổ sung dinh dưỡng → không ghi. Cùng chất mà ghi là phẩm màu / chống oxy hóa kèm mã → ghi.
6. Câu cam kết / quảng cáo ("không chất bảo quản") và cảnh báo dị ứng → không ghi.
7. Số không phải mã (khối lượng, %, mã loại bột như "Bột mì 607") → không ghi.
8. Văn bản và ảnh khác nhau → gán theo **văn bản** (`toan_van_thanh_phan`), ghi khác biệt vào `ghi_chu`.

## Tra mã ở đâu

1. Codex CXG 36 (`knowledge_base/sources/raw/external/cxg_036e.pdf`) — gốc của mã INS. Section 3 theo số, Section 4
   theo tên tiếng Anh. Quyết định khi các nguồn lệch nhau.
2. TT 24/2019/TT-BYT Phụ lục 1 (`knowledge_base/sources/raw/vn/TT24_2019_TT-BYT_phu_luc_full.pdf`) — tên tiếng Việt.
3. `danh_muc_phu_gia.csv` chỉ để tra nhanh: đó là từ điển của linker hệ thống, chất không có trong đó vẫn phải tra
   1–2 rồi ghi mã đúng.

**Không** chạy hệ thống / xem output hệ thống khi gán. **Không** mở `sample_key.json`.
Nhiều người gán: mỗi người một file `gold_<tên>.csv`, làm độc lập, xong mới so và thống nhất.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", default=str(DATA_DIR / "foodhealthqa_eval_set.jsonl"))
    ap.add_argument("--out-dir", default=str(DATA_DIR / "gold_linking"))
    ap.add_argument("--split", choices=["test", "all"], default="test")
    ap.add_argument("--dev-fraction", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--annotators", nargs="+", default=["A"], help="Tên người gán; mỗi người một file gold_<tên>.csv")
    for name, q in DEFAULT_QUOTAS.items():
        ap.add_argument(f"--n-{name}", type=int, default=q, dest=f"n_{name.replace('-', '_').replace('+', 'p')}",
                        help=f"Số ảnh tầng {name} (mặc định {q})")
    ap.add_argument("--force", action="store_true", help="Ghi đè file gán đã có (mất phần đã gán!)")
    args = ap.parse_args()

    bench = Path(args.benchmark)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = [out_dir / f"gold_{a}.csv" for a in args.annotators]
    existing = [t for t in targets if t.exists()]
    if existing and not args.force:
        ap.error("Đã có file gán: " + ", ".join(str(t) for t in existing)
                 + ". Dùng --force nếu thật sự muốn ghi đè (mất phần đã gán).")

    records = cc.load_benchmark(bench)
    first_by_img = {}
    for r in records:
        first_by_img.setdefault(str(r.get("split_group")), r)
    images = sorted(g for g, r in first_by_img.items()
                    if args.split == "all" or cc.split_of(r, args.dev_fraction) == args.split)

    by_stratum: dict[str, list[str]] = defaultdict(list)
    info = {}
    for g in images:
        r = first_by_img[g]
        text = gp._ground_truth_text(r)
        n = count_codes(text)
        s = stratum_of(n)
        by_stratum[s].append(g)
        info[g] = {"text": text, "n_codes_regex": n, "stratum": s,
                   "product": r.get("product_name", ""), "image_ref": r.get("image_ref", "")}

    rng = random.Random(args.seed)
    chosen = []
    quotas = {name: getattr(args, f"n_{name.replace('-', '_').replace('+', 'p')}") for name, _, _ in STRATA}
    for name, _, _ in STRATA:
        pool = sorted(by_stratum.get(name, []))
        chosen.extend(rng.sample(pool, min(quotas[name], len(pool))))
    chosen.sort()  # theo mã ảnh: dễ đối chiếu giữa 2 file; tầng không lộ vì không ghi vào file gán

    # MỘT file: mỗi ảnh một dòng đầu có toàn văn; người gán chèn thêm dòng bên dưới (chép anh_id, để trống toàn văn)
    for t in targets:
        with open(t, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=GOLD_COLUMNS)
            w.writeheader()
            for g in chosen:
                w.writerow({"anh_id": g, "ten_san_pham": info[g]["product"], "anh": info[g]["image_ref"],
                            "toan_van_thanh_phan": info[g]["text"],
                            "cum_nguyen_van": "", "gold_ins": "", "khong_chac": "", "ghi_chu": ""})

    population = {name: len(by_stratum.get(name, [])) for name, _, _ in STRATA}
    sampled = defaultdict(int)
    for g in chosen:
        sampled[info[g]["stratum"]] += 1
    key = {
        "sampler_version": SAMPLER_VERSION,
        "benchmark": str(bench.relative_to(PROJECT_ROOT) if bench.is_relative_to(PROJECT_ROOT) else bench).replace("\\", "/"),
        "benchmark_sha1": file_sha1(bench),
        "split": args.split,
        "dev_fraction": args.dev_fraction,
        "seed": args.seed,
        "n_images_pool": len(images),
        "unit": "image; annotator lists every additive in the full Config-B ingredient text (one row per substance)",
        "stratum_rule": "number of numeric additive-like codes in the text (regex, quantities removed), not the linker",
        "stratum_population": population,
        "stratum_sampled": dict(sampled),
        "stratum_weight_note": "chỉ số toàn tập test = Σ_s (population_s / Σ population) × chỉ số_s",
        "annotators": args.annotators,
        "images": {g: {"stratum": info[g]["stratum"], "n_codes_regex": info[g]["n_codes_regex"]} for g in chosen},
    }
    (out_dir / "sample_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    n_ref = write_registry_reference(out_dir / "danh_muc_phu_gia.csv")
    (out_dir / "HUONG_DAN_GAN_NHAN.md").write_text(GUIDE, encoding="utf-8")

    est_rows = sum(info[g]["n_codes_regex"] for g in chosen)
    print(f"Ảnh ({args.split}): {len(images)} | lấy mẫu: {len(chosen)} ảnh | "
          f"ước lượng ≥ {est_rows} dòng phụ gia có mã số (chưa tính phụ gia chỉ ghi tên)")
    print("Tầng        tổng thể  lấy mẫu")
    for name, _, _ in STRATA:
        print(f"  {name:<9} {population[name]:>8}  {sampled.get(name, 0):>7}")
    for t in targets:
        print(f"Gán: {t}")
    print(f"Hướng dẫn: {out_dir / 'HUONG_DAN_GAN_NHAN.md'} | danh mục tham khảo: {n_ref} mã")
    print(f"Khóa (người gán không mở): {out_dir / 'sample_key.json'}")


if __name__ == "__main__":
    main()
