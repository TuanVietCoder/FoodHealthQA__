# -*- coding: utf-8 -*-
"""Áp dụng quy tắc nhãn rút ra từ lần rà soát tay 153 câu (nhật ký: data/audit-changelog-label-v5.md).

Hai quy tắc, mỗi quy tắc đã được kiểm tay trên mẫu 153 câu và khớp 100% (không có phản ví dụ):

R1  SAFE + đáp án mở đầu "KHÔNG PHÁT HIỆN ..." (nhãn chỉ không kê khai một nhóm chất)
      -> label_v5 = NOT_DECLARED, gold_safety_label = CAUTION, binary_answer = No,
         binary_answer_v5 = Not_declared; đáp án được nối thêm mệnh đề "không thể coi là an toàn".
R2  CRITICAL_ALERT + đáp án mở đầu "CẢNH BÁO KHẨN CẤP (NHIỄM CHÉO)" (chỉ có cảnh báo PAL)
      -> label_v5 = CAUTION, gold_safety_label = CAUTION; đổi tiêu đề thành "THẬN TRỌNG (NHIỄM CHÉO)"
         và thay câu "Người dị ứng nặng cần tránh." bằng câu nêu rõ đây chỉ là cảnh báo phòng ngừa.

R3  SAFE + đáp án mở đầu "AN TOÀN VỀ NGƯỠNG ADI (THEO JECFA)" (JECFA xếp chất vào nhóm "ADI not specified / not limited")
      -> GIỮ nhãn SAFE, gold, binary; chỉ sửa chữ: tiêu đề thành "PHỤ GIA CÓ ADI KHÔNG CẦN QUY ĐỊNH SỐ (THEO JECFA)"
         và thay câu "không có ngưỡng số để so sánh ... không đánh giá được mức phơi nhiễm" bằng câu mô tả đúng nhóm ADI.
         (12 câu; quyết định của tác giả, phương án A, không phải kiểm tay từng câu.)

KHÔNG tự động áp dụng: câu đường "ít hơn X g" (R4, chỉ có 1 trường hợp mẫu đã sửa tay).

Quy tắc idempotent: chạy lại trên bộ đã áp dụng thì không đổi gì.

Bộ đánh giá chính (data/foodhealthqa_eval_set.jsonl) hiện là v1.2; v1.0 và v1.1 lưu ở data/archive/eval_set_versions/.

Cách dùng (từ thư mục gốc dự án):
  # 1) Kiểm tra hồi quy: áp quy tắc lên bộ v1.0 rồi so với bộ v1.1 đã kiểm tay (phải 0 sai khác)
  python scripts_research/apply_label_rules.py --dry-run \
         --src data/archive/eval_set_versions/foodhealthqa_eval_set_v1_0.jsonl \
         --check-against data/archive/eval_set_versions/foodhealthqa_eval_set_v1_1.jsonl
  # 2) Tạo lại v1.2 từ v1.1 (mặc định ghi vào data/foodhealthqa_eval_set.jsonl, GHI ĐÈ bộ đánh giá chính)
  python scripts_research/apply_label_rules.py
  #    muốn thử mà không đụng bộ chính: thêm --out data/tmp_eval_set.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CHANGELOG = DATA / "audit-changelog-label-v5.md"
VERSIONS = DATA / "archive" / "eval_set_versions"
LF = chr(10)
CRLF = chr(13) + chr(10)

# ------------------------------------------------------------------ R1
R1_FAMILIES = [
    ("NSS", "KHÔNG PHÁT HIỆN CHẤT NGỌT"),
    ("PHOSPHATE", "KHÔNG PHÁT HIỆN PHOTPHAT"),
    ("MCCANN", "KHÔNG PHÁT HIỆN CHẤT TRONG NGHIÊN CỨU"),
    ("ASPARTAME", "KHÔNG PHÁT HIỆN ASPARTAME"),
    ("CAFFEINE", "KHÔNG PHÁT HIỆN NGUỒN CAFFEINE"),
]

# Mệnh đề nối thêm, được trích NGUYÊN VĂN từ 142 câu đã kiểm tay (mỗi (họ chất, hồ sơ) có đúng một mệnh đề; 5 họ: NSS, photphat, McCann, aspartame, caffeine).
R1_APPEND = {
    ("NSS", "child_5yo"): "Do đó không thể coi sản phẩm là 'an toàn' cho trẻ em; kết quả chỉ cho biết nhãn không kê khai chất ngọt không đường (NSS), cần xét thêm các phụ gia và yếu tố khác trên nhãn.",
    ("NSS", "pregnant_woman"): "Do đó không thể coi sản phẩm là 'an toàn' cho thai phụ; kết quả chỉ cho biết nhãn không kê khai chất ngọt không đường (NSS), cần xét thêm các phụ gia và yếu tố khác trên nhãn.",
    ("PHOSPHATE", "ckd_stage3"): "Vì vậy không thể coi sản phẩm là 'an toàn' cho bệnh nhân CKD: cần tính cả phospho có sẵn trong thực phẩm và phụ gia photphat ngoài nhóm, theo hướng dẫn của bác sĩ/chuyên gia dinh dưỡng.",
    ("ASPARTAME", "pku_patient"): "Vì vậy không thể coi sản phẩm là 'an toàn' cho người PKU: người bệnh vẫn cần tính tổng lượng phenylalanine từ protein và các thành phần khác theo hướng dẫn của bác sĩ/chuyên gia dinh dưỡng.",
    ("CAFFEINE", "child_5yo"): "Do đó không thể coi sản phẩm là 'an toàn' cho trẻ em; kết quả chỉ cho biết nhãn không kê khai nguồn caffeine, cần xét thêm các yếu tố khác trên nhãn.",
    ("MCCANN", "child_5yo"): "Do đó không thể kết luận sản phẩm 'an toàn' trước nguy cơ tăng động; kết quả chỉ cho biết nhãn không kê khai nhóm 7 chất này.",
}

# ------------------------------------------------------------------ R2
R2_HEAD_OLD = "CẢNH BÁO KHẨN CẤP (NHIỄM CHÉO)"
R2_HEAD_NEW = "THẬN TRỌNG (NHIỄM CHÉO)"
R2_SENT_OLD = "Người dị ứng nặng cần tránh."
R2_SENT_NEW = "Nhãn chỉ là cảnh báo phòng ngừa (PAL), không phải kê khai trực tiếp; người dị ứng nên cân nhắc tránh, đặc biệt là người dị ứng nặng."

_TAGS = re.compile(r"((?:\s*\[[A-Z0-9_]+\])+)\s*$")
ANSWER_FIELDS = ("reference_answer", "reference_answer_v5")


def head_of(answer: str) -> str:
    return (answer or "").split(" — ")[0].strip()


def r1_family(rec: dict):
    h = head_of(rec.get("reference_answer", "")).upper()
    for key, prefix in R1_FAMILIES:
        if h.startswith(prefix):
            return key
    return None


def _append_before_tags(text: str, addition: str) -> str:
    m = _TAGS.search(text)
    if not m:
        return text.rstrip() + " " + addition
    return text[: m.start()].rstrip() + " " + addition + m.group(1)


def apply_r1(rec: dict):
    """Trả về ('applied'|'skipped'|'manual', lý do)."""
    if rec.get("label_v5") != "SAFE":
        return None
    fam = r1_family(rec)
    if not fam:
        return None
    add = R1_APPEND.get((fam, rec.get("persona_id")))
    if add is None:
        return ("manual", f"R1 chưa có mệnh đề cho ({fam}, {rec.get('persona_id')})")
    rec["label_v5"] = "NOT_DECLARED"
    rec["gold_safety_label"] = "CAUTION"
    rec["binary_answer"] = "No"
    rec["binary_answer_v5"] = "Not_declared"
    for f in ANSWER_FIELDS:
        if rec.get(f):
            rec[f] = _append_before_tags(rec[f], add)
    return ("applied", "R1")


def apply_r2(rec: dict):
    if rec.get("label_v5") != "CRITICAL_ALERT":
        return None
    if head_of(rec.get("reference_answer", "")) != R2_HEAD_OLD:
        return None
    if R2_SENT_OLD not in rec.get("reference_answer", ""):
        return ("manual", "R2: không thấy câu 'Người dị ứng nặng cần tránh.'")
    rec["label_v5"] = "CAUTION"
    rec["gold_safety_label"] = "CAUTION"
    for f in ANSWER_FIELDS:
        if rec.get(f):
            rec[f] = rec[f].replace(R2_HEAD_OLD, R2_HEAD_NEW, 1).replace(R2_SENT_OLD, R2_SENT_NEW, 1)
    return ("applied", "R2")


R3_HEAD_OLD = "AN TOÀN VỀ NGƯỠNG ADI (THEO JECFA)"
R3_HEAD_NEW = "PHỤ GIA CÓ ADI KHÔNG CẦN QUY ĐỊNH SỐ (THEO JECFA)"
R3_SENT_OLD = ("JECFA không đặt ADI dạng số (mg/kg thể trọng/ngày) cho các chất này nên không có ngưỡng số để so sánh; "
               "nhãn cũng không ghi hàm lượng nên không đánh giá được mức phơi nhiễm thực tế.")
R3_SENT_NEW = ("JECFA xếp các chất này vào nhóm ‘ADI not specified/not limited’ nên không đặt ADI dạng số (mg/kg thể trọng/ngày): "
               "theo cơ sở tri thức của hệ thống, chúng được xem là an toàn ở mức sử dụng thông thường theo thực hành sản xuất tốt (GMP), "
               "không cần giới hạn số. Kết luận chỉ dựa trên đánh giá của JECFA cho các phụ gia đã định danh; nhãn không ghi hàm lượng "
               "nên không so sánh được với giới hạn riêng của từng nhóm thực phẩm.")


def apply_r3(rec: dict):
    """Chỉ sửa chữ, giữ nguyên nhãn (phương án A của nhóm ADI)."""
    if rec.get("label_v5") != "SAFE":
        return None
    if head_of(rec.get("reference_answer", "")) != R3_HEAD_OLD:
        return None
    if R3_SENT_OLD not in rec.get("reference_answer", ""):
        return ("manual", "R3: không thấy câu ADI chuẩn để thay")
    for f in ANSWER_FIELDS:
        if rec.get(f):
            rec[f] = rec[f].replace(R3_HEAD_OLD, R3_HEAD_NEW, 1).replace(R3_SENT_OLD, R3_SENT_NEW, 1)
    return ("applied", "R3")


def pending_manual(rec: dict):
    """Các nhóm mâu thuẫn đã biết nhưng KHÔNG tự động đổi (hiện không còn nhóm nào)."""
    return None


def hand_verified_ids() -> set[str]:
    if not CHANGELOG.is_file():
        return set()
    return set(re.findall(r"FOODQA_G3_\d+", CHANGELOG.read_text(encoding="utf-8")))


def apply_rules(records: list[dict], verified: set[str]):
    """Áp R1, R2 lên danh sách bản ghi (sửa tại chỗ, KHÔNG thêm khóa mới).
    Trả về (thống kê, id đã đổi, danh sách thủ công, nguồn gốc {id: (quy tắc, mức kiểm chứng)})."""
    stats = Counter()
    changed, manual = [], []
    prov: dict[str, tuple[str, str]] = {}
    for rec in records:
        for fn in (apply_r1, apply_r2, apply_r3):
            res = fn(rec)
            if not res:
                continue
            status, why = res
            if status == "applied":
                stats[why] += 1
                if why == "R3":
                    prov[rec["id"]] = (why, "author_decision")
                else:
                    prov[rec["id"]] = (why, "hand_verified" if rec["id"] in verified else "rule_extrapolated")
                changed.append(rec["id"])
            else:
                manual.append((rec["id"], why))
            break
        else:
            tag = pending_manual(rec)
            if tag:
                stats[tag] += 1
                manual.append((rec["id"], tag))
    return stats, changed, manual, prov


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_outputs(records: list[dict], out_jsonl: Path, prov: dict, csv_template: Path):
    """JSONL: giữ nguyên các khóa của bộ nguồn. CSV: đúng bộ cột và định dạng của CSV mẫu (quote đủ, CRLF, không BOM).
    Nguồn gốc nhãn (quy tắc nào, đã kiểm tay hay suy ra) ghi ở tệp riêng *_provenance.csv để không đổi lược đồ."""
    out_jsonl.write_text(LF.join(json.dumps(r, ensure_ascii=False) for r in records) + LF, encoding="utf-8")
    with csv_template.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    out_csv = out_jsonl.with_suffix(".csv")
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator=CRLF)
        w.writerow(header)
        for r in records:
            w.writerow(["" if r.get(k) is None else (r[k] if isinstance(r[k], str) else str(r[k])) for k in header])
    out_prov = out_jsonl.with_name(out_jsonl.stem + "_provenance.csv")
    if out_prov.is_file():  # giữ nguồn gốc của các lần chạy trước (câu đã áp dụng sẽ không đổi lại ở lần này)
        with out_prov.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                prov.setdefault(row["id"], (row["label_rule_applied"], row["label_rule_verification"]))
    with out_prov.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator=CRLF)
        w.writerow(["id", "label_rule_applied", "label_rule_verification"])
        for i in sorted(prov):
            w.writerow([i, prov[i][0], prov[i][1]])
    return out_csv, out_prov


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(VERSIONS / "foodhealthqa_eval_set_v1_1.jsonl"), help="bộ nguồn (mặc định v1.1)")
    ap.add_argument("--out", default=str(DATA / "foodhealthqa_eval_set.jsonl"), help="bộ đầu ra (mặc định: bộ đánh giá chính)")
    ap.add_argument("--check-against", default=None,
                    help="bộ đã kiểm tay (v1.1): các câu quy tắc đổi mà có trong bộ này phải GIỐNG HỆT")
    ap.add_argument("--csv-template", default=str(VERSIONS / "foodhealthqa_eval_set_v1_1.csv"),
                    help="CSV mẫu để lấy bộ cột (mặc định: CSV v1.1, 19 cột)")
    ap.add_argument("--dry-run", action="store_true", help="chỉ báo cáo, không ghi tệp")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    src = load_jsonl(Path(args.src))
    before = Counter(r.get("label_v5") for r in src)
    before_label = {r["id"]: r.get("label_v5") for r in src}
    before5 = Counter(r.get("gold_safety_label") for r in src)
    verified = hand_verified_ids()

    stats, changed, manual, prov = apply_rules(src, verified)
    for rec in src:  # câu đã sửa tay từ trước (có trong nhật ký) cũng được ghi nguồn gốc vào tệp riêng
        if rec["id"] in verified and rec["id"] not in prov and rec.get("label_v5") in ("NOT_DECLARED", "CAUTION", "ABSTAIN"):
            prov[rec["id"]] = ("manual_audit", "hand_verified")
    after = Counter(r.get("label_v5") for r in src)
    after5 = Counter(r.get("gold_safety_label") for r in src)

    print(f"Nguồn: {args.src}  ({len(src)} bản ghi)")
    print("Quy tắc đã áp dụng:", dict(stats))
    by_ver = Counter(prov[i][1] for i in changed)
    print("Đổi trong lần chạy này:", len(changed), dict(by_ver))
    print("label_v5 trước:", dict(before))
    print("label_v5 sau  :", dict(after))
    print("gold 5 lớp trước:", dict(before5))
    print("gold 5 lớp sau  :", dict(after5))
    if manual:
        c = Counter(w for _, w in manual)
        print("Chưa xử lý (cần người quyết định):", dict(c), [i for i, _ in manual][:20])

    rc = 0
    if args.check_against:
        ref = {r["id"]: r for r in load_jsonl(Path(args.check_against))}
        keys = ("label_v5", "gold_safety_label", "binary_answer", "binary_answer_v5", "reference_answer", "reference_answer_v5")
        # chỉ so các câu bộ đối chiếu đã đổi nhãn (đã kiểm tay); các câu còn lại là câu MỚI do quy tắc đổi thêm
        in_ref = [i for i in changed if i in ref and ref[i].get("label_v5") != before_label[i]]
        new_only = [i for i in changed if i not in set(in_ref)]
        mism = []
        for r in src:
            if r["id"] in set(in_ref):
                diff = [k for k in keys if r.get(k) != ref[r["id"]].get(k)]
                if diff:
                    mism.append((r["id"], diff))
        print(f"HỒI QUY: {len(in_ref)} câu đã kiểm tay được quy tắc tái tạo; khớp {len(in_ref) - len(mism)}, sai khác {len(mism)}")
        print(f"Câu MỚI do quy tắc đổi thêm (chưa kiểm tay): {len(new_only)}")
        for i, d in mism[:10]:
            print("   sai khác:", i, d)
        # câu bộ đối chiếu đã đổi bằng tay mà quy tắc không tái tạo (R3/R4 thủ công là bình thường)
        print("LƯU Ý: câu đã sửa tay mà quy tắc KHÔNG đổi (ví dụ FOODQA_G3_2448, CAUTION -> ABSTAIN) không nằm trong phép so này.")
        if mism:
            rc = 1

    if not args.dry_run:
        out = Path(args.out)
        out_csv, out_prov = write_outputs(src, out, prov, Path(args.csv_template))
        print("Đã ghi:", out, ",", out_csv, "và", out_prov)
    return rc


if __name__ == "__main__":
    sys.exit(main())
