# -*- coding: utf-8 -*-
"""Kiểm thử quy tắc nhãn rút ra từ rà soát tay 153 câu (scripts_research/apply_label_rules.py)."""
import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts_research"))

import apply_label_rules as alr  # noqa: E402

VERSIONS = ROOT / "data" / "archive" / "eval_set_versions"
OLD = VERSIONS / "foodhealthqa_eval_set_v1_0.jsonl"   # bộ gốc trước rà soát
V11 = VERSIONS / "foodhealthqa_eval_set_v1_1.jsonl"   # bộ đã kiểm tay 153 câu
KEYS = ("label_v5", "gold_safety_label", "binary_answer", "binary_answer_v5", "reference_answer", "reference_answer_v5")


def _rec(label, head, persona, tail="[EFSA_OPINIONS]"):
    ans = f"{head} — Nhãn 'X' không kê khai nhóm chất. Kết luận chỉ về nhóm này. {tail}"
    return {"id": "T1", "label_v5": label, "gold_safety_label": "SAFE", "binary_answer": "Yes", "binary_answer_v5": "Yes",
            "persona_id": persona, "reference_answer": ans, "reference_answer_v5": ans}


class TestRulesUnit(unittest.TestCase):
    def test_r1_changes_label_binary_and_appends_before_tag(self):
        r = _rec("SAFE", "KHÔNG PHÁT HIỆN PHOTPHAT NHÓM EFSA", "ckd_stage3")
        stats, changed, _, _ = alr.apply_rules([r], set())
        self.assertEqual(r["label_v5"], "NOT_DECLARED")
        self.assertEqual(r["gold_safety_label"], "CAUTION")
        self.assertEqual(r["binary_answer"], "No")
        self.assertIn("không thể coi sản phẩm là 'an toàn'", r["reference_answer"])
        self.assertTrue(r["reference_answer"].endswith("[EFSA_OPINIONS]"))
        self.assertEqual(r["reference_answer"], r["reference_answer_v5"])

    def test_r2_downgrades_pal(self):
        ans = "CẢNH BÁO KHẨN CẤP (NHIỄM CHÉO) — Có thể chứa vết. Người dị ứng nặng cần tránh. [US_FDA_FALCPA]"
        r = {"id": "T2", "label_v5": "CRITICAL_ALERT", "gold_safety_label": "CRITICAL_ALERT", "persona_id": "allergy_patient",
             "reference_answer": ans, "reference_answer_v5": ans}
        alr.apply_rules([r], set())
        self.assertEqual(r["label_v5"], "CAUTION")
        self.assertTrue(r["reference_answer"].startswith("THẬN TRỌNG (NHIỄM CHÉO)"))
        self.assertNotIn("KHẨN CẤP", r["reference_answer"])

    def test_idempotent(self):
        r = _rec("SAFE", "KHÔNG PHÁT HIỆN ASPARTAME", "pku_patient")
        alr.apply_rules([r], set())
        once = copy.deepcopy(r)
        stats, changed, _, _ = alr.apply_rules([r], set())
        self.assertEqual(changed, [])
        self.assertEqual({k: r[k] for k in KEYS}, {k: once[k] for k in KEYS})

    def test_r3_adi_changes_text_only_and_keeps_label(self):
        ans = (f"{alr.R3_HEAD_OLD} — Theo JECFA: Citric Acid (INS 330): ADI 'Not limited' (đánh giá 2014). "
               f"{alr.R3_SENT_OLD} [JECFA_EVALUATIONS]")
        r = {"id": "T3", "label_v5": "SAFE", "gold_safety_label": "SAFE", "binary_answer": "Yes", "binary_answer_v5": "Yes",
             "persona_id": "healthy_adult", "reference_answer": ans, "reference_answer_v5": ans}
        stats, changed, _, prov = alr.apply_rules([r], set())
        self.assertEqual((r["label_v5"], r["gold_safety_label"], r["binary_answer"]), ("SAFE", "SAFE", "Yes"))
        self.assertTrue(r["reference_answer"].startswith(alr.R3_HEAD_NEW))
        self.assertNotIn("không đánh giá được mức phơi nhiễm", r["reference_answer"])
        self.assertTrue(r["reference_answer"].endswith("[JECFA_EVALUATIONS]"))
        self.assertEqual(prov["T3"], ("R3", "author_decision"))
        # tiêu đề mới phải còn hợp lệ với cổng G1 cho nhãn SAFE
        self.assertTrue(alr.R3_HEAD_NEW.startswith(("AN TOÀN", "PHỤ GIA", "KHÔNG PHÁT HIỆN")))
        self.assertEqual(alr.apply_rules([r], set())[1], [])  # idempotent

    def test_unmatched_records_untouched(self):
        r = _rec("SAFE", "AN TOÀN VỀ HÀM LƯỢNG NATRI", "diabetes_hypertension")
        before = copy.deepcopy(r)
        alr.apply_rules([r], set())
        self.assertEqual(r, before)


@unittest.skipUnless(OLD.is_file() and V11.is_file(), "thiếu bộ dữ liệu để kiểm tra hồi quy")
class TestRegressionAgainstHandAudit(unittest.TestCase):
    def test_rules_reproduce_all_hand_verified_edits(self):
        old = alr.load_jsonl(OLD)
        v11 = {r["id"]: r for r in alr.load_jsonl(V11)}
        before = {r["id"]: r["label_v5"] for r in old}
        _, changed, _, _ = alr.apply_rules(old, alr.hand_verified_ids())
        by_id = {r["id"]: r for r in old}
        hand_changed = [i for i in changed if v11[i]["label_v5"] != before[i]]
        self.assertEqual(len(hand_changed), 152)  # 142 R1 + 10 R2; câu thứ 153 (2448, ABSTAIN) sửa tay riêng
        for i in hand_changed:
            for k in KEYS:
                self.assertEqual(by_id[i].get(k), v11[i].get(k), f"{i}.{k}")

    def test_rules_do_not_touch_records_outside_patterns(self):
        old = alr.load_jsonl(OLD)
        snap = {r["id"]: copy.deepcopy(r) for r in old}
        _, changed, _, _ = alr.apply_rules(old, set())
        for r in old:
            if r["id"] not in set(changed):
                self.assertEqual(r, snap[r["id"]])


if __name__ == "__main__":
    unittest.main()
