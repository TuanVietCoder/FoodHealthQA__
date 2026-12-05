# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts_research"))

from modules import label_absence, pipeline  # noqa: E402


def _item(raw, ins=None):
    return {"raw_mention": raw, "matched_entity": {"ins_code": ins} if ins else None}


class LabelAbsenceTests(unittest.TestCase):
    def test_bases_match_source_grounding(self):
        import source_grounding_v5 as sg
        self.assertEqual(label_absence.NSS_BASES, set(sg.NSS_BASES))
        self.assertEqual(label_absence.PHOS_BASES, sg.PHOS_BASES)
        self.assertEqual(label_absence.MCCANN_BASES, sg.MCCANN_BASES)
        self.assertEqual(label_absence.ASPARTAME_BASES, sg.ASPARTAME_BASES)

    def test_not_declared_when_group_absent(self):
        q = "Tôi bị PKU — chất tạo ngọt trong sản phẩm có an toàn cho tôi không?"
        self.assertEqual(label_absence.assess(q, [_item("Đường", None)])["family"], "ASPARTAME")
        q2 = "nhãn có chứa chất ngọt không đường mà WHO nói đến không?"
        self.assertEqual(label_absence.assess(q2, [_item("Nước")])["family"], "NSS")

    def test_declared_group_is_flagged_not_absent(self):
        q = "nhãn có chứa chất ngọt không đường mà WHO nói đến không?"
        self.assertEqual(label_absence.assess(q, [_item("Chất tạo ngọt (INS 955)", "955")])["kind"], "flagged")
        self.assertEqual(label_absence.assess(q, [_item("Sucralose")])["kind"], "flagged")

    def test_flagged_additive_without_family(self):
        q = "Tôi đang mang thai — sản phẩm có an toàn không?"
        self.assertEqual(label_absence.assess(q, [_item("Titanium dioxide", "171")])["family"], "FLAGGED_ADDITIVE")
        self.assertIsNone(label_absence.assess("INS 171 có được phép dùng không?", [_item("TiO2", "171")]))

    def test_bare_number_is_not_a_code(self):
        q = "Tôi đang mang thai — sản phẩm có an toàn không?"
        self.assertIsNone(label_absence.assess(q, [_item("Năng lượng 171 kcal")], [{"raw_mention": "Năng lượng 171 kcal"}]))

    def test_unrelated_question_has_no_family(self):
        self.assertIsNone(label_absence.assess("INS 330 có an toàn không?", [_item("Nước")]))

    def test_kb_generalized_specific_additive_absence(self):
        res = label_absence.assess("Sản phẩm này có chứa natri benzoat không?", [_item("Nước")])
        self.assertIsNotNone(res)
        self.assertEqual(res["kind"], "not_declared")
        self.assertTrue(res["family"].startswith("KB_ADDITIVE:"))
        # Khi phụ gia có mặt trên nhãn (và không thuộc FLAGGED_BASES), không trả về not_declared
        self.assertIsNone(label_absence.assess("Nhãn có chứa INS 330 không?", [_item("Chất điều chỉnh độ acid (330)", "330")]))

    def test_kb_generalized_functional_group_absence(self):
        res = label_absence.assess("Bánh này có chứa chất bảo quản không?", [_item("Bột mì"), _item("Đường")])
        self.assertIsNotNone(res)
        self.assertEqual(res["kind"], "not_declared")
        self.assertTrue(res["family"].startswith("KB_FUNC:"))
        # Khi nhãn có kê khai phụ gia thuộc nhóm chức năng đó (vd INS 202 - chất bảo quản), không báo not_declared
        self.assertIsNone(label_absence.assess("Bánh này có chứa chất bảo quản không?", [_item("Kali sorbat", "202")]))

    def test_kb_generalized_allergen_group_absence(self):
        res = label_absence.assess("'Sữa tươi Vinamilk' có chứa dị nguyên cá không?", [_item("Sữa bò tươi")])
        self.assertIsNotNone(res)
        self.assertEqual(res["kind"], "not_declared")
        self.assertEqual(res["family"], "KB_ALLERGEN:FISH")

    def test_guardrail_maps_not_declared_to_caution(self):
        self.assertEqual(pipeline.guardrail_status_to_safety_label("NOT_DECLARED"), "CAUTION")


if __name__ == "__main__":
    unittest.main()
