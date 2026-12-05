# -*- coding: utf-8 -*-
"""Ba quy tắc thêm sau khi đối chiếu máy luật với nhãn vàng v1.2 (đều dựa trên nguồn chính, không phải để khớp điểm):

1. PKU + nhãn kê khai aspartame → CRITICAL_ALERT (21 CFR 172.804(d)(2)).
2. Cụm thuộc khối "có thể chứa" (PAL) là thận trọng, kể cả khi chữ của cụm đã tách khỏi cụm "có thể chứa".
3. Câu hỏi nêu đích danh phụ gia → chỉ xét độ đủ dữ liệu ADI của chính phụ gia đó (trừ câu hỏi về liều/vượt ADI).
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules import abstention  # noqa: E402
from modules.ocr_extractor import parse_allergen_statements, parse_ingredients_from_ocr  # noqa: E402
from modules.pipeline import (  # noqa: E402
    _pku_aspartame_hit, _precautionary_texts, _question_additive_bases, evaluate_safety_and_guardrail,
)

PKU = {"name": "PKU", "conditions": ["phenylketonuria_pku"], "allergies": ["phenylalanine"], "weight_kg": 60.0}
EGG = {"name": "dị ứng trứng", "conditions": ["egg_allergy"], "allergies": ["egg"], "weight_kg": 60.0}


def _item(raw, ins=None, name=""):
    return {"raw_mention": raw, "retrieval_confidence": 0.97,
            "matched_entity": {"ins_code": ins, "canonical_name": name or raw} if ins else None}


class PkuRuleTests(unittest.TestCase):
    def test_pku_with_aspartame_is_critical(self):
        ev = evaluate_safety_and_guardrail([_item("Chất tạo ngọt (951)", "INS 951", "Aspartame")], PKU,
                                           "Sản phẩm có an toàn cho người PKU không?")
        self.assertEqual(ev["safety_label"], "CRITICAL_ALERT")
        self.assertIn("US_FDA_21CFR172_804", ev["citations"])

    def test_aspartame_by_name_only(self):
        self.assertTrue(_pku_aspartame_hit(PKU, [], [{"raw_mention": "chất tạo ngọt aspartame"}]))

    def test_no_aspartame_or_not_pku_is_not_critical(self):
        self.assertIsNone(_pku_aspartame_hit(PKU, [_item("Sucralose", "INS 955")]))
        self.assertIsNone(_pku_aspartame_hit({"conditions": ["healthy"], "allergies": []}, [_item("Aspartame", "INS 951")]))


class PrecautionaryFlagTests(unittest.TestCase):
    TEXT = ("Thành phần: Bột mì, đường, sữa bột. Cảnh báo: Thành phần sản phẩm có chứa: Lúa mì, sữa. "
            "Sản phẩm có thể chứa trứng, mè, cá.")

    def test_split_pal_items_are_flagged_and_screened_as_caution(self):
        mentions = parse_ingredients_from_ocr(self.TEXT, include_allergen_statements=True)
        self.assertIn("trứng", _precautionary_texts(mentions))
        linked = [{"raw_mention": m["raw_mention"], "retrieval_confidence": 0.9, "matched_entity": None} for m in mentions]
        ev = evaluate_safety_and_guardrail(linked, EGG, "Tôi dị ứng trứng, có nên tránh không?", all_mentions=mentions)
        self.assertEqual(ev["safety_label"], "CAUTION")
        self.assertTrue(all(a.get("is_pal") for a in ev["alerts"] if a.get("allergen_key") == "egg"))

    def test_cross_contact_question_sees_flagged_items(self):
        mentions = parse_ingredients_from_ocr(self.TEXT, include_allergen_statements=True)
        self.assertTrue(abstention.label_declares_cross_contact([], mentions, ["trứng"]))

    def test_pal_phrasings(self):
        self.assertIn("đậu phộng",
                      " ".join(parse_allergen_statements("Được sản xuất trên dây chuyền cùng sản phẩm có chứa đậu phộng.")["pal_allergens"]))
        st = parse_allergen_statements("Được sản xuất trên cùng thiết bị với các sản phẩm có thành phần gây dị ứng như: Trứng, Sữa.")
        self.assertTrue(st["pal_allergens"])

    def test_pal_inside_comma_list_does_not_cut_the_list(self):
        items = [m["raw_mention"] for m in parse_ingredients_from_ocr(
            "Thành phần: Đường, Bơ, Có thể chứa lúa mì và đậu phộng, Acid lactic, Phẩm màu: Allura Red AC. Bảo quản nơi khô")]
        self.assertTrue(any("Allura" in i for i in items), items)

    def test_pal_sentence_after_list_stops_the_list(self):
        items = [m["raw_mention"] for m in parse_ingredients_from_ocr(
            "Thành phần: Đường, Bột mì. Sản phẩm có thể chứa trứng, mè, cá")]
        self.assertFalse(any("trứng" in i for i in items), items)


class ScopedAdiTests(unittest.TestCase):
    def test_question_additive_bases_ignore_quoted_product_name(self):
        self.assertEqual(_question_additive_bases("Tôi ăn 'Bánh 621' thường xuyên — phụ gia INS150A có ảnh hưởng không?"), {"150"})


if __name__ == "__main__":
    unittest.main()
