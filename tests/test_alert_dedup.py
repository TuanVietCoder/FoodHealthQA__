# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.constraint_model import CONSTRAINT_ALLERGEN_RISK  # noqa: E402
from modules.pipeline import _drop_generic_allergen_duplicates, evaluate_safety_and_guardrail  # noqa: E402

MILK_PERSONA = {"name": "dị ứng sữa", "conditions": [], "allergies": ["milk"], "weight_kg": 60.0}


class AllergenAlertDedupTests(unittest.TestCase):
    def test_same_mention_gives_one_specific_alert(self):
        item = {"raw_mention": "Gia Vị: 5% (Sữa, Nước Cốt Dừa, Đường)", "retrieval_confidence": 0.95,
                "matched_entity": None, "constraint_type": CONSTRAINT_ALLERGEN_RISK}
        ev = evaluate_safety_and_guardrail([item], MILK_PERSONA, "Có dùng được không?")
        alerts = ev["alerts"]
        self.assertEqual(len(alerts), 1, [a["additive"] for a in alerts])
        self.assertTrue(alerts[0].get("allergen_key"))
        self.assertIn("milk", alerts[0]["message"])

    def test_generic_alert_kept_when_no_specific_one_covers_it(self):
        generic = {"additive": "Trứng", "message": "Nhãn/OCR có thể khớp với thuật ngữ dị nguyên 'Trứng'. Cần xác minh"}
        other = {"additive": "Dị nguyên: Sữa", "message": "x", "allergen_key": "milk"}
        warn = [generic, other]
        _drop_generic_allergen_duplicates(warn)
        self.assertEqual(warn, [generic, other])

    def test_generic_alert_dropped_when_specific_covers_same_mention(self):
        generic = {"additive": "Sữa", "message": "Nhãn/OCR có thể khớp với thuật ngữ dị nguyên 'Sữa'. Cần xác minh"}
        specific = {"additive": "Dị nguyên: Sữa", "message": "x", "allergen_key": "milk"}
        warn, caut = [generic], [specific]
        _drop_generic_allergen_duplicates(warn, caut)
        self.assertEqual(warn, [])
        self.assertEqual(caut, [specific])


if __name__ == "__main__":
    unittest.main()
