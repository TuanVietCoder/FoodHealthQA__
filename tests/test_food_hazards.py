"""check_food_hazards (khớp chặt) và prompt trả lời v2 (giữ nhãn bộ luật, sự cố ghi rõ là sản phẩm khác)."""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules import pipeline  # noqa: E402


def _m(*names):
    return [{"raw_mention": n} for n in names]


def _hz(title, product, hazard, category="allergens"):
    return {"title": title, "product": product, "hazard": hazard, "hazard_category": category,
            "product_category": "cereals and bakery products"}


HAZARDS = [
    _hz("Butter cookie recall", "butter cookies", "milk and products thereof"),
    _hz("Peanut cookie recall", "cookies", "peanuts and products thereof"),
    _hz("Fish cookie oddity", "cookies", "fish and products thereof"),
    _hz("Thickened cream recall", "thickened cream", "listeria monocytogenes", "biological"),
    _hz("Macaroni salad recall", "macaroni salad", "listeria monocytogenes", "biological"),
    _hz("Smoked sausage recall", "smoked sausage", "milk and products thereof"),
    _hz("Instant noodle soy recall", "instant noodles", "soybeans and products thereof"),
]


def _titles(product, mentions):
    return [h["title"] for h in pipeline.check_food_hazards(product, mentions, HAZARDS)]


class StrictHazardMatchTests(unittest.TestCase):
    def test_same_product_type_and_hazard_on_label_matches(self):
        self.assertEqual(_titles("Bánh quy bơ sữa", _m("Bột mì", "Sữa bột", "Đường")), ["Butter cookie recall"])

    def test_product_of_another_type_does_not_match_even_if_allergen_on_label(self):
        # bản cũ: nhãn có "sữa" là khớp mọi vụ thu hồi dị nguyên (xúc xích, kem tươi...)
        titles = _titles("Bánh quy bơ sữa", _m("Sữa bột"))
        self.assertNotIn("Smoked sausage recall", titles)
        self.assertNotIn("Thickened cream recall", titles)

    def test_unknown_product_type_returns_nothing(self):
        # "VPMILK" không phải từ "milk" đứng riêng: không đoán được loại sản phẩm -> không gắn sự cố
        self.assertEqual(_titles("VPMILK NUTRI MALT", _m("Sữa bột", "Mạch nha")), [])

    def test_hazard_not_on_label_does_not_match(self):
        self.assertNotIn("Peanut cookie recall", _titles("Bánh quy", _m("Bột mì", "Đường")))

    def test_whole_word_match_not_substring(self):
        # "cá" không được khớp trong "các"
        self.assertNotIn("Fish cookie oddity", _titles("Bánh quy", _m("Bột mì", "các chất điều vị")))

    def test_noodles_do_not_get_unrelated_salad_listeria(self):
        titles = _titles("Mì tôm chua cay", _m("Bột mì", "Dầu cọ", "Lecithin đậu nành", "Sữa bột"))
        self.assertNotIn("Macaroni salad recall", titles)
        self.assertIn("Instant noodle soy recall", titles)

    def test_product_type_is_the_head_noun_not_table_order(self):
        # "Xốt ... bánh mì" là xốt: không được gắn sự cố của bánh quy
        hz = HAZARDS + [_hz("Mayo recall", "mayonnaise", "eggs and products thereof")]
        titles = [h["title"] for h in pipeline.check_food_hazards("Xốt Kewpie bánh mì tiêu", _m("Trứng", "Bột mì", "Sữa"), hz)]
        self.assertEqual(titles, ["Mayo recall"])

    def test_empty_inputs(self):
        self.assertEqual(pipeline.check_food_hazards("Bánh quy", _m("Sữa"), []), [])
        self.assertEqual(pipeline.check_food_hazards("", _m("Sữa"), HAZARDS), [])
        self.assertEqual(pipeline.check_food_hazards("Bánh quy", [], HAZARDS), [])


class AnswerPromptV2Tests(unittest.TestCase):
    def _prompts(self, replies, safety_label="UNSAFE", hazards=None):
        evaluation = {"title": "t", "advice": "a", "safety_label": safety_label, "status": safety_label,
                      "alerts": [], "regulatory": [], "citations": ["JECFA_EVALUATIONS"]}
        linked = [{"raw_mention": "Natri benzoat", "matched_entity": {"canonical_name": "Natri benzoat",
                                                                      "ins_code": "INS 211", "jecfa_adi": "0-20"}}]
        calls = []

        def fake_llm(prompt, **kwargs):
            calls.append(prompt)
            return replies[min(len(calls) - 1, len(replies) - 1)]

        with mock.patch.object(pipeline, "_llm_ready", return_value=True), \
                mock.patch.object(pipeline, "_get_gemini_api_key", return_value="k"), \
                mock.patch.object(pipeline, "get_llm_provider", return_value="gemini"), \
                mock.patch.object(pipeline, "_call_llm", side_effect=fake_llm):
            pipeline.generate_llm_answer(evaluation, linked, {"conditions": [], "allergies": []}, "An toàn không?",
                                         detected_hazards=hazards)
        return calls

    def test_prompt_tells_model_to_keep_rule_label(self):
        prompt = self._prompts(["Không phù hợp [JECFA_EVALUATIONS]. SAFETY_LABEL: UNSAFE"])[0]
        self.assertNotIn("chọn đúng 1 trong 5", prompt)
        self.assertIn("KHÔNG được đổi sang nhãn khác", prompt)
        self.assertIn("SAFETY_LABEL: UNSAFE", prompt)

    def test_hazards_are_labelled_as_other_products(self):
        hz = [{"severity": "HIGH", "title": "Butter cookie recall", "hazard": "milk"}]
        prompt = self._prompts(["Không phù hợp [JECFA_EVALUATIONS]. SAFETY_LABEL: UNSAFE"], hazards=hz)[0]
        self.assertNotIn("Lịch sử sự cố liên quan", prompt)
        self.assertIn("SẢN PHẨM KHÁC", prompt)
        self.assertIn("Butter cookie recall", prompt)

    def test_retry_prompt_names_reason_and_required_label(self):
        calls = self._prompts(["Chỉ cần thận trọng [JECFA_EVALUATIONS].\nSAFETY_LABEL: CAUTION",
                               "Không phù hợp [JECFA_EVALUATIONS].\nSAFETY_LABEL: UNSAFE"])
        self.assertEqual(len(calls), 2)
        self.assertIn("bị từ chối vì", calls[1])
        self.assertIn("SAFETY_LABEL: UNSAFE (không đổi nhãn)", calls[1])

    def test_prompt_version_is_v2(self):
        self.assertEqual(pipeline.ANSWER_PROMPT_VERSION, "answer_prompt_v2")


class PromptV1ReproductionTests(unittest.TestCase):
    """ANSWER_PROMPT_VERSION=answer_prompt_v1: dựng lại nguyên văn v1 để tái lập lần chạy đánh giá cũ."""

    def setUp(self):
        patcher = mock.patch.object(pipeline, "ANSWER_PROMPT_VERSION", "answer_prompt_v1")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_v1_prompt_lets_model_pick_label_and_uses_old_hazard_heading(self):
        hz = [{"severity": "HIGH", "title": "Butter cookie recall", "hazard": "milk"}]
        calls = AnswerPromptV2Tests._prompts(self, ["Không phù hợp [JECFA_EVALUATIONS]. SAFETY_LABEL: UNSAFE"],
                                             hazards=hz)
        self.assertIn("chọn đúng 1 trong 5 nhãn", calls[0])
        self.assertIn("### Lịch sử sự cố liên quan:", calls[0])
        self.assertNotIn("KHÔNG được đổi sang nhãn khác", calls[0])

    def test_v1_retry_prompt_is_the_old_one(self):
        calls = AnswerPromptV2Tests._prompts(self, ["Chỉ cần thận trọng [JECFA_EVALUATIONS].\nSAFETY_LABEL: CAUTION",
                                                    "Không phù hợp [JECFA_EVALUATIONS].\nSAFETY_LABEL: UNSAFE"])
        self.assertTrue(calls[1].endswith("Kết thúc bằng dòng SAFETY_LABEL."))
        self.assertNotIn("bị từ chối vì", calls[1])

    def test_v1_hazard_matching_is_the_old_loose_one(self):
        # v1 gắn cả xúc xích cho bánh quy chỉ vì nhãn có "sữa" (lý do phải sửa ở v2)
        titles = [h["title"] for h in pipeline.check_food_hazards("Bánh quy bơ sữa", _m("Sữa bột"), HAZARDS)]
        self.assertIn("Smoked sausage recall", titles)


if __name__ == "__main__":
    unittest.main()
