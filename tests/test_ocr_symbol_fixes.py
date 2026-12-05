# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.ocr_extractor import post_process_ocr_spelling  # noqa: E402


def fix(text):
    return post_process_ocr_spelling(text)["final"]


class SymbolFixTests(unittest.TestCase):
    def test_degree_sign_read_as_question_mark(self):
        self.assertIn("160°C-180°C", fix("nhiệt độ 160?C-180?C"))
        self.assertIn("160°C - 180°C", fix("ở 160?C - 180?C"))

    def test_question_mark_without_digit_or_unit_is_kept(self):
        self.assertIn("?", fix("Bạn có chắc không?"))
        self.assertNotIn("°", fix("mã 5?Cal"))

    def test_email_at_sign(self):
        self.assertIn("nganthuanbpt@gmail.com", fix("Email: nganthuanbptOgmail.com"))
        self.assertIn("a.b@gmail.com", fix("a.bOgmail.com"))


if __name__ == "__main__":
    unittest.main()


class IngredientSectionTests(unittest.TestCase):
    def _items(self, text):
        from modules.ocr_extractor import parse_ingredients_from_ocr
        return [m["raw_mention"] for m in parse_ingredients_from_ocr(text)]

    def test_logo_tagline_between_heading_and_list_is_dropped_and_groups_split(self):
        text = ("Thành Phần MANG HƯƠNG VỊ CÀ MAU ĐẾN MỌI GIA ĐÌNH VIỆT ĐƯA ĐẶC SẢN VIỆT VƯƠN XA NĂM CHÂU "
                "- Các Loại Trái Cây Và Rau Củ Tươi Sống: 45% (Chuối, Mít, Môn) Gia Vị: 5% (Sữa, Nước Cốt Dừa, Đường) "
                "Bột Năng: 50% Hướng dẫn sử dụng: Dùng lửa nhỏ")
        self.assertEqual(self._items(text), [
            "Các Loại Trái Cây Và Rau Củ Tươi Sống: 45% (Chuối, Mít, Môn)",
            "Gia Vị: 5% (Sữa, Nước Cốt Dừa, Đường)",
            "Bột Năng: 50%",
        ])

    def test_uppercase_ingredient_list_is_kept(self):
        self.assertEqual(self._items("THÀNH PHẦN: BỘT MÌ, ĐƯỜNG, MUỐI ĂN"), ["BỘT MÌ", "ĐƯỜNG", "MUỐI ĂN"])

    def test_uppercase_text_without_bullet_is_kept(self):
        items = self._items("Thành phần: NƯỚC CỐT DỪA ĐƯỜNG MUỐI BỘT NĂNG LÁ DỨA")
        self.assertEqual(items, ["NƯỚC CỐT DỪA ĐƯỜNG MUỐI BỘT NĂNG LÁ DỨA"])

    def test_plain_percent_in_comma_list_is_not_split(self):
        self.assertEqual(self._items("Thành phần: Sữa tươi 80%, Đường 10%, Bột cacao 2%"),
                         ["Sữa tươi 80%", "Đường 10%", "Bột cacao 2%"])
