# -*- coding: utf-8 -*-
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.reading_order import assemble_text, reading_order  # noqa: E402


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def line(text, x0, y0, x1, y1):
    return {"text": text, "box": box(x0, y0, x1, y1)}


class ReadingOrderTests(unittest.TestCase):
    def test_single_column_is_top_to_bottom(self):
        boxes = [box(10, 10 + 25 * i, 300, 30 + 25 * i) for i in range(6)]
        self.assertEqual(reading_order(boxes), list(range(6)))

    def test_two_columns_read_column_by_column(self):
        left = [line(f"L{i}", 10, 10 + 25 * i, 200, 30 + 25 * i) for i in range(4)]
        right = [line(f"R{i}", 260, 10 + 25 * i, 450, 30 + 25 * i) for i in range(4)]
        interleaved = [x for pair in zip(left, right) for x in pair]   # thứ tự theo hàng (cách cũ)
        self.assertEqual(assemble_text(interleaved, "row"), "L0 R0 L1 R1 L2 R2 L3 R3")
        self.assertEqual(assemble_text(interleaved, "xycut"), "L0 L1 L2 L3 R0 R1 R2 R3")

    def test_wide_heading_above_columns_is_read_first(self):
        lines = [line("TITLE", 10, 0, 450, 20)]
        lines += [line(f"L{i}", 10, 40 + 25 * i, 200, 60 + 25 * i) for i in range(3)]
        lines += [line(f"R{i}", 260, 40 + 25 * i, 450, 60 + 25 * i) for i in range(3)]
        self.assertEqual(assemble_text(lines, "xycut"), "TITLE L0 L1 L2 R0 R1 R2")

    def test_wide_paragraph_lines_not_split(self):
        # các dòng đoạn văn rộng, lệch nhau một chút: không có khe dọc nào → giữ thứ tự theo hàng
        lines = [line(f"P{i}", 10 + (i % 2) * 5, 10 + 25 * i, 400 + (i % 2) * 20, 30 + 25 * i) for i in range(6)]
        self.assertEqual(assemble_text(lines, "xycut"), " ".join(f"P{i}" for i in range(6)))

    def test_missing_boxes_keep_saved_order(self):
        lines = [{"text": "a"}, {"text": "b", "box": box(0, 0, 1, 1)}]
        self.assertEqual(assemble_text(lines, "xycut"), "a b")

    def test_few_boxes_use_row_order(self):
        lines = [line("B", 300, 10, 400, 30), line("A", 10, 10, 100, 30)]
        self.assertEqual(assemble_text(lines, "xycut"), "A B")


if __name__ == "__main__":
    unittest.main()


class MarginFilterTests(unittest.TestCase):
    def _label(self):
        return [
            line("Thành Phần", 27, 100, 205, 140),
            line("MANG HƯƠNG VỊ CÀ MAU ĐẾN MỌI", 455, 100, 816, 140),      # khẩu hiệu logo cùng hàng, lệch phải
            line("ĐƯA ĐẶC SẢN VIỆT VƯƠN XA", 481, 130, 779, 168),           # khẩu hiệu dòng 2, căn giữa
            line("- Các loại trái cây: 45% (Chuối, Mít)", 35, 150, 1100, 200),
            line("Gia vị: 5% (Sữa, Đường)", 35, 200, 533, 240),
            line("Hướng dẫn sử dụng:", 32, 260, 309, 300),
            line("- Dùng lửa nhỏ", 45, 300, 500, 340),
        ]

    def test_off_margin_logo_text_is_dropped(self):
        t = assemble_text(self._label(), "row+margin")
        self.assertNotIn("MANG", t)
        self.assertNotIn("ĐƯA ĐẶC", t)
        self.assertIn("Thành Phần - Các loại trái cây", t)

    def test_plain_row_mode_unchanged(self):
        self.assertIn("MANG HƯƠNG", assemble_text(self._label(), "row"))

    def test_text_on_same_row_right_after_heading_is_kept(self):
        lines = [line("Thành phần:", 20, 100, 200, 130), line("Bột mì, đường, muối", 210, 100, 600, 130),
                 line("Hướng dẫn bảo quản", 20, 200, 300, 230)]
        self.assertIn("Bột mì, đường, muối", assemble_text(lines, "row+margin"))

    def test_text_after_section_stop_is_not_filtered(self):
        lines = self._label() + [line("Công ty ABC", 500, 400, 900, 440)]
        self.assertIn("Công ty ABC", assemble_text(lines, "row+margin"))

    def test_no_heading_means_no_filtering(self):
        lines = [line("A", 20, 10, 100, 30), line("B", 600, 40, 700, 60)]
        self.assertEqual(assemble_text(lines, "row+margin"), "A B")
