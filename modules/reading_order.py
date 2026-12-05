# -*- coding: utf-8 -*-
"""Thứ tự đọc theo CỘT cho các khung chữ OCR (recursive XY-cut).

Cách cũ (ocr_extractor._sort_boxes_reading_order) gom khung theo hàng rồi xếp trái→phải, nên nhãn có nhiều cột bị
đọc xen kẽ: một dòng của cột trái nối với dòng cùng hàng của cột phải, và cụm từ dừng của khối bên cạnh cắt
mất danh sách thành phần. XY-cut tìm khe trống chạy hết chiều cao khối (khe dọc) hoặc hết chiều rộng khối
(khe ngang) rồi đọc từng phần theo thứ tự, đệ quy; không tìm được khe thì rơi về thứ tự theo hàng.

Chỉ dùng hình học khung chữ, không phụ thuộc nội dung chữ.
"""
from __future__ import annotations

import re
import unicodedata
from statistics import median

ROW_BUCKET = 15            # cùng hằng số với cách cũ: gom khung cùng hàng
V_GAP_FACTOR = 1.0         # khe dọc phải rộng ≥ V_GAP_FACTOR × chiều cao khung trung vị
H_GAP_FACTOR = 0.3         # khe ngang phải cao ≥ H_GAP_FACTOR × chiều cao khung trung vị
MIN_ITEMS_FOR_CUT = 4      # ít hơn thì không cắt (không đủ dữ liệu để tin là có cột)


def _bbox(poly):
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def _row_key(rect):
    x0, y0, x1, y1 = rect
    return (round(((y0 + y1) / 2) / ROW_BUCKET) * ROW_BUCKET, (x0 + x1) / 2)


def _gaps(intervals, min_gap):
    """Khe trống (a, b) giữa các đoạn [lo, hi] đã gộp, rộng ≥ min_gap."""
    merged = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return [(merged[i][1], merged[i + 1][0]) for i in range(len(merged) - 1)
            if merged[i + 1][0] - merged[i][1] >= min_gap]


def _split(items, rects, axis, min_gap):
    """Tách items theo các khe trên trục axis (0 = x, 1 = y). Trả về list nhóm theo thứ tự, hoặc None nếu không cắt được."""
    lo_i, hi_i = (0, 2) if axis == 0 else (1, 3)
    gaps = _gaps([(rects[i][lo_i], rects[i][hi_i]) for i in items], min_gap)
    if not gaps:
        return None, 0.0
    cuts = [(a + b) / 2 for a, b in gaps]
    groups = [[] for _ in range(len(cuts) + 1)]
    for i in items:
        c = (rects[i][lo_i] + rects[i][hi_i]) / 2
        groups[sum(c > cut for cut in cuts)].append(i)
    groups = [g for g in groups if g]
    return (groups if len(groups) > 1 else None), max(b - a for a, b in gaps)


def _order(items, rects, med_h):
    if len(items) < MIN_ITEMS_FOR_CUT:
        return sorted(items, key=lambda i: _row_key(rects[i]))
    v_groups, v_gap = _split(items, rects, 0, V_GAP_FACTOR * med_h)
    h_groups, h_gap = _split(items, rects, 1, H_GAP_FACTOR * med_h)
    # khe dọc (cột) được ưu tiên: nhãn nhiều cột thường có hàng thẳng hàng nên cũng có khe ngang giữa mọi dòng
    groups = v_groups or h_groups
    if groups is None:
        return sorted(items, key=lambda i: _row_key(rects[i]))
    out = []
    for g in groups:
        out.extend(_order(g, rects, med_h))
    return out


def reading_order(polygons):
    """Chỉ số các khung theo thứ tự đọc theo cột. polygons: list đa giác [[x, y], ...]."""
    if not polygons:
        return []
    rects = [_bbox(p) for p in polygons]
    med_h = median(max(r[3] - r[1], 1.0) for r in rects)
    return _order(list(range(len(rects))), rects, med_h)


_HEADING = re.compile(r"^\s*(?:thanh\s*phan|ingredients?)(?!\s*dinh)", re.I)
_SECTION_STOP = re.compile(r"huong\s*dan|bao\s*quan|han\s*su\s*dung|canh\s*bao|thong\s*tin|khoi\s*luong|nutrition", re.I)
OFF_MARGIN_FRACTION = 0.2      # dòng bắt đầu lệch phải so với lề tiêu đề > 20% bề rộng ảnh = khối khác
SAME_ROW_GAP_FRACTION = 0.1    # dòng cùng hàng với tiêu đề: chỉ nhận nếu bắt đầu ngay sau tiêu đề (≤ 10% bề rộng)


def _fold(text):
    t = unicodedata.normalize("NFKD", str(text).casefold().replace("đ", "d"))
    return "".join(c for c in t if not unicodedata.combining(c))


def drop_off_margin_lines(lines, order):
    """Bỏ các dòng của khối KHÁC (logo, khẩu hiệu, cột bên cạnh) lọt vào giữa tiêu đề 'Thành phần' và danh sách.

    Dòng thành phần thật bắt đầu gần lề trái của tiêu đề (hoặc ngay sau tiêu đề nếu cùng hàng); khẩu hiệu căn giữa
    hay cột bên phải bắt đầu lệch xa. Chỉ xét từ tiêu đề đến điểm dừng đầu tiên (hướng dẫn / bảo quản / …).
    `order` = chỉ số dòng theo thứ tự đọc; trả về chỉ số còn giữ."""
    if not lines or not all(l.get("box") for l in lines):
        return list(order)
    rects = [_bbox(l["box"]) for l in lines]
    width = max(r[2] for r in rects) - min(r[0] for r in rects)
    if width <= 0:
        return list(order)
    head_pos = next((k for k, i in enumerate(order)
                     if _HEADING.match(_fold(lines[i].get("text", "")))), None)
    if head_pos is None:
        return list(order)
    hx0, hy0, hx1, hy1 = rects[order[head_pos]]
    kept = list(order[:head_pos + 1])
    in_section = True
    for i in order[head_pos + 1:]:
        if in_section and _SECTION_STOP.search(_fold(lines[i].get("text", ""))):
            in_section = False
        if not in_section:
            kept.append(i)
            continue
        x0, y0, x1, y1 = rects[i]
        same_row = (y0 + y1) / 2 <= hy1 and (y0 + y1) / 2 >= hy0
        if same_row:
            off = (x0 - hx1) > SAME_ROW_GAP_FRACTION * width
        else:
            off = (x0 - hx0) > OFF_MARGIN_FRACTION * width
        if not off:
            kept.append(i)
    return kept


def assemble_text(lines, mode="row"):
    """Ghép chữ từ các dòng OCR đã lưu kèm khung ({'text', 'box'}).

    mode: 'row' = đúng thứ tự đã lưu (theo hàng, cách cũ); 'xycut' = theo cột; thêm '+margin' ('row+margin',
    'xycut+margin') = bỏ thêm dòng của khối khác lọt vào giữa tiêu đề thành phần và danh sách.
    Dòng không có khung thì giữ nguyên thứ tự đã lưu."""
    texts = [str(l.get("text", "")).strip() for l in lines]
    base = mode.split("+")[0]
    if not lines or not all(l.get("box") for l in lines):
        return " ".join(t for t in texts if t)
    order = reading_order([l["box"] for l in lines]) if base == "xycut" else list(range(len(lines)))
    if "margin" in mode.split("+")[1:]:
        order = drop_off_margin_lines(lines, order)
    return " ".join(texts[i] for i in order if texts[i])
