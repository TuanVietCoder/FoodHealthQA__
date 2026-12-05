# Hướng dẫn gán gold phụ gia theo ảnh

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
