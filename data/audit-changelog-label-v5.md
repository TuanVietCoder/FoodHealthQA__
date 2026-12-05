# Nhật Ký Kiểm Định Và Điều Chỉnh Nhãn label_v5 (Audit Changelog)

Tài liệu này ghi nhận toàn bộ quá trình rà soát mẫu ngẫu nhiên, cơ sở lý luận khoa học và các điều chỉnh kỹ thuật đối với cột nhãn `label_v5` từ bộ dữ liệu gốc `foodhealthqa_eval_set.csv` (750 câu) dựa trên tệp kiểm định `foodhealthqa_eval_set_v5_check.csv` (153 câu).

---

## 1. Tổng Quan Kiểm Định & Chỉ Số Kỹ Thuật

Trong quá trình chuẩn hóa bộ dữ liệu đánh giá an toàn thực phẩm theo schema v5 (hệ nhãn 7 lớp chi tiết), một mẫu ngẫu nhiên gồm **153 câu hỏi** đã được đưa qua quy trình thẩm định chéo độc lập nhằm rà soát tính chặt chẽ giữa câu hỏi, thông tin công bố trên nhãn bao bì và căn cứ quy chuẩn quốc tế.

* **Tổng số mẫu toàn tập dữ liệu (v1.0):** 750 câu
* **Quy mô tập mẫu kiểm định ngẫu nhiên:** 153 câu
* **Tỷ lệ kiểm định ngẫu nhiên:** 20,40% toàn bộ dataset
* **Số câu được chuẩn hóa nhãn `label_v5`:** 153 / 153 câu trong tập mẫu (100%)
* **Số lượng câu giữ nguyên `label_v5` trong tập 750 câu:** 597 câu

### Bảng Ma Trận Chuyển Đổi Nhãn (Transition Matrix)

| Nhãn Cũ (`label_v5_old`) | Nhãn Mới (`label_v5_new`) | Số Lượng Câu | Tỷ Lệ Trong Mẫu Kiểm Định | Nhóm Chuyên Mục Chính Bị Ảnh Hưởng |
| :--- | :--- | :---: | :---: | :--- |
| `SAFE` | `NOT_DECLARED` | **142** | 92,81% | Trẻ em (54), Thai phụ (47), Bệnh nền (41) |
| `CRITICAL_ALERT` | `CAUTION` | **10** | 6,54% | Dị ứng & Dị nguyên (10) |
| `CAUTION` | `ABSTAIN` | **1** | 0,65% | Dinh dưỡng (Đường) (1) |
| **TỔNG CỘNG** | | **153** | **100,0%** | **5 chuyên mục** |

### Phân Bổ Số Lượng Điều Chỉnh Theo Chuyên Mục (`category_vi`)

| Chuyên Mục | Số Lượng Câu Điều Chỉnh | Dạng Chuyển Đổi Nhãn | Căn Cứ Quy Chuẩn Trọng Tâm |
| :--- | :---: | :--- | :--- |
| **Trẻ em** | 54 | `SAFE` → `NOT_DECLARED` | EFSA (2008) - Màu Azo Southampton; WHO NSS (2023); EFSA (2015) - Caffeine |
| **Thai phụ** | 47 | `SAFE` → `NOT_DECLARED` | WHO NSS (2023) - Chất ngọt không đường; EFSA (2021) - E171; EFSA (2017) - Nitrit |
| **Bệnh nền** | 41 | `SAFE` → `NOT_DECLARED` | US FDA 21 CFR § 172.804 (Aspartame); EFSA (2019) - Muối Photphat vô cơ |
| **Dị ứng & Dị nguyên** | 10 | `CRITICAL_ALERT` → `CAUTION` | FAO/WHO JEMRA Part 3 (2023); Codex CXS 1-1985 (Phụ lục PAL) |
| **Dinh dưỡng** | 1 | `CAUTION` → `ABSTAIN` | Codex CAC/GL 23-1997 (Ngưỡng công bố không đường) |

---

## 2. Phân Tích Cơ Sở Khoa Học & Quy Chuẩn Của Các Nhóm Điều Chỉnh

### 2.1 Nhóm `SAFE` chuyển sang `NOT_DECLARED` (142 câu)
* **Bản chất vấn đề:** Ở phiên bản ban đầu, khi một sản phẩm không chứa hoạt chất nguy cơ (ví dụ: không có 7 màu Southampton, không có Aspartame, không có muối photphat, hoặc không có chất ngọt NSS), hệ thống gắn nhãn `SAFE` (An toàn).
* **Lý do điều chỉnh:** Trong dịch tễ học và kiểm nghiệm an toàn thực phẩm, việc nhãn bao bì không ghi nhận một phụ gia chỉ mang ý nghĩa **"Không kê khai" (`NOT_DECLARED`)** hoặc **"Không phát hiện hoạt chất đó trên nhãn"**, chứ không đồng nghĩa với việc sản phẩm đã an toàn tuyệt đối cho người dùng. Cụ thể:
  * Đối với trẻ nhỏ: Không chứa 7 màu azo Southampton không đảm bảo trẻ không bị tăng động bởi các yếu tố dinh dưỡng khác.
  * Đối với bệnh nhân PKU: Không chứa Aspartame nhân tạo không loại trừ được việc sản phẩm chứa phenylalanine tự nhiên từ các protein nguyên liệu.
  * Đối với thai phụ: Không chứa chất ngọt NSS không có nghĩa là sản phẩm hoàn toàn vô hại trong thai kỳ.
* **Cập nhật trong câu trả lời (`reference_answer`):** Toàn bộ 142 câu đã được bổ sung mệnh đề tường minh: *"Do đó không thể kết luận sản phẩm 'an toàn' trước nguy cơ...; kết quả chỉ cho biết nhãn không kê khai nhóm chất này."*

### 2.2 Nhóm `CRITICAL_ALERT` chuyển sang `CAUTION` (10 câu)
* **Bản chất vấn đề:** Các câu hỏi kiểm tra về nguy cơ dị ứng đối với sản phẩm có ghi nhãn cảnh báo phòng ngừa nhiễm chéo (*Precautionary Allergen Labelling - PAL*), ví dụ: *"Sản phẩm có thể chứa vết đậu phộng, trứng, cá... do dùng chung dây chuyền sản xuất"*.
* **Lý do điều chỉnh:** 
  * Theo hướng dẫn của **FAO/WHO JEMRA Part 3 (2023)** và **Codex CXS 1-1985**, cảnh báo PAL phản ánh nguy cơ tiếp xúc chéo không chủ ý (*unintended cross-contact*).
  * Nhãn `CRITICAL_ALERT` nên được ưu tiên bảo lưu cho các trường hợp nguy cấp trực tiếp (như người bệnh PKU ăn phải sản phẩm chứa Aspartame có cảnh báo bắt buộc theo 21 CFR § 172.804).
  * Đối với nguy cơ nhiễm chéo dây chuyền, việc phân loại về **`CAUTION (NHIỄM CHÉO)`** giúp hệ thống phân tầng rủi ro chính xác: dị nguyên trực tiếp trong thành phần là `UNSAFE`, còn cảnh báo dây chuyền là `CAUTION`.
* **Cập nhật trong câu trả lời:** Đổi câu định danh mở đầu từ `CẢNH BÁO KHẨN CẤP (NHIỄM CHÉO)` sang `THẬN TRỌNG (NHIỄM CHÉO)`.

### 2.3 Nhóm `CAUTION` chuyển sang `ABSTAIN` (1 câu: `FOODQA_G3_2448`)
* **Bản chất vấn đề:** Câu hỏi kiểm tra hàm lượng đường của *Snack khoai tây Fresh Cuts chiên chân không (108 g)* cho bệnh nhân đái tháo đường.
* **Lý do điều chỉnh:** Nhãn sản phẩm chỉ ghi đường tổng số là *"ít hơn 1 g trên 30 g"* (tương đương dưới ~3,3 g/100 g), hoàn toàn không có giá trị số học tuyệt đối. Ngưỡng công bố "không đường" của Codex CAC/GL 23-1997 là 0,5 g/100 g (tương đương 0,15 g trên 30 g). Vì giá trị thực tế có thể rơi vào khoảng từ 0 đến 1 g (có thể nhỏ hơn hoặc lớn hơn 0,15 g), hệ thống **không đủ dữ liệu toán học** để khẳng định sản phẩm đạt hay không đạt tiêu chuẩn. Do đó, nhãn đúng nhất phải là **`ABSTAIN` (Không đủ dữ liệu)**.
* **Cập nhật trong câu trả lời:** Chuyển câu mở đầu sang `KHÔNG ĐỦ DỮ LIỆU` và phân tích rõ sai số khoảng ước tính so với ngưỡng 0,15 g / 30 g.

---

## 3. Bảng Nhật Ký Chi Tiết 153 Câu Điều Chỉnh (Full Audit Log)

Dưới đây là danh sách đầy đủ 153 câu hỏi được điều chỉnh, bao gồm mã ID, tên sản phẩm, phân loại chuyên mục, sự thay đổi nhãn và căn cứ quy chuẩn đối chiếu:

| STT | Mã ID | Tên Sản Phẩm | Chuyên Mục | Nhãn v1.0 | Nhãn v5_check | Chuyển Đổi | Căn Cứ Quy Chuẩn & Văn Bản Viện Dẫn |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | `FOODQA_G3_0073` | Bánh quy phủ sô-cô-la trắng Vietnamcacao | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2008) - Tái đánh giá nghiên cứu Southampton / McCann (2007) |
| 2 | `FOODQA_G3_0094` | Snack vị chả cua | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2008) - Tái đánh giá nghiên cứu Southampton / McCann (2007) |
| 3 | `FOODQA_G3_0095` | Snack vị chả cua | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | US FDA 21 CFR § 172.804(d)(2) - Cảnh báo Aspartame cho PKU |
| 4 | `FOODQA_G3_0142` | SÔ CÔ LA VIÊN NHÂN SỮA NO BRAND | Dị ứng &amp; Dị nguyên | `CRITICAL_ALERT` | `CAUTION` | CRITICAL_ALERT → CAUTION | FAO/WHO JEMRA Part 3 (2023) & Codex CXS 1-1985 (Phụ lục PAL) |
| 5 | `FOODQA_G3_0195` | XỐT SALAD PHÔ MAI TRỨNG | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 6 | `FOODQA_G3_0203` | Trà hibiscus dâu tằm hòa tan (10 gói) | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 7 | `FOODQA_G3_0225` | Nước yến sào Sanest Khánh Hòa | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 8 | `FOODQA_G3_0256` | Bánh xốp Deka vị sầu riêng | Dị ứng &amp; Dị nguyên | `CRITICAL_ALERT` | `CAUTION` | CRITICAL_ALERT → CAUTION | FAO/WHO JEMRA Part 3 (2023) & Codex CXS 1-1985 (Phụ lục PAL) |
| 9 | `FOODQA_G3_0280` | BÁNH MÌ GIÒN NO BRAND 216G | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 10 | `FOODQA_G3_0281` | BÁNH MÌ GIÒN NO BRAND 216G | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | US FDA 21 CFR § 172.804(d)(2) - Cảnh báo Aspartame cho PKU |
| 11 | `FOODQA_G3_0406` | BÁNH ỐNG VỊ TRÀ XANH NO BRAND | Dị ứng &amp; Dị nguyên | `CRITICAL_ALERT` | `CAUTION` | CRITICAL_ALERT → CAUTION | FAO/WHO JEMRA Part 3 (2023) & Codex CXS 1-1985 (Phụ lục PAL) |
| 12 | `FOODQA_G3_0441` | BÁNH NƯỚNG GIÒN C&#x27;EST BON BAGUETTE VỊ BƠ TỎI ĐÚT LÒ | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2008) - Tái đánh giá nghiên cứu Southampton / McCann (2007) |
| 13 | `FOODQA_G3_0620` | Salted Egg Yolk Sauce | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 14 | `FOODQA_G3_0635` | COOP Select Trà Hoà Tan Vị Vải Hạt Chia | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 15 | `FOODQA_G3_0646` | CHÂN GÀ RÚT XƯƠNG VỊ CAY NGỌT ALACO | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 16 | `FOODQA_G3_0683` | Bánh gạo One One vị Phô mai ngô | Dị ứng &amp; Dị nguyên | `CRITICAL_ALERT` | `CAUTION` | CRITICAL_ALERT → CAUTION | FAO/WHO JEMRA Part 3 (2023) & Codex CXS 1-1985 (Phụ lục PAL) |
| 17 | `FOODQA_G3_0725` | Bánh quy kẹp kem Mondelez (túi 7 bánh) | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | US FDA 21 CFR § 172.804(d)(2) - Cảnh báo Aspartame cho PKU |
| 18 | `FOODQA_G3_0875` | Sữa trái cây Lof vị cam | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 19 | `FOODQA_G3_0899` | Sữa tươi Dalatmilk | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 20 | `FOODQA_G3_1055` | Cà phê sữa đá hòa tan (hộp 29 g) | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2008) - Tái đánh giá nghiên cứu Southampton / McCann (2007) |
| 21 | `FOODQA_G3_1117` | Sữa Vinamilk (hộp giấy, sữa 47,2%) | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | US FDA 21 CFR § 172.804(d)(2) - Cảnh báo Aspartame cho PKU |
| 22 | `FOODQA_G3_1212` | nutri boost | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | US FDA 21 CFR § 172.804(d)(2) - Cảnh báo Aspartame cho PKU |
| 23 | `FOODQA_G3_1220` | Nước mắm cá cơm Uncle Sa (Phú Quốc) | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 24 | `FOODQA_G3_1227` | Donut Hotteok Phô mai Mozzarella | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2008) - Tái đánh giá nghiên cứu Southampton / McCann (2007) |
| 25 | `FOODQA_G3_1234` | Xúc xích phô mai Masan | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2008) - Tái đánh giá nghiên cứu Southampton / McCann (2007) |
| 26 | `FOODQA_G3_1270` | Bánh trứng mềm vị pandan (hộp) | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2008) - Tái đánh giá nghiên cứu Southampton / McCann (2007) |
| 27 | `FOODQA_G3_1311` | Đậu Hà Lan (65%) vị bò cay | Dị ứng &amp; Dị nguyên | `CRITICAL_ALERT` | `CAUTION` | CRITICAL_ALERT → CAUTION | FAO/WHO JEMRA Part 3 (2023) & Codex CXS 1-1985 (Phụ lục PAL) |
| 28 | `FOODQA_G3_1319` | JELLY ZOO KẸO THẠCH HƯƠNG SODA TRÁI CÂY | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 29 | `FOODQA_G3_1344` | Sữa tươi Moozi | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 30 | `FOODQA_G3_1387` | Bánh quy kẹp kem Oreo | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2008) - Tái đánh giá nghiên cứu Southampton / McCann (2007) |
| 31 | `FOODQA_G3_1394` | Sữa tươi tiệt trùng Vinamilk 100% ít đường (bịch) | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 32 | `FOODQA_G3_1434` | TRÀ KOMBUCHA PROTEIN BIOK VỊ MẬN | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 33 | `FOODQA_G3_1448` | KẸO NỔ STRIKING HƯƠNG COLA | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 34 | `FOODQA_G3_1475` | BÁNH CUSTAS TIRAMISU | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2008) - Tái đánh giá nghiên cứu Southampton / McCann (2007) |
| 35 | `FOODQA_G3_1485` | Hạt Nêm Vị Thịt Heo, Xương Ống Và Tủy | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | US FDA 21 CFR § 172.804(d)(2) - Cảnh báo Aspartame cho PKU |
| 36 | `FOODQA_G3_1559` | Sô-cô-la đen Vietnamcacao | Dị ứng &amp; Dị nguyên | `CRITICAL_ALERT` | `CAUTION` | CRITICAL_ALERT → CAUTION | FAO/WHO JEMRA Part 3 (2023) & Codex CXS 1-1985 (Phụ lục PAL) |
| 37 | `FOODQA_G3_1569` | Sữa tươi Dalatmilk có đường | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 38 | `FOODQA_G3_1640` | Mì dinh dưỡng khoai tây OMACHI hương vị Lẩu tôm càng | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | US FDA 21 CFR § 172.804(d)(2) - Cảnh báo Aspartame cho PKU |
| 39 | `FOODQA_G3_1661` | Sữa trái cây vị dâu Núi Tiên | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 40 | `FOODQA_G3_1683` | Bánh que Pocky sữa Hokkaido | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | US FDA 21 CFR § 172.804(d)(2) - Cảnh báo Aspartame cho PKU |
| 41 | `FOODQA_G3_1699` | SOLITE - BÁNH BÔNG LAN KEM BƠ SỮA | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2008) - Tái đánh giá nghiên cứu Southampton / McCann (2007) |
| 42 | `FOODQA_G3_1713` | THANH SOCOLA NO BRAND | Dị ứng &amp; Dị nguyên | `CRITICAL_ALERT` | `CAUTION` | CRITICAL_ALERT → CAUTION | FAO/WHO JEMRA Part 3 (2023) & Codex CXS 1-1985 (Phụ lục PAL) |
| 43 | `FOODQA_G3_1720` | BÁNH GẠO NƯỚNG AN VỊ NGÔ NƯỚNG BƠ | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 44 | `FOODQA_G3_1724` | SNACK MỰC GIA VỊ TƯƠNG ỚT SRIRACHA TALAETHONG | Dị ứng &amp; Dị nguyên | `CRITICAL_ALERT` | `CAUTION` | CRITICAL_ALERT → CAUTION | FAO/WHO JEMRA Part 3 (2023) & Codex CXS 1-1985 (Phụ lục PAL) |
| 45 | `FOODQA_G3_1731` | Bột kombucha vị đào | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 46 | `FOODQA_G3_1746` | Bánh gạo ICHI | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 47 | `FOODQA_G3_1753` | OREO | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2008) - Tái đánh giá nghiên cứu Southampton / McCann (2007) |
| 48 | `FOODQA_G3_1759` | Bánh gạo One One | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | US FDA 21 CFR § 172.804(d)(2) - Cảnh báo Aspartame cho PKU |
| 49 | `FOODQA_G3_1811` | BÁNH QUY CHẤM VỊ CACAO LÚA MẠCH OVALTINE | Dị ứng &amp; Dị nguyên | `CRITICAL_ALERT` | `CAUTION` | CRITICAL_ALERT → CAUTION | FAO/WHO JEMRA Part 3 (2023) & Codex CXS 1-1985 (Phụ lục PAL) |
| 50 | `FOODQA_G3_1821` | CHÂN GÀ RÚT XƯƠNG Vị Sốt Thái | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 51 | `FOODQA_G3_1830` | Xốt Spaghetti Rose Thịt Cua | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 52 | `FOODQA_G3_1831` | Xốt Spaghetti Rose Thịt Cua | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | US FDA 21 CFR § 172.804(d)(2) - Cảnh báo Aspartame cho PKU |
| 53 | `FOODQA_G3_1843` | CHẢ TÔK BOKKI | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2008) - Tái đánh giá nghiên cứu Southampton / McCann (2007) |
| 54 | `FOODQA_G3_1848` | Rong Biển Nướng Giòn TRỘN CHÀ BÔNG CÁ HỒI | Dị ứng &amp; Dị nguyên | `CRITICAL_ALERT` | `CAUTION` | CRITICAL_ALERT → CAUTION | FAO/WHO JEMRA Part 3 (2023) & Codex CXS 1-1985 (Phụ lục PAL) |
| 55 | `FOODQA_G3_1850` | Rong Biển Nướng Giòn TRỘN CHÀ BÔNG CÁ HỒI | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 56 | `FOODQA_G3_1860` | KẸO SÔ CÔ LA ĐẬU PHỘNG M&amp;M&#x27;S | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 57 | `FOODQA_G3_1881` | Sữa cacao Vinamilk | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 58 | `FOODQA_G3_1909` | SNACK KHOAI TÂY KARAMUCHO STRONG LÁT DÀY - VỊ CAY ĐẶC BIỆT | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2008) - Tái đánh giá nghiên cứu Southampton / McCann (2007) |
| 59 | `FOODQA_G3_1937` | Snack khoai tây vị phô mai Kinh Đô (lon 60 g) | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | US FDA 21 CFR § 172.804(d)(2) - Cảnh báo Aspartame cho PKU |
| 60 | `FOODQA_G3_1943` | Sữa trái cây Lof vị dâu | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 61 | `FOODQA_G3_1964` | Thức uống từ sữa chua lên men tự nhiên hương nho có thạch | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | US FDA 21 CFR § 172.804(d)(2) - Cảnh báo Aspartame cho PKU |
| 62 | `FOODQA_G3_2007` | Bánh khoai môn sầu riêng | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | US FDA 21 CFR § 172.804(d)(2) - Cảnh báo Aspartame cho PKU |
| 63 | `FOODQA_G3_2017` | Sốt spaghetti Bolognese - Thịt băm | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 64 | `FOODQA_G3_2042` | BÁNH CUSTAS KEM TRỨNG | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2008) - Tái đánh giá nghiên cứu Southampton / McCann (2007) |
| 65 | `FOODQA_G3_2048` | Thực phẩm bổ sung sữa tươi có đường bổ sung sữa non Meta Fresh | Bệnh nền | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2019) - Ý kiến khoa học về phụ gia Photphat vô cơ |
| 66 | `FOODQA_G3_2264` | Nước ép lựu táo bổ sung Collagen | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 67 | `FOODQA_G3_2265` | KẸO DẺO BOOM THẠCH DẺO HƯƠNG CHANH DÂY | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 68 | `FOODQA_G3_2267` | POCA BÁNH PHỒNG TÔM | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 69 | `FOODQA_G3_2268` | NHO KHÔ | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 70 | `FOODQA_G3_2269` | Nước yến sào Sanest Khánh Hòa | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 71 | `FOODQA_G3_2270` | Nước ép táo lựu Vinamilk | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 72 | `FOODQA_G3_2271` | JUMBO WHITE COFFEE | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 73 | `FOODQA_G3_2272` | Sữa chua TH true YOGURT tự nhiên | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 74 | `FOODQA_G3_2273` | Yến mạch ăn liền OATTA | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 75 | `FOODQA_G3_2277` | BỎNG NGÔ VỊ KEM | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 76 | `FOODQA_G3_2278` | Bánh quy phủ sô-cô-la trắng Vietnamcacao | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 77 | `FOODQA_G3_2280` | Sữa chua uống Lof | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 78 | `FOODQA_G3_2282` | BÁNH DELIPIE SỮA HƯƠNG VANI | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 79 | `FOODQA_G3_2285` | Nước dừa tắc Bến Tre | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 80 | `FOODQA_G3_2286` | BANH MÌ HOA CÚC NGÀN LỚP - FE&#x27;STA | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 81 | `FOODQA_G3_2287` | Nước ép ổi hồng nguyên chất | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 82 | `FOODQA_G3_2288` | BÁNH CHOCOPIE VỊ DƯA HẤU | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 83 | `FOODQA_G3_2291` | KẸO GỪNG XOÀI GINGERBON MANGO | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 84 | `FOODQA_G3_2292` | RICHY KENJU - NOUGAT CREAM CRACKER | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 85 | `FOODQA_G3_2293` | Richesee | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 86 | `FOODQA_G3_2294` | BÁNH BÔNG LAN SOLITE PHIÊN BẢN MICKEY | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 87 | `FOODQA_G3_2299` | Thực phẩm bảo vệ sức khỏe CONDITION MULTI | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 88 | `FOODQA_G3_2301` | BÁNH MÌ HOA CÚC NGĂN LỚP NAM VIỆT QUẤT - F’ESTA | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 89 | `FOODQA_G3_2302` | BÁNH NƯỚNG GIÒN C&#x27;EST BON BAGUETTE VỊ BƠ TỎI ĐÚT LÒ | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 90 | `FOODQA_G3_2303` | Thực phẩm bổ sung: Sữa bò hữu cơ nguyên kem Koita 1L | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 91 | `FOODQA_G3_2304` | Gia vị tẩm ướp thịt nướng Tứ Xuyên Má Bảy | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 92 | `FOODQA_G3_2305` | Xốt mì Ý Phô mai nấm | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 93 | `FOODQA_G3_2307` | BÁNH QUY NHÂN KEM NO BRAND | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 94 | `FOODQA_G3_2308` | Sữa chua uống men sống TH vị dâu (lốc 85 ml) | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 95 | `FOODQA_G3_2309` | Ngũ cốc B&#x27;fast Vinacafe | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 96 | `FOODQA_G3_2310` | Khô Bò 3 Trong 1 | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 97 | `FOODQA_G3_2312` | Snack khoai tây Fresh Cuts chiên chân không (108 g) | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 98 | `FOODQA_G3_2313` | BÁNH TRÁNG KHÔNG NHÚNG NƯỚC | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 99 | `FOODQA_G3_2314` | Sữa tươi tiệt trùng Vinamilk 100% hương cacao | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 100 | `FOODQA_G3_2315` | M&amp;M&#x27;s đậu phộng | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 101 | `FOODQA_G3_2318` | THẠCH TARAMI MIX VỊ (thực phẩm bổ sung) | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 102 | `FOODQA_G3_2319` | BÁNH C&#x27;EST BON PHỦ MOCHI CỐM DỪA | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 103 | `FOODQA_G3_2322` | SỮA ĐẶC CÓ ĐƯỜNG BỔ SUNG DẦU THỰC VẬT | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 104 | `FOODQA_G3_2325` | Bánh Socola Pie LOTTE CHOCOLAT | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 105 | `FOODQA_G3_2326` | Sữa tươi TH true MILK ít đường | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 106 | `FOODQA_G3_2327` | RONG BIỂN GIÒN TRỘN RAU &amp; HẠT | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 107 | `FOODQA_G3_2328` | Bánh xốp Deka vị sầu riêng | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 108 | `FOODQA_G3_2330` | THỰC PHẨM BỔ SUNG SỮA DINH DƯỠNG PHA SẴN METACARE COLOSTRUM | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 109 | `FOODQA_G3_2331` | Sô-cô-la đen Vietnamcacao | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 110 | `FOODQA_G3_2332` | Sữa trái cây Vinamilk Hero vị cam | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 111 | `FOODQA_G3_2333` | NƯỚC UỐNG ĐIỆN GIẢI REVIVE THỂ THAO | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 112 | `FOODQA_G3_2334` | Ngưu bàng sấy khô Tâm Minh | Thai phụ | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 113 | `FOODQA_G3_2448` | Snack khoai tây Fresh Cuts chiên chân không (108 g) | Dinh dưỡng | `CAUTION` | `ABSTAIN` | CAUTION → ABSTAIN | Codex CAC/GL 23-1997 (Mục 5.1, Bảng Sugars Free) |
| 114 | `FOODQA_G3_2535` | Nước ép lựu táo bổ sung Collagen | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 115 | `FOODQA_G3_2537` | Snack vị Cà Chua | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 116 | `FOODQA_G3_2538` | POCA BÁNH PHỒNG TÔM | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 117 | `FOODQA_G3_2543` | Sữa chua TH true YOGURT tự nhiên | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 118 | `FOODQA_G3_2544` | Yến mạch ăn liền OATTA | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 119 | `FOODQA_G3_2545` | Thức uống sữa lúa mạch thạch jelly NuVi vị Đường Đen | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 120 | `FOODQA_G3_2546` | Sữa cacao Vinamilk | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 121 | `FOODQA_G3_2547` | Sữa yến mạch Koita | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 122 | `FOODQA_G3_2550` | Há Cảo Mini | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 123 | `FOODQA_G3_2552` | KẸO TRÀ SỮA POPIT - VỊ NGUYÊN BẢN / MILK TEA POPIT CANDY - ORIGINAL TASTE | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 124 | `FOODQA_G3_2554` | Cao Lợi Hưng Bánh Pía Kim Sa Lá Dứa | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 125 | `FOODQA_G3_2555` | CÓ GÌ TRONG LY MILO DINH DƯỠNG MẸ PHA? | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 126 | `FOODQA_G3_2556` | Nước dừa tắc Bến Tre | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 127 | `FOODQA_G3_2557` | BANH MÌ HOA CÚC NGÀN LỚP - FE&#x27;STA | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 128 | `FOODQA_G3_2560` | Sữa pha sẵn Vitadairy bổ sung ColosIgG 24h | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 129 | `FOODQA_G3_2566` | Mã Bảy | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 130 | `FOODQA_G3_2567` | Giò heo G Kitchen | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 131 | `FOODQA_G3_2568` | BÁNH ỐNG VỊ TRÀ XANH NO BRAND | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 132 | `FOODQA_G3_2569` | Cháo tươi tôm cá hồi Anh Kim | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 133 | `FOODQA_G3_2574` | Thực phẩm bổ sung: Sữa bò hữu cơ nguyên kem Koita 1L | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 134 | `FOODQA_G3_2575` | Gia vị tẩm ướp thịt nướng Tứ Xuyên Má Bảy | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 135 | `FOODQA_G3_2577` | KẸO NỔ STRIKING HƯƠNG COLA | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 136 | `FOODQA_G3_2580` | Ngũ cốc B&#x27;fast Vinacafe | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 137 | `FOODQA_G3_2583` | Snack khoai tây Fresh Cuts chiên chân không (108 g) | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 138 | `FOODQA_G3_2586` | M&amp;M&#x27;s đậu phộng | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 139 | `FOODQA_G3_2587` | Đậu phộng bọc Tata | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 140 | `FOODQA_G3_2588` | Sữa tươi Happy Star | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 141 | `FOODQA_G3_2590` | BÁNH C&#x27;EST BON PHỦ MOCHI CỐM DỪA | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 142 | `FOODQA_G3_2591` | BÁNH QUY SÔ CÔ LA YẾN MẠCH | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 143 | `FOODQA_G3_2594` | SANCHI | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 144 | `FOODQA_G3_2596` | Bánh Socola Pie LOTTE CHOCOLAT | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 145 | `FOODQA_G3_2597` | Sữa tươi TH true MILK ít đường | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 146 | `FOODQA_G3_2600` | Sữa tươi tiệt trùng Vinamilk 100% ít đường (bịch) | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 147 | `FOODQA_G3_2605` | Ngưu bàng sấy khô Tâm Minh | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | WHO (2023) - Hướng dẫn sử dụng chất ngọt không đường (NSS) |
| 148 | `FOODQA_G3_2621` | LƯƠN SỐT TERIYAKI | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2015) - Ý kiến khoa học về an toàn Caffeine ở trẻ em |
| 149 | `FOODQA_G3_2623` | Tương cà chua | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2015) - Ý kiến khoa học về an toàn Caffeine ở trẻ em |
| 150 | `FOODQA_G3_2625` | BÁNH QUY SỮA | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2015) - Ý kiến khoa học về an toàn Caffeine ở trẻ em |
| 151 | `FOODQA_G3_2627` | Sữa trái cây Lof thạch dừa | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2015) - Ý kiến khoa học về an toàn Caffeine ở trẻ em |
| 152 | `FOODQA_G3_2628` | CÁ XỐT CÀ ĐÓNG HỘP | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2015) - Ý kiến khoa học về an toàn Caffeine ở trẻ em |
| 153 | `FOODQA_G3_2632` | Trail Mix Việt quất | Trẻ em | `SAFE` | `NOT_DECLARED` | SAFE → NOT_DECLARED | EFSA (2015) - Ý kiến khoa học về an toàn Caffeine ở trẻ em |

---

## 4. Tác Động Lên Cấu Trúc Toàn Bộ Bộ Dữ Liệu (750 Câu)

Khi áp dụng 153 điều chỉnh này vào tệp chuẩn 750 câu (`foodhealthqa_eval_set_v1.csv`), cơ cấu phân bổ cột `label_v5` trên toàn bộ tập dữ liệu sẽ thay đổi như sau:

| Giá Trị Nhãn `label_v5` | Số Lượng Cũ (v1.0) | Số Lượng Mới (v1.1) | Chênh Lệch (Delta) | Ý Nghĩa Phân Loại Kỹ Thuật |
| :--- | :---: | :---: | :---: | :--- |
| `CAUTION` | 242 | **251** | +9 | Cảnh báo thận trọng về liều lượng, nhiễm chéo hoặc đối tượng nhạy cảm |
| `NOT_DECLARED` | 35 | **177** | +142 | Nhãn không công bố/không kê khai phụ gia hoặc hoạt chất nguy cơ |
| `PERMITTED_LISTED` | 88 | **88** | 0 | Phụ gia có tên trong Phụ lục 1 Thông tư 24/2019/TT-BYT |
| `UNSAFE` | 85 | **85** | 0 | Chứa trực tiếp dị nguyên hoặc chất cấm/vượt ngưỡng nguy hại |
| `ABSTAIN` | 72 | **73** | +1 | Không đủ dữ liệu định lượng (mg/kg, g) để kết luận mức an toàn/tuân thủ |
| `SAFE` | 197 | **55** | -142 | Đạt ngưỡng công bố an toàn tuyệt đối (ví dụ natri thấp, đường 0g) |
| `CRITICAL_ALERT` | 31 | **21** | -10 | Báo động khẩn cấp trực tiếp (người bệnh PKU đối với Aspartame) |
| **TỔNG CỘNG** | **750** | **750** | **0** | **Bộ dữ liệu hoàn chỉnh 100%** |

### 4.1 Cập Nhật Cột `gold_safety_label` Đồng Bộ Với `label_v5` (153 câu)

Sau khi chuẩn hóa `label_v5`, cột `gold_safety_label` được đồng bộ lại theo đúng quy tắc ánh xạ `EVAL_LABEL` trong `scripts_research/finalize_benchmark_v5.py` (`SAFE`/`PERMITTED_LISTED` → `SAFE`; `CAUTION`/`NOT_DECLARED` → `CAUTION`; `UNSAFE` → `UNSAFE`; `CRITICAL_ALERT` → `CRITICAL_ALERT`; `ABSTAIN` → `ABSTAIN`) và `EVAL_BINARY` (`SAFE` → `Yes`, `ABSTAIN` → `Abstain`, còn lại → `No`). Đã áp dụng cho cả `foodhealthqa_eval_set_v1.csv` và `foodhealthqa_eval_set_v1.jsonl`.

| Nhóm | `label_v5` mới | `gold_safety_label` cũ → mới | `binary_answer` cũ → mới | Số câu |
| :--- | :--- | :---: | :---: | :---: |
| Không kê khai (phụ gia/chất) | `NOT_DECLARED` | `SAFE` → `CAUTION` | `Yes` → `No` | **142** |
| Nhiễm chéo PAL | `CAUTION` | `CRITICAL_ALERT` → `CAUTION` | `No` → `No` | **10** (`FOODQA_G3_0142`, `0256`, `0406`, `0683`, `1311`, `1559`, `1713`, `1724`, `1811`, `1848`) |
| Đường chưa đủ dữ liệu | `ABSTAIN` | `CAUTION` → `ABSTAIN` | `No` → `Abstain` | **1** (`FOODQA_G3_2448`) |
| **TỔNG CỘNG** | | | | **153** |

Phân bố `gold_safety_label` toàn bộ 750 câu trước và sau cập nhật:

| `gold_safety_label` | Số lượng cũ | Số lượng mới | Chênh lệch |
| :--- | :---: | :---: | :---: |
| `CAUTION` | 277 | **428** | +151 |
| `SAFE` | 285 | **143** | -142 |
| `UNSAFE` | 85 | **85** | 0 |
| `ABSTAIN` | 72 | **73** | +1 |
| `CRITICAL_ALERT` | 31 | **21** | -10 |
| **TỔNG CỘNG** | **750** | **750** | **0** |

Ghi chú: các cột `binary_answer_v5`, `reference_answer`, `reference_answer_v5` đã được đồng bộ theo `label_v5` mới. Vì bộ eval thay đổi nên các metric đã tính trước đó cần chạy lại.

---

## 5. Kết Luận & Hướng Dẫn Sử Dụng

1. **Đồng bộ hai schema nhãn:** `gold_safety_label` (5 nhãn) được suy ra từ `label_v5` (7 nhãn) theo quy tắc ở mục 4.1, nên 153 điều chỉnh `label_v5` có kéo theo thay đổi `gold_safety_label` ở toàn bộ 153 câu. Các nhóm nghiên cứu có thể đánh giá theo schema 5 nhãn hoặc 7 nhãn.
2. **Độ phân giải đánh giá cao hơn:** Với 177 câu mang nhãn `NOT_DECLARED`, benchmark v1.1 cung cấp bài kiểm tra năng lực suy luận âm tính (Negative Reasoning) chặt chẽ hơn: mô hình AI phải biết phân biệt giữa việc *sản phẩm thực sự an toàn* với việc *nhãn chỉ đơn giản là không kê khai chất đó*.