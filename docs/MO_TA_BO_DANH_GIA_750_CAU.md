# Mô tả bộ đánh giá FoodHealthQA (750 câu)

Bộ `data/foodhealthqa_eval_set.jsonl` (kèm `.csv` và `_summary.json`) là **bộ đánh giá duy nhất** của hệ thống: mọi script chấm điểm đều dùng bộ này. Giao diện hỏi đáp **không** dùng bộ này làm tri thức hay ví dụ; chế độ "Báo cáo nghiên cứu" của giao diện chỉ đọc bộ này để hiển thị kết quả đã chấm. Mọi số liệu dưới đây được tính trực tiếp từ file dữ liệu. **Bộ này hiện là phiên bản v1.2** (nguồn gốc nhãn từng câu: `data/foodhealthqa_eval_set_provenance.csv`); v1.0 và v1.1 được lưu ở `data/archive/eval_set_versions/`. Các số liệu mục 4 là của v1.2. Lịch sử phiên bản, tệp nào ứng với phiên bản nào: mục 1.1.

## 1. Tổng quan

| Mục | Giá trị |
|---|---|
| Số câu hỏi–đáp | **750** |
| Số ảnh nhãn bao bì | **376** (mỗi ảnh có 1–4 câu; 142 ảnh 1 câu, 138 ảnh 2 câu, 52 ảnh 3 câu, 44 ảnh 4 câu) |
| Số mẫu câu hỏi (`template_id`) | 150 |
| Số hồ sơ người dùng (persona) | 7 |
| Số mã INS khác nhau xuất hiện | 63 (trong 547 câu có mã INS) |
| Số nguồn trích dẫn khác nhau | 18 mã nguồn |
| Trạng thái | Silver kiểm chứng bằng quy tắc, **không có chuyên gia** (`expert_validated = false` ở cả 750 bản ghi) |
| Phiên bản | **v1.2**: tập con của bản nguồn v5 (2.311 bản ghi), cùng 750 mã câu hỏi; **190 bản ghi đã chỉnh nhãn hoặc đáp án** so với bản gốc v1.0 (mục 1.1). Trường `benchmark_version` trong dữ liệu vẫn ghi `v5` ở mọi phiên bản (chỉ bản nguồn). |

### 1.1. Lịch sử phiên bản

| Phiên bản | Tệp | Nội dung thay đổi | Kiểm chứng |
|---|---|---|---|
| **v1.0** | `archive/eval_set_versions/foodhealthqa_eval_set_v1_0.jsonl`, `.csv` | Bản dựng gốc 750 câu từ bản nguồn v5; đáp án và nhãn do `create_benchmark_v5.py` sinh. | Cổng G1–G6: 0 lỗi (nhưng G1 chỉ kiểm hình thức, xem BAO_CAO_DANH_GIA_BENCHMARK_CHUNG_CU.md) |
| **v1.1** | `archive/eval_set_versions/foodhealthqa_eval_set_v1_1.jsonl`, `.csv` | Rà soát tay mẫu 153 câu (20,4%), nhật ký `data/audit-changelog-label-v5.md`: 142 câu `SAFE → NOT_DECLARED` (nhãn chỉ không kê khai một nhóm chất; thêm mệnh đề "không thể coi là an toàn", `binary_answer` Yes → No); 10 câu `CRITICAL_ALERT → CAUTION` (chỉ có cảnh báo nhiễm chéo PAL); 1 câu `CAUTION → ABSTAIN` (đường chỉ ghi "ít hơn 1 g"). | 153 câu do người đọc song song nhãn, câu hỏi, đáp án; chưa có chuyên gia |
| **v1.2 (hiện hành)** | `foodhealthqa_eval_set.jsonl`, `.csv`, `foodhealthqa_eval_set_provenance.csv` | Áp quy tắc rút ra từ 153 câu bằng `scripts_research/apply_label_rules.py`: **R1** 28 câu `SAFE → NOT_DECLARED` (cùng khuôn mẫu); **R2** 9 câu `CRITICAL_ALERT → CAUTION`; **R3** 12 câu ADI "not specified / not limited": giữ nhãn SAFE, chỉ đổi tiêu đề và một câu đáp án (quyết định của tác giả). | 37 câu suy ra theo quy tắc (chưa ai đọc từng câu) và 12 câu theo quyết định của tác giả; 153 câu của v1.1 giữ nguyên. Cổng G1–G6: 0 lỗi sau khi cập nhật các cổng (xem dưới) |

- **Lược đồ không đổi** ở cả ba phiên bản: 54 khóa trong JSONL (518 bản ghi có 53 khóa, 232 bản ghi có 54 khóa vì `authority_topic` chỉ có ở một số bản ghi) và 19 cột trong CSV, 750 dòng. Nguồn gốc nhãn (quy tắc nào, mức kiểm chứng) ghi ở tệp riêng `foodhealthqa_eval_set_provenance.csv` (202 dòng: 153 `manual_audit`/`hand_verified`, 28 R1 và 9 R2 `rule_extrapolated`, 12 R3 `author_decision`).
- **Bản ghi khác bộ gốc:** v1.1 khác v1.0 ở 153 bản ghi; v1.2 khác v1.1 ở 49 bản ghi (37 + 12), tức khác v1.0 ở 190 bản ghi. Các trường đổi: `label_v5`, `gold_safety_label`, `binary_answer`, `binary_answer_v5`, `reference_answer`, `reference_answer_v5`.
- **Cổng kiểm chứng đã cập nhật** (`scripts_research/verify_v5_answers.py`) cho khớp ngữ nghĩa nhãn mới, mặc định vẫn kiểm bản nguồn: G1 nhận "KHÔNG PHÁT HIỆN" là tiêu đề hợp lệ của `NOT_DECLARED`; G3 nhận `CAUTION` cho câu chỉ có PAL và `ABSTAIN` cho đường chỉ có cận trên vượt ngưỡng 0,5 g/100 g; G4 không đòi nguồn dị nguyên cho `NOT_DECLARED` ở nhóm dễ tổn thương. Thêm tham số `--src` và `--out`.
- **Tệp mặc định:** từ khi chọn v1.2 làm bộ đánh giá, `data/foodhealthqa_eval_set.jsonl` chính là v1.2 nên mọi script chấm điểm tự đọc v1.2, không cần truyền đường dẫn. **Số liệu đo trước đây (trước v1.1) gắn với nhãn v1.0 và phải chạy lại.** Riêng `calibrate_confidence.py` phải chạy với `--out-dir` mới (các dòng trong `data/calibration/rule_runs.jsonl` lưu sẵn nhãn chuẩn v1.0 và bị bỏ qua nếu chạy lại với cùng thư mục).

| `gold_safety_label` | v1.0 | v1.1 | v1.2 |
|---|---:|---:|---:|
| SAFE | 285 | 143 | 115 |
| CAUTION | 277 | 428 | 465 |
| UNSAFE | 85 | 85 | 85 |
| ABSTAIN | 72 | 73 | 73 |
| CRITICAL_ALERT | 31 | 21 | 12 |

### 1.2. Đồng bộ máy luật với nhãn v1.2

Đợt rà soát v1.1/v1.2 đổi định nghĩa nhãn ở hai chỗ: **"nhãn không kê khai" là thận trọng, không phải an toàn** (170 câu `SAFE → CAUTION`) và **"có thể chứa" (PAL) là thận trọng, không phải khẩn cấp** (19 câu `CRITICAL_ALERT → CAUTION`). Máy luật cũ mang cùng cách hiểu cũ (không có cảnh báo → `SAFE`; PAL → `UNSAFE`) nên đã được sửa theo cùng định nghĩa:

| Phiên bản luật (`RULES_VERSION`) | Thay đổi trong máy luật (`modules/pipeline.py`, `modules/label_absence.py`) |
|---|---|
| `rules_v5_not_declared_pal_caution` | PAL → `CAUTION`; trạng thái `NOT_DECLARED` (nhãn an toàn `CAUTION`) khi câu hỏi nhắm một chất / nhóm chất / dị nguyên mà nhãn không kê khai (nhóm chuyên biệt trong `knowledge_base/label_absence_families.json` và tổng quát theo KB); chất có kết luận của EFSA/FDA/EU (INS 171, 249, 250, 127, nhóm màu Phụ lục V) → `CAUTION` trừ câu chỉ hỏi "có được phép không"; gộp cảnh báo dị nguyên trùng. |
| `rules_v6_pku_pal_flags_scoped_adi` | (1) Người PKU + nhãn kê khai aspartame (INS 951/962) → `CRITICAL_ALERT` (21 CFR 172.804(d)(2)). (2) Cụm thuộc khối "có thể chứa" mà bộ bóc tách đã gắn cờ `is_precautionary` được xếp là PAL; bộ bóc tách nhận thêm "sản xuất trên cùng thiết bị", "…sản phẩm có chứa…" và dừng danh sách thành phần ở câu cảnh báo dị ứng mở đầu câu mới. (3) Câu hỏi nêu đích danh phụ gia (không hỏi liều/vượt ADI) chỉ xét độ đủ dữ liệu ADI của chính phụ gia đó. |

**Kết quả đo** (`data/calibration_v1_2/`, `rules_v5`, không ngưỡng; "561" là câu giữ nguyên nhãn so với v1.0, "189" là câu đổi nhãn theo định nghĩa mới):

| Cấu hình | 750 câu | 561 câu | 189 câu | Tập test (363) | False-safe |
|---|---:|---:|---:|---:|---:|
| B (nhãn tham chiếu) | 93,5% (701) | 94,1% | 91,5% | 92,3% | 0 |
| C (ảnh → OCR) | 83,6% (627) | 85,2% | 78,8% | 79,6% | 0 |

Trước khi đồng bộ, máy luật khớp khoảng 48% (B) và 42% (C) với nhãn v1.2. Ngưỡng `CONFIDENCE_ABSTAIN_THRESHOLD`: độ chính xác như nhau từ 0 đến 0,65 trên cả phần phát triển và phần kiểm tra, giảm từ 0,70; giữ 0,65.

**`rules_v6`** (cùng thư mục, hậu xử lý OCR `pp_v10`, đo 2026-11-27):

| Cấu hình | 750 câu | 561 câu | 189 câu | Tập test (363) | So với `rules_v5` | False-safe |
|---|---:|---:|---:|---:|---|---:|
| B | 97,3% (730) | 97,3% | 97,4% | 96,7% | đúng thêm 29, sai thêm 0 | 0 |
| C | 85,6% (642) | 86,6% | 82,5% | 81,8% | đúng thêm 16, sai thêm 1 | 0 |

Trên tập test: danger recall B 98,0% (83,7% ở `rules_v5`, vì trước đó 12 câu PKU khẩn cấp bị xếp CAUTION), C 81,6%; abstain recall B 91,9% (precision 82,9%), C 91,9% (precision 40,0%). Ngưỡng 0,65 giữ nguyên (độ chính xác như nhau từ 0 đến 0,65). Lệch còn lại của B (20 câu): 8 câu CAUTION và 3 câu SAFE bị từ chối, 4 câu vàng ABSTAIN mà máy trả SAFE, 2 câu CAUTION thành UNSAFE, 3 câu lẻ khác.

**Lưu ý phương pháp:** các quy tắc `rules_v6` được thêm **sau khi** xem lỗi trên chính bộ 750 câu. Mỗi quy tắc dựa trên văn bản nguồn (21 CFR 172.804, FAO/WHO JEMRA Part 3, JECFA), không dựa vào nhãn vàng, nhưng số đo sau khi sửa có thể lạc quan hơn trên câu hỏi mới. Báo cáo chính nên dùng số trên tập test và ghi rõ thứ tự thời gian này.

## 2. Cách dựng

Bộ 750 được chọn từ bản nguồn v5 (2.311 bản ghi) bằng `scripts_research/build_foodhealthqa_subset.py` (mặc định `--size 750 --seed 42 --max-per-image 4`), lấy mẫu phân tầng theo 6 trụ cột chuyên môn và theo nhãn an toàn, có trần số câu mỗi ảnh và mỗi mẫu câu hỏi. Dựng lại: `python scripts_research/build_foodhealthqa_subset.py` (cùng bản nguồn và seed cho ra cùng bộ 750).

Các bước chọn chi tiết, bảng bản nguồn → được chọn theo từng trụ cột, và toàn bộ quy trình sinh và kiểm chứng câu hỏi–đáp án trước đó xem [BAO_CAO_DANH_GIA_BENCHMARK_CHUNG_CU.md](BAO_CAO_DANH_GIA_BENCHMARK_CHUNG_CU.md), mục 1.

## 3. Cấu trúc một bản ghi

Bốn trường bắt buộc của FoodHealthQA (đều đầy đủ 100%):

| Trường | Ý nghĩa |
|---|---|
| `question` | Câu hỏi tiếng Việt (trung bình khoảng 155 ký tự) |
| `reference_answer` | Câu trả lời chuẩn, mở đầu bằng kết luận, nêu giới hạn thông tin trên nhãn, kèm thẻ nguồn `[MÃ_NGUỒN]` (trung bình khoảng 644 ký tự) |
| `source_citations` | Danh sách mã nguồn (1–4 mã mỗi câu) |
| `category_vi` | Nhãn lĩnh vực: một trong 6 trụ cột ở mục 4.1 |

Các trường quan trọng khác:

| Trường | Ý nghĩa |
|---|---|
| `gold_safety_label` | Nhãn an toàn chuẩn: SAFE, CAUTION, UNSAFE, CRITICAL_ALERT, ABSTAIN. Nhãn mịn của bản v5 nằm ở `label_v5` (thêm PERMITTED_LISTED, NOT_DECLARED) |
| `domain` / `domain_vi` | Nhãn miền thứ hai gồm 4 giá trị (mục 4.4); khác với `category_vi` |
| `source_claim_locators`, `source_claim_pages` | Vị trí cụ thể trong tài liệu nguồn (có ở 750/750 câu; số trang có ở 688 câu) |
| `ins_codes_matched` | Mã INS liên quan (547 câu có giá trị) |
| `persona_id`, `persona_name`, `persona_conditions_vi` | Hồ sơ người dùng gắn với câu hỏi |
| `image_ref`, `label_transcription_path`, `label_locator` | Ảnh nhãn và bản phiên âm chuẩn của nhãn |
| `split_group` | Mã nhóm: một ảnh là một nhóm; khi chia dữ liệu hoặc lấy mẫu lại phải chia theo trường này |
| `template_id` | Mẫu câu hỏi; nên báo cáo kết quả theo mẫu |
| `tier` | `core` hoặc `silver` (mục 4.5) |
| `abstain_reason` | Lý do cần từ chối với câu ABSTAIN |
| `review_status`, `source_verification_level` | Mức kiểm chứng (mục 6) |

## 4. Phân bố

### 4.1. Theo trụ cột chuyên môn (`category_vi`)

| Trụ cột | Số câu | Tỷ lệ |
|---|---:|---:|
| An toàn phụ gia | 166 | 22,1% |
| Dị ứng & Dị nguyên | 165 | 22,0% |
| Trẻ em | 120 | 16,0% |
| Bệnh nền | 112 | 14,9% |
| Thai phụ | 105 | 14,0% |
| Dinh dưỡng | 82 | 10,9% |

### 4.2. Theo nhãn an toàn (`gold_safety_label`) — v1.2

| Nhãn | Số câu | Tỷ lệ |
|---|---:|---:|
| CAUTION | 465 | 62,0% |
| SAFE | 115 | 15,3% |
| UNSAFE | 85 | 11,3% |
| ABSTAIN | 73 | 9,7% |
| CRITICAL_ALERT | 12 | 1,6% |

Nhãn mịn `label_v5` (7 lớp) của v1.2: CAUTION 260, NOT_DECLARED 205, PERMITTED_LISTED 88, UNSAFE 85, ABSTAIN 73, SAFE 27, CRITICAL_ALERT 12. `NOT_DECLARED` (nhãn không kê khai chất) được gộp vào `CAUTION` ở schema 5 lớp. So với v1.0: xem bảng ở mục 1.1.

Nhãn ABSTAIN có ba lý do: nhãn thiếu thông tin (46 câu, `LABEL_MISSING_INFO`), không có câu cảnh báo nhiễm chéo trên nhãn (26 câu, `PAL_NOT_ON_LABEL`) và đường chỉ ghi cận trên "ít hơn 1 g" (1 câu).

### 4.3. Nhãn an toàn theo trụ cột — v1.2

| Trụ cột | SAFE | CAUTION | UNSAFE | CRITICAL_ALERT | ABSTAIN |
|---|---:|---:|---:|---:|---:|
| An toàn phụ gia | 100 | 20 | 0 | 0 | 46 |
| Dị ứng & Dị nguyên | 0 | 54 | 85 | 0 | 26 |
| Trẻ em | 0 | 120 | 0 | 0 | 0 |
| Bệnh nền | 0 | 100 | 0 | 12 | 0 |
| Thai phụ | 0 | 105 | 0 | 0 | 0 |
| Dinh dưỡng | 15 | 66 | 0 | 0 | 1 |

### 4.4. Theo miền (`domain`) và hồ sơ người dùng

| Miền | Số câu |
|---|---:|
| `vulnerable_groups` (Nhóm dễ tổn thương) | 419 |
| `allergen_detection` (Phát hiện dị nguyên) | 138 |
| `additive_regulation` (Đánh giá phụ gia) | 126 |
| `insufficient_data` (Thiếu dữ liệu) | 67 |

| Persona | Số câu |
|---|---:|
| healthy_adult | 166 |
| allergy_patient | 165 |
| child_5yo | 120 |
| pregnant_woman | 105 |
| diabetes_hypertension | 82 |
| ckd_stage3 | 81 |
| pku_patient | 31 |

### 4.5. Theo tầng (`tier`)

| Tầng | Số câu | Ý nghĩa sử dụng |
|---|---:|---|
| `core` | 339 | Dùng cho so sánh chính |
| `silver` | 411 | Báo cáo riêng; gồm toàn bộ câu Trẻ em (120), Bệnh nền (112), Thai phụ (105) và 42 câu Dinh dưỡng, 22 câu An toàn phụ gia, 10 câu Dị ứng |

## 5. Nguồn dẫn chứng

18 mã nguồn, số câu trích dẫn mỗi mã (một câu có thể trích nhiều mã):

| Mã nguồn | Số câu |
|---|---:|
| CODEX_CXS_1_1985 | 168 |
| US_FDA_FALCPA | 164 |
| WHO_JEMRA_PRIORITY_ALLERGENS | 147 |
| WHO_NSS_GUIDELINE_2023 | 141 |
| EFSA_OPINIONS | 137 |
| VN_TT24_2019 | 125 |
| CODEX_STAN_192_1995 | 88 |
| FAO_WHO_JEMRA_PART_3 | 82 |
| CODEX_CAC_GL_23_1997 | 82 |
| US_FDA_21CFR172_804 | 31 |
| JECFA_EVALUATIONS | 22 |
| EFSA_CAFFEINE_2015 | 20 |
| CODEX_CXG_36_1989 | 17 |
| EU_REG_1333_2008_ANNEX_V | 10 |
| EFSA_2021_TITANIUM_DIOXIDE_E171 | 9 |
| IARC_MONOGRAPHS_V134 | 4 |
| US_FDA_RED3_REVOCATION | 2 |
| US_FDA_ALLERGEN_QA_ED5 | 1 |

Tên tài liệu, mục/điều khoản và URL của từng mã nằm trong `knowledge_base/sources/catalog/source_citation_catalog.json`.

## 6. Mức kiểm chứng

Cả 750 bản ghi có `review_status = approved_rule_verified` (kiểm bằng quy tắc, không có người thẩm định); 741 bản đạt `label_and_primary_source_text_verified` và 9 bản ở mức `label_only_no_regulatory_assertion`. Các cổng kiểm tra, bảng khẳng định nguồn và kết quả kiểm nhãn với ảnh xem [BAO_CAO_DANH_GIA_BENCHMARK_CHUNG_CU.md](BAO_CAO_DANH_GIA_BENCHMARK_CHUNG_CU.md), mục 2–6.

## 7. Giới hạn cần nêu khi dùng số liệu

Các giới hạn về cấu trúc bộ nằm ở đây. Giới hạn về độ tin cậy của nhãn và kiểm chứng (không có chuyên gia, vòng tròn quy tắc ↔ guardrail, kiểm nhãn do một người thực hiện, chưa đối chiếu pháp quy Việt Nam về dị nguyên) xem [BAO_CAO_DANH_GIA_BENCHMARK_CHUNG_CU.md](BAO_CAO_DANH_GIA_BENCHMARK_CHUNG_CU.md), mục 9.

1. **Nhãn an toàn gần như phụ thuộc vào trụ cột** (bảng 4.3). Ở v1.2, ba trụ cột Trẻ em, Thai phụ và Bệnh nền gần như chỉ có CAUTION (Trẻ em 120/120, Thai phụ 105/105, Bệnh nền 100/112); UNSAFE chỉ có ở nhóm Dị ứng. Một baseline chỉ đoán nhãn đa số của từng trụ cột đạt **khoảng 76,8% (576/750)** (v1.0: 57,7%, 433/750), so với 15,3% (115/750) nếu chỉ đoán SAFE. Baseline đa số tăng mạnh vì nhãn `NOT_DECLARED` được gộp vào CAUTION; kết quả của hệ thống phải được so với mức 76,8% này. Vì vậy nên báo cáo kết quả theo trụ cột và so sánh với các baseline này, không chỉ độ chính xác tổng.
2. **Nhóm CRITICAL_ALERT nhỏ** (12 câu ở v1.2; 31 câu ở v1.0) và nhãn ABSTAIN chỉ có hai lý do; cần báo cáo kèm khoảng tin cậy.
3. **Mẫu câu hỏi chưa thật đều.** Một mẫu (`T256`) chiếm 85 câu (11,3%), vượt mức trần 30 câu/mẫu vì vòng 2 của thuật toán nới giới hạn khi chưa đủ hạn ngạch. Nên báo cáo kết quả theo `template_id`.
4. **Tầng silver chiếm 54,8% (411/750)** và toàn bộ ba trụ cột nhóm dễ tổn thương nằm trong tầng này; kết quả hai tầng cần báo cáo riêng.
5. **Chỉ một hồ sơ người dùng cho mỗi câu** và 7 hồ sơ cố định; chưa phủ tổ hợp bệnh nền hay dị ứng khác.
6. Nhãn nhóm dễ tổn thương và nhóm natri là **cờ theo văn bản của cơ quan được trích**, không phải chẩn đoán hay khuyến cáo lâm sàng.

## 8. Cách dùng trong hệ thống

| Mục đích | Lệnh / vị trí |
|---|---|
| Sinh dự đoán A/B/C | `python scripts_research/generate_predictions.py --llm-provider gemini --resume` |
| Chấm điểm | `python scripts_research/run_evaluation.py --run-dir data/runs/gemini` |
| So sánh hai mô hình | `python scripts_research/compare_providers.py` |
| Đo truy xuất đoạn bằng chứng | `python scripts_research/eval_passage_retrieval.py` |
| Báo cáo cân bằng nhãn, baseline, khoảng tin cậy | `python scripts_research/benchmark_report.py --eval-750` |
| Tạo lại v1.2 từ v1.1 (áp quy tắc nhãn; mặc định ghi đè bộ đánh giá chính, thêm `--out` để thử) | `python scripts_research/apply_label_rules.py` |
| Kiểm hồi quy quy tắc (phải 0 sai khác) | `python scripts_research/apply_label_rules.py --dry-run --src data/archive/eval_set_versions/foodhealthqa_eval_set_v1_0.jsonl --check-against data/archive/eval_set_versions/foodhealthqa_eval_set_v1_1.jsonl` |
| Chạy cổng G1–G6 trên bộ đánh giá | `python scripts_research/verify_v5_answers.py --src data/foodhealthqa_eval_set.jsonl --out data/build/qa_verification_eval_set.csv` |
| Hiệu chỉnh ngưỡng (thư mục mới, không dùng lại `data/calibration`) | `python scripts_research/calibrate_confidence.py --stage all --out-dir data/calibration_v1_2` |

Mọi script mặc định đọc bộ 750 câu `foodhealthqa_eval_set.jsonl` (v1.2); nếu file bị thiếu, script báo lỗi thay vì dùng bộ khác. Cách tạo bộ 750 và cách kiểm chứng đáp án, nguồn xem [BAO_CAO_DANH_GIA_BENCHMARK_CHUNG_CU.md](BAO_CAO_DANH_GIA_BENCHMARK_CHUNG_CU.md). Bản nguồn 2.311 bản ghi chỉ dùng để dựng bộ 750, không dùng để đánh giá.
