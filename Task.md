## Assumptions

* **Ngăn xếp kỹ thuật (Tech stack):** Python 3.10+ (`pandas`, `numpy`, `streamlit`) cho tiền xử lý dữ liệu và web demo; **Java (JDK) + Weka CLI (`weka.jar`)** gọi qua `subprocess` trong Python để huấn luyện và dự đoán cả 3 mô hình (`LinearRegression`, `M5P`, `RandomForest`) nhằm đảm bảo **M5P** là thuật toán chuẩn gốc và so sánh 3 mô hình hoàn toàn công bằng trên cùng một công cụ.
* **Cấu trúc thư mục:** Chưa có sẵn trong repo; toàn bộ đường dẫn file dưới đây đều là đề xuất `(proposed)`.
* **Dữ liệu đầu vào:** Tập `fedesoriano/electric-power-consumption` (52.416 dòng, 9 cột) có thể tải qua Kaggle CLI hoặc đặt thủ công vào `data/raw/powerconsumption.csv`.
* **Ngưỡng tiêu thụ điện cao:** Dùng phân vị thứ 75 (P75) tính trên tập huấn luyện (`train`) để tránh rò rỉ dữ liệu từ tập kiểm thử.
* **Ngoài phạm vi (Out of scope):** Viết báo cáo, xây dựng Data Warehouse/OLAP, hay thêm mô hình ngoài danh sách 3 mô hình đã chốt.

---

## Task List

### Phase 1: Setup

- [x] **T001** Tạo cấu trúc thư mục dự án gồm `data/raw/`, `data/processed/`, `src/`, `models/`, `outputs/` (proposed)
- [x] **T002** `[P]` Khởi tạo môi trường Python và tệp `requirements.txt` (proposed) với `pandas`, `numpy`, `scikit-learn`, `streamlit`, `liac-arff` (hoặc tự xuất ARFF bằng Python thuần)
- [x] **T003** `[P]` Kiểm tra cài đặt Java (`java -version`) và chuẩn bị tệp `libs/weka.jar` (proposed) kèm lệnh kiểm tra gọi thử `java -cp libs/weka.jar weka.core.Version`
- [x] **T004** `[P]` Tải tập dữ liệu Kaggle `fedesoriano/electric-power-consumption` về `data/raw/powerconsumption.csv` (proposed) và xác nhận đủ 52.416 dòng, 9 cột

### Phase 2: Foundational

- [x] **T005** Tạo tệp cấu hình dùng chung `src/config.py` (proposed) định nghĩa đường dẫn file, danh sách 5 biến khí tượng (`Temperature`, `Humidity`, `WindSpeed`, `GeneralDiffuseFlows`, `DiffuseFlows`), danh sách biến thời gian (`Month`, `Day`, `DayOfWeek`, `Hour`, `Minute`), tên biến mục tiêu `Total_Power_Consumption`, tỷ lệ chia 80/20 (`RANDOM_SEED = 42`), và mức phân vị ngưỡng cao (`HIGH_LOAD_QUANTILE = 0.75`)
- [x] **T006** Tạo module tiện ích dùng chung `src/features.py` (proposed) chứa hàm `extract_time_features(df)` chuyển đổi `Datetime` sang đúng thứ tự cột đặc trưng từ `src/config.py` và hàm `write_arff(df, filepath, relation_name)` để cả bước tiền xử lý lẫn bước dự đoán trên web dùng chung một logic biến đổi

### Phase 3: US1 (P1) — Xử lý tập dữ liệu & xác định ngưỡng tiêu thụ điện cao

* **Goal:** Biến tập CSV thô từ Kaggle thành cặp tập `train`/`test` sạch (định dạng `.csv` và `.arff`) và lưu ngưỡng công suất cao + khoảng giá trị đầu vào để dùng cho huấn luyện và web.
* **Done when:** Chạy `python src/preprocess.py` không lỗi; tạo ra `data/processed/train.arff`, `data/processed/test.arff` không còn giá trị khuyết, không còn 3 cột Zone gốc hay cột `Datetime`, và `outputs/metadata.json` chứa giá trị ngưỡng P75 hợp lệ.

- [x] **T007** `[US1]` Viết bước nạp và làm sạch dữ liệu trong `src/preprocess.py` (proposed): đọc `data/raw/powerconsumption.csv`, kiểm tra/xử lý giá trị khuyết và dòng trùng lặp, tạo cột `Total_Power_Consumption = PowerConsumption_Zone1 + PowerConsumption_Zone2 + PowerConsumption_Zone3`, và xóa 3 cột Zone gốc
- [x] **T008** `[US1]` Bổ sung bước tạo đặc trưng và chia tập dữ liệu trong `src/preprocess.py` (proposed): gọi `extract_time_features` từ `src/features.py`, xóa cột `Datetime` gốc, chia Train/Test 80/20 với `RANDOM_SEED = 42`, xuất ra `data/processed/train.csv`, `data/processed/test.csv`, `data/processed/train.arff`, `data/processed/test.arff` (proposed)
- [x] **T009** `[P]` `[US1]` Tính ngưỡng phân vị 75% (`high_load_threshold`) của `Total_Power_Consumption` cùng giá trị `min`/`max`/`median` của 5 biến khí tượng trên tập `train` và lưu vào `outputs/metadata.json` (proposed)
- [x] **T010** `[P]` `[US1]` Xuất thống kê mô tả ngắn gọn sau tiền xử lý (số dòng gốc, số dòng sạch, số dòng train/test, danh sách cột cuối cùng) ra `outputs/data_summary.json` (proposed)

### Phase 4: US2 (P2) — Huấn luyện, so sánh 3 mô hình & chọn mô hình tốt nhất

* **Goal:** Huấn luyện công bằng 3 mô hình (`LinearRegression`, `M5P`, `RandomForest`) trên cùng cặp `train.arff`/`test.arff`, tổng hợp bảng chỉ số đánh giá và chọn ra mô hình tốt nhất.
* **Done when:** Chạy `python src/train_compare.py` hoàn tất cả 3 mô hình; `outputs/model_comparison.csv` có đủ 3 dòng với `Correlation`, `MAE`, `RMSE`; `models/best_model.model` và `outputs/best_model_info.json` được tạo thành công.

- [x] **T011** `[P]` `[US2]` Viết hàm huấn luyện và đánh giá `weka.classifiers.functions.LinearRegression` trong `src/train_linear.py` (proposed) trên `train.arff`/`test.arff`, lưu mô hình vào `models/linear_regression.model` và log kết quả vào `outputs/linear_regression_eval.txt` (proposed)
- [x] **T012** `[P]` `[US2]` Viết hàm huấn luyện và đánh giá `weka.classifiers.trees.M5P` trong `src/train_m5p.py` (proposed) trên `train.arff`/`test.arff`, lưu mô hình vào `models/m5p.model` và log kết quả vào `outputs/m5p_eval.txt` (proposed)
- [x] **T013** `[P]` `[US2]` Viết hàm huấn luyện và đánh giá `weka.classifiers.trees.RandomForest` trong `src/train_rf.py` (proposed) trên `train.arff`/`test.arff`, lưu mô hình vào `models/random_forest.model` và log kết quả vào `outputs/random_forest_eval.txt` (proposed)
- [x] **T014** `[US2]` Tạo script điều phối `src/train_compare.py` (proposed): chạy 3 script huấn luyện, trích xuất `Correlation coefficient`, `MAE`, `RMSE` từ output Weka, xuất bảng so sánh ra `outputs/model_comparison.csv` (proposed), chọn mô hình có `RMSE` thấp nhất để sao chép thành `models/best_model.model` (proposed) và ghi thông tin mô hình thắng cuộc vào `outputs/best_model_info.json` (proposed)

### Phase 5: US3 (P3) — Xây dựng web đơn giản tích hợp mô hình tốt nhất

* **Goal:** Cung cấp giao diện web Streamlit cho người dùng nhập/chọn thời gian và 5 thông số khí tượng, bấm nút "Dự đoán" để xem tổng công suất dự đoán và cảnh báo thời điểm tiêu thụ điện cao.
* **Done when:** Chạy `streamlit run app.py` mở được giao diện web không lỗi; nhập 4 kịch bản mẫu khác nhau (rạng sáng vs giờ cao điểm tối, nhiệt độ thấp vs cao) và bấm "Dự đoán" đều trả về giá trị công suất hợp lý cùng nhãn cảnh báo tương ứng.

- [x] **T015** `[US3]` Xây dựng module suy luận `src/predict.py` (proposed): nhận giá trị thời gian và 5 thông số khí tượng, dùng `src/features.py` tạo file ARFF tạm 1 dòng (biến mục tiêu đặt `?`), gọi `java -cp libs/weka.jar` với `models/best_model.model` để lấy giá trị dự đoán `Total_Power_Consumption`, đối chiếu với `high_load_threshold` trong `outputs/metadata.json` để trả về cả số công suất và nhãn (`Tiêu thụ điện cao` / `Mức tiêu thụ bình thường`)
- [x] **T016** `[US3]` Xây dựng giao diện web `app.py` (proposed) bằng Streamlit: form chọn ngày/giờ (hoặc Tháng, Thứ, Giờ, Phút) + 5 ô nhập số cho `Temperature`, `Humidity`, `WindSpeed`, `GeneralDiffuseFlows`, `DiffuseFlows` (hiển thị giá trị mặc định = median và khoảng min–max từ `outputs/metadata.json`), nút **"Dự đoán"**, khu vực hiển thị tổng công suất dự đoán + cảnh báo màu trực quan, và một bảng nhỏ hiển thị kết quả so sánh 3 mô hình từ `outputs/model_comparison.csv`
- [x] **T017** `[US3]` Kiểm thử đầu cuối `src/predict.py` và `app.py` với 4 kịch bản thực tế (03:00 sáng mát mẻ, 12:00 trưa nắng nóng, 20:00 tối giờ cao điểm, cuối tuần) để xác nhận không lỗi nhập liệu và kết quả biến thiên đúng quy luật

### Phase 6: Polish

- [x] **T018** `[P]` Viết hướng dẫn chạy nhanh trong `README.md` (proposed) gồm các lệnh cài đặt, chạy tiền xử lý, chạy so sánh 3 mô hình và khởi động web Streamlit
- [x] **T019** `[P]` Chạy kiểm tra lại toàn bộ chuỗi lệnh (`preprocess.py` → `train_compare.py` → `streamlit run app.py`), xóa các file tạm không cần thiết và đảm bảo mọi file kết quả trong `outputs/` và `models/` đều sạch, sẵn sàng dùng cho bước viết báo cáo sau này

---

## Dependencies

* **Thứ tự các Phase:** `Phase 1 (Setup)` → `Phase 2 (Foundational)` → `Phase 3 (US1)` → `Phase 4 (US2)` → `Phase 5 (US3)` → `Phase 6 (Polish)`.
* **Phụ thuộc giữa các Story:**
  * `US2` phụ thuộc `US1` (cần `data/processed/train.arff` và `test.arff`).
  * `US3` phụ thuộc `US1` (cần `outputs/metadata.json`) và `US2` (cần `models/best_model.model` và `outputs/model_comparison.csv`).

---

## Parallel Opportunities

* **Setup:** `T002`, `T003`, `T004` chạy song song sau khi `T001` tạo xong thư mục.
* **US1:** `T009` (`outputs/metadata.json`) và `T010` (`outputs/data_summary.json`) chạy song song sau khi `T008` xuất xong tập dữ liệu đã chia.
* **US2:** `T011` (Linear Regression), `T012` (M5P) và `T013` (Random Forest) chạy song song trên 3 file script và 3 file model độc lập, rồi hội tụ tại `T014`.
* **Polish:** `T018` (`README.md`) và `T019` (kiểm tra tổng thể) có thể thực hiện song song sau `T017`.

---

## Suggested MVP

* **Mốc 1 (ML Draft — ~1–1.5 giờ):** Hoàn thành `Setup` + `Foundational` + `US1` + `US2` để có ngay dữ liệu sạch, bảng so sánh số liệu 3 mô hình và file mô hình tốt nhất.
* **Mốc 2 (Full Technical Draft — thêm ~1 giờ):** Tiếp tục `US3` + `Polish` để có web Streamlit chạy được trên máy và hoàn thành trọn vẹn 3 yêu cầu kỹ thuật của bài tập nhóm.

---

## Summary

| Hạng mục | Số lượng task | Yêu cầu bài tập nhóm được đáp ứng |
| :--- | :---: | :--- |
| **Phase 1: Setup** | 4 (`T001`–`T004`) | Chuẩn bị môi trường Python/Java/Weka và tải tập dữ liệu Kaggle |
| **Phase 2: Foundational** | 2 (`T005`–`T006`) | Chuẩn hóa cấu hình cột đặc trưng và logic chuyển đổi dùng chung |
| **Phase 3: US1 (P1)** | 4 (`T007`–`T010`) | Tìm và xử lý tập dữ liệu; tạo biến mục tiêu tổng công suất & ngưỡng tiêu thụ cao |
| **Phase 4: US2 (P2)** | 4 (`T011`–`T014`) | Huấn luyện & so sánh 3 mô hình (Linear Regression, M5P, Random Forest), chọn mô hình tốt nhất |
| **Phase 5: US3 (P3)** | 3 (`T015`–`T017`) | Xây dựng web đơn giản tích hợp mô hình (nhập thuộc tính đầu vào, bấm dự đoán, xuất kết quả) |
| **Phase 6: Polish** | 2 (`T018`–`T019`) | Kiểm thử chuỗi đầu cuối và tài liệu hướng dẫn chạy |
| **Tổng cộng** | **19 tasks** | **Đầy đủ 100% phần kỹ thuật theo yêu cầu bài tập nhóm (chưa gồm báo cáo)** |
