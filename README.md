# Dự báo tổng công suất tiêu thụ điện tại Tetouan, Morocco

Hệ thống dự báo tổng công suất tiêu thụ điện 3 khu vực (`Total_Power_Consumption = Zone1 + Zone2 + Zone3`) theo thời gian và điều kiện khí tượng, sử dụng bộ công cụ Weka 3.8.6 để huấn luyện và so sánh công bằng 3 mô hình hồi quy (`Linear Regression`, `M5P`, `Random Forest`) và tích hợp mô hình tốt nhất vào giao diện web Streamlit.

## Cấu trúc thư mục

```text
.
├── app.py                     # Giao diện web Streamlit
├── requirements.txt           # Thư viện Python
├── Task.md                    # Danh sách công việc và tiến độ
├── powerconsumption.csv.zip   # Tập dữ liệu gốc từ Kaggle
├── data/
│   ├── raw/                   # Dữ liệu CSV thô sau giải nén
│   └── processed/             # Tập train/test định dạng .csv và .arff
├── libs/
│   └── weka.jar               # Weka 3.8.6 JAR (tải khi cài đặt)
├── models/                    # Các file .model đã huấn luyện và best_model.model
├── outputs/                   # Bảng so sánh, log đánh giá và metadata.json
└── src/
    ├── config.py              # Cấu hình đường dẫn, đặc trưng, ngưỡng P75
    ├── features.py            # Trích xuất đặc trưng thời gian và xuất ARFF
    ├── weka_utils.py          # Tiện ích gọi Weka CLI và đọc kết quả test
    ├── preprocess.py          # Làm sạch, chia 80/20 và tính ngưỡng P75
    ├── train_linear.py        # Huấn luyện LinearRegression
    ├── train_m5p.py           # Huấn luyện M5P
    ├── train_rf.py            # Huấn luyện RandomForest
    ├── train_compare.py       # Chạy 3 mô hình, so sánh và lưu best_model.model
    └── predict.py             # Suy luận 1 mẫu qua best_model.model
```

## Cài đặt môi trường

Yêu cầu Python 3.10+ và Java (JDK 11+):

```bash
pip install -r requirements.txt
```

Tải Weka 3.8.6 vào `libs/weka.jar` và kiểm tra:

```bash
curl -fL "https://downloads.sourceforge.net/project/weka/weka-3-8/3.8.6/weka-3-8-6.zip" -o /tmp/weka-3-8-6.zip
python3 -c "import zipfile, shutil; z=zipfile.ZipFile('/tmp/weka-3-8-6.zip'); shutil.copyfileobj(z.open('weka-3-8-6/weka.jar'), open('libs/weka.jar','wb'))"
rm -f /tmp/weka-3-8-6.zip
java --add-opens=java.base/java.lang=ALL-UNNAMED -cp libs/weka.jar weka.core.Version
```

## Chạy toàn bộ pipeline

1. **Tiền xử lý dữ liệu và xác định ngưỡng tiêu thụ cao (P75 = `83,630.59 kW` trên tập train):**

```bash
python3 src/preprocess.py
```

2. **Huấn luyện và so sánh 3 mô hình trên tập kiểm thử (10.484 mẫu):**

```bash
python3 src/train_compare.py
```

3. **Kiểm thử suy luận qua CLI (4 kịch bản mẫu):**

```bash
python3 src/predict.py
```

4. **Khởi chạy ứng dụng web Streamlit:**

```bash
streamlit run app.py
```

## Kết quả so sánh 3 mô hình (tập kiểm thử, 20%)

| Mô hình | Correlation (`r`) | `R²` | `MAE` (kW) | `RMSE` (kW) | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Random Forest** | **0.9958** | **0.9915** | **1,067.74** | **1,578.97** | **Mô hình tốt nhất** |
| **M5P** | 0.9782 | 0.9565 | 1,455.01 | 3,562.78 | — |
| **Linear Regression** | 0.7973 | 0.6356 | 8,138.86 | 10,309.48 | — |
