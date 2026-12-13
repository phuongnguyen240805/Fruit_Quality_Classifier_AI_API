# Fruit Quality Classifier — AI API và huấn luyện năm loại

Nhánh sử dụng: `main`.
Mục tiêu: `apple`, `banana`, `orange`, `mango`, `dragon_fruit`, cùng phân loại chất lượng `fresh`/`rotten`.

**Mặc định đã đóng gói mô hình năm loại** tại `models/candidate-v1`: clone repo là có hai file `.keras`, metadata nhãn và checksum (tổng khoảng 19 MB, không cần Git LFS). Docker và Python dùng bộ này mặc định. Mọi kết quả cần người kiểm tra xác nhận. Không gán nhãn hoặc phần trăm theo tên file, màu ảnh hay lựa chọn của người dùng.

## Runtime

Python 3.10–3.11, TensorFlow 2.16.2, `tf-keras==2.16.0`. Keras 2 được chọn trước khi import TensorFlow để tương thích mô hình H5 cũ. Theo hướng dẫn chính thức: https://blog.tensorflow.org/2024/03/whats-new-in-tensorflow-216.html

```
python -m venv .venv
# Activate your virtual environment
pip install -r requirements-training.txt
python app.py
```

Hoặc `docker compose up --build` cho riêng API. Production dùng gunicorn một worker, hai thread, debug tắt; inference/Grad-CAM được serialize để giới hạn sử dụng tài nguyên.
Compose trong repo web đã nối cả web/MySQL/AI.

## Hợp đồng API

- `GET /api/health`: trạng thái nạp mô hình, nhãn thực tế, nhãn chất lượng hỗ trợ, phiên bản và yêu cầu review. Trả 503 nếu không nạp được mô hình.
- `POST /api/predict`: multipart `file`, tùy chọn `crop_type` là loại dự kiến. Không dùng tên file để chọn nhãn, không ép đầu ra theo crop_type.
- Ảnh JPEG/PNG/WEBP, tối đa 10 MB và giới hạn pixel để tránh ảnh giải nén quá lớn.
- `422`: ảnh/loại yêu cầu không hợp lệ. `413`: quá dung lượng. `503`: suy luận không sẵn sàng.
- Các trường thêm: `model_versions`, `supported_fruits`, `review_required`, `review_reasons`, `heatmap_target`.
- Grad-CAM giải thích lớp chất lượng được dự đoán; sigmoid dùng score hoặc phần bù theo mapping metadata.

`MODEL_CONFIG` trỏ tới JSON có hai mục `fruit` và `quality`, mỗi mục có path/version/labels/input_size/preprocessing/review_required. Xem `models/legacy.json`.
Mô hình mới nhúng phép chuẩn hóa MobileNet vào graph và nhận RGB 0–255. Các nhãn/lớp đầu ra phải khớp metadata. Đường dẫn model tính từ thư mục config.

## Nguồn dữ liệu Internet

Xem `docs/DATA_SOURCES.md` để biết giấy phép, tác giả và mapping nhãn. Tải lại có checksum:

```
python -m training.fetch_public
python -m training.curate
```

Ảnh/metadata tải về nằm ở `datasets/` (không commit ảnh vào Git). Công cụ giữ ảnh gốc, bỏ bản balanced/augmentation và không lấy ảnh lá/cành.
`candidate-manifest.csv` và contact sheet là dữ liệu cần kiểm tra, không phải chứng nhận nhóm quả đã được xác minh. Perceptual hash chỉ hỗ trợ tìm ảnh gần trùng; cùng quả chụp khác góc vẫn có thể bị tách nhóm.

## Quy trình dữ liệu

1. Kiểm tra contact sheet, nhãn và file không phù hợp.
2. Sửa `group_id` để ảnh cùng quả/phiên chụp cùng nhóm; ghi `group_method=human_reviewed` khi đã kiểm tra thực sự. Không đổi trạng thái này chỉ để vượt kiểm tra.
3. Giữ nguồn dữ liệu, mapping nhãn và checksum.
4. Chia tập một lần, cố định trước huấn luyện:

```
python -m training.manifest datasets/candidate-manifest.csv --split --output datasets/experiment.csv
python -m training.manifest datasets/experiment.csv
```

Mặc định cần đủ năm loại × hai chất lượng trong cả train/val/test. Ảnh trùng byte, nhóm đi qua nhiều tập hoặc thiếu nhãn sẽ làm audit thất bại. Tăng cường ảnh chỉ áp dụng train.

## Huấn luyện và đánh giá

```
python -m training.run train --manifest datasets/experiment.csv --task fruit --output runs/experiment-01 --version fruit-5-v1
python -m training.run train --manifest datasets/experiment.csv --task quality --output runs/experiment-01 --version quality-5-v1
python -m training.run evaluate --manifest datasets/experiment.csv --task fruit --output runs/experiment-01 --version fruit-5-v1 --model runs/experiment-01/fruit.keras --split val
python -m training.run evaluate --manifest datasets/experiment.csv --task quality --output runs/experiment-01 --version quality-5-v1 --model runs/experiment-01/quality.keras --split val
```

Sau khi chốt cấu hình bằng validation, chạy lệnh evaluate tương ứng với `--split test`. Không dùng test để tiếp tục lựa chọn mô hình rồi gọi đó là đánh giá độc lập.
Đầu ra: `.keras`, metadata nhãn/preprocessing, lịch sử train, SHA-256 mô hình/manifest, confusion matrix, precision/recall/F1, kết quả chất lượng theo từng loại và thời gian gồm I/O.

Nếu chủ động chạy thí nghiệm sơ bộ với nhóm hash chưa được xác minh, phải thêm `--allow-provisional-groups` vào train/evaluate. Báo cáo lưu cờ provisional; không trình bày số đo này như kiểm tra độc lập theo quả vật lý. Mô hình ứng viên vẫn bắt buộc review.

Không có script nào tự bật xoài/thanh long hoặc sửa cấu hình legacy sau khi train. Chỉ tạo config phục vụ mới sau khi kiểm tra đủ hai mô hình và báo cáo đánh giá; khai báo path tương đối chính xác và giữ `review_required=true`.

## Kiểm thử

```
python -m unittest discover -s tests -v
python -m unittest discover -s integration -v
```

Nhóm tests kiểm tra hợp đồng/dữ liệu và HTTP với inference stub. Nhóm integration dùng TensorFlow và H5 thật, kiểm tra khả năng chạy, không chứng minh accuracy.
CI chạy cả hai nhóm trên Linux. Trên máy Windows hiện tại, Application Control chặn TensorFlow native DLL; không có kết quả train hoặc kiểm thử suy luận local được công bố.

Notebook cũ giữ làm tài liệu tham khảo, không dùng làm pipeline train mới do đường dẫn và tiền xử lý không nhất quán.
## Thí nghiệm trên GitHub Actions

Workflow `Five-fruit exploratory training` tải lại dữ liệu công khai, giữ checksum, lọc trùng, chia nhóm tạm thời và train hai mô hình ứng viên năm loại. Chạy tự động khi cập nhật chính file workflow trên nhánh triển khai; có thể chạy thủ công sau khi workflow có trên default branch.

Đây là thí nghiệm thăm dò: giữ `review_required=true`, đánh giá validation, lưu cờ `provisional_groups=true`, chưa chạy test độc lập hoặc thay cấu hình phục vụ. Nhóm gần trùng và mẫu thối đen trên cây cần được xem xét trước khi kết luận khả năng áp dụng sau thu hoạch.

Artifact giữ 14 ngày gồm hai model, metadata, lịch sử, metrics và bằng chứng dữ liệu. Ảnh gốc tải lại từ nguồn, không commit vào Git.

Training CI and Docker use Python 3.11: Keras 2.16 random seed initialization uses an integer-valued float that Python 3.12 rejects. Python 3.12 is used only for the dependency-free local checks.

## Kết quả ứng viên đã huấn luyện

Hai mô hình ứng viên năm loại đã train và qua kiểm thử suy luận/Grad-CAM trên Linux. Xem `reports/exploratory-v1/README.md` và JSON metrics để biết kết quả từng loại, hạn chế nhóm ảnh và checksum.

Mô hình v1 đã có trong Git, không cần cài artifact. Installer chỉ dành cho phục hồi v1 vào thư mục mới. Chạy API riêng:

```
docker compose -f docker-compose.yml -f docker-compose.candidate.yml up --build -d
```

Chế độ này bật mô hình thăm dò có yêu cầu xác nhận; Override vẫn được giữ cho lệnh cũ; mặc định hiện đã dùng `models/candidate-v1/candidate.json`.


## Trọng số trong Git

Chỉ hai model v1 đã kiểm tra checksum được theo dõi tại models/candidate-v1. Model huấn luyện mới vẫn bị .gitignore loại trừ. Hai model v1 được huấn luyện từ dữ liệu có nguồn/giấy phép ghi trong docs/DATA_SOURCES.md; giữ review_required=true và các báo cáo giới hạn dữ liệu. Muốn dùng H5 cũ, đặt MODEL_CONFIG=/app/models/legacy.json trong container (hoặc đường dẫn tương ứng khi chạy Python).
