# Kết quả huấn luyện thăm dò năm loại — v1

Run: https://github.com/phuongnguyen240805/Fruit_Quality_Classifier_AI_API/actions/runs/48957440377
Commit huấn luyện: e1128e69e72cb61e4b5a199982345b5359bea93f

Hai mô hình MobileNetV2 đã huấn luyện 5 epoch với backbone đóng băng. Cả hai đã được nạp lại và chạy suy luận/Grad-CAM cho một ảnh validation của từng loại. Metadata/checksum và báo cáo được lưu trong thư mục này.

| Mô hình | Validation | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Loại quả (5 lớp) | 372 | 99,46% | 97,95% |
| Chất lượng (2 lớp) | 372 | 98,39% | 98,38% |

Recall mẫu hỏng theo loại:

| Loại | Số mẫu hỏng validation | Nhận đúng | Recall |
|---|---:|---:|---:|
| Táo | 7 | 5 | 71,43% |
| Chuối | 8 | 8 | 100% |
| Cam | 7 | 5 | 71,43% |
| Xoài | 134 | 134 | 100% |
| Thanh long | 41 | 40 | 97,56% |

## Giới hạn kết luận

- Đây là validation trên nhóm ảnh tạm thời theo perceptual hash, chưa xác minh độc lập từng quả/phiên chụp. Không dùng các số này để khẳng định accuracy ngoài thực tế.
- Dữ liệu mất cân bằng: validation có 237 ảnh xoài nhưng chỉ 19 ảnh táo và 20 ảnh cam. Accuracy tổng không thay thế kết quả từng loại.
- Thanh long thối đen trên cây khác ảnh sau thu hoạch. Xoài có nhiều góc chụp gần giống nhau. Cần đánh giá trên ảnh chụp độc lập trước khi triển khai sử dụng thực tế.
- Mẫu hỏng táo/cam ít và recall còn thấp. Mô hình vẫn yêu cầu người kiểm tra xác nhận mọi mẫu.
- Chưa dùng tập test để ra quyết định mô hình. Không công bố test score độc lập khi nhóm vật lý chưa được kiểm tra.

## Chạy thử bằng artifact đã xác minh

**Trọng số v1 hiện đã được commit vào `models/candidate-v1`**, clone repo là có sẵn và được chọn mặc định. Không cần tải artifact hoặc chạy installer. Artifact cũ chỉ là bản lưu có thời hạn; khi cần phục hồi ZIP vào thư mục mới có thể dùng:

```
python -m training.install_candidate path/to/five-fruit-candidates.zip
```

Công cụ kiểm tra SHA-256 artifact và từng model, chỉ ghi các file được cho phép vào `models/candidate-v1`. Không ghi đè thư mục cũ hoặc đổi mô hình mặc định.

SHA-256 artifact:
`8216dfffc638efc38b29723538e8926f5a8e2f4331a265fb656340e0a533c93d`

Với bản workspace hiện tại, hai model đã được cài tại `models/candidate-v1`. Để bật trong môi trường demo Docker, dùng compose override được cung cấp. Giao diện web tự đọc phạm vi năm loại từ API; vẫn lưu phiên bản và bắt buộc xác nhận.

ZIP artifact không được commit; hai trọng số đã xác minh cùng metadata và metrics được commit trực tiếp vào Git. Pipeline và nguồn dữ liệu có thể tái lập; khi train lại phải có phiên bản/checksum mới và không dùng installer khóa checksum v1 cho artifact khác.
