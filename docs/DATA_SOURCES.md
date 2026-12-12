# Nguồn dữ liệu và phạm vi nhãn

## Xoài

- Bộ: Spoiled and fresh fruit inspection dataset.
- Tác giả: Cesar Giovany Pachon Suescun; Javier Orlando Pinzón Arenas; Robinson Jiménez-Moreno (2020).
- DOI: https://doi.org/10.17632/6ps7gtp2wg.1
- Trang: https://data.mendeley.com/datasets/6ps7gtp2wg/1
- Giấy phép: CC BY 4.0 — https://creativecommons.org/licenses/by/4.0/
- Lấy ảnh gốc ở `F_Mango` (1000) và `S_Mango` (1000).
- Mapping: F_Mango → mango/fresh; S_Mango → mango/rotten. `rotten` ở ứng dụng được diễn đạt là hỏng, tương ứng nhãn spoiled của nguồn, không xác định tác nhân bệnh.
- Nguồn mô tả có thay đổi nền, góc và ánh sáng; ảnh cùng quả/phiên chụp cần được gom khi chia tập. File ID không tự chứng minh ảnh thuộc quả độc lập.

## Thanh long

- Bộ: DragonFruit-MultiOrgan Dataset.
- Tác giả: MD. FAHIZ SIDDIKUR PRANTO; Anamika Dhar; Rokonozzaman Ayon (2026).
- DOI: https://doi.org/10.17632/kpsywfwkrf.1
- Trang: https://data.mendeley.com/datasets/kpsywfwkrf/1
- Giấy phép: CC BY 4.0 — https://creativecommons.org/licenses/by/4.0/
- Lấy `Dragon Fruit/Fruit/Healthy_fruit` (650) và `Dragon Fruit/Fruit/Black_Rot` (675).
- Mapping: Healthy_fruit → dragon_fruit/fresh; Black_Rot → dragon_fruit/rotten.
- Bỏ nhánh Balanced, Fungi và toàn bộ Stem/Leaf để giữ phạm vi rõ ràng.
- Giới hạn: quả trên cây và thối đen không đại diện mọi dạng hỏng sau thu hoạch. Cần ảnh bổ sung khi đánh giá sử dụng thực tế.

## Dữ liệu ba loại cũ

Ảnh trong repo do người dùng cung cấp được giữ nguồn `user-repository-legacy`. Ghép loại quả và chất lượng bằng SHA-256 giữa hai thư mục, không ghép bằng tên file. Các file không có nhãn chất lượng phù hợp không tự gán nhãn.
Trước công bố bộ dữ liệu tổng hợp cần rà soát nguồn/giấy phép gốc của nhóm legacy; không tự tuyên bố các ảnh này thuộc CC BY.

## Những thay đổi do dự án thực hiện

Chọn các nhóm ảnh nêu trên, ánh xạ nhãn thành hai chất lượng, bỏ trùng byte, tạo nhóm ảnh gần trùng tạm thời và resize/tăng cường khi train. Giữ metadata tác giả, giấy phép, URL và checksum nguồn tải trong `datasets/sources`.
Các tác giả bộ dữ liệu không được diễn đạt là chứng thực hệ thống này.

FruityHub chỉ là nguồn đã khảo sát, không dùng cho đợt tải hiện tại vì nhãn damaged/severely damaged và các frame video cần xem xét riêng.
