# Chẩn đoán bệnh lá đậu

## 1. Ý tưởng
App nhận ảnh một lá đậu chụp ngoài ruộng và cho biết lá khỏe, bị đốm góc (angular leaf spot) hay bị gỉ sắt (bean rust). Người dùng là nông dân trồng đậu. Bài toán là phân loại ảnh 3 lớp.

Chỉ số mục tiêu là macro-F1 từ 0.85 trở lên trên tập test không dùng khi chọn mô hình. Hai bệnh cần cách xử lý khác nhau, nên một lớp tệ không được che đi. Macro-F1 lấy trung bình F1 của từng lớp nên phản ánh điều đó, còn accuracy có thể che mất.

## 2. Dữ liệu (data card)
Nguồn: Beans (AI-Lab-Makerere/beans) trên Hugging Face, giấy phép MIT. Gồm 1295 ảnh lá đậu chụp ngoài ruộng ở Uganda, 3 lớp: angular_leaf_spot, bean_rust, healthy. Toàn bộ là dữ liệu tải về, nguồn và lệnh tải lại nằm trong `dataset/SOURCES.md` và `scripts/download_data.py`.

| Tập | angular_leaf_spot | bean_rust | healthy | Tổng |
|---|---|---|---|---|
| train | 345 | 348 | 341 | 1034 |
| val | 44 | 45 | 44 | 133 |
| test | 43 | 43 | 42 | 128 |

Không có ảnh tự thu thập. Không có điều kiện chụp hai bệnh này ngoài ruộng, còn ảnh CC trên iNaturalist và Wikimedia Commons chủ yếu là hoa, quả, hạt, không có lá bệnh rõ ràng nên bị loại. Phần tự làm gồm chia dữ liệu, kiểm tra trùng lặp và rà nhãn test.

Nhãn do tác giả Beans gán và không được gán lại. Dữ liệu không có ảnh người.

Cách chia giữ nguyên của tác giả, danh sách từng ảnh nằm ở `dataset/splits.csv` (tạo bằng `scripts/make_splits.py`). 

## 3. Model và train
Bài cá nhân. Mô hình là ResNet18 của torchvision với trọng số pretrained ImageNet (`ResNet18_Weights.DEFAULT`), dùng lại nguyên trạng. Phần tự làm là thay lớp cuối bằng 3 đầu ra và fine-tune toàn bộ trên Beans. Code train, eval và app nằm trong `src/`. ResNet18 được chọn vì nhỏ, đủ cho 1034 ảnh train và chạy nhanh trên laptop.

| Mục | Giá trị |
|---|---|
| Ảnh | resize 224x224 |
| Augmentation | random crop, lật ngang và dọc, đổi nhẹ độ sáng và màu |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-4, cosine schedule |
| Batch, epoch, seed | 32, 10, 0 |
| Máy, thời gian | RTX 4060 laptop, khoảng 1 phút |

Augmentation được dùng vì ảnh ngoài ruộng khác nhau nhiều về ánh sáng và góc chụp. Epoch được chọn là epoch có macro-F1 cao nhất trên val (133 ảnh): epoch 9, val macro-F1 = 0.9925. Log: `docs/train-log.csv`. Code: `src/train.py`. Trọng số: `models/final.pt`.

## 4. Đo trung thực
Kết quả test: Macro-F1 = 0.9690

Đo một lần trên 128 ảnh test sau khi mô hình đã chốt. Accuracy = 0.9688, có 4 lỗi. Không dùng ngưỡng khi đo, mỗi ảnh lấy lớp có xác suất cao nhất. Mục tiêu 0.85 đạt. Log: `docs/test-metrics.txt`. Ảnh lỗi: `docs/errors/`.

Giới hạn: test chỉ có 128 ảnh nên một lỗi thêm hoặc bớt làm macro-F1 đổi khoảng 0.8 điểm. Test cùng nguồn với train (cùng nhóm tác giả, cùng vùng) nên con số này chưa cho biết kết quả với ảnh từ ruộng hay điện thoại khác.

Cả 4 lỗi:

| Ảnh | Thật | Đoán | Xác suất | Nhận xét |
|---|---|---|---|---|
| test_0006 | đốm góc | gỉ sắt | 0.86 | Nhiều đốm nâu nhỏ. Hai bệnh trông gần giống nhau khi đốm còn nhỏ. |
| test_0037 | đốm góc | gỉ sắt | 0.99 | Vài đốm nhỏ có quầng vàng. Mô hình rất tự tin nhưng sai. |
| test_0050 | gỉ sắt | đốm góc | 0.89 | Đốm nâu có vòng nhạt, giống kiểu đốm của bệnh còn lại. |
| test_0115 | khỏe | đốm góc | 0.60 | Vài chấm nâu nhỏ. Có thể là lá bệnh rất nhẹ mà nhãn ghi là khỏe. |

![test_0006](docs/errors/test_0006.jpg) ![test_0037](docs/errors/test_0037.jpg) ![test_0050](docs/errors/test_0050.jpg) ![test_0115](docs/errors/test_0115.jpg)

Ba trong bốn lỗi là nhầm giữa hai bệnh khi triệu chứng còn nhẹ. Kết quả của app chỉ nên xem là gợi ý, không phải chẩn đoán chắc chắn.

## 5. App
App Gradio (`src/app.py`). Người dùng tải lên một ảnh lá đậu, app trả về xác suất của ba lớp và một kết luận kèm lời khuyên ngắn cho từng bệnh (bỏ lá bệnh, giữ ruộng thoáng, hỏi cán bộ khuyến nông).

Nếu xác suất cao nhất dưới 0.70, app không nêu tên bệnh mà yêu cầu chụp lại hoặc nhờ cán bộ khuyến nông xem. Ngưỡng 0.70 được đặt tay làm quy tắc an toàn, không chọn trên val và không dùng khi đo ở mục 4. Trên test, ngưỡng này chặn được 1 trong 4 lỗi (`test_0115`), vì ba lỗi còn lại có xác suất cao.

Demo: docs/demo/ (kết quả của app trên ba ảnh test: `angular_leaf_spot.png`, `bean_rust.png`, `healthy.png`, tạo bằng `src/make_demo.py`).

## 6. Thử nghiệm thêm (tuỳ chọn)
Mô hình chính được so sánh với ba biến thể. Mỗi biến thể được chốt trên val (epoch, hoặc bộ câu mô tả với CLIP) rồi đo test một lần trên cùng 128 ảnh. Mô hình chính vẫn được chọn theo val, không theo test. Log: `docs/exp/results.txt`, `docs/exp/noaug-log.csv`, `docs/exp/frozen-log.csv`. Code: `src/experiments.py`, `src/train.py --name noaug --no-aug` và `--name frozen --freeze`.

| Biến thể | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|
| Chính: có augmentation, fine-tune toàn bộ | 0.9925 | 0.9690 | 0.9688 |
| Không augmentation | 0.9699 | 0.9612 | 0.9609 |
| Đóng băng backbone, chỉ train lớp cuối | 0.8809 | 0.8342 | 0.8359 |
| Zero-shot CLIP ViT-B/32 (không train) | 0.2430 | 0.2204 | 0.3203 |

Augmentation giúp một chút trên val (0.9925 so với 0.9699), nhưng trên test chênh khoảng 0.8 điểm, tương đương một lỗi, nên kết luận yếu.

Fine-tune toàn bộ là cần thiết. Chỉ train lớp cuối thì test giảm còn 0.83, nên đặc trưng ImageNet có sẵn chưa đủ để phân biệt hai bệnh. Ở biến thể này, thống kê BatchNorm vẫn được cập nhật khi train.

Zero-shot CLIP gần như ngẫu nhiên (accuracy 0.32 với 3 lớp). Đã thử hai bộ câu mô tả, chọn bộ tốt hơn trên val và cả hai đều kém. Với hai bộ câu này CLIP không phân biệt được các bệnh lá đậu. Chưa thử cách viết câu mô tả khác, nên đây không phải giới hạn tuyệt đối của zero-shot.

## 7. Hạn chế và bước tiếp
Dữ liệu chỉ có lá đậu chụp gần ở Uganda, mỗi ảnh một lá. App có thể sai với ảnh cả cánh đồng, ảnh thiếu sáng, giống đậu khác, hoặc lá bị bệnh khác và sâu hại, vì mô hình chỉ biết ba lớp và luôn chọn một trong ba. Chưa đo trên ảnh nào ngoài Beans nên chưa biết mức giảm điểm ngoài đời. Mô hình cũng dễ nhầm hai bệnh khi triệu chứng nhẹ.

Nếu có thêm một tuần:
- Thu ảnh thật từ nhiều ruộng và nhiều điện thoại để làm test độc lập.
- Thêm lớp "không phải lá đậu hoặc bệnh khác".
- Chọn ngưỡng 0.70 dựa trên val thay vì đặt tay.
- Nhờ chuyên gia xem lại các nhãn nhẹ như `test_0115`.

## 8. Cách chạy lại
```sh
pip install -r requirements.txt
python scripts/download_data.py   # tải Beans về dataset/beans/
python scripts/make_splits.py     # dataset/splits.csv và ảnh rà nhãn test
python src/train.py               # docs/train-log.csv, models/final.pt
python src/evaluate.py            # docs/test-metrics.txt, docs/errors/
python src/make_demo.py           # docs/demo/
python src/train.py --name noaug --no-aug && python src/train.py --name frozen --freeze
python src/experiments.py         # mục 6, docs/exp/results.txt
python src/app.py                 # mở http://127.0.0.1:7860
```
Dữ liệu ở `dataset/beans/<train|validation|test>/<lớp>/`. Trọng số ở `models/final.pt` (khoảng 43 MB, nằm trong repo). Khi đo không dùng ngưỡng. Ngưỡng 0.70 của app nằm trong `src/predict.py`.
