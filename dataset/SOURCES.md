# Nguồn dữ liệu

| Nguồn | Loại | Giấy phép | Số ảnh | Dùng cho |
|---|---|---|---|---|
| Beans, AI-Lab-Makerere/beans, https://huggingface.co/datasets/AI-Lab-Makerere/beans | Tải về | MIT | 1295 | train 1034, val 133, test 128 (chia sẵn của tác giả) |

Theo lớp (train/val/test): angular_leaf_spot 345/44/43, bean_rust 348/45/43, healthy 341/44/42.

Tải lại: `python scripts/download_data.py` (ra `dataset/beans/<split>/<lớp>/`).

Không có ảnh tự thu thập: thử iNaturalist và Wikimedia Commons nhưng không có lá bệnh dùng được.

Chia tập: `dataset/splits.csv` (file, class, split, md5), tạo bằng `python scripts/make_splits.py`. Không có md5 nào xuất hiện ở hai tập.
