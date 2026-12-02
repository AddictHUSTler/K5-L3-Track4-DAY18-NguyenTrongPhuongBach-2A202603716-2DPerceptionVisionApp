# <Tên app của bạn>

> Xoá các dòng trích dẫn (>) hướng dẫn khi viết xong. `python verify.py` kiểm tra đủ 8 mục dưới đây. Giữ cả tiêu đề mục 6, kể cả khi bạn không thử thêm gì.

## 1. Ý tưởng
> App làm gì, cho ai, ở đâu? Con số nào trên dữ liệu chưa thấy cho biết app dùng được (ví dụ: recall ≥ 0.8)?

## 2. Dữ liệu (data card)
> Nguồn: chụp/quay ở đâu, khi nào; bao nhiêu ảnh, từ bao nhiêu nguồn. Phần nào tự làm, phần nào tải về? Gán nhãn bằng gì (tay, auto-label + sửa...),
> mất bao lâu, soát thế nào. Chia train / val / test ra sao, vì sao không rò rỉ. License, riêng tư (đồng ý, làm mờ).

## 3. Model và train
> Bài toán, framework, model. Cấu hình chính và lý do chọn. Train ở đâu, mất bao lâu. Log ở đâu.

## 4. Đo trung thực
> Số trên test tách riêng (metric nào, ở ngưỡng nào, bao nhiêu ảnh; mAP thì ghi rõ mAP50 hay mAP50-95; đường dẫn tới log). Ít nhất 3 ví dụ model sai, kèm ảnh và giải thích.
> Con số này đáng tin đến đâu?

## 5. App
> App làm gì với kết quả của model (đếm, cảnh báo, đo...)? Demo: ảnh/GIF/video trong docs/, hoặc link.

## 6. Thử nghiệm thêm (tuỳ chọn)
> Bạn đã thử thay đổi gì? So sánh công bằng (cùng val, test chỉ đo cho model cuối)? Kết quả, kể cả khi không tốt hơn.

## 7. Hạn chế và bước tiếp
> App sẽ hỏng ở đâu ngoài đời? Nếu có thêm một tuần, bạn làm gì?

## 8. Cách chạy lại
> Các lệnh cài đặt, train, đo và chạy app, đường dẫn tới weights, dataset (hoặc link).
