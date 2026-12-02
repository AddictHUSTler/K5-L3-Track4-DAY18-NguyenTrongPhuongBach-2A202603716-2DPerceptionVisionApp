# Lab N18 · App thị giác của riêng bạn

**Đề bài, cả lab chỉ có một câu:** tự chuẩn bị một dataset, train một model trên dataset đó, rồi làm một app dùng
model ấy.

Chủ đề, bài toán, công nghệ, cách làm, hình thức app: **bạn chọn hết.** Không có đáp án đúng, không có độ chính xác
tối thiểu. Điểm nằm ở việc bạn làm thật, đo trung thực, và kể lại được.

![Năm thứ bắt buộc: dataset, model, đo, app, report](assets/journey.svg)

> **Hướng dẫn tương tác:** mở [`guide/index.html`](guide/index.html) trong trình duyệt (tải repo về, bấm đúp file).
> 23 trang, mỗi trang một việc: máy gợi ý ý tưởng, chia dữ liệu không rò rỉ, trò chơi soát nhãn, đường cong train,
> ngưỡng precision/recall, chống nhấp nháy cảnh báo, tự chấm theo rubric, checklist nộp bài.
>
> [![Trang đầu của hướng dẫn](assets/guide-cover.jpg)](guide/index.html)

## Năm thứ cần có khi nộp

| # | Cần có | Ý nghĩa |
|---|---|---|
| 1 | **Dataset của bạn** | Bạn tự thu thập hoặc tuyển chọn, rồi gán nhãn: ảnh điện thoại, video, screenshot, ảnh vẽ, ảnh tổng hợp... Được dựa trên dataset công khai nếu bạn thêm phần của mình, và ghi rõ phần nào tự làm, phần nào tải về, nguồn và license. |
| 2 | **Model bạn tự train hoặc fine-tune** trên dataset đó | Framework nào cũng được. Chỉ chạy model pretrained thì chưa đủ. |
| 3 | **Một phép đo trung thực** | Đo trên dữ liệu model chưa từng thấy khi train và khi chọn cấu hình. Có một con số, kèm vài ví dụ model sai. |
| 4 | **Một app dùng model, có demo** | Web, mobile, bot chat, CLI, game, Raspberry Pi, extension... Demo bằng GIF, video, ảnh hoặc link. |
| 5 | **`REPORT.md`** | Theo khung có sẵn, cộng hướng dẫn để người khác chạy lại được. |

## Mọi thứ khác là tự do

- **Bài toán:** classification, detection, segmentation, keypoint/pose, OCR, tracking, đếm, anomaly detection,
  depth... hoặc ghép vài bài với nhau.
- **Gán nhãn:** bằng tay, auto-label bằng model lớn (open-vocabulary detector, SAM), active learning, nhãn sinh
  từ dữ liệu synthetic...
- **Công cụ:** Ultralytics, torchvision, Hugging Face, timm, Detectron2, MMDetection, Keras, ONNX, Label Studio,
  CVAT, Roboflow... hoặc thứ bạn tự viết.
- **Chạy ở đâu:** Colab, Kaggle, laptop, máy lab.

Không có code mẫu bắt buộc. Trang *Công thức theo công cụ* trong hướng dẫn có điểm bắt đầu ngắn cho Ultralytics,
torchvision, Hugging Face, công cụ không code, và cách dùng model zero-shot để tạo nhãn nháp hoặc làm baseline.

## Vài ý tưởng để khởi động

| Bài toán | Ý tưởng |
|---|---|
| Classification | phân loại rác tái chế · món ăn căng tin → tính tiền · lá cây khoẻ / bệnh · bài viết tay đẹp / xấu |
| Detection | đếm người đi xe máy có / không đội mũ bảo hiểm ở cổng trường · kiểm kê chai trên kệ · tìm chỗ đỗ xe trống · đếm trứng, bánh, linh kiện |
| Segmentation | đo % diện tích lá bị bệnh · vết nứt tường · vùng nước đọng sau mưa · tách nền ảnh sản phẩm |
| Keypoint / pose | đếm squat, hít đất · nhắc ngồi thẳng lưng khi học · kim đồng hồ đo → đọc số · game điều khiển bằng tư thế |
| Ghép nhiều bài | detect biển số rồi OCR · detect rồi tracking để đếm vật đi qua vạch · pose rồi classify động tác |
| Lạ hơn | nhận diện quân cờ → gợi ý nước đi · nhận nốt nhạc trên bản nhạc · đếm khuẩn lạc trên đĩa petri · phát hiện meme trùng |

## Gợi ý thời gian (2 giờ trên lớp)

Chỉ là gợi ý; nhóm nào đi khác cũng được.

| Mốc | Gợi ý |
|---|---|
| 0:00 | chọn ý tưởng, viết một câu "app làm gì, cho ai, con số nào cho biết nó dùng được" |
| 0:10 | thu thập dữ liệu (ví dụ 60–200 ảnh, từ ≥ 3 nguồn hoặc buổi chụp khác nhau) |
| 0:35 | gán nhãn, soát nhãn; chia train / val / test theo nguồn (trước khi augmentation), và gán nhãn phần test cẩn thận nhất |
| 1:00 | train, chạy trên GPU Colab/Kaggle; trong lúc chờ thì dựng khung app |
| 1:20 | đo trên val, xem ảnh sai, thử một thay đổi nếu còn giờ; chốt model rồi mới đo test |
| 1:40 | nối model vào app, quay demo, viết REPORT |

## Hai điều quyết định điểm

**1. Đo trên thứ model chưa từng thấy.** Hai frame liền nhau của một video gần như giống hệt. Chia theo *nguồn*
(video, buổi chụp, địa điểm), không chia theo từng ảnh. Val dùng để chọn epoch, ngưỡng, cấu hình; test chỉ đo một lần cho model đã chốt:

![Chia ngẫu nhiên theo ảnh dễ rò rỉ; chia theo nguồn tránh được phần lớn](assets/split.svg)

**2. Một con số không đủ: nhìn ảnh sai, và chọn ngưỡng trên val theo cái giá của lỗi.** App an toàn cần recall cao; app
tính tiền cần precision cao. Trên video, đừng để cảnh báo chớp theo từng frame.

| Ngưỡng confidence đổi precision và recall | Bật cảnh báo sau N frame liền nhau |
|---|---|
| [![](assets/guide-measure.jpg)](guide/index.html#measure) | [![](assets/guide-logic.jpg)](guide/index.html#logic) |

## Vài luật nhỏ

- **Riêng tư.** Chụp người khác thì phải được họ đồng ý. Không đưa lên repo khuôn mặt hay biển số nhận diện được của
  người lạ: làm mờ, hoặc chọn chủ đề khác. Dữ liệu tải về phải ghi nguồn và license.
- **Trung thực khi đo.** Dữ liệu dùng để đo không được dùng để train, và không được dùng để chọn cấu hình.
  Frame liền nhau của cùng một video phải nằm trong cùng một split. Số trong report phải có log hoặc chạy lại được.
- **Trợ lý AI** được dùng để code. Bạn phải giải thích được mọi phần trong repo của mình.

## Nộp bài

1. Dán URL repo GitHub **public** vào LMS. Repo gồm code, `REPORT.md`, file demo trong `docs/` (hoặc link) và
   hướng dẫn chạy.
2. Dataset hoặc weights lớn hơn ~50 MB: để trên Drive, Hugging Face hoặc GitHub Release, rồi dán link trong REPORT.
3. Chạy `python verify.py`: nó chỉ kiểm tra sơ bộ: REPORT đủ mục, có số đo, có demo, không có file quá lớn. Nó không kiểm tra số đo của bạn có đúng hay không. Nó không chấm công nghệ bạn dùng.

## Cách chấm

![Rubric: 100 điểm + 10 bonus, trần 50 nếu đo sai](assets/rubric.svg)

Chi tiết: [`RUBRIC.md`](RUBRIC.md). Tự chấm trước khi nộp: trang *Tự chấm theo rubric* trong hướng dẫn.
