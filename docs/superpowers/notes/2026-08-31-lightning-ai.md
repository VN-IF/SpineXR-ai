# Training on Lightning.ai — findings and options

**Ngày:** 2026-08-31
**Lý do:** GPU cục bộ (RTX 3050 Laptop, 4096 MiB) không đủ, và torch 2.11+cu130 mới hơn driver
555.97 nên `torch.cuda.is_available()` là False. Cần GPU thuê ngoài để chạy được benchmark.
**Trạng thái:** khảo sát xong, chưa triển khai.

---

## 1. Gói free cho được gì

| Hạng mục | Free tier |
|---|---|
| Credits | 15 Lightning credits / tháng, không cần thẻ |
| Quy đổi | ~22 giờ trên T4, hoặc ~80 giờ trên máy interruptible |
| GPU khả dụng | T4 (16 GB) · L4 · A10G · L40S — credits cháy nhanh hơn với GPU lớn |
| Studio | 1 Studio hoạt động, tự khởi động lại sau mỗi 4 giờ ở chế độ free CPU |
| Lưu trữ | 100 GB Studio storage (+10 GB Drive) — **thừa sức**, xem mục 2 |

**T4 có 16 GB VRAM, gấp 4 lần máy hiện tại.** Điều đó giải quyết trọn vấn đề batch size: mọi
`batch:` trong `configs/models/` được viết cho card 8 GB, nên trên T4 chúng chạy được nguyên trạng
mà không phải hiệu chỉnh — và như vậy các con số vẫn so sánh được với ý định thiết kế ban đầu.

## 2. Chỉ cần đẩy 2.3 GB, không phải 37 GB

Đo trực tiếp:

```
data/raw       37 GB    ← DICOM gốc. KHÔNG cần đưa lên.
data/interim  2.3 GB    ← 10.466 JPG (2.2 GB) + labels (8 MB) + CSV
```

Bước `make convert` (DICOM → JPG 1024px + CLAHE) đã chạy xong ở máy local. Training chỉ đọc
`data/interim`, nên phần phải truyền đi nhỏ hơn 16 lần so với con số 37 GB thường được nhắc tới.
2.3 GB nằm gọn trong hạn mức 100 GB và upload một lần là xong — Studio storage bền qua các phiên.

## 3. Bốn cách kết nối

| Cách | Dùng khi |
|---|---|
| **VS Code / Cursor remote** | Code như trên máy mình, file tự đồng bộ lên Studio. Dễ nhất để bắt đầu |
| **SSH** | Hover "SSH" ở góc phải trên Studio → "Connect via SSH" để lấy địa chỉ. Dùng được cho mọi IDE hỗ trợ remote server, và cho `rsync` |
| **CLI** | Quản lý Studio từ terminal |
| **Python SDK** (`lightning_sdk`) | Tự động hoá: script bật máy, upload, chạy, tải kết quả về, tắt máy |

SDK là cách hợp với hạ tầng thí nghiệm của dự án nhất, vì nó biến "chạy một experiment" thành một
lệnh có thể lặp lại:

```python
from lightning_sdk import Studio, Machine

s = Studio(name="spinexr", teamspace="...", user="...")
s.start(Machine.T4)                 # hoặc s.switch_machine(Machine.T4)

out, code = s.run_with_exit_code(
    "cd SpineXR-ai && python scripts/experiment.py run "
    "--config configs/experiments/E001_yolo11s_p2_baseline.yaml"
)

s.download_folder(remote_path="/teamspace/studios/this_studio/SpineXR-ai/experiments/runs",
                  target_path="experiments/runs")
s.stop()                            # QUAN TRỌNG: không tắt là vẫn cháy credits
```

Xác thực bằng biến môi trường `LIGHTNING_USER_ID` và `LIGHTNING_API_KEY`.

## 4. Vấn đề lớn nhất: ngân sách không đủ cho kế hoạch benchmark

Ước lượng cho E001 (YOLO11s+P2, 120 epoch, 6720 ảnh train, batch 8, imgsz 1024) trên T4:
khoảng **10-12 giờ GPU**, tức **một nửa ngân sách tháng cho MỘT lần chạy MỘT model**.

Kế hoạch thí nghiệm cần nhiều kiến trúc × nhiều seed. Một mình gói free không kham nổi. Bốn hướng,
không loại trừ nhau:

1. **Gộp tài khoản cả nhóm.** Team có 5 người; 5 × 15 credits ≈ 75 credits/tháng. Hạ tầng ở PR 1
   *đã* hỗ trợ đúng kiểu làm việc này: mỗi run là một thư mục tự chứa được commit vào git, nên năm
   người chạy năm experiment trên năm tài khoản rồi push run folder lên là ghép được thành một
   leaderboard. Đây không phải mẹo lách — nó chính là mô hình cộng tác mà thiết kế nhắm tới.
2. **Xin credits học thuật.** Lightning có chương trình cho sinh viên (`lightning.ai/docs/team-management/academia/students`).
   Cả nhóm là sinh viên INSA Lyon — đáng nộp đơn trước khi tiêu credits free.
3. **Sàng lọc rẻ, chung kết đắt.** Dùng lịch trình ngắn / imgsz nhỏ để loại bớt kiến trúc, chỉ chạy
   đủ 120 epoch ở 1024px cho vài ứng viên vào chung kết. Cần cẩn thận: xếp hạng ở imgsz nhỏ chưa
   chắc giữ nguyên ở 1024, đặc biệt với head P2 vốn sinh ra để bắt vật thể nhỏ — nên coi vòng sàng
   lọc là loại bỏ, không phải xếp hạng.
4. **Trả tiền cho lần chạy cuối.** Chỉ mua credits cho các run đưa vào báo cáo.

## 5. Hệ quả trực tiếp lên kế hoạch code: `--resume` không còn hoãn được

Phần lớn giờ GPU của gói free nằm trên **máy interruptible** (có thể bị thu hồi giữa chừng). Một
run 11 giờ bị ngắt mà không resume được là mất trắng 11 giờ và một nửa ngân sách tháng.

PR 1 cố tình để `--resume` thoát mã 2 thay vì làm nửa vời, và xếp việc port logic nối W&B run id
sang PR 2. **Quyết định đó cần đảo lại nếu đi đường Lightning:** trên hạ tầng interruptible, resume
chuyển từ "tiện" thành "bắt buộc", và nên là hạng mục đầu tiên của PR 2.

Kèm theo: `save_period` trong config nên đặt thấp hơn (checkpoint dày hơn) để mất mát khi bị ngắt
là nhỏ.

## 6. Dữ liệu bệnh nhân — cần xác nhận, không phải cấm

VinDr-SpineXR nằm dưới PhysioNet Restricted Health Data License. Đưa `data/interim` lên Studio là
đưa dữ liệu lên hạ tầng bên thứ ba.

Bối cảnh: dự án **đã** làm việc tương tự — `src/modal_app/indexer.py` upload JPG training lên Modal
Volume, và embedding lên Pinecone. Nên đây không phải tiền lệ mới, nhưng đúng là một nơi nữa.

Việc cần làm trước khi upload, không phải sau: đọc lại DUA đã ký để xác nhận (a) được lưu trên
compute riêng do mình kiểm soát, và (b) Studio phải để **private**, không share teamspace với người
chưa ký DUA. Điểm (b) là rủi ro thực tế lớn hơn — Lightning khuyến khích chia sẻ Studio công khai,
và một cú click nhầm là công bố dữ liệu y tế.

## 7. Bước tiếp theo đề xuất

1. Nộp đơn chương trình sinh viên trước (miễn phí, và quyết định luôn ngân sách thật là bao nhiêu).
2. Tạo Studio **private**, kết nối bằng VS Code remote để làm quen.
3. `git clone` repo trong Studio; upload riêng `data/interim` (2.3 GB) — không đưa `data/raw`.
4. Chạy `E000_smoke` trên T4 để xác nhận đường ống chạy đúng trên GPU thật (lần này có CUDA, khác
   với lần chạy CPU đã qua cổng).
5. Làm `--resume` trước khi khởi động bất kỳ run 120-epoch nào.
6. Rồi mới chạy E001.
