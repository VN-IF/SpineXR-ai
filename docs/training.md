# Training — SpineXR YOLOv8 Baseline

Tài liệu này mô tả toàn bộ pipeline training cho ticket **AI-06**: cấu hình, chạy training, experiment tracking, checkpoint, resume và cách đọc kết quả.

---

## Kiến trúc tổng quan

```
scripts/train.py          ← CLI entry point (typer)
    └── spinexr.training.train
            ├── _init_wandb()             ← khởi W&B run trước khi train
            ├── _make_metrics_log_callback()  ← ghi JSONL mỗi epoch
            ├── _make_last_pt_callback()  ← upload last.pt lên W&B artifact
            ├── train_model()             ← full training từ config YAML
            └── train_prototype()         ← quick run YOLOv8n (50 epochs)
                    └── ultralytics YOLO.train()
```

**Luồng chính khi chạy `train_model()`:**

1. Đọc `configs/train.yaml` → load hyperparams
2. `_init_wandb()` — khởi W&B run với toàn bộ config trước khi ultralytics bắt đầu
3. Khởi YOLO model (base weights hoặc checkpoint nếu resume)
4. Đăng ký 2 callback trên event `on_fit_epoch_end`:
   - `_make_metrics_log_callback` → ghi `train_metrics.jsonl`
   - `_make_last_pt_callback` → upload `last.pt` lên W&B artifact ở epoch cuối
5. `model.train()` chạy — ultralytics tự log metrics/loss lên W&B qua built-in callback, lưu `best.pt` và `last.pt`, gọi `wandb.finish()` khi kết thúc

---

## Cài đặt

```bash
# Core + training deps
pip install -e ".[training]"

# Đăng nhập W&B (chỉ cần làm 1 lần)
wandb login
```

---

## Config YAML (`configs/train.yaml`)

| Field | Mô tả | Mặc định |
|---|---|---|
| `model` | Weights khởi tạo (yolov8n/s/m/l.pt) | `yolov8m.pt` |
| `data` | Đường dẫn đến data.yaml | `configs/data.yaml` |
| `epochs` | Số epoch tối đa | `150` |
| `patience` | Early stopping patience | `30` |
| `batch` | Batch size | `16` |
| `imgsz` | Kích thước ảnh đầu vào (px) | `1024` |
| `lr0` | Learning rate ban đầu | `0.001` |
| `seed` | Random seed cho reproducibility | `42` |
| `amp` | Mixed precision (bắt buộc trên Modal GPU) | `true` |
| `project` | Thư mục lưu run local | `runs` |
| `name` | Tên run (subdirectory trong `project`) | `spinexr` |
| `wandb_project` | Tên project trên W&B | `spinexr` |
| `wandb_entity` | Team slug W&B (để trống = personal account) | `""` |

**Augmentation đã được điều chỉnh cho X-quang cột sống:**

- `hsv_h: 0.0`, `hsv_s: 0.0` — không thay đổi màu sắc (ảnh grayscale)
- `flipud: 0.0` — không flip dọc (cột sống có ngữ nghĩa hướng)
- `fliplr: 0.5` — flip ngang an toàn
- `mosaic: 0.0`, `mixup: 0.0` — tắt hoàn toàn (phá vỡ context giải phẫu)
- `fl_gamma: 1.5` — focal loss để xử lý mất cân bằng class (Osteophytes chiếm đa số)

---

## Chạy training

### Full training (từ `configs/train.yaml`)

```bash
python scripts/train.py
# hoặc
make train
```

### Prototype nhanh (YOLOv8n, 50 epochs, batch=8)

```bash
python scripts/train.py --prototype
```

Dùng để kiểm tra pipeline end-to-end trước khi chạy full training.

### Dùng config khác

```bash
python scripts/train.py --config configs/train_small.yaml
```

---

## Resume training bị ngắt

### Auto-detect checkpoint (tìm `runs/<name>/weights/last.pt`)

```bash
python scripts/train.py --resume
```

### Chỉ định checkpoint cụ thể

```bash
python scripts/train.py --resume --weights runs/spinexr/weights/last.pt
```

> **Lưu ý kỹ thuật:** Ultralytics yêu cầu checkpoint phải được load trực tiếp làm model (`YOLO("last.pt")`), không phải base weights + flag `resume=True`. Script đã xử lý điều này tự động.

Nếu checkpoint không tồn tại, script sẽ raise `FileNotFoundError` với thông báo rõ ràng thay vì train lại từ đầu.

---

## Experiment Tracking (W&B)

Sau khi `wandb login`, mỗi lần chạy `train_model()` sẽ tự động:

| Được log | Cơ chế |
|---|---|
| Hyperparameters (toàn bộ config) | `wandb.init(config=...)` trong `_init_wandb()` |
| Loss curves mỗi epoch (box, cls, dfl) | ultralytics built-in W&B callback |
| mAP@0.5, mAP@0.5:0.95 mỗi epoch | ultralytics built-in W&B callback |
| `best.pt` (artifact) | ultralytics `on_train_end` callback |
| `last.pt` (artifact) | callback `_make_last_pt_callback` ở epoch cuối |

W&B project: **`spinexr`** (cấu hình qua `wandb_project` trong train.yaml).

Nếu `wandb` không được cài, training vẫn chạy bình thường — chỉ bỏ qua phần tracking.

---

## Output structure

```
runs/
└── spinexr/
    ├── weights/
    │   ├── best.pt          ← checkpoint val mAP cao nhất
    │   └── last.pt          ← checkpoint epoch cuối (dùng cho resume)
    ├── results.csv          ← metrics mỗi epoch (ultralytics tự sinh)
    ├── train_metrics.jsonl  ← metrics JSONL (1 dòng/epoch, machine-readable)
    ├── confusion_matrix.png
    ├── PR_curve.png
    └── ...
```

**Checkpoints KHÔNG được commit vào git** — `.gitignore` đã loại `runs/` và `*.pt`. Checkpoints được lưu trữ dài hạn trên W&B artifacts.

### Đọc `train_metrics.jsonl`

```python
import json
from pathlib import Path

metrics = [json.loads(line) for line in Path("runs/spinexr/train_metrics.jsonl").read_text().splitlines()]
# [{"epoch": 0, "box_loss": 1.23, "cls_loss": 0.45, "dfl_loss": 0.67, "mAP50": 0.12, "mAP50_95": 0.08}, ...]
```

---

## Makefile targets

```bash
make train          # python scripts/train.py
make split          # tạo splits trước khi train
```

---

## Checklist trước khi train lần đầu

- [ ] Dataset đã được chuẩn bị: `make data` (organize → convert → labels → split → validate)
- [ ] `configs/data.yaml` trỏ đúng `path` tới thư mục data
- [ ] `wandb login` đã thực hiện (hoặc set `WANDB_API_KEY`)
- [ ] GPU khả dụng: `device: 0` trong `train.yaml`, hoặc đổi thành `device: cpu` để test
