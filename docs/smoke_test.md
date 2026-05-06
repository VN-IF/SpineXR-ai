# Smoke test — verify train pipeline trước khi chạy 30h

Ai đã có CUDA chạy được full GPU thì làm trước; máy không có CUDA chỉ verify được schema (ultralytics key alignment), không verify được forward/backward thật.

## Tại sao cần smoke test

Lần trước (YOLO11x, batch=2) chạy 30h ra mAP50 = 0.245. Smoke test 1-2 epoch trên fraction nhỏ catch được:

- Key không hợp lệ trong `train.yaml` (vd. `fl_gamma` đã bị ultralytics 8.4+ loại bỏ → SystemExit ngay khi vào `model.train()`)
- Path resolution sai (`configs/data.yaml` `path: ../data` phụ thuộc `datasets_dir` trong `~/.config/Ultralytics/settings.json`)
- VRAM OOM với batch=8 + imgsz=1024 + multi_scale
- Callback `_make_metrics_log_callback` ghi `train_metrics.jsonl` đúng schema
- W&B `wandb_id.txt` được tạo đúng chỗ trong lần init đầu

---

## Pre-flight

```bash
# 1) venv + deps
source .venv/bin/activate
pip install -e ".[training]"

# 2) Dataset đã có (3GB JPGs + labels + splits)
ls data/processed_jpg | head            # phải có *.jpg
ls data/yolo_labels | head               # phải có *.txt
ls data/splits/                          # train.txt, val.txt, test.txt, split_info.json

# 3) W&B login một lần (smoke test sẽ disable wandb để khỏi tạo run rác)
wandb login
```

Nếu ultralytics báo `Dataset 'configs/data.yaml' images not found, missing path '.../SPINEXR_AI_AGENT/data/splits/val.txt'`:

```bash
# Vá datasets_dir cho repo này (chỉ làm 1 lần / máy)
python -c "from ultralytics import settings; settings.update({'datasets_dir': '$(pwd)'})"
```

---

## Smoke test 1 — schema only (chạy ở mọi máy, kể cả không CUDA)

Catch được `fl_gamma`, `label_smoothing`, key sai chính tả… **trước khi** load model / dataset.

```bash
python -c "
from ultralytics.cfg import check_dict_alignment, DEFAULT_CFG_DICT
import yaml
with open('configs/train.yaml') as f:
    cfg = yaml.safe_load(f)
for k in ['wandb_project','wandb_entity','deterministic','model','data']:
    cfg.pop(k, None)
check_dict_alignment(DEFAULT_CFG_DICT, cfg)
print('OK: all keys aligned')
"
```

Expect: `OK: all keys aligned` (có thể kèm warning `label_smoothing deprecated` — không sao).
Fail: `SystemExit: '<key>' is not a valid YOLO argument` → xoá/đổi tên key trong `train.yaml`.

---

## Smoke test 2 — full pipeline 1 epoch trên GPU

Cần CUDA. Chạy trên fraction = 1% data + epochs=2 + batch nhỏ để xong trong < 5 phút.

```bash
WANDB_MODE=disabled python -c "
import yaml
from ultralytics import YOLO
with open('configs/train.yaml') as f:
    cfg = yaml.safe_load(f)
for k in ['wandb_project','wandb_entity','deterministic']:
    cfg.pop(k, None)

# Override để smoke test nhanh, KHÔNG đụng vào file
cfg.update(dict(
    epochs=2,
    name='smoketest',
    exist_ok=True,
    plots=False,
    save_period=-1,
    cache=False,           # khỏi nuốt 3GB RAM
    workers=2,
    multi_scale=False,     # ổn định để debug
    batch=4,               # ↓ phòng OOM
    imgsz=640,             # ↓ tốc độ
    fraction=0.01,         # 1% data
))
model_name = cfg.pop('model'); data = cfg.pop('data')
m = YOLO(model_name)
m.train(data=data, **cfg)
print('SMOKE TEST OK')
"
```

Expect cuối log:

- `1 epoch completed in ...` × 2
- `Results saved to runs/smoketest`
- `SMOKE TEST OK`

Verify outputs:

```bash
cat runs/smoketest/train_metrics.jsonl   # 2 dòng JSON, có mAP50 và mAP50_95
ls runs/smoketest/weights/                # last.pt và best.pt
# wandb_id.txt KHÔNG nên tồn tại vì WANDB_MODE=disabled
```

---

## Smoke test 3 — resume path

Test riêng W&B run-id persistence (review của baoanhtran):

```bash
# Lần 1: chạy 1 epoch không disable wandb
python -c "
import yaml, sys
from ultralytics import YOLO
sys.path.insert(0, 'src')
from spinexr.training.train import train_model
from pathlib import Path

# Tạo config tạm chỉ 1 epoch
import shutil
shutil.copy('configs/train.yaml', '/tmp/smoke.yaml')
"

# Hoặc đơn giản hơn: bằng tay trong runs/smoketest/, kiểm tra
ls runs/smoketest/wandb_id.txt 2>/dev/null && echo "run_id persisted ✓"

# Lần 2: resume
python scripts/train.py --resume --weights runs/smoketest/weights/last.pt
# Expect: cùng W&B run id (không tạo run mới trên UI)
```

Trên W&B UI → project `spinexr` → run `smoketest` chỉ là 1 run duy nhất, loss curves nối liền hai lần chạy.

---

## Smoke test 4 — VRAM / batch fit

Trước khi chạy full 150 epoch trên RTX 4060 8GB, check 1 batch để chắc batch=8 + imgsz=1024 + AMP không OOM:

```bash
WANDB_MODE=disabled python -c "
import yaml
from ultralytics import YOLO
with open('configs/train.yaml') as f:
    cfg = yaml.safe_load(f)
for k in ['wandb_project','wandb_entity','deterministic']:
    cfg.pop(k, None)
cfg.update(dict(epochs=1, name='vram_check', exist_ok=True,
                plots=False, save_period=-1, fraction=0.005))
model_name = cfg.pop('model'); data = cfg.pop('data')
YOLO(model_name).train(data=data, **cfg)
" 2>&1 | grep -iE "(memory|cuda|oom|batch)" | head
```

Nếu OOM → giảm `batch: 8 → 6 → 4` và bù lại bằng `nbs: 64` giữ nguyên (gradient accumulation tự nhân lên).

---

## Sau smoke test — chạy thật

```bash
# Xoá run smoke để khỏi nhầm
rm -rf runs/smoketest runs/vram_check

# Chạy full
make train
# = python scripts/train.py
```

Nếu rớt giữa chừng:

```bash
python scripts/train.py --resume   # auto-detect runs/spinexr_yolo11s/weights/last.pt
```

---

## Đo noise floor (BẮT BUỘC trước khi tuyên bố cải thiện)

`deterministic: false` mặc định → 2 lần chạy cùng `seed: 42` vẫn khác mAP ±0.01-0.03 do cuDNN. Nếu chưa biết noise floor, không thể nói "config mới tăng mAP 0.05" là tín hiệu hay nhiễu.

**Một lần làm, dùng cho mọi so sánh sau này:**

```bash
# Chạy 1: baseline với train.yaml hiện tại (đầy đủ 150 epoch)
make train
# Đổi tên run để khỏi đè lần 2:
mv runs/spinexr_yolo11s runs/spinexr_yolo11s_seed42_run1

# Chạy 2: cùng seed, cùng config — chỉ khác cuDNN nondeterminism
make train
mv runs/spinexr_yolo11s runs/spinexr_yolo11s_seed42_run2
```

Compare:

```python
import json
def best_map50(run):
    return max(json.loads(l)['mAP50']
               for l in open(f'runs/{run}/train_metrics.jsonl'))

m1 = best_map50('spinexr_yolo11s_seed42_run1')
m2 = best_map50('spinexr_yolo11s_seed42_run2')
print(f'Δ noise floor = {abs(m1-m2):.4f}')
# Quy tắc: chỉ tin các thay đổi config có Δ mAP > 2× noise floor.
```

Nếu không có thời gian chạy 2 × 30h, làm version rút gọn: `epochs: 30 fraction: 0.2` → noise floor đo được sẽ là cận trên (ngắn hơn = nhiễu hơn).

---

## Báo bug về cho team

Nếu smoke test fail, ghi lại:

- Phiên bản ultralytics: `python -c "import ultralytics; print(ultralytics.__version__)"`
- Phiên bản torch + CUDA: `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`
- Output đầy đủ (đặc biệt 30 dòng cuối)
- File `train.yaml` đang dùng (commit hash)
