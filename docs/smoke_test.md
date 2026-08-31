# Pre-flight & smoke tests — verify train pipeline trước khi chạy 30h

Lần trước (YOLO11x, batch=2) chạy 30h ra mAP50 = 0.245. Giờ pipeline có 2 lớp tự động chặn các kiểu lỗi đã từng gặp.

## Workflow chuẩn trước mỗi long run

```bash
make preflight    # automated config + GPU smoke checks (~1 phút trên GPU box)
make sanity       # overfit-1-batch (~5 phút trên GPU box)
make exp CONFIG=configs/experiments/E001_yolo11s_p2_baseline.yaml   # full run
make eval RUN=<run_id>              # mAP@0.5 + per-class AP50 trên val
make eval RUN=<run_id> SPLIT=test   # 1 lần duy nhất, không retune sau bước này
```

`make preflight && make sanity && make exp CONFIG=...` đảm bảo training chỉ start nếu cả hai lớp pass — exit code khác 0 chặn bước sau.

Ngoài ra `manifest.json` của mỗi run ghi sẵn `test_eval_count`. Luật kỷ luật tập test cộng dồn con số đó trên mọi run cùng `meta.name`: chấm 30 kiến trúc lên tập test 2077 ảnh rồi chọn cái cao nhất thì con số công bố bị thổi phồng bởi chính thao tác chọn.

---

## Lớp 1 — `make preflight`

Pytest tests trong [tests/test_pipeline_preflight.py](tests/test_pipeline_preflight.py).

**CPU-only (luôn chạy):**

| Test | Catch lỗi |
|---|---|
| `TestSchemaAlignment` | Key sai chính tả / đã bị ultralytics loại bỏ (vd. `fl_gamma` 8.4+ → SystemExit) |
| `TestNoOpKeysAbsent` | `copy_paste`, `dropout`, `fl_gamma` — silent no-op trên detection |
| `TestAnatomicalSafety` | `flipud=0`, `erasing=0`, `hsv=0` — augmentation huỷ tín hiệu y khoa |
| `TestEarlyStopMosaicSafety` | `patience > close_mosaic` — early stop không fire trong mosaic phase |
| `TestStrideCompatibility` | `imgsz % 32 == 0` |
| `TestFreezeContract` | `freeze: 10` còn trong config (drift sẽ silently bỏ freeze fix) |
| `TestDatasetResolution` | `data.yaml` trỏ đúng splits (skip nếu chưa `make data`) |
| `TestPerClassMetricsCallback` | `_per_class_metrics` extract đúng schema validator + fail-soft khi schema đổi |

**GPU-only (auto-skip nếu không có CUDA):**

| Test | Catch lỗi |
|---|---|
| `test_freeze_10_actually_freezes_layers` | Ultralytics có honour `freeze: 10` không (kiểm `requires_grad`) |
| `test_jsonl_has_per_class_ap50` | JSONL có `AP50_<class>` keys (rare-class collapse detector) |
| `test_worst_case_multi_scale_under_8gb` | Peak VRAM tại **batch=8 imgsz=1536 amp=true** (multi_scale upper bound) < 7000 MB |
| `test_peak_memory_reported` | Diagnostic — in peak VRAM ra stdout để debug khi gần threshold |

GPU tests dùng 2 fixtures: `gpu_smoke_run` (640/4 cho freeze + JSONL, ~2 phút) và `worst_case_vram_run` (1536/8 amp cho VRAM, ~1-2 phút). Total ~3-4 phút trên RTX 4060.

Chạy riêng nhóm CPU:
```bash
pytest tests/test_pipeline_preflight.py -v -k "not Gpu"
```

---

## Lớp 2 — `make sanity`

[scripts/sanity_overfit.py](scripts/sanity_overfit.py) — overfit 16 ảnh có ≥1 bbox / 30 epoch / no aug / high LR. Pass khi mỗi loss drop > 70%.

Bảng triệu chứng → nguyên nhân khi sanity fail:

| Triệu chứng | Nguyên nhân hay gặp |
|---|---|
| `cls_loss` không giảm | Class ID lệch (off-by-one, id ngoài [0..6]) |
| `box_loss` không giảm | Label x/y swap, img_w/img_h truyền nhầm |
| `dfl_loss` ổn định plateau cao | Box quá nhỏ sau resize (sub-pixel) |
| Cả 3 loss flat | `data.yaml` sai split, hoặc preprocessing wipe signal |

---

## Đo noise floor (1 lần / setup)

`deterministic: false` → 2 lần cùng `seed: 42` vẫn khác mAP ±0.01-0.03 do cuDNN. Không có noise floor, không thể nói "config mới tăng mAP 0.05" là tín hiệu hay nhiễu.

```bash
make exp CONFIG=configs/experiments/E001_yolo11s_p2_baseline.yaml

python scripts/experiment.py run --config configs/experiments/E001_yolo11s_p2_baseline.yaml --seed 43
```

```python
import json
def best_map50(run):
    return max(json.loads(l)['mAP50']
               for l in open(f'experiments/runs/{run}/train_metrics.jsonl'))
print(f'Δ noise floor = {abs(best_map50("..._run1") - best_map50("..._run2")):.4f}')
# Quy tắc: chỉ tin các thay đổi config có Δ mAP > 2× noise floor.
```

Không có 2 × 30h? Rút gọn: `epochs: 30 fraction: 0.2` đo cận trên (ngắn = nhiễu hơn).

---

## Cái KHÔNG có trong test suite

- **W&B resume continuity** — cần wandb login + network. Cách verify thủ công:

  ```bash
  make exp CONFIG=configs/experiments/E001_yolo11s_p2_baseline.yaml   # Ctrl+C giữa chừng
  # --resume CHƯA có (thoát mã 2 thay vì làm nửa vời). Đây là hạng mục
  # đầu tiên của PR 2 — bắt buộc trước khi chạy trên GPU interruptible.
  ```

  Trên W&B UI → project `spinexr` → **chỉ 1 run duy nhất**, loss curves liền mạch.

- **Path resolution debug khi test skip** — nếu `TestDatasetResolution` skip với "Dataset not materialised":

  ```bash
  python -c "from ultralytics import settings; settings.update({'datasets_dir': '$(pwd)'})"
  ```

---

## Báo bug về team

Khi `make preflight` hoặc `make sanity` fail, attach:

- `python -c "import ultralytics; print(ultralytics.__version__)"`
- `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`
- Output đầy đủ của make command (`make preflight 2>&1 | tee preflight.log`)
- Không cần chép tay commit hash nữa: `manifest.json` của mỗi run đã ghi `git_commit`, `git_dirty`, `splits_sha256`, `env` và `protocol_version`.
