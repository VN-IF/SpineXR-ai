# Configuration Guide

Tài liệu giải thích chi tiết các file cấu hình trong SpineXR AI service.

---

## 1. Tổng quan các file config

| File | Mục đích | Khi nào edit |
|---|---|---|
| `pyproject.toml` | Project metadata + dependencies + tool config | Khi thêm/xóa package, đổi tool settings |
| `configs/data.yaml` | Ultralytics YOLO dataset config | Khi đổi cấu trúc data hoặc số class |
| `configs/train.yaml` | Hyperparameters cho training | Khi tune model |
| `configs/inference.yaml` | Cấu hình runtime cho API/deploy | Khi đổi confidence threshold, device |
| `.env` | Secrets + per-environment values | Trên mỗi máy/môi trường |
| `.env.example` | Template cho `.env` (commit vào git) | Khi thêm env var mới |
| `.pre-commit-config.yaml` | Git hooks chạy trước mỗi commit | Hiếm khi |
| `Makefile` | Shortcuts cho các lệnh thường dùng | Khi thêm workflow mới |
| `Dockerfile` + `docker-compose.yml` | Container hóa training và API | Khi đổi runtime environment |

---

## 2. `pyproject.toml` — Trái tim của project

### 2.1 Cấu trúc

```toml
[project]
name = "spinexr"
version = "0.1.0"
requires-python = ">=3.10,<3.12"
dependencies = [
    "ultralytics>=8.1.0,<9.0",   # core: cần cho cả training và inference
    "pydicom>=2.4.0",             # core: đọc DICOM files
    ...
]

[project.optional-dependencies]
api = [...]      # FastAPI, uvicorn, pinecone — chỉ khi chạy API
deploy = [...]   # Modal, boto3, httpx — chỉ khi deploy lên cloud
dev = [...]      # pytest, ruff, jupyter — chỉ khi develop
```

### 2.2 Cách cài

```bash
pip install -e .              # chỉ core deps
pip install -e ".[dev]"       # core + dev tools
pip install -e ".[api]"       # core + API stack
pip install -e ".[dev,api]"   # full local dev setup
pip install -e ".[deploy]"    # core + Modal stack
```

`-e` (editable install) — code thay đổi áp dụng ngay, không cần reinstall.

---

## 3. Tại sao không dùng `requirements-train.txt` + `requirements-serve.txt`?

Đây là pattern phổ biến trong nhiều ML project: tách 2 file requirements để image inference nhẹ hơn image training. Pattern này **không sai**, nhưng `pyproject.toml` với optional dependencies giải quyết cùng vấn đề **tốt hơn**. Lý do:

### 3.1 Single source of truth

**Với 2 file requirements:**
```
requirements-train.txt          requirements-serve.txt
ultralytics>=8.1.0              ultralytics>=8.1.0
pydicom>=2.4.0                  pydicom>=2.4.0
opencv-python-headless>=4.8.0   opencv-python-headless>=4.8.0
numpy>=1.24.0,<2.0              numpy>=1.24.0,<2.0
pandas>=2.0.0                   fastapi>=0.104.0
scikit-learn>=1.3.0             uvicorn[standard]>=0.24.0
matplotlib>=3.7.0               python-multipart>=0.0.6
seaborn>=0.12.0
jupyter>=1.0.0
fastapi>=0.104.0
uvicorn[standard]>=0.24.0
...
```

Phần core (ultralytics, pydicom, opencv, numpy) **bị duplicate**. Khi update version `numpy`, phải sửa cả 2 file. Sớm muộn cũng quên một file → version drift → bug "works on my machine".

**Với `pyproject.toml`:**
```toml
dependencies = [           # core - viết 1 lần
    "ultralytics>=8.1.0",
    "pydicom>=2.4.0",
    "opencv-python-headless>=4.8.0",
    "numpy>=1.24.0,<2.0",
]

[project.optional-dependencies]
api = ["fastapi", "uvicorn"]   # chỉ phần khác biệt
dev = ["pytest", "jupyter"]
```

Update numpy → sửa 1 chỗ → cả 4 environment đều dùng version mới.

### 3.2 Combinations linh hoạt hơn

Với 2 file requirements, mỗi tổ hợp môi trường = thêm 1 file:

```
requirements-train.txt
requirements-serve.txt
requirements-train-dev.txt    ← train + jupyter + pytest
requirements-serve-dev.txt    ← serve + pytest
requirements-deploy.txt       ← Modal + boto3
```

Càng nhiều file càng dễ inconsistent. Với `pyproject.toml`, các nhóm **compose tự do**:

```bash
pip install -e ".[dev]"           # train + dev tools
pip install -e ".[api]"           # serve only
pip install -e ".[dev,api]"       # train + serve + dev tools (CI)
pip install -e ".[deploy]"        # Modal deployment
pip install -e ".[dev,api,deploy]" # full stack
```

Không cần tạo file mới khi thêm tổ hợp.

### 3.3 Package metadata + tool config tập trung

`pyproject.toml` không chỉ chứa dependencies mà còn:

```toml
[project]
name = "spinexr"
version = "0.1.0"
requires-python = ">=3.10,<3.12"   # enforce Python version
authors = [...]
license = {...}

[tool.setuptools.packages.find]
where = ["src"]                     # tự install package "spinexr"

[tool.ruff]
target-version = "py311"
line-length = 100

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

Với `requirements.txt` thì cần thêm:
- `setup.py` hoặc `setup.cfg` cho package metadata
- `.ruffrc` cho ruff config
- `pytest.ini` cho pytest config
- `MANIFEST.in` cho package data

→ 4-5 file rời rạc thay vì 1 file.

### 3.4 Editable install + import resolution

```bash
pip install -e .
```

Sau lệnh này, `import spinexr` hoạt động ở mọi nơi trên máy — không phải thêm `sys.path.append("src")` ở đầu mỗi script. Pure `requirements.txt` không làm được điều này (cần `setup.py`).

### 3.5 Chuẩn hiện đại (PEP 621)

- `requirements.txt` là pattern từ những năm 2010, không có spec chính thức
- `pyproject.toml` là **PEP 517/518/621**, được Python.org chính thức bảo trợ
- Tool ecosystem hiện đại (`uv`, `poetry`, `pdm`, `hatch`, `rye`) đều dùng `pyproject.toml`

### 3.6 Khi nào VẪN nên dùng `requirements.txt`?

`pyproject.toml` declares **version ranges** (ví dụ `numpy>=1.24,<2.0`). Khi deploy production cần **lock version chính xác** để reproducibility:

```
# requirements.lock (generated)
numpy==1.26.4
ultralytics==8.1.42
pydicom==2.4.4
...
```

Pattern phổ biến: `pyproject.toml` cho **declaration**, lock file cho **production deploy**. Lock file được generate bằng `pip-compile`, `uv pip compile`, hoặc `poetry lock` — không phải viết tay.

```bash
# Generate lock file
uv pip compile pyproject.toml -o requirements.lock

# Production install
pip install -r requirements.lock
```

**Không nên** viết `requirements.txt` thủ công — đó là tệ hơn cả 2 thế giới.

### 3.7 Tóm tắt so sánh

| Tiêu chí | 2 × requirements.txt | pyproject.toml |
|---|---|---|
| Single source of truth | ❌ duplicate core deps | ✅ |
| Linh hoạt tổ hợp env | ❌ thêm file mỗi tổ hợp | ✅ compose tự do |
| Package metadata | ❌ cần `setup.py` | ✅ tích hợp |
| Tool config (ruff, pytest) | ❌ file rời | ✅ tích hợp |
| Editable install | ❌ | ✅ |
| Chuẩn hiện đại | ❌ ad-hoc | ✅ PEP 621 |
| Lock cho production | ❌ phải tự maintain | ✅ generate từ pyproject |

### 3.8 Image inference nhẹ hơn — vẫn đạt được

Lo ngại chính của pattern 2 file requirements là: image serving không nên có pandas/jupyter/matplotlib (nặng). Với `pyproject.toml` + Docker multi-stage, vẫn đạt được:

```dockerfile
# Dockerfile (multi-stage)
FROM python:3.11-slim AS base
COPY pyproject.toml .

# Stage cho training: cài full
FROM base AS train
RUN pip install -e ".[dev]"

# Stage cho API: cài tối thiểu
FROM base AS api
RUN pip install -e ".[api]"   # KHÔNG có pandas, jupyter, matplotlib
CMD ["uvicorn", "spinexr.inference.app:app", ...]
```

Build target khác nhau → image size khác nhau:
```bash
docker build --target train -t spinexr:train .   # ~5 GB
docker build --target api -t spinexr:api .       # ~1.5 GB
```

→ Lợi ích "image nhẹ" của 2 file requirements **được giữ lại hoàn toàn**, mà không mất các lợi ích khác của `pyproject.toml`.

---

## 4. `configs/*.yaml` — Hyperparameters tách khỏi code

### 4.1 `data.yaml` — Dataset descriptor

```yaml
path: ../data/processed
train: images/train
val: images/val
test: images/test
nc: 7                       # số class
names:
  0: Osteophytes
  1: Disc space narrowing
  ...
```

Format **bắt buộc** của Ultralytics. YOLO đọc file này để biết dataset nằm đâu và có những class nào.

### 4.2 `train.yaml` — Training hyperparameters

3 nhóm chính:

**Model & schedule:**
```yaml
model: yolov8m.pt
imgsz: 1024              # X-ray cần resolution cao
epochs: 150
patience: 30             # early stopping
batch: 16
optimizer: AdamW
lr0: 0.001
```

**Augmentation (conservative cho medical imaging):**
```yaml
hsv_h: 0.0               # X-ray là grayscale, không đổi màu
flipud: 0.0              # KHÔNG flip dọc — cột sống có hướng trên/dưới
fliplr: 0.5              # flip ngang OK
mosaic: 0.0              # KHÔNG dùng — phá vỡ cấu trúc giải phẫu
degrees: 5.0             # xoay nhẹ ±5°
```

**Loss tuning:**
```yaml
fl_gamma: 1.5            # Focal loss — xử lý class imbalance 46.9x
```

### 4.3 `inference.yaml` — Runtime config

```yaml
weights_path: runs/spinexr/weights/best.pt
device: cpu              # đổi "cuda:0" khi có GPU
conf_threshold: 0.25     # chỉ hiện detection nếu conf > 25%
iou_threshold: 0.45      # NMS threshold
imgsz: 1024
max_det: 50

api_host: 0.0.0.0
api_port: 8000

modal_gpu: "T4"
modal_timeout: 60
```

### 4.4 Tại sao tách config khỏi code?

- **Experiment dễ hơn:** thay đổi hyperparameter không cần sửa Python code → không lo break logic
- **Reproducibility:** mỗi training run lưu file config → biết chính xác đã train với setting nào
- **Code review sạch hơn:** PR thay đổi hyperparameter chỉ thấy diff trong YAML, không lẫn với code change
- **A/B testing:** dễ tạo `train_v2.yaml`, `train_aggressive.yaml` để so sánh

---

## 5. `.env` vs `.env.example`

### Cấu trúc

```bash
# .env.example (commit vào git — template)
PINECONE_API_KEY=your-pinecone-api-key-here
S3_BUCKET_NAME=spinexr-uploads
...

# .env (KHÔNG commit — gitignored)
PINECONE_API_KEY=pcsk_xxxxxxxxxxxxxxxxxxxxxx
S3_BUCKET_NAME=spinexr-uploads-dev
...
```

### Quy tắc

- **`.env.example`** = template, dùng giá trị giả, commit vào git để team biết cần env vars nào
- **`.env`** = giá trị thật, mỗi máy/môi trường khác nhau, không bao giờ commit
- Khi thêm env var mới: cập nhật `.env.example` cùng commit để team đồng bộ

### Tại sao phải có `.env.example`?

Nếu chỉ có `.env` (gitignored), team mới join sẽ không biết cần set env vars nào. Phải đọc toàn bộ code tìm `os.environ.get(...)` → mệt và dễ sót.

`.env.example` là **contract**: liệt kê tất cả env vars cần thiết, kèm comment giải thích.

---

## 6. `.pre-commit-config.yaml` — Git hooks tự động

Chạy tự động trước mỗi `git commit`:

| Hook | Tác dụng |
|---|---|
| `ruff --fix` | Lint Python code, tự sửa lỗi style |
| `ruff-format` | Format code (như Black) |
| `trailing-whitespace` | Xóa khoảng trắng thừa cuối dòng |
| `end-of-file-fixer` | Đảm bảo file kết thúc bằng newline |
| `check-yaml` | Validate YAML syntax |
| `check-added-large-files` | Chặn commit file > 500KB (bảo vệ DICOM/weights) |
| `detect-private-key` | Chặn commit nếu phát hiện secret |
| `check-merge-conflict` | Chặn commit còn `<<<<<<` markers |

Setup 1 lần qua `make setup`. Sau đó hoạt động tự động.

---

## 7. `Makefile` — Workflow shortcuts

Đóng vai trò "single entry point" cho tất cả workflow:

```makefile
make setup       # Tạo venv + cài dependencies + pre-commit
make data        # Pipeline xử lý data: organize → convert → labels → split
make train       # Train YOLO model
make deploy      # Deploy lên Modal.com
make docker-*    # Docker workflows (build, train, api)
make lint        # Run ruff
make test        # Run pytest
make clean       # Xóa cache, runs, build artifacts
```

Ưu điểm:
- Mới join project chỉ cần `make setup` → không cần đọc tài liệu dài
- Tên target ngắn, dễ nhớ hơn lệnh đầy đủ
- Dependencies giữa các target được Makefile xử lý

---

## 8. Mối quan hệ giữa các file config

```
                    ┌──────────────────┐
                    │  pyproject.toml  │  ← package + deps + tool config
                    └────────┬─────────┘
                             │ install
                             ▼
                    ┌──────────────────┐
                    │   .venv / venv   │
                    └────────┬─────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
              ▼              ▼              ▼
      ┌─────────────┐ ┌───────────┐ ┌──────────────┐
      │ Makefile    │ │  scripts/ │ │  Dockerfile  │
      │ shortcuts   │ │  train.py │ │  multi-stage │
      └──────┬──────┘ │  ...      │ └──────────────┘
             │        └─────┬─────┘
             │              │ reads
             ▼              ▼
      ┌─────────────────────────┐
      │  configs/*.yaml         │ ← hyperparameters
      │  .env                   │ ← secrets + per-env
      └─────────────────────────┘
```

Tóm lại:
- `pyproject.toml` = **what to install**
- `configs/*.yaml` = **how to train/infer**
- `.env` = **secrets + environment-specific**
- `Makefile` + `Dockerfile` = **how to run**
