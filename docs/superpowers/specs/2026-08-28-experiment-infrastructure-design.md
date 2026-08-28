# Hạ tầng thí nghiệm đa mô hình — Design

**Ngày:** 2026-08-28
**Trạng thái:** Đã duyệt, đã qua một vòng review và vá, chờ implementation plan
**Phạm vi:** `configs/`, `experiments/` (mới), `src/spinexr/experiments/` (mới), `scripts/`, `Makefile`, `docs/`
**Không đụng tới:** data pipeline (`src/spinexr/data/`), `src/modal_app/` (trừ một đường dẫn mặc định)

---

## 1. Vấn đề

Repo hiện tại chạy được đúng một mô hình một lần. Sắp tới sẽ thử rất nhiều kiến trúc thuộc ba
framework khác nhau, nên bảy điểm sau trở thành vật cản:

| # | Vấn đề hiện tại | Hệ quả khi thử nhiều mô hình |
|---|---|---|
| P1 | `name: spinexr_yolo11s_p2` cố định trong config, `exist_ok: false` | Chạy lại lần hai là crash; đổi tên bằng tay thì mất dấu vết |
| P2 | Weights ở `runs/<name>/`, eval JSON ở `results/`, ảnh vis ở thư mục thứ ba | Không có một chỗ duy nhất trả lời "mô hình này ra sao" |
| P3 | Không lưu git commit, hash split, phiên bản thư viện cùng run | Ba tháng sau không tái lập được, không biết run nào chạy trên dữ liệu nào |
| P4 | Khối augmentation bị copy-paste giữa ba config | Thêm một biến thể = nhân bản 150 dòng; sửa chính sách augmentation phải sửa N chỗ |
| P5 | `evaluate.py` gọi thẳng `YOLO(weights)` | RT-DETR và mmdet không đi qua được đường đánh giá |
| P6 | Không có bảng so sánh chéo | README hứa "report Δ-mAP" nhưng không có gì sinh ra nó |
| P7 | Mỗi framework tự tính mAP theo cách riêng | So mAP của Ultralytics với mAP của MMDetection là so táo với cam |

P7 là vấn đề nghiêm trọng nhất và cũng là vấn đề ít lộ ra nhất. Nó không làm hỏng thứ gì cho tới
lúc ta công bố một bảng so sánh sai.

## 2. Nguyên tắc thiết kế

1. **Adapter không được sinh metrics.** Mỗi framework chỉ có nhiệm vụ tạo ra predictions thô.
   Một evaluator duy nhất biến predictions thành số. Đây là điều làm cho bảng so sánh bảo vệ được.
2. **Một run là một thư mục tự chứa.** Đọc thư mục đó là biết đủ mọi thứ, không phải đi tìm nơi khác.
3. **Bản ghi khoa học nằm trong git.** Metrics, manifest, report được commit; weights, output thô và
   **mọi pixel ảnh bệnh nhân** thì không. Lịch sử thí nghiệm nằm trong `git log`, phản biện diễn ra
   trong PR.
4. **Giao thức đánh giá bị đóng băng trong code, không phải trong YAML.** Đổi giao thức là được
   phép, nhưng phải bump version và các run thuộc hai version khác nhau không được xếp chung bảng.
5. **Không bao giờ ghi đè.** Chạy lại tạo run mới. Đĩa rẻ hơn kết quả bị mất.
6. **Không có file chia sẻ có thể ghi.** Mọi bảng tổng hợp đều dẫn xuất được từ các manifest, để năm
   người làm trên năm nhánh không xung đột.

## 3. Layout

### 3.1 Configs

```
configs/
├── classes.yaml                 # giữ nguyên
├── data.yaml                    # giữ nguyên
├── yolo11s-p2.yaml              # giữ nguyên (kiến trúc Ultralytics)
├── base/
│   ├── aug_medical.yaml         # chính sách augmentation dùng chung
│   ├── data_default.yaml        # split, imgsz, cache, workers, expected_splits_sha256
│   ├── eval_protocol.yaml       # phải khớp hằng số trong protocol.py, nếu không thì lỗi
│   └── reference_baselines.yaml # số đã công bố, kèm trích dẫn
├── models/
│   ├── yolo11s_p2.yaml
│   ├── rtdetr_l.yaml
│   ├── sparse_rcnn_r50.yaml
│   └── ...                      # mỗi kiến trúc một file
└── experiments/
    ├── E000_smoke.yaml          # toolchain smoke, 500 ảnh (thay cho --prototype cũ)
    ├── E001_yolo11s_p2_baseline.yaml
    ├── E002_yolo11s_p2_mixup015.yaml
    └── ...                      # thường 8-15 dòng mỗi file
```

### 3.2 Thư mục thí nghiệm

```
experiments/
├── LEADERBOARD.md               # git — tự sinh, dẫn xuất hoàn toàn
├── .gitignore
└── runs/
    └── 20260828-1435__E001_yolo11s_p2_baseline__c437e5f/
        ├── manifest.json            git   ← nguồn duy nhất để dựng leaderboard
        ├── config.resolved.yaml     git
        ├── train_metrics.jsonl      git
        ├── REPORT.md                git
        ├── eval/
        │   ├── val_metrics.json     git
        │   ├── test_metrics.json    git
        │   └── val_predictions.json  — bị ignore, nặng
        ├── plots/                   git — CHỈ biểu đồ tổng hợp, tối đa 4 file
        ├── qualitative/              — bị ignore, chứa pixel bệnh nhân
        ├── weights/                  — bị ignore
        └── framework/                — bị ignore, output thô của ultralytics/mmdet
```

`experiments/.gitignore`:

```
runs/*/weights/
runs/*/framework/
runs/*/qualitative/
runs/*/eval/*_predictions.json
```

`.gitignore` gốc bỏ dòng `runs/` chặn tất cả (giữ nguyên `*.pt`, `wandb/`).

### 3.3 Ranh giới dữ liệu bệnh nhân (bắt buộc)

Dataset nằm dưới PhysioNet Restricted License. Commit một ảnh X-quang lên repo là vi phạm giấy phép,
và git thì không quên. Vì vậy:

- `plots/` **chỉ** chứa biểu đồ tổng hợp: PR curve, AP per-class, đường loss và val mAP theo epoch,
  confusion matrix. Không bao giờ chứa pixel ảnh.
- Ảnh overlay GT-vs-pred (thứ mà `visualize_predictions` hiện tại sinh ra, và là công cụ phân tích
  giá trị nhất cho một dự án y tế) đi vào `qualitative/`, luôn bị gitignore.
- Có một test tự động kiểm tra `plots/` không chứa file nào có nguồn gốc từ ảnh dataset.

**Lỗi tiềm ẩn có sẵn cần vá kèm:** `scripts/evaluate.py` hiện ghi ảnh overlay vào
`results/eval_<run>_<split>_samples/`, mà `results/` **không có** trong `.gitignore`. Thư mục đó
chưa từng được tạo nên chưa xảy ra sự cố, nhưng chạy `make eval` rồi `git add -A` là dính. Vá
`.gitignore` cho `results/` ngay ở PR 1, đừng đợi tới lúc xoá `scripts/evaluate.py` ở PR 2.

### 3.4 Danh tính run

```
run_id = "{YYYYMMDD-HHMM}__{meta.name}__{git_short_sha}"
```

Sắp xếp được theo thời gian, tự nói ra nó là thí nghiệm nào ở commit nào. Working tree bẩn thì thêm
hậu tố `-dirty` vào phần sha, vì khi đó sha là một lời nói dối. Trùng hoàn toàn thì thêm `-2`.

### 3.5 manifest.json

```json
{
  "run_id": "...",
  "experiment": "E001_yolo11s_p2_baseline",
  "framework": "ultralytics",
  "status": "done",
  "protocol_version": 1,
  "git": { "commit": "c437e5f", "branch": "...", "dirty": false },
  "data": {
    "splits_sha256": { "train": "...", "val": "...", "test": "..." },
    "coco_gt_sha256": { "val": "...", "test": "..." },
    "n_images": { "train": 6711, "val": 1678, "test": 2077 }
  },
  "detection_postprocess": {
    "kind": "nms", "iou": 0.6, "max_det": 300
  },
  "env": {
    "python": "3.11.9", "torch": "2.3.1", "cuda": "12.1",
    "ultralytics": "8.2.0", "gpu": "NVIDIA GeForce RTX 4060 8GB"
  },
  "timing": { "started_at": "...", "finished_at": "...", "duration_s": 18432 },
  "metrics_summary": { "val_map50": 0.358, "val_map50_95": 0.191 },
  "wandb_run_id": "abc123",
  "seed": 42
}
```

`status` nhận `running` / `done` / `failed` / `killed`. Ghi `running` ngay khi bắt đầu để một run bị
kill giữa chừng vẫn để lại dấu vết thay vì biến mất. **Run `failed` vẫn sinh REPORT.md** — "OOM ở
batch=8 imgsz=1024 trên 4060" là thông tin khoa học, không phải rác.

`metrics_summary` là bản sao rút gọn của `eval/val_metrics.json`, có mặt để dựng leaderboard mà
không phải mở mọi file eval.

## 4. Config composition

### 4.1 Cơ chế

Khoá `extends:` nhận danh sách đường dẫn tương đối so với `configs/`. Giải quyết theo thứ tự sâu
trước, deep-merge dict, file sau đè file trước, nội dung của chính file đè lên tất cả. Phát hiện
vòng lặp thì báo lỗi.

```yaml
# configs/experiments/E002_yolo11s_p2_mixup015.yaml
extends: [experiments/E001_yolo11s_p2_baseline.yaml]

meta:
  name: yolo11s_p2_mixup015
  hypothesis: "mixup=0.15 phục hồi AP lớp hiếm mà không phá localization vật thể nhỏ"
  baseline: yolo11s_p2_baseline
train:
  mixup: 0.15
```

### 4.2 Schema

Config đã resolve có đúng sáu namespace top-level:

| Namespace | Nội dung |
|---|---|
| `meta` | `name`, `description`, `hypothesis`, `baseline`, `tags`. `name` mặc định lấy theo tên file config (bỏ đuôi `.yaml`); khai báo tường minh thì đè lên. Đây là khoá gom nhóm seed ở leaderboard, nên hai biến thể khác nhau phải có `name` khác nhau. `baseline` trỏ tới **tên thí nghiệm khác**, không phải một run id |
| `framework` | `ultralytics` \| `mmdet` \| `hf` — chọn adapter |
| `model` | `arch`, `init_weights`, tham số riêng của kiến trúc, **kể cả tham số hậu xử lý phát hiện** (NMS iou, hoặc num_queries với họ DETR) |
| `data` | `yaml`, `imgsz`, `cache`, `workers`, `expected_splits_sha256` (mốc chuẩn cho R2, không truyền xuống framework) |
| `train` | kwargs truyền thẳng cho framework (epochs, lr0, augmentation, ...) |
| `eval` | `protocol_version`, `score_threshold`, `max_det` — chỉ ba trường, xem mục 4.4 |

### 4.3 Hai guardrail

**G1 — khoá lạ ở top level thì lỗi ngay.** Chặn lỗi kinh điển: gõ `mix_up: 0.15` thay vì `mixup`,
framework im lặng bỏ qua, người chạy tưởng đã kiểm chứng mixup trong khi chưa hề.

**G2 — `eval:` phải khớp hằng số trong `protocol.py`.** Xem mục 4.4.

### 4.4 Giao thức đánh giá — đóng băng trong code

Bản đầu của spec này để giao thức trong `configs/base/eval_protocol.yaml` và cho R1 so run với file
đó. Cách đó **tự phá được**: sửa file là mọi run sau đều "khớp", trong khi run cũ đã đo bằng giao
thức khác. Chốt chặn tự vô hiệu hoá.

Cách làm đúng:

```python
# src/spinexr/experiments/protocol.py
PROTOCOL_VERSION = 1
PROTOCOL = {"score_threshold": 0.001, "max_det": 300}
```

`configs/base/eval_protocol.yaml` phải khớp hằng số này, lệch thì báo lỗi lúc load. Đổi giao thức =
sửa hằng số **và** bump `PROTOCOL_VERSION`. Leaderboard **gom nhóm theo protocol version** và không
xếp chung hai version — số cũ vẫn giữ nguyên giá trị, chỉ nằm ở bảng khác.

**Giao thức chỉ còn hai trường, và đó là chủ ý.** Bản đầu có `conf`, `iou`, `tta`; cả ba đều sai:

- **`tta` bị bỏ.** Ultralytics `augment=True`, TTA pipeline của MMDet, và HF (không có sẵn) là ba
  thứ khác nhau. Gọi chúng là "cùng giao thức" là nói dối. TTA là mẹo triển khai; muốn đo thì làm
  thành trục thí nghiệm riêng với `name` riêng.
- **`iou` (ngưỡng NMS) bị chuyển sang `model:`.** Nó **vô nghĩa với họ DETR** — RT-DETR và
  Deformable DETR dùng set prediction, không có NMS. Ranh giới cũ đặt NMS vào vùng "protocol" là
  sai: **NMS là một phần của model**, không phải của thước đo. Cách mỗi framework sinh tập box được
  ghi vào `manifest.detection_postprocess` như thuộc tính của model, không giả vờ là biến kiểm soát.
- **`conf` đổi tên thành `score_threshold`** cho đúng bản chất: nó là ngưỡng cắt đuôi trước khi tính
  AP, áp dụng được cho mọi họ model.

## 5. Adapter

### 5.1 Giao diện

```python
class Adapter(Protocol):
    framework: str

    def fit(self, cfg: ResolvedConfig, run: RunDir) -> None:
        """Train. Ghi checkpoint vào run.weights_dir, log epoch vào
        run.train_metrics_path theo schema mục 5.5. KHÔNG trả về metrics."""

    def predict(self, cfg: ResolvedConfig, run: RunDir, split: str) -> Path:
        """Chạy inference trên split. Ghi predictions dạng COCO detections
        và trả về đường dẫn. KHÔNG tính mAP."""

    def describe_postprocess(self, cfg: ResolvedConfig) -> dict:
        """Mô tả cách adapter sinh tập box (nms + tham số, hay set_prediction).
        Đi thẳng vào manifest.detection_postprocess."""
```

Đăng ký bằng decorator `@register("mmdet")`. Import framework thực hiện lazy bên trong hàm, để
thiếu mmdet không làm hỏng `import spinexr`.

### 5.2 Định dạng predictions

Danh sách COCO detections, toạ độ tuyệt đối theo pixel của ảnh gốc:

```json
[{"image_id": 42, "category_id": 0, "bbox": [x, y, w, h], "score": 0.87}]
```

`image_id` là số nguyên do `coco.py` gán, ổn định giữa các lần chạy vì bắt nguồn từ thứ tự sắp xếp
của file split. Adapter lọc theo `score_threshold` và cắt ở `max_det` của giao thức, không làm gì
thêm.

### 5.3 Ba adapter

| Adapter | Ghi chú |
|---|---|
| `ultralytics` | YOLO và RT-DETR. Chuyển từ code hiện có. Callback log metrics theo epoch giữ nguyên |
| `mmdet` | Cần `coco.py` sinh COCO GT (chính là TODO đang ghi ở `configs/train_sparse_rcnn.yaml`). Chạy qua API mmdet, parse log của nó thành `train_metrics.jsonl` |
| `hf` | `AutoModelForObjectDetection` + training loop tự viết. Nặng nhất |

### 5.4 Ground truth dùng chung

`coco.py` chuyển nhãn YOLO của một split thành COCO GT **một lần**, cache tại
`data/splits/coco_{split}.json`. Mọi mô hình được chấm trên đúng file đó. Hash của file GT được ghi
vào manifest.

### 5.5 Schema bắt buộc của `train_metrics.jsonl`

Mỗi framework đặt tên loss khác nhau: YOLO cho `box/cls/dfl_loss`, RT-DETR cho `giou/cls/l1_loss`,
mmdet và HF lại khác nữa. Nếu không ép schema chung thì các luật R5, R6, R7 sẽ **âm thầm không chạy**
trên adapter nào quên ghi trường chúng cần — đúng loại lỗi tệ nhất.

Mỗi dòng bắt buộc có:

```json
{"epoch": 12, "val_map50": 0.331, "losses": {"box_loss": 1.42, "cls_loss": 0.88}}
```

`epoch` và `val_map50` là bắt buộc; `losses` là dict tự do. Adapter thiếu trường bắt buộc thì test
fail — đây là điều kiện nghiệm thu của mỗi adapter, không phải khuyến nghị.

**`val_map50` ở đây là số của framework, không phải của evaluator chung.** Nó chỉ dùng để chẩn đoán
hội tụ (R5/R6/R7) và vẽ đường cong. **Không được** đưa lên bảng so sánh hay trích dẫn ở bất kỳ đâu
— mọi con số công bố đều đến từ mục 6. Câu này phải xuất hiện cả trong docstring của
`train_metrics.jsonl` writer, vì sáu tháng nữa sẽ có người định trích nhầm nó.

## 6. Evaluator dùng chung

Module `src/spinexr/experiments/evaluate.py` nhận `(coco_gt.json, predictions.json)` và không biết
framework nào đã tạo ra predictions.

### 6.1 Chỉ số cốt lõi (pycocotools COCOeval)

`mAP@0.5`, `mAP@0.5:0.95`, per-class `AP50` / `AP75`, `AP_small` / `AP_medium` / `AP_large`, `AR@100`.

Lý do dùng pycocotools chứ không lấy số của framework: con số 33.15% của MICCAI 2021 là COCO-style
AP@0.5. Ultralytics tính mAP khác (nội suy 101 điểm so với trapezoid, matching IoU khác). Code hiện
tại lấy số của Ultralytics rồi so với số COCO của bài báo — một sai lệch âm thầm. Dùng pycocotools
là so đúng thước đo.

### 6.2 Phân tích lỗi

| Đầu ra | Câu hỏi nó trả lời | PR |
|---|---|---|
| Confusion matrix có cột `background` | Lớp nào đang bị nuốt thành nền? Đây đúng là failure mode đã ghi nhận: 71-93% lesion hiếm biến thành background trong khi mAP toàn cục vẫn đẹp | 3 |
| FN theo bucket diện tích bbox (small/medium/large) | Thước đo trực tiếp cho giả thuyết của P2 head. Không có nó thì "P2 giúp vật thể nhỏ" chỉ là niềm tin | 3 |
| P/R per-class tại ngưỡng vận hành | mAP là số để báo cáo; P/R tại ngưỡng triển khai là số bác sĩ thực sự gặp | 3 |
| Phân loại FP kiểu TIDE: `Cls` / `Loc` / `Both` / `Dupe` / `Bkg` | Model sai vì không thấy, hay thấy mà gọi nhầm tên? Hai bệnh, hai cách chữa | 4 |

TIDE nằm ở PR riêng vì đây là **khối code thuật toán mới lớn nhất của cả dự án** (~200 dòng, nhiều
ca biên trong việc gán FP vào đúng loại). Ba dòng đầu bảng đủ để REPORT.md có giá trị ngay; TIDE
trượt tiến độ cũng không chặn gì.

### 6.3 Định dạng đầu ra

`eval/{split}_metrics.json`, có `schema_version` và `protocol_version`, key sắp xếp cố định để
`git diff` giữa hai run đọc được bằng mắt.

## 7. REPORT.md

Bảy mục, sinh bằng jinja2 từ `templates/report.md.j2`.

1. **Header** — run id, giả thuyết lấy từ `meta.hypothesis`, trạng thái, protocol version
2. **Config diff so với cha** — chỉ in thứ đã đổi so với config mà nó `extends`. Đọc năm dòng là
   biết thí nghiệm này thay đổi cái gì
3. **Provenance** — commit, dirty flag, hash split, GPU, phiên bản thư viện, `detection_postprocess`
4. **Kết quả** — bảng global và per-class, kèm cột Δ so với thí nghiệm ở `meta.baseline`
5. **Plots** — tối đa 4 biểu đồ tổng hợp: PR curve, AP per-class, loss + val mAP theo epoch,
   confusion matrix. Ép metadata tất định (`matplotlib` không nhét timestamp) để regenerate không
   sinh blob mới khi hình không đổi
6. **Phản biện tự động** — mục 8
7. **Ghi chú của người** — nằm giữa `<!-- BEGIN HUMAN -->` và `<!-- END HUMAN -->`

Sinh lại report **phải bảo toàn** khối ghi chú tay. Đây là hành vi bắt buộc, có test riêng.

## 8. Phản biện tự động

| # | Luật | Mức | Ý nghĩa |
|---|---|---|---|
| R1 | `eval:` lệch hằng số `protocol.py`, hoặc protocol version khác baseline đang so | FAIL | `NOT COMPARABLE`, không xếp chung bảng |
| R2 | Hash split khác mốc chuẩn | FAIL | Dữ liệu đổi giữa chừng, mọi so sánh vô hiệu |
| R3 | Có class `AP50 < 0.3` | WARN | Liệt kê tên class |
| R4 | Trên 50% GT của một class rơi vào background | FAIL | Class sụp đổ, mAP toàn cục đang che giấu |
| R5 | Best epoch dưới 20% lịch trình | WARN | LR quá cao hoặc schedule thừa |
| R6 | Best epoch là epoch cuối | WARN | Chưa hội tụ, nên tăng epochs |
| R7 | val mAP giảm từ 5 epoch liên tiếp khi train loss vẫn giảm | WARN | Overfit |
| R8 | \|Δ mAP50 so với baseline\| nhỏ hơn độ lệch giữa các seed | NOTE | Chưa kết luận được, cần chạy seed thứ hai |
| R9 | Git working tree dirty lúc train | WARN | Run này không tái lập được |

R8 là luật quan trọng nhất về mặt khoa học. "Hơn baseline 0.4 điểm phần trăm" là vô nghĩa nếu chưa
biết dao động giữa các seed là bao nhiêu. Layout mới làm việc chạy nhiều seed thành gần như miễn
phí: cùng config, đổi `train.seed`, ra run id khác, không cần thêm hạ tầng gì.

**Nguồn của "mốc chuẩn" trong R2.** `configs/base/data_default.yaml` giữ trường
`expected_splits_sha256` (git-tracked, vì `data/splits/split_info.json` bị gitignore nên không dùng
được). R2 so hash trong manifest với trường này. Nếu trường còn `null` (lần đầu tiên) thì R2 cho
NOTE "chưa đặt mốc" kèm hash đo được, để người chạy dán vào config và chốt mốc — không phải FAIL.

**Nguồn của "độ lệch giữa các seed" trong R8.** Lấy từ các run cùng `meta.name`, cùng protocol
version, quét được từ các manifest. Dưới hai seed thì chưa ước lượng được phương sai, R8 cho NOTE
"chưa có ước lượng phương sai — cần chạy seed thứ hai trước khi kết luận". Từ hai seed trở lên thì
so `|Δ|` với độ lệch chuẩn gộp của nhóm baseline và nhóm challenger.

Mỗi luật là một hàm thuần nhận `(metrics, manifest, train_metrics, all_manifests)` và trả về
`Verdict(level, message)`. Mỗi luật có một test riêng với metrics giả.

## 9. Registry dẫn xuất và LEADERBOARD.md

Bản đầu của spec này có `experiments/registry.jsonl` append-only, git-tracked. Đó là một **máy sinh
merge conflict**: năm người trên năm nhánh cùng append vào một file thì xung đột mỗi lần merge.

Bỏ hẳn file đó. Registry được **dựng bằng cách quét `experiments/runs/*/manifest.json`**. Không còn
file chia sẻ có thể ghi nào. `LEADERBOARD.md` là thứ dẫn xuất hoàn toàn — xung đột thì chạy lại
`leaderboard` chứ không merge tay.

```
## Protocol version 1

| Experiment            | Seeds | mAP@0.5        | Δ vs baseline | So sánh được? | Report |
|-----------------------|-------|----------------|---------------|---------------|--------|
| sparse_rcnn_r50       | 1     | 0.3315         | —  (baseline) | ✅            | [→]    |
| yolo11s_p2_baseline   | 3     | 0.358 ± 0.011  | +2.65 pp      | ✅            | [→]    |
| rtdetr_l              | 1     | 0.341          | +0.95 pp      | ✅            | [→]    |
| yolo11s_p2_tta        | 1     | 0.402          | —             | ❌ R1         | [→]    |

_[published — chưa tái lập]_ Sparse R-CNN, Cao et al. MICCAI 2021: mAP@0.5 = 33.15%
```

Gom nhóm theo `meta.name`; từ hai seed trở lên hiện `mean ± std`. **Mỗi protocol version một bảng
riêng.** Run vi phạm R1 hoặc R2 vẫn hiện nhưng bị đánh dấu và không được xếp hạng — thấy được mà
không lừa được ai.

Baseline Sparse R-CNN chỉ chạy được ở giai đoạn cuối, nên trước đó cột Δ sẽ trống.
`configs/base/reference_baselines.yaml` giữ con số 33.15% kèm trích dẫn, hiển thị ở dòng riêng gắn
nhãn `[published — chưa tái lập]`. Có mốc để so ngay mà không giả vờ rằng ta đã tự đo được nó.

## 10. CLI

Một entry point duy nhất, `scripts/experiment.py`:

```bash
python scripts/experiment.py run --config configs/experiments/E002.yaml
python scripts/experiment.py run --config configs/experiments/E002.yaml --seed 43
python scripts/experiment.py run --config configs/experiments/E002.yaml --dry-run
python scripts/experiment.py run --resume <run_id>
python scripts/experiment.py eval    --run <run_id> --split test
python scripts/experiment.py report  --run <run_id>
python scripts/experiment.py compare --runs <A> <B> <C>
python scripts/experiment.py leaderboard
python scripts/experiment.py list --framework mmdet --status done
```

`--dry-run` resolve config, chạy validate, in ra YAML đã merge, không tốn GPU. Dùng nhiều nhất khi
đang nặn hàng loạt biến thể.

`--resume <run_id>` ghi tiếp vào đúng run dir cũ thay vì tạo run mới, và nối lại **cùng một W&B
run** (logic giữ `wandb_id` liền mạch trong `train.py` hiện tại phải được mang sang, không viết
lại). Train nhiều giờ trên RTX 4060 8GB mà mất resume là mất thật.

`compare` in bảng ra stdout và không ghi file — nó là công cụ tra cứu nhanh. Bảng bền vững duy nhất
là `LEADERBOARD.md`.

**Sở hữu vòng đời W&B thuộc về `run.py`, không phải adapter.** `run.py` gọi `wandb.init` / `finish`
và ghi `wandb_run_id` vào manifest; adapter chỉ log vào run đang mở. Để adapter tự làm thì ba
adapter lặp cùng một đoạn code và sẽ lệch nhau.

Makefile rút gọn: thêm `make exp CONFIG=...` và `make leaderboard`; giữ `make sanity`,
`make preflight`, `make lint`, `make test`, toàn bộ nhóm data và deploy; xoá `train`, `train-list`,
`train-baseline`, `train-yolo11s-p2`, `train-rt-detr`, `eval`.

Chế độ `--prototype` cũ (smoke 500 ảnh) không còn là một cờ mà trở thành
`configs/experiments/E000_smoke.yaml` — cùng một cơ chế với mọi thí nghiệm khác, không phải đường
code riêng.

## 11. Migration

### Xoá

- `scripts/train.py`
- `scripts/evaluate.py`
- `src/spinexr/training/` (cả ba file)
- `configs/train_yolo11s_p2.yaml`, `configs/train_rt_detr.yaml`, `configs/train_sparse_rcnn.yaml`
- Sáu target trong `Makefile`

Ba file config cũ chứa nhiều comment giải thích *vì sao* chọn từng hyperparameter — ví dụ lý do
`freeze: 10` dựa trên phân bố lớp hiếm, hay lý do bỏ mixup với P2 head. **Toàn bộ phần chữ đó
chuyển nguyên vẹn** sang `configs/models/*.yaml` và `configs/base/aug_medical.yaml`. Không mất dòng
nào. Đây là điều kiện nghiệm thu của PR 2, không phải việc tuỳ nghi.

Tương tự, `visualize_predictions` trong `scripts/evaluate.py` **không bị xoá mà được chuyển** thành
`plots.py::save_qualitative_samples`, ghi vào `qualitative/`. Đây là công cụ phân tích giá trị nhất
cho một dự án ảnh y tế; bản đầu của spec bỏ sót nó.

### Thêm

```
src/spinexr/experiments/
├── __init__.py
├── protocol.py     # PROTOCOL_VERSION + hằng số giao thức
├── config.py       # extends, deep-merge, validate, kiểm tra giao thức
├── run.py          # RunDir, sinh run_id, manifest, vòng đời W&B
├── coco.py         # YOLO → COCO GT, cache
├── evaluate.py     # pycocotools + phân tích lỗi
├── critique.py     # R1..R9
├── report.py       # jinja2 → REPORT.md, bảo toàn khối ghi chú tay
├── plots.py        # biểu đồ tổng hợp + ảnh định tính (vào qualitative/)
├── registry.py     # quét manifest → LEADERBOARD.md
└── adapters/
    ├── __init__.py # registry + @register
    ├── base.py     # Protocol
    ├── ultralytics.py
    ├── mmdet.py
    └── hf.py
scripts/experiment.py
templates/report.md.j2
configs/{base,models,experiments}/
experiments/.gitignore
```

### Sửa

| File | Thay đổi |
|---|---|
| `src/spinexr/constants.py` | `RUNS_DIR` → `EXPERIMENTS_DIR` |
| `scripts/sanity_overfit.py` | Output sang `experiments/_sanity/` |
| `tests/test_pipeline_preflight.py` | Viết lại quanh API mới |
| `src/modal_app/app.py` | Đường dẫn weights mặc định ở dòng 338 |
| `.gitignore` | Thêm `results/` (vá lỗi tiềm ẩn mục 3.3, làm ngay ở PR 1); bỏ `runs/` chặn tất cả; thêm rule hẹp cho `experiments/` |
| `pyproject.toml` | `pycocotools`, `matplotlib`, `jinja2` chuyển từ dev sang core; thêm extras `mmdet`, `hf` |
| `docs/training.md`, `docs/config.md`, `docs/metrics.md`, `docs/train_yaml_explained.md`, `docs/smoke_test.md` | Cập nhật theo layout mới |
| `README.md` | Mục 4 và mục 6 |

Không có run nào tồn tại trên đĩa (`runs/` chưa được tạo), nên không phải migrate dữ liệu cũ.

## 12. Test

| Module | Test then chốt |
|---|---|
| `protocol.py` + `config.py` | `eval_protocol.yaml` lệch hằng số thì lỗi lúc load; chuỗi `extends` nhiều tầng; thứ tự ưu tiên khi merge; khoá lạ báo lỗi; phát hiện vòng lặp `extends` |
| `run.py` | Định dạng run_id (kể cả hậu tố `-dirty`); các trường của manifest; không bao giờ ghi đè; resume ghi tiếp đúng run dir và nối lại đúng W&B run |
| `coco.py` | Chuyển đổi YOLO sang COCO trên nhãn tổng hợp; `image_id` ổn định giữa các lần chạy |
| `evaluate.py` | GT và pred tổng hợp có đáp án biết trước: pred hoàn hảo cho 1.0, không pred cho 0.0, trường hợp IoU biên 0.5 |
| `critique.py` | Mỗi luật R1–R9 một test với metrics giả |
| `report.py` | Sinh lại report không xoá khối ghi chú tay |
| `registry.py` | Quét manifest; gom nhóm seed; render `mean ± std`; tách bảng theo protocol version |
| `adapters/*` | Mỗi adapter phải ghi `train_metrics.jsonl` có đủ `epoch` và `val_map50`; xác nhận `predict` ghi predictions và không trả metrics |
| Bảo mật dữ liệu | `plots/` không chứa file nào bắt nguồn từ pixel dataset |

## 13. Chia PR

| PR | Nội dung | Repo còn chạy được sau PR? |
|---|---|---|
| 1 | `protocol.py`, `config.py`, `run.py`, khung CLI, `--dry-run`; vá `.gitignore` cho `results/` | Có — đường cũ còn nguyên |
| 2 | Adapter ultralytics, `coco.py`, evaluator; chạy E001 end-to-end; chuyển `visualize_predictions` sang `plots.py`; xoá `scripts/train.py`, `scripts/evaluate.py`, `src/spinexr/training/` | Có — đường mới thay thế hoàn toàn |
| 3 | `critique.py`, `report.py`, `registry.py`, leaderboard, confusion matrix + FN theo diện tích | Có |
| 4 | Phân loại FP kiểu TIDE | Có |
| 5 | Adapter mmdet (mở khoá baseline Sparse R-CNN) và adapter hf | Có |

Bản đầu gộp TIDE vào PR 3 và gộp hai adapter vào một PR. Tách ra vì TIDE là hạng mục rủi ro tiến độ
cao nhất, còn HF object detection cần training loop tự viết — không nên để một PR chứa hai khối
nặng độc lập.

## 14. Những gì cố tình không làm

- **Không dùng Hydra.** `@hydra.main` đổi working directory và chiếm quyền CLI, buộc viết lại toàn
  bộ entry point typer hiện có. Cơ chế `extends` deep-merge chỉ tốn khoảng 40 dòng và dự đoán được.
- **Không dùng MLflow.** `mlruns/` là cây thư mục hash, không đọc và không diff được bằng mắt trong
  git — đá thẳng vào yêu cầu mỗi mô hình một thư mục review qua PR.
- **Không tự động tuning hyperparameter.** Sweep là việc riêng, làm sau nếu cần; hạ tầng này không
  cản trở nó.
- **Không versioning dataset bằng DVC.** Hash của file split trong manifest đã đủ phát hiện dữ liệu
  bị đổi, mà không thêm một công cụ nữa cho team năm người.
- **Không giữ shim tương thích ngược** cho `scripts/train.py`. Không có run cũ, không có người dùng
  ngoài, giữ shim chỉ tạo hai đường làm cùng một việc.
- **Không đưa TTA vào giao thức so sánh.** Xem mục 4.4 — ba framework hiện thực TTA khác nhau nên
  không thể là biến kiểm soát.

## 15. Nhật ký sửa đổi

**2026-08-28, sau vòng review đầu tiên** — vá 10 phát hiện:

1. Giao thức đóng băng chuyển từ YAML sang hằng số trong `protocol.py` + `PROTOCOL_VERSION`; trước
   đó guardrail tự phá được bằng cách sửa một file (mục 4.4)
2. Bỏ `tta` khỏi giao thức, chuyển ngưỡng NMS sang `model:` vì nó vô nghĩa với họ DETR (mục 4.4)
3. Thêm ranh giới dữ liệu bệnh nhân: `plots/` chỉ biểu đồ tổng hợp, `qualitative/` bị gitignore; vá
   luôn lỗi tiềm ẩn `results/` chưa được gitignore (mục 3.3)
4. Ép schema bắt buộc cho `train_metrics.jsonl`, kèm cảnh báo `val_map50` là số của framework và
   không được trích dẫn (mục 5.5)
5. Bỏ `registry.jsonl`, dựng registry bằng cách quét manifest để tránh merge conflict (mục 9)
6. `meta.baseline_run` (run id cứng) đổi thành `meta.baseline` (tên thí nghiệm) (mục 4.2)
7. Thêm `run --resume` và yêu cầu mang nguyên logic nối W&B run (mục 10)
8. Chỉ định `run.py` sở hữu vòng đời W&B, không phải adapter (mục 10)
9. Tách TIDE thành PR riêng vì là hạng mục rủi ro tiến độ cao nhất (mục 6.2, 13)
10. Giới hạn 4 biểu đồ, ép metadata tất định để tránh phình git (mục 7)

Kèm hai sửa nhỏ: `--prototype` trở thành `E000_smoke.yaml`, và run `failed` vẫn sinh REPORT.md.
