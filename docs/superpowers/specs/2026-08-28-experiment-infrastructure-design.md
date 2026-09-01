# Hạ tầng thí nghiệm đa mô hình — Design

**Ngày:** 2026-08-28
**Trạng thái:** PR 1 và PR 2 đã hiện thực xong. Xem nhật ký sửa đổi ở cuối cho những chỗ spec sai và đã được thực tế sửa lại.
**Phạm vi:** `configs/`, `experiments/` (mới), `src/spinexr/experiments/` (mới), `scripts/`, `Makefile`, `docs/`, và một thay đổi có chủ đích trong `src/spinexr/data/splitter.py` (mục 3.6)
**Không đụng tới:** `src/modal_app/` (trừ một đường dẫn mặc định)

---

## 1. Vấn đề

Repo hiện tại chạy được đúng một mô hình một lần. Sắp tới sẽ thử nhiều kiến trúc thuộc ba framework
khác nhau, nên tám điểm sau trở thành vật cản:

| # | Vấn đề hiện tại | Hệ quả khi thử nhiều mô hình |
|---|---|---|
| P1 | `name:` cố định trong config, `exist_ok: false` | Chạy lại lần hai là crash; đổi tên bằng tay thì mất dấu vết |
| P2 | Weights ở `runs/<name>/`, eval JSON ở `results/`, ảnh vis ở thư mục thứ ba | Không có một chỗ duy nhất trả lời "mô hình này ra sao" |
| P3 | Không lưu git commit, hash split, phiên bản thư viện cùng run | Ba tháng sau không tái lập được |
| P4 | Khối augmentation bị copy-paste giữa ba config | Thêm một biến thể = nhân bản 150 dòng |
| P5 | `evaluate.py` gọi thẳng `YOLO(weights)` | RT-DETR và mmdet không đi qua được đường đánh giá |
| P6 | Không có bảng so sánh chéo | README hứa "report Δ-mAP" nhưng không có gì sinh ra nó |
| P7 | Mỗi framework tự tính mAP theo cách riêng | So mAP của Ultralytics với mAP của MMDetection là so táo với cam |
| P8 | `train.txt` lặp dòng tới 7× để cân bằng lớp | Ultralytics đọc file đó nên **được cân bằng lớp miễn phí**; adapter đọc COCO JSON thì không. Các model sẽ nhìn thấy phân bố lớp khác nhau trên tập lệch 46× |

P7 và P8 là hai vấn đề nghiêm trọng nhất, và cũng là hai vấn đề ít lộ ra nhất. Chúng không làm hỏng
thứ gì cho tới lúc ta công bố một bảng so sánh sai.

## 2. Nguyên tắc thiết kế

1. **Adapter không được sinh metrics.** Mỗi framework chỉ tạo ra predictions thô. Một evaluator duy
   nhất biến predictions thành số. Đây là điều làm cho bảng so sánh bảo vệ được.
2. **Một run là một thư mục tự chứa.**
3. **Bản ghi khoa học nằm trong git.** Metrics, manifest, report được commit; weights, output thô và
   **mọi pixel ảnh bệnh nhân** thì không.
4. **Không có file chia sẻ có thể ghi.** Mọi bảng tổng hợp đều dẫn xuất từ các manifest, để năm người
   trên năm nhánh không xung đột.
5. **Không bao giờ ghi đè.** Chạy lại tạo run mới.
6. **Một sự thật ở đúng một chỗ.** Không có bản sao nào có thể trôi lệch khỏi bản gốc — không cache
   metrics vào manifest, không mirror hằng số vào YAML, không giữ hai hash của cùng một sự việc.

Nguyên tắc 6 là bài học của vòng review thứ hai: bản đầu của spec này tự vi phạm nó ba lần.

## 3. Layout

### 3.1 Configs

```
configs/
├── classes.yaml                 # sự thật cấp dataset, của ta
├── data.yaml                    # cấp dataset, schema Ultralytics (giữ ở root: path: ../data)
├── archs/                       # schema của FRAMEWORK, ta truyền thẳng, không validate
│   └── yolo11s-p2.yaml          #   (config .py của mmdet sẽ vào đây ở PR 3)
├── base/
│   └── default.yaml             # augmentation dùng chung + split/imgsz/cache/workers
├── models/
│   ├── yolo11s_p2.yaml          # extends: base/default.yaml
│   ├── rtdetr_l.yaml
│   ├── sparse_rcnn_r50.yaml
│   └── ...
└── experiments/
    ├── E000_smoke.yaml          # toolchain smoke (thay cho --prototype cũ)
    ├── E001_yolo11s_p2_baseline.yaml
    └── ...                      # thường 8-15 dòng mỗi file
```

Không có `eval_protocol.yaml` và không có `reference_baselines.yaml` — xem mục 4.4 và mục 9.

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
        ├── REPORT.md                git — tự sinh, ghi đè mỗi lần
        ├── NOTES.md                 git — người viết, KHÔNG BAO GIỜ tự sinh
        ├── eval/
        │   ├── val_metrics.json     git
        │   ├── test_metrics.json    git
        │   └── val_predictions.json  — bị ignore, nặng
        ├── plots/                   git — đúng 3 file, xem mục 7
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

**`REPORT.md` và `NOTES.md` là hai file tách rời, và đó là chủ ý.** Bản đầu của spec để ghi chú tay
nằm trong REPORT.md giữa cặp mốc `<!-- BEGIN HUMAN -->`, và yêu cầu bộ sinh bảo toàn khối đó — tức
là một phép **merge hai chiều trên file tự sinh**, với đủ ca biên: thiếu mốc, trùng mốc, mốc nằm
trong code fence, người viết ra ngoài khối rồi mất chữ. File riêng mà generator không bao giờ mở thì
không thể mất nội dung vì bug regenerate. Rẻ hơn và bền hơn.

### 3.3 Ranh giới dữ liệu bệnh nhân (bắt buộc)

Dataset nằm dưới PhysioNet Restricted License. Commit một ảnh X-quang lên repo là vi phạm giấy phép,
và git thì không quên.

- `plots/` chỉ chứa biểu đồ tổng hợp. Ảnh overlay GT-vs-pred đi vào `qualitative/`, luôn bị gitignore.
- **Bất biến được cưỡng chế tại đúng nơi pixel được ghi ra:** `plots.py::save_qualitative_samples`
  **từ chối** mọi đích đến nằm ngoài `qualitative/`, và có test cho sự từ chối đó.
- Test thứ hai: khẳng định `runs/*/qualitative/` khớp với gitignore hiệu lực.

Bản đầu của spec yêu cầu một test "`plots/` không chứa file nào bắt nguồn từ pixel dataset". Bỏ nó:
**không thể kiểm chứng nguồn gốc của một file PNG.** Mọi hiện thực chỉ là proxy (mẫu tên file, kích
thước, allowlist hàm vẽ), và một proxy xanh khiến người ta ngừng suy nghĩ về một vi phạm giấy phép
mà git sẽ nhớ mãi. Như vậy còn tệ hơn không có test.

> Lỗi tiềm ẩn `results/` chưa được gitignore đã được vá ở commit `ca73521`. Không còn việc phải làm.

### 3.4 Danh tính run

```
run_id = "{YYYYMMDD-HHMM}__{meta.name}__{git_short_sha}"
```

Working tree bẩn thì thêm hậu tố `-dirty` vào phần sha, vì khi đó sha là một lời nói dối. Trùng hoàn
toàn thì thêm `-2`.

### 3.5 manifest.json

```json
{
  "run_id": "...",
  "experiment": "yolo11s_p2_baseline",
  "framework": "ultralytics",
  "status": "running",
  "protocol_version": 1,
  "seed": 42,
  "git_commit": "c437e5f",
  "git_dirty": false,
  "splits_sha256": { "train": "...", "val": "...", "test": "..." },
  "preprocessing": { "content_sha256": "...", "n_images": 10466,
                     "params": { "clahe_clip_limit": 2.0, "channels": 1, "target_size": 1024 } },
  "n_images": { "train": 6720, "val": 1669, "test": 2077 },
  "test_eval_count": 0,
  "env": { "python": "3.11.15", "torch": "2.13.0", "cuda": "13.0",
           "ultralytics": "8.4.38", "gpu": "Tesla T4" },
  "started_at": "...", "finished_at": "...", "duration_s": 18432,
}
```

`preprocessing` được thêm sau khi phát hiện `splits_sha256` chỉ băm **danh sách đường dẫn**, nên
mù trước mọi thay đổi tiền xử lý — xem mục 8, luật C1.

Ví dụ `env` ở trên là số đo thật từ một run Modal T4. Bản trước ghi "RTX 4060 8GB", chép lại từ
comment của config cũ mà không kiểm chứng; máy local thực tế là RTX 3050 Laptop 4 GB, và đó chính
là lý do training chuyển sang Modal.

16 trường, không phải 25. Đã bỏ: `metrics_summary` (bản sao có thể trôi lệch khỏi `eval/*.json` —
đúng loại bug spec này sinh ra để chặn; ≤60 run thì đọc thẳng file gốc mất vài mili-giây),
`coco_gt_sha256` (dẫn xuất tất định từ `splits_sha256` — hai hash cho một sự việc),
`detection_postprocess` (không ai đọc; thông tin đã nằm trong `config.resolved.yaml` cùng thư mục),
`git.branch` (nhánh bị xoá, commit thì không).

`env` thu thập generic bằng `importlib.metadata.version` trên một danh sách tên ngắn, không viết tay
theo từng framework.

**`status` chỉ có ba giá trị: `running` / `done` / `failed`.** Bản đầu có `killed` — một trạng thái
**không thể ghi được**: process bị OOM, bị reboot, bị Ctrl-C thì không ai chạy code để ghi gì cả, nên
run đó nằm lại ở `running` vĩnh viễn và leaderboard tích tụ hàng zombie. Thay bằng luật hiển thị:
manifest `running` có mtime cũ hơn 12 giờ thì leaderboard render là `presumed dead`. Không cần
wrapper, không cần atexit.

**Run `failed` vẫn sinh REPORT.md** — "OOM ở batch=8 imgsz=1024 trên 4060" là thông tin khoa học.

### 3.6 Bỏ oversampling — thay bằng loss weighting

`data/splits/train.txt` hiện có **12313 dòng cho 6720 ảnh duy nhất** (đo trực tiếp), do
`compute_image_oversample_factors()` trong `src/spinexr/data/splitter.py` nhân bản mẫu của lớp hiếm
tới 7×. `val.txt` (1669) và `test.txt` (2077) không lặp.

Hệ quả là P8: adapter Ultralytics đọc thẳng `train.txt` nên hưởng cân bằng lớp miễn phí, còn adapter
mmdet/HF đọc COCO JSON thì không — trừ khi mỗi adapter tự nhân bản lại. Khi đó "mọi model được chấm
trên cùng dữ liệu" đúng ở khâu eval và **sai ở khâu train**, làm hỏng chính tuyên bố của tài liệu này.

**Quyết định: bỏ oversampling ngoại tuyến.** `make split` sinh `train.txt` không lặp dòng; cân bằng
lớp chuyển sang **loss weighting / focal loss khai báo trong config của từng model** — thứ mà cả ba
framework đều có. Một đường dữ liệu duy nhất cho mọi adapter, và đòn bẩy cân bằng lớp trở thành một
trục thí nghiệm tường minh thay vì một hiệu ứng phụ ẩn trong định dạng file.

**Cách thực hiện rẻ hơn nhiều so với dự tính ban đầu.** `scripts/split_dataset.py` đã có sẵn cờ
`--max-oversample`, và docstring của `compute_image_oversample_factors()` ghi rõ "Pass `max_dup=1` to
disable oversampling entirely". Nên việc cần làm chỉ là **đổi giá trị mặc định từ 8 xuống 1** — không
xoá hàm, không xoá bốn test của nó, không mất phần docstring giải thích vì sao chọn sqrt thay vì
tuyến tính.

Giữ lại hàm còn đúng hơn về mặt thiết kế: mục tiêu không phải là cấm oversampling mà là **không để nó
bật ngầm và chỉ tác dụng lên một framework**. Mặc định tắt thì cả ba adapter thấy cùng một dữ liệu;
ai muốn nghiên cứu oversampling vẫn bật được tường minh, và khi đó `splits_sha256` đổi nên C1 sẽ chặn
việc đem run đó so với run không bật.

Đây là thay đổi duy nhất chạm vào data pipeline. Nó rẻ vì chưa có run nào tồn tại để làm mất giá trị.
Hash split thay đổi, đó là điều mong đợi.

## 4. Config composition

### 4.1 Cơ chế — chuỗi cha đơn

`extends:` nhận **một chuỗi** (không phải danh sách). Đi ngược lên theo chuỗi, deep-merge con đè cha.
Vòng lặp thì báo lỗi.

```
base/default.yaml  ←  models/yolo11s_p2.yaml  ←  experiments/E001.yaml  ←  experiments/E002.yaml
```

**Vì cha là đơn nên `base/` chỉ được có một file.** Bản trước liệt kê `aug_medical.yaml` *và*
`data_default.yaml`, nhưng một config chỉ `extends` được một cha — file thứ hai sẽ không bao giờ nằm
trong chuỗi. Hai file luôn cùng áp dụng thì thực ra là một file: gộp thành `base/default.yaml`.

```yaml
# configs/experiments/E002_yolo11s_p2_mixup015.yaml — toàn bộ file
extends: experiments/E001_yolo11s_p2_baseline.yaml
meta:
  name: yolo11s_p2_mixup015
  hypothesis: "mixup=0.15 phục hồi AP lớp hiếm mà không phá localization vật thể nhỏ"
  baseline: yolo11s_p2_baseline
train:
  mixup: 0.15
```

Bản đầu cho `extends:` nhận danh sách với phân giải sâu-trước — tức là đa kế thừa có thứ tự phân
giải, đúng thứ khiến defaults list của Hydra làm mọi người bối rối, trong khi mục 14 lại chê Hydra vì
phức tạp. Thứ ta thực sự cần là một **chuỗi**, không phải lưới. Khoảng 40 dòng, không có MRO phải
giải thích, phát hiện vòng lặp còn ba dòng.

### 4.2 Schema — năm namespace

| Namespace | Nội dung |
|---|---|
| `meta` | `name`, `description`, `hypothesis`, `baseline`, `tags`. `name` mặc định lấy theo tên file (bỏ đuôi `.yaml`). Đây là khoá gom nhóm seed ở leaderboard. `baseline` trỏ tới **tên thí nghiệm khác**, không phải một run id |
| `framework` | `ultralytics` \| `mmdet` \| `hf` — chọn adapter |
| `model` | `arch`, `init_weights`, tham số riêng của kiến trúc, tham số hậu xử lý (NMS iou, num_queries), và **trọng số cân bằng lớp** (mục 3.6) |
| `data` | `yaml`, `imgsz`, `cache`, `workers`, `limit_train_images` (null = dùng hết; `E000_smoke.yaml` đặt 500) |
| `train` | kwargs truyền thẳng cho framework |

Không còn namespace `eval:` — xem mục 4.4.

### 4.3 Guardrail G1 — khoá lạ ở top level thì lỗi ngay

Chặn lỗi kinh điển: gõ `mix_up: 0.15` thay vì `mixup`, framework im lặng bỏ qua, người chạy tưởng đã
kiểm chứng mixup trong khi chưa hề. Rẻ, và bắt đúng bug có thật.

### 4.4 Giao thức đánh giá — hai hằng số, một chỗ

```python
# trong src/spinexr/experiments/__init__.py
PROTOCOL_VERSION = 1
PROTOCOL = {"score_threshold": 0.001, "max_det": 300}
```

Đặt ở `__init__.py` chứ không phải `run.py`: ba nơi cùng đọc nó — `run.py` đóng dấu vào manifest,
`evaluate.py` ghi vào file metrics, và adapter dùng để lọc predictions. Để trong `run.py` thì adapter
phải import ngược lên module điều phối chính nó.

`run.py` đóng dấu thẳng vào manifest. Hết. Không có YAML, không có namespace `eval:`, không có
guardrail G2, không có luật kiểm tra trôi lệch.

Bản đầu để giao thức trong YAML. Bản vá thứ nhất nhận ra cách đó tự phá được (sửa file là mọi run sau
đều "khớp") nên chuyển sang hằng số — **nhưng vẫn giữ luôn cả file YAML lẫn namespace `eval:`, rồi
thêm code chứng minh cả ba khớp nhau, rồi thêm luật R1 chứng minh lại lần nữa lúc phản biện.** Ba
biểu diễn của hai con số, cộng hai lớp kiểm tra. Một namespace config mà giá trị hợp lệ duy nhất là
một hằng số thì không phải là config. Xoá cả ba lớp: freeze mạnh hơn vì giờ hai con số chỉ tồn tại ở
đúng một chỗ.

Đổi giao thức = sửa hằng số **và** bump `PROTOCOL_VERSION`. Leaderboard tách bảng theo version.

**Giao thức chỉ có hai trường, và đó là chủ ý.** `tta` bị bỏ vì Ultralytics `augment=True`, TTA
pipeline của MMDet, và HF (không có sẵn) là ba thứ khác nhau — gọi chúng là "cùng giao thức" là nói
dối. Ngưỡng NMS chuyển vào `model:` vì nó **vô nghĩa với họ DETR** (set prediction, không có NMS):
NMS là một phần của model, không phải của thước đo.

## 5. Adapter

### 5.1 Giao diện — hai method

```python
class Adapter(Protocol):
    framework: str
    def fit(self, cfg: ResolvedConfig, run: RunDir) -> None: ...
    def predict(self, cfg: ResolvedConfig, run: RunDir, split: str) -> Path: ...
```

Bản vá thứ nhất thêm method thứ ba `describe_postprocess()`. Bỏ: nó ra đời chỉ để điền một trường
manifest mà không ai đọc, trong khi thông tin đó đã nằm trong `config.resolved.yaml` **cùng thư mục**.
Một method của interface mà nhiệm vụ là chép dữ liệu từ file A sang file B thì không phải interface.

`Protocol` 12 dòng nằm luôn trong `adapters/__init__.py`, không cần file `base.py` riêng.

### 5.2 Định dạng predictions — ba quy ước phải chốt

```json
[{"image_id": 1734829901, "category_id": 0, "bbox": [x, y, w, h], "score": 0.87}]
```

Ba chỗ mà một sai lệch âm thầm sẽ tạo ra bảng so sánh sai mà không hề crash:

**(a) Không gian toạ độ = ảnh JPG trong `data/interim/images/` đúng như trên đĩa.** Không phải DICOM
gốc — `scripts/convert_dicoms.py` đã resize về `DEFAULT_IMAGE_SIZE = 1024` cạnh dài. Adapter phải gỡ
letterbox padding trước khi ghi. Đây là nguồn kinh điển của chênh lệch 2-3 điểm mAP. Có helper dùng
chung và test round-trip một box đã biết trên **ảnh không vuông**.

**(b) `category_id` giữ 0-based, khớp `configs/classes.yaml`.** COCO theo thông lệ đánh từ 1; YOLO từ
0; mmdet và HF mỗi bên một quy ước `label2id`. Lệch một đơn vị thì **mọi AP per-class dịch sang lớp
bên cạnh** trong khi mAP toàn cục vẫn trông hợp lý. Test khẳng định ánh xạ tên lớp ↔ id ở cả GT lẫn
từng adapter.

**(c) `image_id` = hash ổn định của đường dẫn ảnh, không phải số thứ tự dòng.** Bản đầu nói id ổn định
"vì bắt nguồn từ thứ tự sắp xếp của file split" — sai ngay cả sau mục 3.6, vì thứ tự dòng đổi khi
split đổi. Hash đường dẫn thì độc lập với thứ tự.

> Cụ thể: `int.from_bytes(sha256(rel_path.encode()).digest()[:7], "big")` — pycocotools yêu cầu
> `image_id` là số nguyên, và 7 byte thì luôn dương và vừa int64. **Tuyệt đối không dùng `hash()` của
> Python:** nó bị muối theo `PYTHONHASHSEED` nên đổi giữa hai tiến trình, và mọi predictions sinh ra
> ở lần chạy khác sẽ không khớp GT — im lặng cho ra mAP bằng 0.

Adapter lọc theo `score_threshold` và cắt ở `max_det`, không làm gì thêm.

### 5.3 Ground truth dùng chung và cache

`coco.py` chuyển nhãn YOLO của một split thành COCO GT, cache tại
`data/splits/coco_{split}__{split_sha8}.json`. **Tên cache mang hash của split** — chạy lại `make
split` với seed khác thì cache cũ không bao giờ bị đọc nhầm. Bản đầu cache theo tên split trần và
không nhắc gì tới invalidation; trong một tài liệu mà toàn bộ mục đích là khả năng so sánh, đó là chỗ
hụt nghiêm trọng nhất.

Giao diện công khai đúng một hàm: `coco.get_or_build(split) -> Path`. Adapter mmdet và hf gọi nó để
lấy đường dẫn COCO GT làm đầu vào train/val; `evaluate.py` gọi nó để lấy GT đem chấm. Adapter
ultralytics không cần (nó đọc thẳng `configs/data.yaml`), nhưng GT đem chấm vẫn là file này — cùng
một GT cho cả ba.

### 5.4 Ba adapter

| Adapter | Ghi chú |
|---|---|
| `ultralytics` | YOLO và RT-DETR. Chuyển từ code hiện có |
| `mmdet` | Chạy qua API mmdet, parse log của nó thành `train_metrics.jsonl` |
| `hf` | `AutoModelForObjectDetection` + training loop tự viết. Nặng nhất, ở PR cuối |

> Vòng review thứ hai đề nghị cắt hẳn adapter `hf` vì "không họ kiến trúc nào chỉ HF mới mở khoá
> được". Lập luận đó không đúng: DINO (detection) có trong mmdet, nhưng **DINOv2 và backbone
> ViT/timm thì không** — và đó là phần đã được chọn tường minh khi chốt phạm vi. Giữ.

### 5.5 Schema `train_metrics.jsonl`

```json
{"epoch": 12, "val_map50": 0.331, "losses": {"box_loss": 1.42}}
```

`epoch` và `val_map50` **bắt buộc**, cưỡng chế bằng test nghiệm thu của từng adapter. `losses` **tuỳ
chọn, dict tự do** — bản vá trước ép schema loss xuyên framework chỉ để phục vụ đúng một luật phản
biện (phát hiện overfit), mà luật đó đã bị cắt (mục 8). Ép chuẩn hoá tên loss trên ba framework để
nuôi một luật không tồn tại là chi phí thuần.

**`val_map50` ở đây là số của framework, không phải của evaluator chung.** Chỉ dùng để chẩn đoán hội
tụ và vẽ đường cong. **Không được** đưa lên bảng so sánh hay trích dẫn ở bất kỳ đâu. Câu này phải nằm
trong docstring của writer.

## 6. Evaluator dùng chung

`src/spinexr/experiments/evaluate.py` nhận `(coco_gt.json, predictions.json)` và không biết framework
nào tạo ra predictions. Đây là hạt nhân của cả tài liệu, khoảng 220 dòng.

**Chỉ số cốt lõi (pycocotools COCOeval):** `mAP@0.5`, `mAP@0.5:0.95`, per-class `AP50`/`AP75`,
`AP_small`/`AP_medium`/`AP_large`, `AR@100`.

Lý do dùng pycocotools chứ không lấy số của framework: con số 33.15% của MICCAI 2021 là COCO-style
AP@0.5. Ultralytics tính khác (nội suy 101 điểm vs trapezoid, matching IoU khác). Code hiện tại lấy
số Ultralytics rồi so với số COCO của bài báo — một sai lệch âm thầm.

**Phân tích lỗi — ba đầu ra, tất cả ở PR 2:**

| Đầu ra | Câu hỏi nó trả lời |
|---|---|
| Confusion matrix có cột `background` | Lớp nào đang bị nuốt thành nền? Đúng failure mode đã ghi nhận: 71-93% lesion hiếm biến thành background trong khi mAP toàn cục vẫn đẹp |
| FN theo bucket diện tích bbox | Thước đo trực tiếp cho giả thuyết của P2 head. Không có nó thì "P2 giúp vật thể nhỏ" chỉ là niềm tin |
| P/R per-class tại ngưỡng vận hành | mAP là số để báo cáo; P/R tại ngưỡng triển khai là số bác sĩ thực sự gặp |

**Phân loại FP kiểu TIDE bị cắt.** Nó là khối thuật toán mới lớn nhất của dự án (~200 dòng, nhiều ca
biên), đồng thời là hạng mục **ít làm đổi quyết định nhất**: failure mode đã biết là lesion hiếm rơi
vào background, mà confusion matrix cộng P/R per-class đã nói ra điều đó *và* nói ra cách chữa (loss
weighting, ROI crop — đã có sẵn trong escalation path của `configs/train_yolo11s_p2.yaml`). Nếu sau
này thực sự cần: `pip install tidecv`, đừng tự viết.

`eval/{split}_metrics.json` có `schema_version` và `protocol_version`, key sắp xếp cố định để
`git diff` giữa hai run đọc được bằng mắt.

## 7. REPORT.md

Sinh bằng f-string và `textwrap`, khoảng 110 dòng, **không dùng jinja2** — một dependency lõi mới và
một file template sống tách khỏi code điền nó, để đổi lấy đúng con số không lợi ích ở quy mô này.

Sáu mục:

1. **Header** — run id, `meta.hypothesis`, status, protocol version
2. **Config của thí nghiệm** — in nguyên văn file `experiments/E00x.yaml` (8-15 dòng). Với chuỗi cha
   đơn thì file đó **chính là diff** so với cha; không cần bộ so sánh config đã resolve
3. **Provenance** — commit, dirty, hash split, GPU, phiên bản thư viện
4. **Kết quả** — bảng global và per-class, cột Δ so với thí nghiệm ở `meta.baseline`
5. **Plots** — ba file: confusion matrix, AP per-class, và đường hội tụ.

   Bản trước ghi hai file, với lý do "đường loss đi lên W&B". **W&B không tồn tại trong dự án
   này** — PR 1 xoá `src/spinexr/training/` và mang theo import `wandb` duy nhất. Thêm nó lại
   nghĩa là thêm một dịch vụ ngoài và một tài khoản bắt buộc cho nhóm năm sinh viên làm trên dữ
   liệu có giấy phép hạn chế; bỏ nó thì mất đường hội tụ. Chọn bỏ, và vẽ đường đó từ
   `train_metrics.jsonl` vốn đã chứa sẵn số.

   Kèm theo, yêu cầu "ép metadata matplotlib tất định" **quay lại** — nó bị cắt vì cho rằng
   không commit ảnh nữa. Giờ có commit ảnh, nên nó cần thiết, và có test khẳng định hai lần vẽ
   cùng dữ liệu ra byte y hệt.
6. **Phản biện tự động** — mục 8

Ghi chú của người nằm ở `NOTES.md` riêng (mục 3.2). `report` ghi đè REPORT.md không cần suy nghĩ.

**Run `failed` phải sinh được report với dữ liệu khuyết.** Một run chết ở epoch 0 thì
`train_metrics.jsonl` rỗng và chưa có `eval/`: mục 4 và 5 in "không có dữ liệu", C3/C4/C5 im lặng bỏ
qua thay vì ném lỗi. Mục 3 (provenance) và thông điệp lỗi mới là thứ đáng đọc trong trường hợp đó —
và cũng là lý do run `failed` vẫn đáng sinh report.

`train_metrics.jsonl` là bản ghi hội tụ duy nhất và bền vững. Không có W&B để mất, và C3/C4 đọc
thẳng file đó.

## 8. Phản biện tự động — sáu luật

| # | Luật | Mức | Ý nghĩa |
|---|---|---|---|
| C1 | Hai run đem so nhau khác `splits_sha256` **hoặc** khác `preprocessing.content_sha256` | FAIL | Đo trên dữ liệu khác nhau, so sánh vô hiệu |
| C2 | Trên 50% GT của một class rơi vào background | WARN | Class sụp đổ, mAP toàn cục đang che giấu |
| C3 | Best epoch dưới 20% lịch trình | WARN | LR quá cao hoặc schedule thừa |
| C4 | Best epoch là epoch cuối | WARN | Chưa hội tụ, nên tăng epochs |
| C5 | \|Δ mAP50 so với baseline\| nhỏ hơn độ lệch giữa các seed | NOTE | Chưa kết luận được, cần seed thứ hai |
| C6 | Thí nghiệm này đã chấm trên `test` quá một lần | WARN | Xem bên dưới |

Khoảng 80 dòng, nằm trong `report.py` (nó là khách hàng duy nhất). Không có framework `Verdict`
pluggable, không có chữ ký thống nhất cho "rule plugin" — không ai viết plugin luật.

**C6 là luật quan trọng nhất và là luật mới.** Không có gì trong bản trước ngăn việc chấm cả 30 kiến
trúc lên tập test chính thức 2077 ảnh rồi chọn cái cao nhất — làm vậy thì **đó không còn là tập test**,
mà là tập val thứ hai, và con số công bố bị thổi phồng. Nó cũng phá luôn phép so với MICCAI 2021, vốn
báo cáo 33.15% trên tập test dùng đúng một lần. Cơ chế giữ ở mức ngu nhất có thể: `manifest`
`test_eval_count` đếm lên mỗi lần `eval --split test`. Chọn model vẫn phải dựa trên `val`.

**C6 cộng dồn trên toàn bộ run cùng `meta.name`, không đọc một run.** Chấm test cho ba seed của cùng
một thí nghiệm vẫn là tiêu ba lần ngân sách test của thí nghiệm đó. `test_eval_count` cũng là **trường
duy nhất của manifest bị ghi lại sau khi run kết thúc** — mọi trường khác viết một lần rồi bất biến.

**Vì sao C1 phải so hai hash chứ không một.** `splits_sha256` băm **danh sách đường dẫn**. Chạy
lại `make convert` với clip limit CLAHE khác, hay đổi số kênh, thì mọi file split **giống hệt từng
byte** trong khi mọi ảnh phía sau đã đổi — C1 sẽ im lặng và hai run trên dữ liệu nhìn khác hẳn nhau
vẫn được so như thể cùng dataset. `scripts/convert_dicoms.py` ghi
`data/interim/preprocessing.json` (tham số chuyển đổi + hash trên một mẫu ảnh tất định), manifest
mang theo trong trường `preprocessing`, và C1 so cả hai.

Lỗ này mở ra đúng vào lúc bắt đầu thí nghiệm tiền xử lý — và đó là việc sắp làm, vì đo trên nhãn
cho thấy CLAHE (cân bằng histogram *cục bộ*) xoá đúng loại quan hệ cường độ *toàn cục* định nghĩa
Vertebral collapse và Spondylolysthesis, hai lớp yếu nhất và là hai lớp có **0%** bbox thuộc bucket
"small" của COCO.

**C5 lấy phương sai từ các run cùng `meta.name`, cùng protocol version**, quét từ manifest. Dưới hai
seed thì in "chưa có ước lượng phương sai — cần seed thứ hai". Ở 10-20 giờ một run trên một 4060,
phần lớn thời gian nó sẽ in đúng câu đó — trung thực và đáng in, nhưng là một chuỗi ký tự, không phải
một hệ thống.

**Đã cắt bốn luật khỏi bản trước:**
- *Trôi lệch giao thức* — chết theo mục 4.4, không còn gì để trôi.
- *Class nào có AP50 < 0.3* — với lệch 46× thì luật này kêu ở **100% số run, mãi mãi**. Cảnh báo có
  tần suất bắn 100% không phải cảnh báo, mà là bảng per-class ngay phía trên đọc lại thành câu.
- *Overfit (val mAP giảm 5 epoch liên tiếp)* — `patience: 25` đã xử lý, đường loss đã cho thấy, và nó
  là khách hàng duy nhất của schema loss xuyên framework ở mục 5.5.
- *Working tree dirty* — `run_id` đã kết thúc bằng `-dirty` và manifest đã có `git_dirty: true`. Luật
  đọc một boolean rồi in lại chính boolean đó là nghi thức.

Và *class sụp đổ vào background* hạ từ FAIL xuống WARN: nó sẽ bắn ở phần lớn run đầu, mà để FAIL thì
sẽ dạy team bỏ qua FAIL — làm hỏng C1, cái FAIL duy nhất không được phép bỏ qua.

## 9. LEADERBOARD.md

Dựng bằng cách **quét `experiments/runs/*/manifest.json`** rồi đọc `eval/val_metrics.json` tương ứng.
Không có file registry nào. Bản đầu có `experiments/registry.jsonl` append-only git-tracked — một máy
sinh merge conflict cho năm người trên năm nhánh. Không còn file chia sẻ có thể ghi thì không còn
xung đột; `LEADERBOARD.md` là thứ dẫn xuất hoàn toàn, xung đột thì chạy lại chứ không merge tay.

```
## Protocol version 1

| Experiment            | Seeds | mAP@0.5        | Δ vs baseline | Ghi chú | Report |
|-----------------------|-------|----------------|---------------|---------|--------|
| sparse_rcnn_r50       | 1     | 0.3271         | — (baseline)  |         | [→]    |
| yolo11s_p2_baseline   | 3     | 0.358 ± 0.011  | +3.09 pp      |         | [→]    |
| rtdetr_l              | 1     | 0.341          | +1.39 pp      | C5      | [→]    |
| yolo11s_p2_mixup015   | 1     | —              | —             | presumed dead | [→] |

_[published — chưa tái lập]_ Sparse R-CNN, Cao et al. MICCAI 2021: mAP@0.5 = 33.15%
```

Dòng cuối là một chuỗi hằng trong `leaderboard.py`. Bản đầu đề xuất `configs/base/reference_baselines.yaml`
— một file YAML, một loader và một schema để chứa một con số và một trích dẫn.

**Phân giải `meta.baseline`:** từ hai seed trở lên thì so **trung bình với trung bình**; một seed thì
lấy **run mới nhất**. Bản trước viết "run tốt nhất" — sai về thống kê: lấy best-of-N cho baseline mà
lấy trung bình cho challenger là so sánh thiên vị, đúng loại lỗi tài liệu này tự nhận sinh ra để chặn.

## 10. CLI — bốn lệnh

```bash
python scripts/experiment.py run --config configs/experiments/E002.yaml [--seed 43] [--dry-run]
python scripts/experiment.py run --resume <run_id>
python scripts/experiment.py eval   --run <run_id> --split test
python scripts/experiment.py report --run <run_id>
python scripts/experiment.py leaderboard
```

Bản đầu có tám lệnh con. Cắt `compare` (in ra bảng mà leaderboard đã render từ cùng dữ liệu) và
`list` (lọc thư mục có tên đã chứa sẵn tên thí nghiệm — `ls experiments/runs/` cộng với mắt là đủ).
`eval` và `report` **phải** tách khỏi `run` để sinh lại không cần train lại; đó là nhu cầu thật.

`--resume <run_id>` ghi tiếp vào run dir cũ. Bản trước yêu cầu "nối lại cùng một W&B run, mang
nguyên logic giữ `wandb_id`" — **không có logic đó để mang**: nó bị xoá cùng
`src/spinexr/training/` ở PR 1. Resume rút gọn về đúng bản chất: trỏ ultralytics vào `last.pt`, và
không truyền thêm kwargs nào (ultralytics khôi phục toàn bộ tham số từ checkpoint; truyền lại sẽ âm
thầm ghi đè lịch trình mà nửa đầu run đã train). **Resume ở commit khác thì từ chối**, trừ khi có cờ tường minh; run_id
khai một sha, mà các epoch sau lại do code khác sinh ra, là một lỗ hổng tái lập trong chính tài liệu
lấy tái lập làm mục đích.


Makefile: thêm `make exp CONFIG=...` và `make leaderboard`; giữ `sanity`, `preflight`, `lint`, `test`,
nhóm data và deploy; xoá `train`, `train-list`, `train-baseline`, `train-yolo11s-p2`, `train-rt-detr`,
`eval`.

## 11. Migration

### Xoá
`scripts/train.py` · `scripts/evaluate.py` · `src/spinexr/training/` · `configs/train_{yolo11s_p2,rt_detr,sparse_rcnn}.yaml` · sáu target Makefile

(`compute_image_oversample_factors()` **không** bị xoá — chỉ đổi mặc định, xem mục 3.6.)

Ba file config cũ chứa nhiều comment giải thích *vì sao* chọn từng hyperparameter — lý do `freeze: 10`
dựa trên phân bố lớp hiếm, lý do bỏ mixup với P2 head. **Toàn bộ phần chữ đó chuyển nguyên vẹn** sang
`configs/models/*.yaml` và `configs/base/default.yaml`. Điều kiện nghiệm thu của PR 1, không phải
việc tuỳ nghi — lập luận đó không tái dựng lại được.

`visualize_predictions` **không bị xoá mà chuyển** thành `plots.py::save_qualitative_samples`, ghi vào
`qualitative/`. Với một dự án ảnh y tế, nhìn ảnh sai thật là công cụ phân tích giá trị nhất.

### Thêm — bảy module
```
src/spinexr/experiments/
├── __init__.py     # PROTOCOL_VERSION + PROTOCOL (mục 4.4)
├── config.py       # chuỗi extends, deep-merge, G1
├── run.py          # RunDir, run_id, manifest, resume guards
├── coco.py         # YOLO → COCO GT, cache theo hash split
├── evaluate.py     # pycocotools + confusion matrix + FN buckets + P/R
├── report.py       # REPORT.md bằng f-string + sáu luật phản biện
├── plots.py        # 2 biểu đồ + ảnh định tính (vào qualitative/)
├── leaderboard.py  # quét manifest → LEADERBOARD.md
└── adapters/
    ├── __init__.py # Protocol + @register
    ├── ultralytics.py · mmdet.py · hf.py
scripts/experiment.py · configs/{base,models,experiments}/ · experiments/.gitignore
```

### Sửa

| File | Thay đổi |
|---|---|
| `scripts/split_dataset.py` | `max_oversample` mặc định 8 → 1 (mục 3.6). `splitter.py` không đổi |
| `src/spinexr/constants.py` | `RUNS_DIR` → `EXPERIMENTS_DIR` |
| `scripts/sanity_overfit.py` | Output sang `experiments/_sanity/` |
| `src/modal_app/app.py` | Đường dẫn weights mặc định ở dòng 338 |
| `.gitignore` | Bỏ `runs/` chặn tất cả; thêm rule hẹp cho `experiments/`. (`results/` đã xong ở `ca73521`) |
| `pyproject.toml` | `pycocotools` + `matplotlib` từ dev sang core; thêm extras `mmdet`, `hf`. **Không thêm jinja2** |
| 5 file `docs/*.md` + `README.md` §4, §6 | Cập nhật theo layout mới |

**`tests/test_pipeline_preflight.py` là hạng mục riêng, không phải một ô trong bảng: 390 dòng phải
viết lại quanh API mới.** Đây là khối công việc ẩn lớn nhất của cả migration; nó cần người phụ trách
và một dòng riêng trong kế hoạch.

Không có run nào tồn tại trên đĩa, nên không phải migrate dữ liệu cũ.

## 12. Test

| Module | Test then chốt |
|---|---|
| `config.py` | Chuỗi `extends` nhiều tầng; thứ tự ưu tiên khi merge; khoá lạ báo lỗi; phát hiện vòng lặp |
| `run.py` | Định dạng run_id kể cả hậu tố `-dirty`; không bao giờ ghi đè; resume ghi tiếp đúng run dir và **từ chối khi thiếu checkpoint hoặc khi commit đã đổi** |
| `coco.py` | Ánh xạ tên lớp ↔ `category_id` (quy ước (b)); `image_id` ổn định khi thứ tự dòng đổi (quy ước (c)); cache không bị đọc nhầm khi split đổi |
| Toạ độ | Round-trip một box đã biết qua letterbox, trên **ảnh không vuông** (quy ước (a)) |
| `evaluate.py` | GT/pred tổng hợp có đáp án biết trước: pred hoàn hảo → 1.0, không pred → 0.0, IoU biên 0.5 |
| `report.py` | Sáu luật phản biện trên metrics giả |
| `leaderboard.py` | Quét manifest; gom nhóm seed; `mean ± std`; tách bảng theo protocol version; render `presumed dead` |
| `adapters/*` | Mỗi adapter ghi `train_metrics.jsonl` có đủ `epoch` + `val_map50`; `predict` ghi predictions và không trả metrics |
| Dữ liệu bệnh nhân | `save_qualitative_samples` **từ chối** đích ngoài `qualitative/`; `qualitative/` khớp gitignore |

Bỏ mệnh lệnh "mỗi luật một test riêng" — đó là ~250 dòng test nhiều fixture cho ~80 dòng số học.

## 13. Chia PR — ba, không phải năm

| PR | Nội dung | Kết quả kiểm chứng được |
|---|---|---|
| 1 | `config.py`, `run.py`, `coco.py`, `evaluate.py` (**chỉ phần chỉ số cốt lõi pycocotools**), adapter ultralytics, CLI; bỏ oversampling; chuyển `visualize_predictions`. Chỉ xoá đường cũ **sau khi** một run thật đã chạy trọn trên đường mới | E001 train xong và ra metrics COCO |
| 2 | `report.py` (kèm 6 luật), `plots.py`, `leaderboard.py`, và **phần phân tích lỗi của `evaluate.py`**: confusion matrix, FN buckets, P/R per-class | REPORT.md + LEADERBOARD.md có thật |
| 3 | Adapter mmdet (mở khoá baseline Sparse R-CNN), rồi adapter hf | Δ so với baseline tái lập được |

Bản đầu tách PR 1 chỉ chứa hạ tầng với tiêu chí nghiệm thu là "bộ phân tích config phân tích được" —
một vòng review không ship được gì ai chạy được, và lỗi thiết kế ở tầng config chỉ lộ ra khi có một
run thật đi xuyên qua nó. Lát cắt dọc trước.

## 14. Những gì cố tình không làm

- **Không dùng Hydra.** `@hydra.main` đổi working directory và chiếm quyền CLI. Chuỗi cha đơn tốn ~40
  dòng và dự đoán được.
- **Không dùng MLflow.** `mlruns/` là cây thư mục hash, không đọc và không diff được bằng mắt trong
  git — đá thẳng vào yêu cầu mỗi mô hình một thư mục review qua PR.
- **Không tự viết TIDE.** Xem mục 6.
- **Không tự động tuning hyperparameter, không DVC.** Hash split trong manifest đã đủ.
- **Không giữ shim tương thích ngược** cho `scripts/train.py`.
- **Không đưa TTA vào giao thức so sánh.** Xem mục 4.4.

## 15. Nhật ký sửa đổi

**Vòng 1 — tìm lỗi đúng/sai.** Giao thức đóng băng chuyển từ YAML sang hằng số; bỏ `tta` và chuyển
NMS sang `model:`; thêm ranh giới dữ liệu bệnh nhân; ép schema `train_metrics.jsonl`; bỏ
`registry.jsonl`; `meta.baseline` trỏ tên thí nghiệm; thêm `--resume`; `run.py` sở hữu W&B; tách TIDE
thành PR riêng; giới hạn số biểu đồ.

**Vòng 2 — tìm chỗ thừa, và tìm nốt chỗ sai còn lại.** Vòng 1 vá đúng hướng nhưng để lại quá nhiều
guardrail canh guardrail: ước tính ~6000 dòng hạ tầng cho 20-60 run, gấp 3-4 lần phần khoa học nó phục
vụ, do năm sinh viên vừa xây vừa phải train model.

Cắt: `eval_protocol.yaml` + namespace `eval:` + G2 + luật trôi lệch giao thức (ba biểu diễn của hai
con số) · bốn luật phản biện · yêu cầu `losses` bắt buộc · jinja2 và cơ chế bảo toàn khối ghi chú tay
· `describe_postprocess()` · `metrics_summary` · `coco_gt_sha256` · `git.branch` ·
`reference_baselines.yaml` · `expected_splits_sha256` · TIDE · `compare` và `list` · PR 1 độc lập ·
test "plots không chứa pixel dataset" (không kiểm chứng được) · đa kế thừa trong `extends:` ·
`status: killed` (không thể ghi được).

Sửa sai: **bỏ oversampling ngoại tuyến** (P8 — lỗ hổng lớn nhất của cả tài liệu, phát hiện ở vòng
này) · chốt ba quy ước toạ độ / `category_id` / `image_id` · cache COCO theo hash split · `meta.baseline`
so trung bình với trung bình thay vì best-of-N · `--resume` từ chối khi commit đổi ·
`data.limit_train_images` cho `E000_smoke` · thêm C6 kỷ luật tập test · `test_pipeline_preflight.py`
390 dòng tách thành hạng mục riêng · mục 3.3 lạc hậu (`results/` đã vá ở `ca73521`).

Giữ nguyên bất chấp đề nghị cắt: **adapter HuggingFace** — DINOv2 và backbone ViT/timm không có trong
Ultralytics lẫn mmdet, và đây là phạm vi đã chốt tường minh.

**Vòng 3 — soi mâu thuẫn nội tại.** Chín chỗ, phần lớn do chính lần viết lại ở vòng 2 tạo ra:

1. `base/` có hai file trong khi cha là đơn — file thứ hai không bao giờ vào được chuỗi. Gộp thành
   `base/default.yaml` (mục 3.1, 4.1)
2. `PROTOCOL` để trong `run.py` buộc adapter import ngược lên module điều phối chính nó. Chuyển sang
   `experiments/__init__.py` (mục 4.4)
3. `image_id` chỉ nói "hash đường dẫn" — chưa nói phải là số nguyên cho pycocotools, và chưa cấm
   `hash()` của Python (bị muối theo `PYTHONHASHSEED`, đổi giữa hai tiến trình → mAP bằng 0 âm thầm).
   Chốt `sha256[:7]` (mục 5.2c)
4. `coco.py` chưa có giao diện công khai cho adapter mmdet/hf. Thêm `get_or_build(split)` (mục 5.3)
5. C6 nói "thí nghiệm này" nhưng `test_eval_count` là trường của một run. Chốt: cộng dồn theo
   `meta.name`, và ghi rõ đây là trường duy nhất của manifest bị ghi lại sau khi run kết thúc (mục 8)
6. "Run `failed` vẫn sinh REPORT.md" nhưng C3/C4/C5 và bảng kết quả đều giả định có dữ liệu. Chốt
   hành vi khi khuyết (mục 7)
7. Đường loss chỉ đi lên W&B, trong khi `wandb` nằm ở extras chứ không phải core. Nói rõ
   `train_metrics.jsonl` mới là bản ghi bền vững (mục 7)
8. `evaluate.py` bị xếp vào PR 1 trong khi ba đầu ra phân tích lỗi của nó nằm ở PR 2. Tách rõ trong
   bảng PR (mục 13)
9. Bảng leaderboard ví dụ lấy baseline đúng bằng 0.3315 — đọc như thể đã tái lập chính xác con số
   công bố. Đổi thành 0.3271 và tính lại hai cột Δ cho khớp (mục 9)

**Vòng 4 — đọc code lúc lập kế hoạch.** Mục 3.6 nói "gỡ `compute_image_oversample_factors()`", nhưng
`scripts/split_dataset.py` đã có sẵn cờ `--max-oversample` và docstring của chính hàm đó ghi "Pass
`max_dup=1` to disable oversampling entirely". Việc cần làm chỉ là đổi mặc định 8 → 1: giữ được hàm,
bốn test của nó, và phần docstring giải thích vì sao chọn sqrt thay vì tuyến tính. Giữ lại còn đúng
hơn về thiết kế — mục tiêu là không để oversampling bật ngầm và chỉ tác dụng lên một framework, chứ
không phải cấm nó.

Kết quả: 10 module → 7, 9 luật → 6, 8 lệnh CLI → 4, 5 PR → 3, và bỏ được một dependency lõi.

**Vòng 5 — thực thi PR 2.** Bỏ hẳn W&B thay vì hiện thực nó: spec nói `run.py` sở hữu vòng đời W&B
và `--resume` phải port logic nối run id, nhưng **cả hai đều không tồn tại** — PR 1 đã xoá import
`wandb` duy nhất cùng `src/spinexr/training/`. Thêm lại nghĩa là thêm một dịch vụ ngoài cho nhóm năm
sinh viên làm trên dữ liệu hạn chế; bỏ đi thì mất đường hội tụ, nên đường đó thành plot thứ ba vẽ từ
`train_metrics.jsonl`. Extras `[training]` bị gỡ khỏi `pyproject.toml`.

Hai lỗi phát hiện khi chạy trên dữ liệu thật, cả hai đều vô hình với unit test:

- **C5 không bao giờ kích hoạt được.** Nó đọc `meta.baseline` từ manifest, mà CLI chưa từng ghi
  trường đó. Test canh chỉ khẳng định tên luật có trong một tuple — xanh, trên một luật đã chết.
- **Độ lệch đếm theo *run* thay vì theo *seed***. Ba run smoke cùng seed 42 được báo là "2 seeds";
  hai lần chạy cùng seed chỉ khác nhau bởi tính bất định nên độ lệch ≈ 0, và độ lệch gần 0 chính là
  thứ cho một Δ vô nghĩa vượt qua kiểm tra ý nghĩa. Sai theo hướng nguy hiểm.
