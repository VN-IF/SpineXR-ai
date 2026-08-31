# Training — the experiment runner

Every model is trained through one command, writes into one self-contained
directory, and is scored by one shared evaluator. That last point is the whole
design: each framework computes mAP its own way, so a number from Ultralytics
and a number from MMDetection are two different measurements. Comparing them
directly and calling the difference a result is the failure this runner exists
to prevent.

Design rationale: [docs/superpowers/specs/2026-08-28-experiment-infrastructure-design.md](superpowers/specs/2026-08-28-experiment-infrastructure-design.md)

---

## 1. Run an experiment

```bash
make exp CONFIG=configs/experiments/E001_yolo11s_p2_baseline.yaml
```

Called without `CONFIG=`, `make exp` lists what is available. Underneath it is:

```bash
python scripts/experiment.py run --config <cfg>            # train
python scripts/experiment.py run --config <cfg> --seed 43  # a second seed
python scripts/experiment.py run --config <cfg> --dry-run  # resolve + validate, no GPU
python scripts/experiment.py eval --run <run_id>           # score with the shared evaluator
```

`--dry-run` prints the fully resolved config and validates it without touching a
GPU. Use it whenever you are shaping a new variant.

## 2. Config chain

`extends:` takes **one** parent. Walk up the chain, merge child over parent:

```
configs/base/default.yaml       shared augmentation, imgsz, workers, seed
        ↑
configs/models/yolo11s_p2.yaml  architecture, optimiser, loss weights, freeze
        ↑
configs/experiments/E001_...    hypothesis, and what this run changes
```

A new variant is usually 8-15 lines:

```yaml
extends: experiments/E001_yolo11s_p2_baseline.yaml
meta:
  name: yolo11s_p2_mixup015
  hypothesis: "mixup recovers rare-class AP without hurting small-object localisation"
  baseline: yolo11s_p2_baseline
train:
  mixup: 0.15
```

Five namespaces exist and no others: `meta`, `framework`, `model`, `data`,
`train`. **An unknown top-level key is an error, not a warning.** Writing
`mix_up` instead of `mixup` would otherwise be silently ignored by the
framework, and you would finish a 12-hour run believing you had tested
something you never enabled.

`meta.name` is how the leaderboard groups seeds, so two different variants must
never share one.

## 3. What a run leaves behind

```
experiments/runs/20260831-0930__yolo11s_p2_baseline__c437e5f/
├── manifest.json          git   commit, split hashes, env, GPU, timing, status
├── config.resolved.yaml   git   exactly what ran, after merging
├── train_metrics.jsonl    git   one line per epoch
├── REPORT.md              git   auto-generated (PR 2)
├── NOTES.md               git   yours; never generated, never overwritten
├── eval/*_metrics.json    git
├── plots/                 git   aggregate charts only
├── qualitative/           ignored — patient pixels
├── weights/               ignored — large
└── framework/             ignored — raw ultralytics output
```

The run id is `{timestamp}__{meta.name}__{git_sha}`, with `-dirty` appended when
the tree was not clean — without that marker the id would advertise a commit
that does not describe the code that ran. Re-running never overwrites; it
creates a new directory.

**`qualitative/` is gitignored and that is not negotiable.** VinDr-SpineXR is
under the PhysioNet Restricted Health Data License, and git does not forget.
`plots.py::save_qualitative_samples` refuses to write anywhere else.

## 4. Where numbers come from

| Number | Source | Citable? |
|---|---|---|
| `eval/*_metrics.json` | `evaluate.py`, via pycocotools | **Yes** — this is the only citable source |
| `train_metrics.jsonl` `val_map50` | the framework's own validator | **No** — convergence diagnosis and curves only |

The published VinDr-SpineXR baseline (Cao et al., MICCAI 2021, mAP@0.5 = 33.15%)
is COCO-style AP@0.5. Ultralytics computes mAP differently — 101-point
interpolation versus trapezoid, different IoU matching — so reading its number
and setting it beside the paper's, as the old code did, compared two different
things. pycocotools is the same ruler the paper used.

The evaluation protocol is two frozen values, defined once in
`src/spinexr/experiments/__init__.py`:

```python
PROTOCOL_VERSION = 1
PROTOCOL = {"score_threshold": 0.001, "max_det": 300}
```

TTA is deliberately absent: the three frameworks implement it differently, so
calling them "the same protocol" would be false. An NMS IoU threshold is absent
too — it is meaningless for the DETR family, which uses set prediction and no
NMS. How a model produces its final box set is a property of the model,
recorded in `model:`, not a property of the measurement.

Changing either value means bumping `PROTOCOL_VERSION`; the leaderboard groups
by version and never ranks across versions, so old numbers keep their meaning.

## 5. Before a long run

```bash
make preflight   # config validation; GPU checks auto-skip on a CPU box
make sanity      # overfit one batch — catches label/preprocessing bugs
make exp CONFIG=configs/experiments/E000_smoke.yaml   # full pipeline, 3 epochs, 320px
```

`E000_smoke` replaces the old `--prototype` flag. It is an ordinary experiment
rather than a separate code path, so the thing being smoke-tested is the thing
that actually runs. It leaves `device` unset, so it uses a GPU where one exists
and CPU otherwise. **Never cite its numbers.**

## 6. Training on a GPU you do not own

The local machine has a 4 GB RTX 3050 whose driver predates the installed torch
build, so CUDA is unavailable there. Runs go to a Modal T4 (16 GB):

```bash
modal run src/modal_app/train.py::check                          # wiring, CPU, ~free
modal run src/modal_app/train.py::upload_dataset                 # once, ~2.3 GB
modal run src/modal_app/train.py::train --config configs/experiments/E000_smoke.yaml
modal run src/modal_app/train.py::evaluate --run-id <run_id>
modal run src/modal_app/train.py::download_runs                  # bring results back for git
```

The container runs the same `scripts/experiment.py` command as a local run —
there is no separate cloud training path to drift out of sync.

Only `data/interim` and `data/splits` are uploaded, about 2.3 GB. `data/raw` is
37 GB of DICOMs that training never reads, because `make convert` already turned
them into `data/interim`.

Budget: the free tier is roughly 50 T4-hours a month, and a full 120-epoch E001
is an estimated 10-12 of them. Stop what you are not watching.

## 7. Adding a model

Same framework (Ultralytics covers YOLO and RT-DETR): add
`configs/models/<arch>.yaml` and an experiment that extends it. No code.

A different framework: add an adapter under
`src/spinexr/experiments/adapters/`, register it with `@register("name")`, and
implement two methods.

```python
def fit(self, cfg, run) -> None: ...            # train; write checkpoints and per-epoch JSONL
def predict(self, cfg, run, split) -> Path: ... # write COCO detections; return the path
```

**An adapter must not compute metrics.** It emits raw predictions; `evaluate.py`
turns them into numbers. That is what makes a cross-framework comparison mean
anything.

Three conventions a new adapter has to honour, each a place where a silent
mismatch produces a wrong table without ever crashing:

1. **Coordinates** are pixels of the JPG in `data/interim/images/`, letterbox
   padding removed. Not the original DICOM — `convert_dicoms.py` already resized
   to 1024 on the long side.
2. **`category_id` is 0-based**, matching `configs/classes.yaml`. COCO
   conventionally starts at 1; an off-by-one shifts every per-class AP onto a
   neighbouring class while global mAP still looks plausible.
3. **`image_id`** comes from `coco.image_id_for()` — a hash of the image path.
   Never Python's `hash()`, which is salted per process, so predictions from one
   run would match no ground truth in the next and produce mAP 0.0 silently.

`train_metrics.jsonl` must carry `epoch` and `val_map50` on every line;
`losses` is free-form. The convergence rules read exactly those two fields and
would silently never fire without them. Adapter tests enforce this.

## 8. Class imbalance

Offline oversampling is **off by default** (`scripts/split_dataset.py`,
`--max-oversample 1`). It duplicated lines in `train.txt`, which only the
Ultralytics adapter reads — mmdet and HF consume COCO JSON and never saw it — so
enabling it made the frameworks train on different class distributions of a
46×-imbalanced dataset, quietly invalidating the comparison.

Class balance belongs in per-model loss weighting, which all three frameworks
can express. Turning oversampling back on is allowed and changes
`splits_sha256`, which is what makes the resulting run visibly non-comparable.
