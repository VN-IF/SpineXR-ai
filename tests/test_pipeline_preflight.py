"""Automated pre-flight & smoke tests for the training pipelines.

Runs the CPU-only safety/schema tests against EVERY Ultralytics-compatible
pipeline (configs/train_yolo11s_p2.yaml, configs/train_rt_detr.yaml). The
Sparse R-CNN baseline is excluded because it lives outside Ultralytics
(MMDetection) and has its own schema; it must be smoke-tested by mmdet's
own tooling once the runner is wired in.

GPU-only smoke tests run once on a representative Ultralytics config
(YOLO11s+P2) — RT-DETR-l is heavier and would OOM on 8GB at the same
batch/imgsz, which is the wrong failure mode to test on every commit.

Usage:
    pytest tests/test_pipeline_preflight.py -v
    pytest tests/test_pipeline_preflight.py -v -k "not gpu"
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import yaml

CONFIGS_DIR = Path(__file__).parent.parent / "configs"
DATA_YAML_PATH = CONFIGS_DIR / "data.yaml"

# Every Ultralytics-compatible pipeline config goes through the schema
# and anatomical-safety tests. New pipelines added to this list are
# automatically validated.
ULTRALYTICS_CONFIGS = [
    CONFIGS_DIR / "train_yolo11s_p2.yaml",
    CONFIGS_DIR / "train_rt_detr.yaml",
]

# Reserved for the GPU smoke run — kept small enough for an 8GB card.
GPU_SMOKE_CONFIG = CONFIGS_DIR / "train_yolo11s_p2.yaml"

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="needs CUDA — friend's box has GPU; user's box does not",
)


@pytest.fixture(scope="module", params=ULTRALYTICS_CONFIGS, ids=lambda p: p.stem)
def cfg(request) -> dict:
    """Load each Ultralytics pipeline config in turn (parametrised)."""
    with open(request.param) as f:
        return yaml.safe_load(f)


# =========================================================================
# CPU-only — config validation. Run these on every commit.
# Each test class runs once per Ultralytics config (parametrised via cfg).
# =========================================================================


class TestSchemaAlignment:
    """`fl_gamma` was removed in ultralytics 8.4 — passing it raises SystemExit
    inside model.train(). Catch any future schema drift before training."""

    def test_all_train_yaml_keys_are_valid_yolo_args(self, cfg):
        from ultralytics.cfg import DEFAULT_CFG_DICT, check_dict_alignment

        # Strip wrapper-only keys that we forward outside of ultralytics.
        c = {
            k: v
            for k, v in cfg.items()
            if k not in {"wandb_project", "wandb_entity", "deterministic", "model", "data"}
        }
        check_dict_alignment(DEFAULT_CFG_DICT, c)


class TestNoOpKeysAbsent:
    """Keys that ultralytics 8.4+ silently no-ops on detection. Keeping them
    in the config is misleading documentation."""

    @pytest.mark.parametrize("key", ["fl_gamma", "copy_paste", "dropout"])
    def test_no_op_key_not_present(self, cfg, key):
        assert key not in cfg, (
            f"{key!r} is a silent no-op on detection in ultralytics 8.4+. "
            "Either it requires polygon masks (copy_paste) or it only attaches "
            "to the classification head (dropout) or has been removed (fl_gamma)."
        )


class TestAnatomicalSafety:
    """Augmentations that can destroy medical signal must be disabled
    across EVERY pipeline — same medical constraints apply regardless of
    architecture."""

    def test_flipud_disabled(self, cfg):
        # Spine has fixed up/down semantics; flipping vertically swaps
        # cervical and sacral regions — a different anatomy entirely.
        assert cfg.get("flipud", 0.0) == 0.0

    def test_random_erasing_disabled(self, cfg):
        # With one lesion per image typical, erasing 20% of pixels can
        # erase the lesion itself — disastrous on rare classes.
        assert cfg.get("erasing", 0.0) == 0.0

    def test_no_colour_jitter(self, cfg):
        # Grayscale X-rays have no colour information.
        assert cfg.get("hsv_h", 0.0) == 0.0
        assert cfg.get("hsv_s", 0.0) == 0.0


class TestEarlyStopMosaicSafety:
    """patience must be > close_mosaic ONLY when mosaic is actually enabled.
    With mosaic: 0.0 (all three SpineXR pipelines), close_mosaic is moot —
    early stop never fires inside a phase that doesn't exist."""

    def test_patience_greater_than_close_mosaic(self, cfg):
        if cfg.get("mosaic", 0.0) == 0.0:
            pytest.skip("mosaic disabled — close_mosaic threshold is moot")
        patience = cfg.get("patience", 0)
        close_mosaic = cfg.get("close_mosaic", 0)
        assert patience > close_mosaic, (
            f"patience={patience} <= close_mosaic={close_mosaic} — "
            "early stop could fire entirely inside mosaic-on phase, "
            "before the model ever trains on the clean val-like distribution."
        )


class TestStrideCompatibility:
    """imgsz must be divisible by 32 (largest stride in YOLO11; RT-DETR also
    uses stride-32 P5 features)."""

    def test_imgsz_divisible_by_32(self, cfg):
        imgsz = cfg["imgsz"]
        assert imgsz % 32 == 0, f"imgsz={imgsz} not divisible by 32 (stride)"


class TestFreezeContract:
    """Both YOLO11s+P2 and RT-DETR-l rely on freeze=10 (backbone+early-neck
    frozen) to protect COCO BatchNorm stats from batch=8 / batch=4 noise on
    rare-class-empty batches. Drift here silently disables the freeze fix."""

    def test_freeze_value_set_to_10(self, cfg):
        assert cfg.get("freeze") == 10, (
            f"freeze={cfg.get('freeze')!r}; expected 10. "
            "Backbone+early-neck freeze protects COCO BatchNorm stats from "
            "small-batch noise on rare-class-empty batches."
        )


class TestDatasetResolution:
    """`path: ../data` in data.yaml resolves via ultralytics' datasets_dir
    setting (NOT CWD), which is a common source of "dataset not found"."""

    def test_data_yaml_resolves_to_existing_splits(self):
        from ultralytics.data.utils import check_det_dataset

        try:
            data = check_det_dataset(str(DATA_YAML_PATH))
        except (FileNotFoundError, RuntimeError) as e:
            pytest.skip(
                f"Dataset not materialised on this box ({e}). "
                "Run `make data` first, or fix datasets_dir: "
                '`python -c "from ultralytics import settings; '
                "settings.update({'datasets_dir': '$(pwd)'})\"`"
            )
        for split in ("train", "val"):
            assert split in data, f"data.yaml missing required split: {split}"


class TestPerClassMetricsCallback:
    """Per-class AP50 in train_metrics.jsonl is the only way we'll catch
    rare-class collapse during training (global mAP is dominated by the
    head class on a 47×-imbalanced dataset)."""

    def test_extracts_per_class_keys_from_validator(self):
        from spinexr.training.train import _per_class_metrics

        # Build a fake trainer that mimics ultralytics' validator schema.
        trainer = MagicMock()
        trainer.data = {"names": {0: "Osteophytes", 1: "Disc space narrowing"}}
        trainer.validator.metrics.box.ap50 = np.array([0.45, 0.12])
        # ap is per-class × per-IoU; mean(axis=1) → per-class mAP50-95.
        trainer.validator.metrics.box.ap = np.array([[0.45, 0.40, 0.30], [0.12, 0.08, 0.05]])
        trainer.validator.metrics.box.ap_class_index = np.array([0, 1])

        out = _per_class_metrics(trainer)

        assert out["AP50_Osteophytes"] == pytest.approx(0.45)
        assert out["AP50_Disc_space_narrowing"] == pytest.approx(0.12)
        assert "AP5095_Osteophytes" in out
        assert "AP5095_Disc_space_narrowing" in out

    def test_returns_empty_dict_on_garbage_input(self):
        # If ultralytics changes its validator schema, the callback must
        # NOT crash — it must just skip per-class metrics this epoch.
        from spinexr.training.train import _per_class_metrics

        trainer = MagicMock()
        trainer.validator = None
        assert _per_class_metrics(trainer) == {}


class TestModelClassDispatch:
    """RT-DETR vs YOLO dispatcher in src/spinexr/training/train.py must
    pick the right class based on model name prefix. A drift here silently
    routes rtdetr-l.pt through ultralytics.YOLO (which loads it as a
    YOLO checkpoint and corrupts the head)."""

    def test_yolo_names_route_to_yolo(self):
        from ultralytics import YOLO

        from spinexr.training.train import _select_model_class

        assert _select_model_class("yolo11s.pt") is YOLO
        assert _select_model_class("configs/yolo11s-p2.yaml") is YOLO

    def test_rtdetr_names_route_to_rtdetr(self):
        from ultralytics import RTDETR

        from spinexr.training.train import _select_model_class

        assert _select_model_class("rtdetr-l.pt") is RTDETR
        assert _select_model_class("RTDETR-x.pt") is RTDETR


# =========================================================================
# GPU-only — slow smoke tests. Auto-skip on a CPU-only box.
# Runs ONCE on YOLO11s+P2 (representative Ultralytics config; small enough
# for 8GB VRAM). RT-DETR-l smoke is run manually when bringing it up.
# =========================================================================


@pytest.fixture(scope="module")
def gpu_smoke_cfg() -> dict:
    """Load the single config used for GPU smoke (NOT parametrised)."""
    with open(GPU_SMOKE_CONFIG) as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def gpu_smoke_run(tmp_path_factory, gpu_smoke_cfg):
    """Run a tiny end-to-end training once and reuse the artifacts.

    fraction=0.005, epochs=1, imgsz=640 — should finish in < 2 minutes
    on an RTX 4060.
    """
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")

    from spinexr.training.train import _select_model_class

    out_dir = tmp_path_factory.mktemp("preflight_run")
    overrides = {
        k: v
        for k, v in gpu_smoke_cfg.items()
        if k not in {"wandb_project", "wandb_entity", "deterministic"}
    }
    overrides.update(
        epochs=1,
        project=str(out_dir),
        name="gpu_smoke",
        exist_ok=True,
        plots=False,
        save_period=-1,
        cache=False,
        workers=2,
        multi_scale=False,
        batch=4,
        imgsz=640,
        fraction=0.005,
    )
    model_name = overrides.pop("model")
    data = overrides.pop("data")

    import os

    os.environ["WANDB_MODE"] = "disabled"

    model = _select_model_class(model_name)(model_name)
    # Register the metrics callback so we can verify the JSONL output.
    from spinexr.training.train import _make_metrics_log_callback

    log_path = out_dir / "gpu_smoke" / "train_metrics.jsonl"
    model.add_callback("on_fit_epoch_end", _make_metrics_log_callback(log_path))
    model.train(data=data, **overrides)

    return {"out_dir": out_dir / "gpu_smoke", "model": model, "log_path": log_path}


@pytest.fixture(scope="module")
def worst_case_vram_run(tmp_path_factory, gpu_smoke_cfg):
    """Run 1 epoch at WORST-CASE production resolution to verify 8GB headroom.

    multi_scale=true in production randomly samples scale ∈ [0.5, 1.5] × imgsz
    per batch — peak VRAM is hit at the upper bound (imgsz=1536). Here we
    force imgsz=1536 multi_scale=false so peak is deterministic.

    Threshold: < 7000 MB on an 8192 MB card leaves ~1 GB for display +
    driver + activation growth in late epochs.
    """
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")

    from spinexr.training.train import _select_model_class

    out_dir = tmp_path_factory.mktemp("preflight_vram")
    overrides = {
        k: v
        for k, v in gpu_smoke_cfg.items()
        if k not in {"wandb_project", "wandb_entity", "deterministic"}
    }
    overrides.update(
        epochs=1,
        project=str(out_dir),
        name="vram",
        exist_ok=True,
        plots=False,
        save_period=-1,
        cache=False,
        workers=2,
        fraction=0.002,
        # Worst-case: keep batch + amp from production, force the
        # upper-bound resolution that multi_scale would otherwise sample.
        imgsz=1536,
        multi_scale=False,
    )
    model_name = overrides.pop("model")
    data = overrides.pop("data")

    import os

    os.environ["WANDB_MODE"] = "disabled"
    torch.cuda.reset_peak_memory_stats()

    _select_model_class(model_name)(model_name).train(data=data, **overrides)
    return {"peak_mb": torch.cuda.max_memory_allocated() / 1e6}


@requires_cuda
class TestGpuSmoke:
    def test_freeze_10_actually_freezes_layers(self, gpu_smoke_run):
        # If ultralytics' freeze schema drifts, the YAML key is silently
        # ignored — backbone trains anyway and BN stats drift.
        model = gpu_smoke_run["model"].model
        layers = list(model.model[:10].parameters())
        frozen = [p for p in layers if not p.requires_grad]
        assert len(frozen) == len(layers), (
            f"freeze:10 had no effect — {len(layers) - len(frozen)} of "
            f"{len(layers)} params in first 10 layers still require grad."
        )

    def test_jsonl_has_per_class_ap50(self, gpu_smoke_run):
        # The whole point of S4 — verify the callback wrote per-class keys.
        log_path = gpu_smoke_run["log_path"]
        assert log_path.exists(), f"No JSONL written at {log_path}"
        lines = log_path.read_text().strip().splitlines()
        assert lines, "JSONL is empty"

        last = json.loads(lines[-1])
        per_class_keys = [k for k in last if k.startswith("AP50_")]
        assert per_class_keys, (
            f"No per-class AP50_<name> keys in JSONL. Got: {sorted(last.keys())}. "
            "ultralytics validator schema may have changed — fix _per_class_metrics."
        )


@requires_cuda
class TestProductionVram:
    """Verify the FULL production config fits on 8GB at multi_scale's upper
    bound. The cheaper TestGpuSmoke fixture runs at imgsz=640 batch=4 which
    cannot detect OOM at production scale."""

    def test_worst_case_multi_scale_under_8gb(self, worst_case_vram_run):
        peak_mb = worst_case_vram_run["peak_mb"]
        # 8192 MB total - ~1000 MB for Windows display + drivers + other
        # processes - ~200 MB headroom for late-epoch activation growth.
        assert peak_mb < 7000, (
            f"Peak VRAM at production worst-case (batch=8 imgsz=1536 amp=true) "
            f"= {peak_mb:.0f} MB. RTX 4060 (8192 MB) WILL OOM in mid-training "
            "when multi_scale samples a high resolution. Reduce batch to 6 or "
            "disable multi_scale."
        )

    def test_peak_memory_reported(self, worst_case_vram_run):
        # Always-pass diagnostic so the friend sees the actual number in
        # pytest -v output, not just a green tick.
        peak_mb = worst_case_vram_run["peak_mb"]
        print(f"\n  Peak VRAM (batch=8 imgsz=1536 amp=true): {peak_mb:.0f} MB")
        assert peak_mb > 0  # sanity: CUDA accounting actually ran
