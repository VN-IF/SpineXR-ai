"""Automated pre-flight checks for the experiment runner.

CPU-only config validation runs on every commit and is fast. The GPU smoke
section auto-skips on a box without CUDA.

Rewritten for the experiment runner: configs are now resolved through their
inheritance chain rather than read as flat YAML, and the checks that used to
poke at `spinexr.training.train` internals are gone. Per-class metrics moved
to `evaluate.py` (covered by tests/test_experiments_evaluate.py) and model
dispatch moved to the Ultralytics adapter (covered by
tests/test_experiments_adapters.py), so duplicating either here would only
create two places to update.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from spinexr.experiments.config import resolve_config

CONFIGS_DIR = Path(__file__).parent.parent / "configs"
DATA_YAML_PATH = CONFIGS_DIR / "data.yaml"

# Everything anyone can actually launch. New experiment files are picked up
# automatically, which is the point: a config that cannot pass these checks
# should never reach a GPU.
EXPERIMENT_CONFIGS = sorted((CONFIGS_DIR / "experiments").glob("*.yaml"))

# Model-level decisions (freeze, optimiser) live here, not in the leaf.
MODEL_CONFIGS = sorted((CONFIGS_DIR / "models").glob("*.yaml"))

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="needs CUDA",
)


@pytest.fixture(params=EXPERIMENT_CONFIGS, ids=lambda p: p.stem)
def cfg(request) -> dict:
    """Each experiment config in turn, fully resolved through its chain."""
    return resolve_config(request.param, configs_root=CONFIGS_DIR)


@pytest.fixture(params=MODEL_CONFIGS, ids=lambda p: p.stem)
def model_cfg(request) -> dict:
    return resolve_config(request.param, configs_root=CONFIGS_DIR)


# =========================================================================
# CPU-only — config validation. Runs on every commit.
# =========================================================================


class TestSchemaAlignment:
    """Everything under `train:` is forwarded verbatim to model.train().

    This check is exact now in a way it could not be before: the old flat
    configs mixed our own keys with ultralytics' and the test had to strip a
    hand-maintained deny-list. The `train:` namespace is defined as pure
    ultralytics kwargs, so anything unknown in it is a real bug -- and
    `fl_gamma`, removed in ultralytics 8.4, raises SystemExit inside
    model.train() rather than being ignored.
    """

    def test_all_train_keys_are_valid_ultralytics_args(self, cfg):
        from ultralytics.cfg import DEFAULT_CFG_DICT, check_dict_alignment

        check_dict_alignment(DEFAULT_CFG_DICT, dict(cfg["train"]))

    def test_adapter_forwarded_data_keys_are_valid(self, cfg):
        """imgsz/cache/workers reach ultralytics; the rest of `data:` is ours."""
        from ultralytics.cfg import DEFAULT_CFG_DICT, check_dict_alignment

        forwarded = {k: cfg["data"][k] for k in ("imgsz", "cache", "workers") if k in cfg["data"]}
        check_dict_alignment(DEFAULT_CFG_DICT, forwarded)


class TestNoOpKeysAbsent:
    """Keys ultralytics silently no-ops on detection are misleading docs."""

    @pytest.mark.parametrize("key", ["fl_gamma", "copy_paste", "dropout"])
    def test_no_op_key_not_present(self, cfg, key):
        assert key not in cfg["train"], (
            f"{key!r} is a silent no-op on detection in ultralytics 8.4+. "
            "Either it requires polygon masks (copy_paste), or it only attaches "
            "to the classification head (dropout), or it has been removed (fl_gamma)."
        )


class TestAnatomicalSafety:
    """Augmentations that destroy medical signal must be off in EVERY config.

    These are dataset properties, not architecture choices, so they hold
    regardless of which model a config selects.
    """

    def test_flipud_disabled(self, cfg):
        # Spine has fixed up/down semantics; flipping vertically swaps
        # cervical and sacral regions -- a different anatomy entirely.
        assert cfg["train"].get("flipud", 0.0) == 0.0

    def test_random_erasing_disabled(self, cfg):
        # With one lesion per image typical, erasing 20% of pixels can erase
        # the lesion itself -- disastrous on rare classes.
        assert cfg["train"].get("erasing", 0.0) == 0.0

    def test_no_colour_jitter(self, cfg):
        # Grayscale X-rays carry no colour information.
        assert cfg["train"].get("hsv_h", 0.0) == 0.0
        assert cfg["train"].get("hsv_s", 0.0) == 0.0


class TestEarlyStopMosaicSafety:
    """patience must exceed close_mosaic ONLY when mosaic is actually on.

    With mosaic disabled, close_mosaic is moot: early stop cannot fire inside
    a phase that does not exist.
    """

    def test_patience_greater_than_close_mosaic(self, cfg):
        if cfg["train"].get("mosaic", 0.0) == 0.0:
            pytest.skip("mosaic disabled — close_mosaic threshold is moot")
        patience = cfg["train"].get("patience", 0)
        close_mosaic = cfg["train"].get("close_mosaic", 0)
        assert patience > close_mosaic, (
            f"patience={patience} <= close_mosaic={close_mosaic} — early stop "
            "could fire entirely inside the mosaic-on phase, before the model "
            "ever trains on the clean val-like distribution."
        )


class TestStrideCompatibility:
    """imgsz must be divisible by 32 (largest stride in YOLO11; RT-DETR also
    uses stride-32 P5 features)."""

    def test_imgsz_divisible_by_32(self, cfg):
        imgsz = cfg["data"]["imgsz"]
        assert imgsz % 32 == 0, f"imgsz={imgsz} not divisible by 32 (stride)"


class TestFreezeContract:
    """Freezing is only meaningful over weights that were transferred.

    An earlier version of this test asserted every model config sets freeze=10.
    That was too rigid, and measurement made it actively wrong: COCO weights
    transfer 198/198 backbone tensors into yolo11s-p2 but only 165/198 into
    yolo26s-p2, so freezing the latter would pin 33 tensors as random for the
    whole run. The real contract is the conditional one.
    """

    def test_freezing_requires_weights_to_freeze(self, model_cfg):
        """The rationale is 'protect COCO BatchNorm statistics', so there have
        to be some.

        Two legitimate sources. A `.pt` arch IS a pretrained checkpoint --
        rtdetr-l.pt arrives with COCO weights and needs no transfer. A `.yaml`
        arch is a layer specification and is randomly initialised, so it needs
        an explicit init_weights. Only the second case can silently freeze
        random tensors, which is why the rule is conditional rather than a
        blanket demand for init_weights.
        """
        model = model_cfg["model"]
        if not model_cfg["train"].get("freeze"):
            return

        arch = str(model.get("arch", ""))
        pretrained_arch = arch.endswith((".pt", ".pth"))
        assert pretrained_arch or model.get("init_weights"), (
            f"freeze is set but arch {arch!r} is a layer spec with no "
            "init_weights: this would pin a randomly initialised backbone for "
            "the entire run"
        )

    def test_yolo11s_p2_keeps_its_documented_freeze(self):
        """The one config whose freeze value has a measured justification:
        full 198/198 transfer, and BN drift at batch=8 on rare-class-empty
        batches."""
        cfg = resolve_config(CONFIGS_DIR / "models" / "yolo11s_p2.yaml", configs_root=CONFIGS_DIR)

        assert cfg["train"]["freeze"] == 10
        assert cfg["model"]["init_weights"] == "yolo11s.pt"


class TestMetaContract:
    """meta.name is the leaderboard's grouping key for seeds."""

    def test_every_experiment_has_a_name(self, cfg):
        assert cfg["meta"]["name"]

    @pytest.mark.parametrize("path", EXPERIMENT_CONFIGS, ids=lambda p: p.stem)
    def test_name_is_declared_explicitly_not_inherited_from_the_filename(self, path):
        """`meta.name` defaults to the filename stem, and the filenames carry an
        E-number for chronological ordering. Relying on the default would make
        the leaderboard key `E003_foo` while its siblings are `foo` -- two
        conventions in one table, and seeds of the same experiment grouped
        apart. The default stays for ad-hoc configs; committed experiments
        declare it.
        """
        import yaml as _yaml

        raw = _yaml.safe_load(path.read_text()) or {}
        assert (raw.get("meta") or {}).get("name"), (
            f"{path.name}: declare meta.name explicitly. Inheriting it from the "
            "filename would put the E-number into the leaderboard's grouping key."
        )

    def test_experiment_names_are_unique(self):
        names = [
            resolve_config(p, configs_root=CONFIGS_DIR)["meta"]["name"] for p in EXPERIMENT_CONFIGS
        ]
        assert len(names) == len(set(names)), (
            f"duplicate meta.name in {names} — the leaderboard would average "
            "two different experiments together as if they were seeds of one."
        )


class TestDatasetResolution:
    """`path: ../data` in data.yaml resolves via ultralytics' datasets_dir
    setting (NOT cwd), a common source of "dataset not found"."""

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


# =========================================================================
# GPU-only — slow smoke. Auto-skips on a CPU-only box.
# =========================================================================


@pytest.fixture(scope="module")
def gpu_smoke_run(tmp_path_factory):
    """Train one tiny epoch through the real adapter and reuse the artifacts.

    Goes through UltralyticsAdapter rather than calling ultralytics directly,
    so what is smoke-tested is the code path that actually runs.
    """
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")

    import os

    from spinexr.experiments.adapters.ultralytics import UltralyticsAdapter
    from spinexr.experiments.run import create_run

    os.environ["WANDB_MODE"] = "disabled"

    cfg = resolve_config(CONFIGS_DIR / "experiments" / "E000_smoke.yaml", configs_root=CONFIGS_DIR)
    cfg["data"].update(imgsz=640, limit_train_images=16, cache=False, workers=2)
    cfg["train"].update(epochs=1, device=0, amp=True, batch=2, plots=False, save_period=-1)

    run = create_run("gpu_smoke", root=tmp_path_factory.mktemp("preflight"))
    UltralyticsAdapter().fit(cfg, run)
    return run


@requires_cuda
class TestGpuSmoke:
    def test_train_metrics_jsonl_has_the_required_fields(self, gpu_smoke_run):
        """epoch and val_map50 are the contract the convergence rules read."""
        lines = gpu_smoke_run.train_metrics_path.read_text().strip().splitlines()
        assert lines, "no per-epoch metrics were written"
        entry = json.loads(lines[0])
        assert "epoch" in entry
        assert "val_map50" in entry

    def test_checkpoint_is_copied_into_the_run_directory(self, gpu_smoke_run):
        """The run folder must be self-describing, not a pointer into framework/."""
        assert (gpu_smoke_run.weights_dir / "best.pt").exists()

    def test_peak_memory_fits_this_card(self, gpu_smoke_run):
        """Budget is read from the device, not hardcoded.

        The previous version asserted "< 7000 MB on an 8192 MB card". This box
        has 4096 MiB, so that threshold would have passed while telling you
        nothing. Ask the card how much it has.
        """
        total_mb = torch.cuda.get_device_properties(0).total_memory / 1024**2
        peak_mb = torch.cuda.max_memory_allocated() / 1024**2
        assert peak_mb < 0.85 * total_mb, (
            f"peak {peak_mb:.0f} MB of {total_mb:.0f} MB total — under 15% "
            "headroom leaves nothing for display, driver, and activation "
            "growth in later epochs."
        )
