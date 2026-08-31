# Experiment Infrastructure PR 1 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the single-model training path with a run-registry vertical slice: one config resolves through an inheritance chain, one run writes a self-contained folder, and one shared pycocotools evaluator produces every headline number.

**Architecture:** A new `src/spinexr/experiments/` package. Config files inherit through a single-parent chain and resolve into five namespaces. `run.py` mints an immutable run directory and manifest. Adapters produce *only* raw COCO-format predictions; `evaluate.py` alone turns predictions into metrics, so numbers from different frameworks are comparable by construction. PR 1 ships the Ultralytics adapter; mmdet and HF land in PR 3.

**Tech Stack:** Python 3.10–3.11, typer (CLI), PyYAML, pycocotools, ultralytics, pytest, ruff.

**Spec:** [docs/superpowers/specs/2026-08-28-experiment-infrastructure-design.md](../specs/2026-08-28-experiment-infrastructure-design.md)

## Status — 2026-08-31 — COMPLETE

**All 13 tasks done and committed on `refactor/experiment-infrastructure`.**

Suite: `4 failed, 234 passed, 7 skipped`. The 4 are the known-red baseline described below, unchanged.

The Task 10 gate passed on CPU (`E000_smoke`, imgsz 320, 500 images, 3 epochs, 963 s), producing
run `20260831-0930__smoke__1b79684` with a complete manifest, per-epoch metrics, `weights/best.pt`
and `eval/val_metrics.json`. It caught four bugs that no unit test would have — see the commit log
between `825f302` and `57cb8ac`:

1. Split entries are relative, and ultralytics 8.4 leaves a bare relative path-list line verbatim.
   Training discarded every image, exited 0, and would have recorded `status: done`.
2. `on_fit_epoch_end` fires twice for the final epoch — 4 lines for 3 epochs, which would corrupt
   the best-epoch calculation the PR 2 convergence rules rest on.
3. `.gitignore` had `runs/` unanchored, so it matched at any depth and swallowed
   `experiments/runs/` — the entire scientific record.
4. pycocotools' `-1` sentinel reached `map50_95`. It sorts below 0, so a model that detected
   nothing would have ranked below one scoring zero.

**Two deviations from this plan, both deliberate and both already reflected above:**

- Task 9 turned out to be a default change (`--max-oversample` 8 → 1), not a deletion.
  `compute_image_oversample_factors` and its four tests stay.
- `materialize_data_yaml` replaced the planned `limited_data_yaml`: it now rewrites train, val and
  test as absolute paths on every run, not only when truncating.

**Local GPU is unusable, and training now runs on Modal.** The card is an RTX 3050 Laptop with
4096 MiB, not the "RTX 4060 8GB" every inherited config comment claims, and `torch 2.11.0+cu130`
is newer than driver 555.97 (CUDA 12.5), so `torch.cuda.is_available()` is False. Every `batch:`
in `configs/models/` is calibrated for 8 GB and expected to OOM at imgsz=1024 — on a Modal T4
(16 GB) they fit as written.

`src/modal_app/train.py` runs the same `scripts/experiment.py` command inside a container, so
there is no separate cloud training path. See `docs/training.md` §6. Modal was chosen over
Lightning.ai because `modal run` streams logs back to the local shell, the free tier is ~50
T4-hours against ~22, and it was already a dependency here. Comparison notes:
`docs/superpowers/notes/2026-08-31-lightning-ai.md`.

**What PR 2 should start with, and why it changed.** `--resume` was deferred here on the grounds
that a half-built resume is worse than none. That reasoning still holds, but its priority does
not: cheap cloud GPU hours are largely on *interruptible* machines, and Modal caps a single
function call at 24 h. A 10-12 h E001 run that is preempted without resume costs a large fraction
of a month's budget. Resume is now PR 2's first item, not a later one.

---

## Global Constraints

- **Run tests and linters from WSL, not Git Bash.** `.venv/bin/*` shebangs are hardcoded to `/mnt/d/.../.venv/bin/python` and do not resolve under MSYS2. `git` commands are fine from either shell. Invoke via:
  ```bash
  wsl.exe -e bash -lc 'cd /mnt/d/Documents/INSA_Lyon/INSA_4A/4IF2/Projects_4IF/SPINEXR_AI_AGENT/SpineXR-ai && ./.venv/bin/python -m pytest tests/ -q'
  ```
  Verified working: Python 3.11.15, pycocotools present. Cold start takes ~30s; the full suite takes ~113s.
- **Known-red baseline: 4 pre-existing failures.** `tests/test_modal_preprocessing.py::TestPreprocessForYolo` (4 tests) fail on this branch. They are stale assertions expecting 2-D grayscale where `preprocess_for_yolo` correctly returns 3-channel; the fix is commit `c437e5f`, which lives on `fix/modal-preprocessing-3channel-tests` and is not an ancestor of this branch. **Do not fix them here** — that is the other PR's content. The baseline is `4 failed, 150 passed, 7 skipped`. Every "run the suite" step below means *no failures beyond those four*; a fifth failure is a real regression.
- Python `>=3.10,<3.12`. Ruff `line-length = 100`, `target-version = "py311"`, rules `E,F,I,N,UP,B,A,SIM`; `scripts/*.py` ignores `B008` (typer requires `typer.Option()` as a default), `tests/*.py` ignores `SIM300`.
- pytest config: `testpaths = ["tests"]`, `pythonpath = ["src"]`. First-party import name for isort is `spinexr`.
- **Never commit patient pixels.** Anything derived from `data/interim/images/` is PhysioNet Restricted. Qualitative overlays go only to `<run>/qualitative/`, which is gitignored.
- Evaluation protocol is exactly two frozen values, defined once: `score_threshold = 0.001`, `max_det = 300`, `PROTOCOL_VERSION = 1`.
- `category_id` is **0-based**, matching `configs/classes.yaml`. `image_id` is `int.from_bytes(sha256(rel_path.encode()).digest()[:7], "big")` — **never** Python's `hash()`, which is salted per process.
- Class names come from `spinexr.constants.CLASS_NAMES` (loaded from `configs/classes.yaml`). Never hardcode the list.

---

### Task 1: Config resolution — `config.py`

**Files:**
- Create: `src/spinexr/experiments/__init__.py`
- Create: `src/spinexr/experiments/config.py`
- Test: `tests/test_experiments_config.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `PROTOCOL_VERSION: int`, `PROTOCOL: dict[str, float | int]` (from `__init__.py`); `ConfigError(ValueError)`, `resolve_config(path: Path, configs_root: Path | None = None) -> dict` (from `config.py`).

- [ ] **Step 1: Write the failing tests**

Create `tests/test_experiments_config.py`:

```python
"""Config chain resolution for the experiment runner."""

import pytest
import yaml

from spinexr.experiments.config import ConfigError, resolve_config


def _write(root, rel, data):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def _minimal(**extra):
    base = {
        "framework": "ultralytics",
        "model": {"arch": "yolo11s.pt"},
        "data": {"yaml": "configs/data.yaml"},
        "train": {"epochs": 100},
    }
    base.update(extra)
    return base


class TestChainResolution:
    def test_child_overrides_parent_and_inherits_the_rest(self, tmp_dir):
        _write(tmp_dir, "base/default.yaml", _minimal(train={"epochs": 100, "lr0": 0.001}))
        child = _write(
            tmp_dir,
            "experiments/E001.yaml",
            {"extends": "base/default.yaml", "train": {"epochs": 120}},
        )

        cfg = resolve_config(child, configs_root=tmp_dir)

        assert cfg["train"]["epochs"] == 120
        assert cfg["train"]["lr0"] == 0.001

    def test_three_level_chain_resolves_deepest_first(self, tmp_dir):
        _write(tmp_dir, "base/default.yaml", _minimal(train={"epochs": 100, "lr0": 0.001}))
        _write(
            tmp_dir,
            "models/yolo11s_p2.yaml",
            {"extends": "base/default.yaml", "train": {"epochs": 120}},
        )
        leaf = _write(
            tmp_dir,
            "experiments/E002.yaml",
            {"extends": "models/yolo11s_p2.yaml", "train": {"mixup": 0.15}},
        )

        cfg = resolve_config(leaf, configs_root=tmp_dir)

        assert cfg["train"] == {"epochs": 120, "lr0": 0.001, "mixup": 0.15}

    def test_extends_is_dropped_from_the_resolved_config(self, tmp_dir):
        _write(tmp_dir, "base/default.yaml", _minimal())
        child = _write(tmp_dir, "experiments/E001.yaml", {"extends": "base/default.yaml"})

        cfg = resolve_config(child, configs_root=tmp_dir)

        assert "extends" not in cfg


class TestGuardrailG1:
    def test_unknown_top_level_key_is_rejected(self, tmp_dir):
        path = _write(tmp_dir, "experiments/E001.yaml", _minimal(traln={"epochs": 1}))

        with pytest.raises(ConfigError, match="traln"):
            resolve_config(path, configs_root=tmp_dir)

    def test_missing_required_namespace_is_rejected(self, tmp_dir):
        path = _write(tmp_dir, "experiments/E001.yaml", {"model": {"arch": "x"}})

        with pytest.raises(ConfigError, match="framework"):
            resolve_config(path, configs_root=tmp_dir)


class TestCycleDetection:
    def test_self_reference_raises(self, tmp_dir):
        path = _write(tmp_dir, "experiments/E001.yaml", {"extends": "experiments/E001.yaml"})

        with pytest.raises(ConfigError, match="[Cc]ycle"):
            resolve_config(path, configs_root=tmp_dir)

    def test_two_node_cycle_raises(self, tmp_dir):
        _write(tmp_dir, "a.yaml", {"extends": "b.yaml"})
        path = _write(tmp_dir, "b.yaml", {"extends": "a.yaml"})

        with pytest.raises(ConfigError, match="[Cc]ycle"):
            resolve_config(path, configs_root=tmp_dir)


class TestMetaName:
    def test_name_defaults_to_filename_stem(self, tmp_dir):
        path = _write(tmp_dir, "experiments/E001_yolo11s_p2.yaml", _minimal())

        cfg = resolve_config(path, configs_root=tmp_dir)

        assert cfg["meta"]["name"] == "E001_yolo11s_p2"

    def test_explicit_name_wins(self, tmp_dir):
        path = _write(
            tmp_dir, "experiments/E001.yaml", _minimal(meta={"name": "yolo11s_p2_baseline"})
        )

        cfg = resolve_config(path, configs_root=tmp_dir)

        assert cfg["meta"]["name"] == "yolo11s_p2_baseline"
```

- [ ] **Step 2: Run tests to verify they fail**

Run (from WSL): `.venv/bin/python -m pytest tests/test_experiments_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'spinexr.experiments'`

- [ ] **Step 3: Write the package init with the frozen protocol**

Create `src/spinexr/experiments/__init__.py`:

```python
"""Multi-model experiment infrastructure.

The evaluation protocol lives here rather than in `run.py` because three
modules read it: `run.py` stamps it into the manifest, `evaluate.py` writes
it into the metrics file, and adapters use it to filter predictions.
Keeping it in `run.py` would force adapters to import the module that
orchestrates them.

Changing either value requires bumping PROTOCOL_VERSION. The leaderboard
groups runs by protocol version and never ranks across versions, so old
numbers keep their meaning instead of being silently recompared.
"""

PROTOCOL_VERSION: int = 1
PROTOCOL: dict[str, float | int] = {"score_threshold": 0.001, "max_det": 300}
```

- [ ] **Step 4: Write the config resolver**

Create `src/spinexr/experiments/config.py`:

```python
"""Resolve an experiment config through its single-parent inheritance chain.

`extends:` takes ONE path, relative to the configs root. The chain is walked
to its root, then merged child-over-parent. Single parent rather than a list
is deliberate: the layering we actually want (base -> model -> experiment ->
variant) is a chain, and multiple inheritance would need a documented
resolution order that nobody can hold in their head at 2am.
"""

from pathlib import Path
from typing import Any

import yaml

# `extends` is structural and is stripped after resolution.
REQUIRED_NAMESPACES = {"framework", "model", "data", "train"}
OPTIONAL_NAMESPACES = {"meta"}
TOP_LEVEL_KEYS = REQUIRED_NAMESPACES | OPTIONAL_NAMESPACES | {"extends"}


class ConfigError(ValueError):
    """Raised for any malformed or unresolvable experiment config."""


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` onto `base`, returning a new dict."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load(path: Path) -> dict:
    if not path.exists():
        raise ConfigError(f"Config not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config must be a mapping, got {type(data).__name__}: {path}")
    return data


def _chain(path: Path, configs_root: Path) -> list[tuple[Path, dict]]:
    """Return [(root_ancestor, data), ..., (path, data)] — furthest ancestor first."""
    chain: list[tuple[Path, dict]] = []
    seen: list[Path] = []
    current: Path | None = path.resolve()

    while current is not None:
        if current in seen:
            trail = " -> ".join(p.name for p in [*seen, current])
            raise ConfigError(f"Cycle in extends chain: {trail}")
        seen.append(current)

        data = _load(current)
        chain.append((current, data))

        parent = data.get("extends")
        if parent is None:
            current = None
        elif isinstance(parent, list):
            raise ConfigError(
                f"{current.name}: `extends` takes a single path, not a list. "
                "Chain the configs instead (base -> model -> experiment)."
            )
        else:
            current = (configs_root / parent).resolve()

    chain.reverse()
    return chain


def _validate(resolved: dict[str, Any], path: Path) -> None:
    unknown = set(resolved) - TOP_LEVEL_KEYS
    if unknown:
        raise ConfigError(
            f"{path.name}: unknown top-level key(s) {sorted(unknown)}. "
            f"Allowed: {sorted(TOP_LEVEL_KEYS)}. A typo here would be silently "
            "ignored by the framework, so it is an error."
        )
    missing = REQUIRED_NAMESPACES - set(resolved)
    if missing:
        raise ConfigError(f"{path.name}: missing required namespace(s) {sorted(missing)}")


def resolve_config(path: Path, configs_root: Path | None = None) -> dict:
    """Load `path`, merge its inheritance chain, validate, and return the result.

    `meta.name` defaults to the leaf config's filename stem — it is the key
    the leaderboard groups seeds by, so it must always exist.
    """
    path = Path(path)
    configs_root = Path(configs_root) if configs_root is not None else path.parent.parent

    resolved: dict[str, Any] = {}
    for _, data in _chain(path, configs_root):
        resolved = _deep_merge(resolved, data)

    resolved.pop("extends", None)
    _validate(resolved, path)

    meta = resolved.setdefault("meta", {})
    meta.setdefault("name", path.stem)
    return resolved
```

- [ ] **Step 5: Run tests to verify they pass**

Run (from WSL): `.venv/bin/python -m pytest tests/test_experiments_config.py -v`
Expected: PASS — 9 passed

- [ ] **Step 6: Lint and commit**

```bash
.venv/bin/python -m ruff check src/spinexr/experiments/ tests/test_experiments_config.py --fix
.venv/bin/python -m ruff format src/spinexr/experiments/ tests/test_experiments_config.py
git add src/spinexr/experiments/__init__.py src/spinexr/experiments/config.py tests/test_experiments_config.py
git commit -m "feat(experiments): config chain resolution with unknown-key guard"
```

---

### Task 2: Run directory and manifest — `run.py`

**Files:**
- Create: `src/spinexr/experiments/run.py`
- Test: `tests/test_experiments_run.py`

**Interfaces:**
- Consumes: `PROTOCOL_VERSION`, `PROTOCOL` from `spinexr.experiments`.
- Produces: `RunDir` (dataclass with `path`, `weights_dir`, `eval_dir`, `qualitative_dir`, `plots_dir`, `framework_dir`, `manifest_path`, `train_metrics_path`, `config_path`), `make_run_id(name: str, commit: str, dirty: bool, existing: set[str]) -> str`, `create_run(name: str, root: Path) -> RunDir`, `git_state(repo: Path) -> tuple[str, bool]`, `split_hashes(splits_dir: Path) -> dict[str, str]`, `write_manifest(run: RunDir, **fields) -> None`, `update_manifest(run: RunDir, **fields) -> None`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_experiments_run.py`:

```python
"""Run directory identity and manifest provenance."""

import json
import re

from spinexr.experiments import PROTOCOL_VERSION
from spinexr.experiments.run import (
    create_run,
    make_run_id,
    split_hashes,
    update_manifest,
    write_manifest,
)

RUN_ID_RE = re.compile(r"^\d{8}-\d{4}__[\w.-]+__[0-9a-f]{7}(-dirty)?(-\d+)?$")


class TestRunId:
    def test_shape_is_timestamp_name_sha(self):
        run_id = make_run_id("yolo11s_p2", commit="c437e5f", dirty=False, existing=set())
        assert RUN_ID_RE.match(run_id), run_id
        assert "__yolo11s_p2__" in run_id
        assert run_id.endswith("c437e5f")

    def test_dirty_tree_is_marked(self):
        run_id = make_run_id("yolo11s_p2", commit="c437e5f", dirty=True, existing=set())
        assert run_id.endswith("c437e5f-dirty")

    def test_collision_gets_a_suffix(self):
        first = make_run_id("m", commit="abc1234", dirty=False, existing=set())
        second = make_run_id("m", commit="abc1234", dirty=False, existing={first})
        assert second != first
        assert second.startswith(first)


class TestCreateRun:
    def test_creates_the_full_subdirectory_layout(self, tmp_dir):
        run = create_run("yolo11s_p2", root=tmp_dir)

        for d in (run.weights_dir, run.eval_dir, run.qualitative_dir, run.plots_dir):
            assert d.is_dir()

    def test_never_overwrites_an_existing_run(self, tmp_dir):
        a = create_run("yolo11s_p2", root=tmp_dir)
        b = create_run("yolo11s_p2", root=tmp_dir)
        assert a.path != b.path


class TestManifest:
    def test_write_then_read_round_trip(self, tmp_dir):
        run = create_run("m", root=tmp_dir)

        write_manifest(run, experiment="m", framework="ultralytics", seed=42)
        data = json.loads(run.manifest_path.read_text())

        assert data["experiment"] == "m"
        assert data["status"] == "running"
        assert data["protocol_version"] == PROTOCOL_VERSION
        assert data["test_eval_count"] == 0

    def test_update_preserves_other_fields(self, tmp_dir):
        run = create_run("m", root=tmp_dir)
        write_manifest(run, experiment="m", framework="ultralytics", seed=42)

        update_manifest(run, status="done", duration_s=120)
        data = json.loads(run.manifest_path.read_text())

        assert data["status"] == "done"
        assert data["duration_s"] == 120
        assert data["seed"] == 42


class TestSplitHashes:
    def test_hash_changes_when_a_split_changes(self, tmp_dir):
        splits = tmp_dir / "splits"
        splits.mkdir()
        for name in ("train", "val", "test"):
            (splits / f"{name}.txt").write_text("a.jpg\n")

        before = split_hashes(splits)
        (splits / "train.txt").write_text("a.jpg\nb.jpg\n")
        after = split_hashes(splits)

        assert before["val"] == after["val"]
        assert before["train"] != after["train"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run (from WSL): `.venv/bin/python -m pytest tests/test_experiments_run.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'spinexr.experiments.run'`

- [ ] **Step 3: Write the run module**

Create `src/spinexr/experiments/run.py`:

```python
"""Run directories and their manifests.

A run directory is immutable once created: re-running a config produces a
new directory rather than overwriting an old one. Disk is cheaper than a
lost result.

Every manifest field is write-once except `test_eval_count`, which is
incremented by `eval --split test`. That counter is what stops the official
test split from silently degrading into a second validation set.
"""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from spinexr.experiments import PROTOCOL_VERSION

TRACKED_PACKAGES = ("torch", "ultralytics", "pycocotools", "numpy")


@dataclass(frozen=True)
class RunDir:
    """Filesystem layout of a single run. All paths are absolute."""

    path: Path

    @property
    def weights_dir(self) -> Path:
        return self.path / "weights"

    @property
    def eval_dir(self) -> Path:
        return self.path / "eval"

    @property
    def qualitative_dir(self) -> Path:
        return self.path / "qualitative"

    @property
    def plots_dir(self) -> Path:
        return self.path / "plots"

    @property
    def framework_dir(self) -> Path:
        return self.path / "framework"

    @property
    def manifest_path(self) -> Path:
        return self.path / "manifest.json"

    @property
    def train_metrics_path(self) -> Path:
        return self.path / "train_metrics.jsonl"

    @property
    def config_path(self) -> Path:
        return self.path / "config.resolved.yaml"


def git_state(repo: Path) -> tuple[str, bool]:
    """Return (short commit sha, dirty flag). ('unknown', True) outside a repo."""

    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, check=True
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
        return out.stdout.strip()

    commit = _git("rev-parse", "--short=7", "HEAD")
    if commit is None:
        return "unknown", True
    status = _git("status", "--porcelain")
    return commit, bool(status)


def make_run_id(name: str, commit: str, dirty: bool, existing: set[str]) -> str:
    """Build a sortable, self-describing run id.

    The `-dirty` marker matters: without it the id claims a commit that does
    not describe the code that actually ran.
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    sha = f"{commit}-dirty" if dirty else commit
    run_id = f"{stamp}__{name}__{sha}"
    if run_id not in existing:
        return run_id
    n = 2
    while f"{run_id}-{n}" in existing:
        n += 1
    return f"{run_id}-{n}"


def create_run(name: str, root: Path, commit: str = "unknown", dirty: bool = True) -> RunDir:
    """Create a fresh run directory under `root`. Never overwrites."""
    root = Path(root)
    runs_root = root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in runs_root.iterdir() if p.is_dir()}

    run = RunDir(runs_root / make_run_id(name, commit, dirty, existing))
    for d in (run.weights_dir, run.eval_dir, run.qualitative_dir, run.plots_dir):
        d.mkdir(parents=True)
    return run


def split_hashes(splits_dir: Path) -> dict[str, str]:
    """sha256 of each split file. Two runs with different hashes are not comparable."""
    out: dict[str, str] = {}
    for name in ("train", "val", "test"):
        path = Path(splits_dir) / f"{name}.txt"
        if path.exists():
            out[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _env() -> dict[str, str]:
    env = {"python": platform.python_version()}
    for pkg in TRACKED_PACKAGES:
        try:
            env[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    try:
        import torch

        env["cuda"] = torch.version.cuda or "cpu"
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001 - provenance is best-effort, never fatal
        pass
    return env


def write_manifest(run: RunDir, **fields) -> None:
    """Write the initial manifest with status=running."""
    manifest = {
        "run_id": run.path.name,
        "status": "running",
        "protocol_version": PROTOCOL_VERSION,
        "test_eval_count": 0,
        "env": _env(),
        "started_at": datetime.now().astimezone().isoformat(),
        **fields,
    }
    run.manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def update_manifest(run: RunDir, **fields) -> None:
    """Merge `fields` into an existing manifest, preserving everything else."""
    manifest = json.loads(run.manifest_path.read_text())
    manifest.update(fields)
    run.manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
```

- [ ] **Step 4: Run tests to verify they pass**

Run (from WSL): `.venv/bin/python -m pytest tests/test_experiments_run.py -v`
Expected: PASS — 9 passed

- [ ] **Step 5: Lint and commit**

```bash
.venv/bin/python -m ruff check src/spinexr/experiments/run.py tests/test_experiments_run.py --fix
.venv/bin/python -m ruff format src/spinexr/experiments/run.py tests/test_experiments_run.py
git add src/spinexr/experiments/run.py tests/test_experiments_run.py
git commit -m "feat(experiments): immutable run directories with provenance manifest"
```

---

### Task 3: Shared COCO ground truth — `coco.py`

**Files:**
- Create: `src/spinexr/experiments/coco.py`
- Test: `tests/test_experiments_coco.py`

**Interfaces:**
- Consumes: `spinexr.constants.CLASS_NAMES`.
- Produces: `image_id_for(rel_path: str) -> int`, `build_coco_gt(split_file: Path, data_root: Path) -> dict`, `get_or_build(split: str, splits_dir: Path, data_root: Path) -> Path`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_experiments_coco.py`:

```python
"""COCO ground truth: id stability, class convention, cache invalidation."""

import json

from spinexr.constants import CLASS_NAMES
from spinexr.experiments.coco import build_coco_gt, get_or_build, image_id_for


def _make_split(root, lines, labels):
    """Materialise a tiny YOLO dataset. `labels` maps image stem -> label text."""
    (root / "interim" / "images" / "train").mkdir(parents=True, exist_ok=True)
    (root / "interim" / "labels" / "train").mkdir(parents=True, exist_ok=True)
    for stem, text in labels.items():
        (root / "interim" / "labels" / "train" / f"{stem}.txt").write_text(text)
    splits = root / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    (splits / "train.txt").write_text("\n".join(lines) + "\n")
    return splits / "train.txt"


class TestImageId:
    def test_is_a_positive_int(self):
        assert image_id_for("interim/images/train/a.jpg") > 0

    def test_is_stable_across_calls(self):
        path = "interim/images/train/a.jpg"
        assert image_id_for(path) == image_id_for(path)

    def test_differs_between_paths(self):
        assert image_id_for("a/b.jpg") != image_id_for("a/c.jpg")

    def test_does_not_depend_on_line_order(self):
        """Regression guard: ids must not be derived from position in the split file."""
        ids_forward = [image_id_for(p) for p in ["a.jpg", "b.jpg"]]
        ids_reverse = [image_id_for(p) for p in ["b.jpg", "a.jpg"]]
        assert set(ids_forward) == set(ids_reverse)


class TestBuildGroundTruth:
    def test_category_ids_are_zero_based_and_named_from_classes_yaml(self, tmp_dir):
        split = _make_split(
            tmp_dir,
            ["interim/images/train/a.jpg"],
            {"a": "0 0.5 0.5 0.2 0.4\n"},
        )

        gt = build_coco_gt(split, data_root=tmp_dir)

        ids = [c["id"] for c in gt["categories"]]
        assert min(ids) == 0
        assert len(ids) == len(CLASS_NAMES)
        assert gt["categories"][0]["name"] == CLASS_NAMES[0]
        assert gt["annotations"][0]["category_id"] == 0

    def test_bbox_is_absolute_xywh(self, tmp_dir):
        """YOLO normalised cx,cy,w,h -> COCO absolute x,y,w,h against a 200x100 image."""
        split = _make_split(
            tmp_dir,
            ["interim/images/train/a.jpg"],
            {"a": "0 0.5 0.5 0.5 0.5\n"},
        )

        gt = build_coco_gt(split, data_root=tmp_dir, image_sizes={"a": (200, 100)})

        assert gt["annotations"][0]["bbox"] == [50.0, 25.0, 100.0, 50.0]

    def test_duplicate_lines_yield_one_image_and_one_annotation(self, tmp_dir):
        """train.txt may carry duplicated lines; GT must be deduplicated."""
        split = _make_split(
            tmp_dir,
            ["interim/images/train/a.jpg"] * 3,
            {"a": "0 0.5 0.5 0.2 0.4\n"},
        )

        gt = build_coco_gt(split, data_root=tmp_dir)

        assert len(gt["images"]) == 1
        assert len(gt["annotations"]) == 1

    def test_image_with_no_label_file_is_kept_as_a_negative(self, tmp_dir):
        split = _make_split(tmp_dir, ["interim/images/train/a.jpg"], {})

        gt = build_coco_gt(split, data_root=tmp_dir)

        assert len(gt["images"]) == 1
        assert gt["annotations"] == []


class TestCache:
    def test_cache_key_changes_when_the_split_changes(self, tmp_dir):
        split = _make_split(tmp_dir, ["interim/images/train/a.jpg"], {"a": "0 .5 .5 .2 .4\n"})
        splits_dir = split.parent

        first = get_or_build("train", splits_dir=splits_dir, data_root=tmp_dir)
        split.write_text("interim/images/train/a.jpg\ninterim/images/train/b.jpg\n")
        second = get_or_build("train", splits_dir=splits_dir, data_root=tmp_dir)

        assert first != second
        assert first.exists() and second.exists()

    def test_second_call_reuses_the_cached_file(self, tmp_dir):
        split = _make_split(tmp_dir, ["interim/images/train/a.jpg"], {"a": "0 .5 .5 .2 .4\n"})
        splits_dir = split.parent

        first = get_or_build("train", splits_dir=splits_dir, data_root=tmp_dir)
        stamp = first.stat().st_mtime_ns
        again = get_or_build("train", splits_dir=splits_dir, data_root=tmp_dir)

        assert again == first
        assert again.stat().st_mtime_ns == stamp
        assert json.loads(again.read_text())["images"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run (from WSL): `.venv/bin/python -m pytest tests/test_experiments_coco.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'spinexr.experiments.coco'`

- [ ] **Step 3: Write the COCO builder**

Create `src/spinexr/experiments/coco.py`:

```python
"""Build the shared COCO ground truth every model is scored against.

One GT file per split, used by every framework. The evaluator reads it; the
mmdet and hf adapters also read it as their training input. The Ultralytics
adapter trains from `configs/data.yaml` directly but is still SCORED against
this file, so all three end up measured identically.
"""

import hashlib
import json
from pathlib import Path

from PIL import Image

from spinexr.constants import CLASS_NAMES


def image_id_for(rel_path: str) -> int:
    """Stable positive integer id derived from the image's relative path.

    pycocotools requires integer ids. Seven bytes of sha256 is always
    positive and always fits in int64.

    NEVER use Python's built-in hash(): it is salted by PYTHONHASHSEED and
    therefore differs between processes, so predictions written by one run
    would match no ground truth in the next -- producing mAP 0.0 with no
    error anywhere. Note that `spinexr.utils.set_seed` assigns
    os.environ["PYTHONHASHSEED"] at runtime, which does NOT re-seed the
    already-running interpreter; it is not a fix for this.
    """
    digest = hashlib.sha256(rel_path.encode("utf-8")).digest()
    return int.from_bytes(digest[:7], "big")


def _label_path_for(image_rel: str, data_root: Path) -> Path:
    label_rel = image_rel.replace("/images/", "/labels/", 1).rsplit(".", 1)[0] + ".txt"
    return data_root / label_rel


def _image_size(image_rel: str, data_root: Path, override: dict | None) -> tuple[int, int]:
    if override is not None:
        stem = Path(image_rel).stem
        if stem in override:
            return override[stem]
    with Image.open(data_root / image_rel) as im:
        return im.size


def build_coco_gt(
    split_file: Path,
    data_root: Path,
    image_sizes: dict[str, tuple[int, int]] | None = None,
) -> dict:
    """Convert a YOLO path-list split into a COCO detection ground truth dict.

    Duplicate lines are collapsed: `train.txt` may carry repeated paths from
    offline oversampling, and counting an image twice would inflate the GT.

    Images with a missing or empty label file are kept as negatives -- they
    are valid samples and dropping them would flatter every model's
    precision.
    """
    data_root = Path(data_root)
    seen: set[str] = set()
    images: list[dict] = []
    annotations: list[dict] = []

    for raw in Path(split_file).read_text().splitlines():
        image_rel = raw.strip()
        if not image_rel or image_rel in seen:
            continue
        seen.add(image_rel)

        width, height = _image_size(image_rel, data_root, image_sizes)
        img_id = image_id_for(image_rel)
        images.append(
            {"id": img_id, "file_name": image_rel, "width": width, "height": height}
        )

        label_path = _label_path_for(image_rel, data_root)
        if not label_path.exists():
            continue
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
            abs_w, abs_h = bw * width, bh * height
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": img_id,
                    "category_id": cls,
                    "bbox": [
                        round((cx - bw / 2) * width, 2),
                        round((cy - bh / 2) * height, 2),
                        round(abs_w, 2),
                        round(abs_h, 2),
                    ],
                    "area": round(abs_w * abs_h, 2),
                    "iscrowd": 0,
                }
            )

    return {
        "images": images,
        "annotations": annotations,
        # 0-based to match configs/classes.yaml. COCO conventionally starts at
        # 1; an off-by-one here shifts every per-class AP to a neighbouring
        # class while global mAP still looks plausible.
        "categories": [{"id": i, "name": name} for i, name in enumerate(CLASS_NAMES)],
    }


def get_or_build(split: str, splits_dir: Path, data_root: Path) -> Path:
    """Return the cached COCO GT for `split`, building it if needed.

    The cache filename carries the split's own hash, so re-running
    `make split` with a different seed can never read a stale file.
    """
    splits_dir = Path(splits_dir)
    split_file = splits_dir / f"{split}.txt"
    sha8 = hashlib.sha256(split_file.read_bytes()).hexdigest()[:8]
    cache = splits_dir / f"coco_{split}__{sha8}.json"

    if not cache.exists():
        gt = build_coco_gt(split_file, data_root=data_root)
        cache.write_text(json.dumps(gt))
    return cache
```

- [ ] **Step 4: Run tests to verify they pass**

Run (from WSL): `.venv/bin/python -m pytest tests/test_experiments_coco.py -v`
Expected: PASS — 10 passed

> If `test_bbox_is_absolute_xywh` fails on image opening, confirm the `image_sizes` override path is taken before `Image.open` — the test deliberately supplies no real JPG.

- [ ] **Step 5: Lint and commit**

```bash
.venv/bin/python -m ruff check src/spinexr/experiments/coco.py tests/test_experiments_coco.py --fix
.venv/bin/python -m ruff format src/spinexr/experiments/coco.py tests/test_experiments_coco.py
git add src/spinexr/experiments/coco.py tests/test_experiments_coco.py
git commit -m "feat(experiments): shared COCO ground truth with hash-keyed cache"
```

---

### Task 4: Shared evaluator — `evaluate.py` (core metrics)

**Files:**
- Create: `src/spinexr/experiments/evaluate.py`
- Test: `tests/test_experiments_evaluate.py`

**Interfaces:**
- Consumes: `PROTOCOL`, `PROTOCOL_VERSION`; COCO GT from `coco.get_or_build`.
- Produces: `evaluate_predictions(gt_path: Path, pred_path: Path, split: str) -> dict`, `write_metrics(metrics: dict, out_path: Path) -> None`. Metrics dict shape: `{"schema_version": 1, "protocol_version": int, "split": str, "global": {"map50": float, "map50_95": float, "map75": float, "ap_small": float, "ap_medium": float, "ap_large": float, "ar100": float}, "per_class": {name: {"ap50": float, "ap75": float, "gt_count": int}}}`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_experiments_evaluate.py`:

```python
"""The one place metrics are produced. Synthetic data with known answers."""

import json

import pytest

from spinexr.experiments import PROTOCOL_VERSION
from spinexr.experiments.evaluate import evaluate_predictions

GT = {
    "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
    "annotations": [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 0,
            "bbox": [10.0, 10.0, 20.0, 20.0],
            "area": 400.0,
            "iscrowd": 0,
        }
    ],
    "categories": [{"id": 0, "name": "Osteophytes"}, {"id": 1, "name": "Disc space narrowing"}],
}


@pytest.fixture
def gt_file(tmp_dir):
    path = tmp_dir / "gt.json"
    path.write_text(json.dumps(GT))
    return path


def _preds(tmp_dir, entries):
    path = tmp_dir / "pred.json"
    path.write_text(json.dumps(entries))
    return path


class TestKnownAnswers:
    def test_perfect_prediction_scores_one(self, tmp_dir, gt_file):
        preds = _preds(
            tmp_dir,
            [{"image_id": 1, "category_id": 0, "bbox": [10.0, 10.0, 20.0, 20.0], "score": 0.9}],
        )

        m = evaluate_predictions(gt_file, preds, split="val")

        assert m["global"]["map50"] == pytest.approx(1.0)

    def test_no_predictions_scores_zero(self, tmp_dir, gt_file):
        preds = _preds(tmp_dir, [])

        m = evaluate_predictions(gt_file, preds, split="val")

        assert m["global"]["map50"] == pytest.approx(0.0)

    def test_wrong_class_scores_zero(self, tmp_dir, gt_file):
        preds = _preds(
            tmp_dir,
            [{"image_id": 1, "category_id": 1, "bbox": [10.0, 10.0, 20.0, 20.0], "score": 0.9}],
        )

        m = evaluate_predictions(gt_file, preds, split="val")

        assert m["global"]["map50"] == pytest.approx(0.0)

    def test_box_below_iou_threshold_scores_zero(self, tmp_dir, gt_file):
        """Shifted far enough that IoU with the GT box is under 0.5."""
        preds = _preds(
            tmp_dir,
            [{"image_id": 1, "category_id": 0, "bbox": [26.0, 26.0, 20.0, 20.0], "score": 0.9}],
        )

        m = evaluate_predictions(gt_file, preds, split="val")

        assert m["global"]["map50"] == pytest.approx(0.0)


class TestSchema:
    def test_shape_is_stable_and_covers_every_class(self, tmp_dir, gt_file):
        preds = _preds(
            tmp_dir,
            [{"image_id": 1, "category_id": 0, "bbox": [10.0, 10.0, 20.0, 20.0], "score": 0.9}],
        )

        m = evaluate_predictions(gt_file, preds, split="val")

        assert m["schema_version"] == 1
        assert m["protocol_version"] == PROTOCOL_VERSION
        assert m["split"] == "val"
        assert set(m["per_class"]) == {"Osteophytes", "Disc space narrowing"}
        assert m["per_class"]["Osteophytes"]["gt_count"] == 1
        assert m["per_class"]["Disc space narrowing"]["gt_count"] == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run (from WSL): `.venv/bin/python -m pytest tests/test_experiments_evaluate.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'spinexr.experiments.evaluate'`

- [ ] **Step 3: Write the evaluator**

Create `src/spinexr/experiments/evaluate.py`:

```python
"""The single place a headline number is produced.

Adapters emit raw predictions; this module turns them into metrics. That
split is the whole point of the package: each framework computes mAP its own
way (101-point interpolation vs trapezoid, different IoU matching), so
comparing Ultralytics' number to MMDetection's is comparing two different
measurements. pycocotools is also the right comparator for the published
VinDr-SpineXR baseline, which reports COCO-style AP@0.5 = 33.15%.
"""

import contextlib
import io
import json
from collections import Counter
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from spinexr.experiments import PROTOCOL, PROTOCOL_VERSION

SCHEMA_VERSION = 1


def _summary(stats) -> dict[str, float]:
    """COCOeval.stats is a fixed 12-element vector; name the ones we report."""
    return {
        "map50_95": float(stats[0]),
        "map50": float(stats[1]),
        "map75": float(stats[2]),
        "ap_small": float(stats[3]),
        "ap_medium": float(stats[4]),
        "ap_large": float(stats[5]),
        "ar100": float(stats[8]),
    }


def _per_class(coco_eval, coco_gt, categories) -> dict[str, dict]:
    """AP@50 and AP@75 per class, plus the GT box count for context.

    `coco_eval.eval["precision"]` has shape
    [iou_thr, recall, category, area_range, max_det]. IoU thresholds start at
    0.50 in 0.05 steps, so index 0 is AP@50 and index 5 is AP@75. Area range 0
    is "all" and max_det index -1 is the largest setting.
    """
    gt_counts = Counter(a["category_id"] for a in coco_gt.dataset["annotations"])
    precision = coco_eval.eval["precision"]
    out: dict[str, dict] = {}

    for idx, cat in enumerate(categories):
        row = {}
        for label, iou_idx in (("ap50", 0), ("ap75", 5)):
            values = precision[iou_idx, :, idx, 0, -1]
            valid = values[values > -1]
            row[label] = float(valid.mean()) if valid.size else 0.0
        row["gt_count"] = int(gt_counts.get(cat["id"], 0))
        out[cat["name"]] = row
    return out


def evaluate_predictions(gt_path: Path, pred_path: Path, split: str) -> dict:
    """Score `pred_path` against `gt_path` and return a stable metrics dict."""
    predictions = json.loads(Path(pred_path).read_text())
    predictions = [p for p in predictions if p["score"] >= PROTOCOL["score_threshold"]]

    # pycocotools writes progress to stdout; suppress it so CLI output stays readable.
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_path))
        categories = sorted(coco_gt.dataset["categories"], key=lambda c: c["id"])

        if predictions:
            coco_dt = coco_gt.loadRes(predictions)
            coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
            coco_eval.params.maxDets = [1, 10, int(PROTOCOL["max_det"])]
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
            global_metrics = _summary(coco_eval.stats)
            per_class = _per_class(coco_eval, coco_gt, categories)
        else:
            global_metrics = dict.fromkeys(
                ("map50_95", "map50", "map75", "ap_small", "ap_medium", "ap_large", "ar100"),
                0.0,
            )
            gt_counts = Counter(a["category_id"] for a in coco_gt.dataset["annotations"])
            per_class = {
                c["name"]: {"ap50": 0.0, "ap75": 0.0, "gt_count": int(gt_counts.get(c["id"], 0))}
                for c in categories
            }

    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "split": split,
        "global": global_metrics,
        "per_class": per_class,
    }


def write_metrics(metrics: dict, out_path: Path) -> None:
    """Write metrics with sorted keys so two runs diff readably in git."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(metrics, indent=2, sort_keys=True))
```

- [ ] **Step 4: Run tests to verify they pass**

Run (from WSL): `.venv/bin/python -m pytest tests/test_experiments_evaluate.py -v`
Expected: PASS — 5 passed

> A negative AP for a class with zero GT is expected from pycocotools (`-1` sentinel); `_per_class` filters those out before averaging.

- [ ] **Step 5: Lint and commit**

```bash
.venv/bin/python -m ruff check src/spinexr/experiments/evaluate.py tests/test_experiments_evaluate.py --fix
.venv/bin/python -m ruff format src/spinexr/experiments/evaluate.py tests/test_experiments_evaluate.py
git add src/spinexr/experiments/evaluate.py tests/test_experiments_evaluate.py
git commit -m "feat(experiments): framework-agnostic pycocotools evaluator"
```

---

### Task 5: Adapter protocol and Ultralytics adapter

**Files:**
- Create: `src/spinexr/experiments/adapters/__init__.py`
- Create: `src/spinexr/experiments/adapters/ultralytics.py`
- Test: `tests/test_experiments_adapters.py`

**Interfaces:**
- Consumes: `RunDir`, `PROTOCOL`.
- Produces: `Adapter` Protocol (`fit(cfg, run) -> None`, `predict(cfg, run, split) -> Path`), `register(name)` decorator, `get_adapter(name) -> Adapter`, `UltralyticsAdapter`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_experiments_adapters.py`:

```python
"""Adapter registry, and the contract every adapter must satisfy."""

import json

import pytest

from spinexr.experiments.adapters import get_adapter, register


class TestRegistry:
    def test_ultralytics_is_registered(self):
        assert get_adapter("ultralytics") is not None

    def test_unknown_framework_raises_with_a_helpful_message(self):
        with pytest.raises(KeyError, match="nope"):
            get_adapter("nope")

    def test_register_adds_a_new_framework(self):
        @register("dummy_for_test")
        class _Dummy:
            framework = "dummy_for_test"

        assert get_adapter("dummy_for_test") is _Dummy


class TestTrainMetricsContract:
    """Every adapter must emit epoch and val_map50; C3/C4 silently die without them."""

    def test_ultralytics_callback_writes_required_fields(self, tmp_dir):
        from spinexr.experiments.adapters.ultralytics import make_metrics_callback

        log = tmp_dir / "train_metrics.jsonl"
        callback = make_metrics_callback(log)

        class _Trainer:
            epoch = 3
            loss_names = ["box_loss", "cls_loss"]
            tloss = None
            metrics = {"metrics/mAP50(B)": 0.42}

        callback(_Trainer())

        entry = json.loads(log.read_text().splitlines()[0])
        assert entry["epoch"] == 3
        assert entry["val_map50"] == pytest.approx(0.42)

    def test_callback_never_raises_on_a_malformed_trainer(self, tmp_dir):
        """A logging failure must never kill a multi-hour training run."""
        from spinexr.experiments.adapters.ultralytics import make_metrics_callback

        callback = make_metrics_callback(tmp_dir / "m.jsonl")
        callback(object())  # no attributes at all
```

- [ ] **Step 2: Run tests to verify they fail**

Run (from WSL): `.venv/bin/python -m pytest tests/test_experiments_adapters.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'spinexr.experiments.adapters'`

- [ ] **Step 3: Write the registry**

Create `src/spinexr/experiments/adapters/__init__.py`:

```python
"""Adapter registry.

An adapter trains a model and emits raw predictions. It must NOT compute
metrics -- that belongs to `evaluate.py` alone, so that numbers from
different frameworks are produced by the same code.

Framework imports happen lazily inside each adapter's methods, so a missing
mmdet or transformers install never breaks `import spinexr`.
"""

from pathlib import Path
from typing import Protocol, runtime_checkable

_ADAPTERS: dict[str, type] = {}


@runtime_checkable
class Adapter(Protocol):
    framework: str

    def fit(self, cfg: dict, run) -> None:
        """Train. Write checkpoints to run.weights_dir and one JSON line per
        epoch to run.train_metrics_path. Returns nothing."""

    def predict(self, cfg: dict, run, split: str) -> Path:
        """Write COCO-format detections for `split` and return the path."""


def register(name: str):
    """Class decorator registering an adapter under a `framework:` value."""

    def _wrap(cls):
        _ADAPTERS[name] = cls
        return cls

    return _wrap


def get_adapter(name: str):
    """Look up a registered adapter class, importing built-ins on first use."""
    if not _ADAPTERS:
        from spinexr.experiments.adapters import ultralytics  # noqa: F401
    if name not in _ADAPTERS:
        raise KeyError(f"Unknown framework {name!r}. Registered: {sorted(_ADAPTERS)}")
    return _ADAPTERS[name]
```

- [ ] **Step 4: Write the Ultralytics adapter**

Create `src/spinexr/experiments/adapters/ultralytics.py`:

```python
"""Ultralytics adapter — covers both YOLO and RT-DETR.

Coordinate space: `results.boxes.xyxy` is already scaled back to the source
image's pixel space by ultralytics, so no letterbox correction is needed
here. The mmdet and hf adapters in PR 3 will need one; the test in
tests/test_experiments_adapters.py pins the convention now so a regression
is visible.
"""

import json
import logging
from pathlib import Path

from spinexr.experiments import PROTOCOL
from spinexr.experiments.adapters import register
from spinexr.experiments.coco import image_id_for


def make_metrics_callback(log_path: Path):
    """Return an on_fit_epoch_end callback writing one JSON line per epoch.

    `epoch` and `val_map50` are mandatory -- the convergence rules (best
    epoch too early, best epoch is last) read them, and would silently never
    fire if an adapter omitted them. `losses` is free-form: each framework
    names its losses differently and nothing downstream depends on those
    names.

    val_map50 here is the FRAMEWORK's own number, for convergence diagnosis
    and curves only. It must never appear in a comparison table -- every
    published figure comes from evaluate.py.
    """

    def _on_fit_epoch_end(trainer) -> None:
        try:
            losses: dict[str, float] = {}
            tloss = getattr(trainer, "tloss", None)
            if tloss is not None:
                values = tloss.tolist() if hasattr(tloss, "tolist") else [float(tloss)]
                names = list(getattr(trainer, "loss_names", []))
                losses = {n: round(v, 6) for n, v in zip(names, values, strict=False)}

            metrics = getattr(trainer, "metrics", {}) or {}
            entry = {
                "epoch": int(getattr(trainer, "epoch", -1)),
                "val_map50": round(float(metrics.get("metrics/mAP50(B)", 0.0)), 6),
                "losses": losses,
            }
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:  # noqa: BLE001 - never kill a multi-hour run over a log line
            logging.warning("train_metrics write failed", exc_info=True)

    return _on_fit_epoch_end


def _model_class(arch: str):
    from ultralytics import RTDETR, YOLO

    return RTDETR if str(arch).lower().startswith("rtdetr") else YOLO


@register("ultralytics")
class UltralyticsAdapter:
    framework = "ultralytics"

    def fit(self, cfg: dict, run) -> None:
        arch = cfg["model"]["arch"]
        model = _model_class(arch)(arch)
        model.add_callback("on_fit_epoch_end", make_metrics_callback(run.train_metrics_path))
        model.train(
            data=cfg["data"]["yaml"],
            imgsz=cfg["data"].get("imgsz", 1024),
            project=str(run.framework_dir),
            name="train",
            exist_ok=True,
            **cfg["train"],
        )
        best = run.framework_dir / "train" / "weights" / "best.pt"
        if best.exists():
            (run.weights_dir / "best.pt").write_bytes(best.read_bytes())

    def predict(self, cfg: dict, run, split: str) -> Path:
        """Run inference over `split` and write COCO detections. No metrics."""
        from ultralytics import RTDETR, YOLO  # noqa: F401  (registers both classes)

        data_root = Path(cfg["data"]["root"])
        split_file = data_root / "splits" / f"{split}.txt"
        image_rels = sorted({ln.strip() for ln in split_file.read_text().splitlines() if ln.strip()})

        model = _model_class(cfg["model"]["arch"])(str(run.weights_dir / "best.pt"))
        detections: list[dict] = []

        for image_rel in image_rels:
            result = model.predict(
                str(data_root / image_rel),
                conf=PROTOCOL["score_threshold"],
                max_det=int(PROTOCOL["max_det"]),
                verbose=False,
            )[0]
            img_id = image_id_for(image_rel)
            for box in result.boxes:
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                detections.append(
                    {
                        "image_id": img_id,
                        "category_id": int(box.cls[0].item()),
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": float(box.conf[0].item()),
                    }
                )

        out = run.eval_dir / f"{split}_predictions.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(detections))
        return out
```

- [ ] **Step 5: Run tests to verify they pass**

Run (from WSL): `.venv/bin/python -m pytest tests/test_experiments_adapters.py -v`
Expected: PASS — 5 passed

- [ ] **Step 6: Lint and commit**

```bash
.venv/bin/python -m ruff check src/spinexr/experiments/adapters/ tests/test_experiments_adapters.py --fix
.venv/bin/python -m ruff format src/spinexr/experiments/adapters/ tests/test_experiments_adapters.py
git add src/spinexr/experiments/adapters tests/test_experiments_adapters.py
git commit -m "feat(experiments): adapter registry + ultralytics adapter (predictions only)"
```

---

### Task 6: Qualitative samples with a destination guard — `plots.py`

**Files:**
- Create: `src/spinexr/experiments/plots.py`
- Test: `tests/test_experiments_plots.py`

**Interfaces:**
- Consumes: `RunDir`, `spinexr.constants.CLASS_NAMES`.
- Produces: `QualitativeDestinationError(ValueError)`, `save_qualitative_samples(weights_path, data_root, split_file, output_dir, n_samples=10, conf=0.25, seed=42) -> list[Path]`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_experiments_plots.py`:

```python
"""Patient pixels may only ever be written into qualitative/."""

import pytest

from spinexr.experiments.plots import QualitativeDestinationError, save_qualitative_samples


class TestDestinationGuard:
    def test_refuses_a_destination_outside_qualitative(self, tmp_dir):
        bad = tmp_dir / "runs" / "r1" / "plots"
        bad.mkdir(parents=True)

        with pytest.raises(QualitativeDestinationError, match="qualitative"):
            save_qualitative_samples(
                weights_path=tmp_dir / "best.pt",
                data_root=tmp_dir,
                split_file=tmp_dir / "val.txt",
                output_dir=bad,
            )

    def test_refuses_the_run_root_itself(self, tmp_dir):
        run_root = tmp_dir / "runs" / "r1"
        run_root.mkdir(parents=True)

        with pytest.raises(QualitativeDestinationError):
            save_qualitative_samples(
                weights_path=tmp_dir / "best.pt",
                data_root=tmp_dir,
                split_file=tmp_dir / "val.txt",
                output_dir=run_root,
            )

    def test_accepts_a_qualitative_directory(self, tmp_dir):
        """Guard passes; the empty split then yields no images rather than raising."""
        good = tmp_dir / "runs" / "r1" / "qualitative"
        good.mkdir(parents=True)
        (tmp_dir / "val.txt").write_text("")

        assert save_qualitative_samples(
            weights_path=tmp_dir / "best.pt",
            data_root=tmp_dir,
            split_file=tmp_dir / "val.txt",
            output_dir=good,
        ) == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run (from WSL): `.venv/bin/python -m pytest tests/test_experiments_plots.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'spinexr.experiments.plots'`

- [ ] **Step 3: Write the module**

Create `src/spinexr/experiments/plots.py` by moving the body of
`visualize_predictions`, `_draw_boxes` and `_read_gt_boxes` from
`src/spinexr/training/evaluate.py` (lines 214-320), with three changes:

1. Rename the public function to `save_qualitative_samples`.
2. Add the destination guard as the very first statement.
3. Take `split_file` and `data_root` directly instead of re-parsing `data.yaml`.

```python
"""Qualitative overlays and aggregate charts.

The overlays draw ground truth and predictions onto real X-rays, which makes
them the most useful analysis artefact in the project AND the one file type
that must never reach git: the dataset is under the PhysioNet Restricted
Health Data License.

Rather than test that a PNG "did not come from patient pixels" -- which
cannot be verified, and whose green tick would only stop people thinking --
the invariant is enforced where the pixels are written: this module refuses
to write anywhere but a directory named `qualitative/`.
"""

import random
from pathlib import Path

import cv2
import numpy as np

from spinexr.constants import CLASS_NAMES


class QualitativeDestinationError(ValueError):
    """Raised when an overlay would be written outside a qualitative/ directory."""


def _assert_qualitative(output_dir: Path) -> None:
    if Path(output_dir).name != "qualitative":
        raise QualitativeDestinationError(
            f"Refusing to write patient-pixel overlays to {output_dir}. "
            "They may only go into a directory named 'qualitative/', which is "
            "gitignored. plots/ is for aggregate charts only."
        )


def _draw_boxes(img, boxes_xyxy, labels, color, label_below=False) -> None:
    """In-place draw rectangles + labels on `img`."""
    h = img.shape[0]
    for (x1, y1, x2, y2), label in zip(boxes_xyxy, labels, strict=False):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        ty = min(y2 + 15, h - 5) if label_below else max(y1 - 5, 12)
        cv2.putText(img, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def _read_gt_boxes(label_path: Path, img_w: int, img_h: int):
    if not label_path.exists():
        return [], []
    boxes, labels = [], []
    for raw in label_path.read_text().splitlines():
        parts = raw.split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        cx, cy, bw, bh = (float(x) for x in parts[1:5])
        boxes.append(
            (
                int((cx - bw / 2) * img_w),
                int((cy - bh / 2) * img_h),
                int((cx + bw / 2) * img_w),
                int((cy + bh / 2) * img_h),
            )
        )
        labels.append(f"GT:{CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else cid}")
    return boxes, labels


def save_qualitative_samples(
    weights_path: Path,
    data_root: Path,
    split_file: Path,
    output_dir: Path,
    n_samples: int = 10,
    conf: float = 0.25,
    seed: int = 42,
) -> list[Path]:
    """Draw GT (green) and predictions (red) for N sampled images.

    conf defaults to 0.25 rather than the evaluation threshold of 0.001: at
    eval-grade confidence every image is saturated with unreadable
    low-confidence boxes. This is a legibility choice, not a metric choice --
    no number produced here goes anywhere near a comparison table.
    """
    _assert_qualitative(output_dir)

    split_file = Path(split_file)
    if not split_file.exists():
        return []
    image_rels = [ln.strip() for ln in split_file.read_text().splitlines() if ln.strip()]
    if not image_rels:
        return []

    from ultralytics import YOLO

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    chosen = random.Random(seed).sample(image_rels, min(n_samples, len(image_rels)))
    model = YOLO(str(weights_path))
    saved: list[Path] = []

    for image_rel in chosen:
        img_path = Path(data_root) / image_rel
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        label_path = Path(data_root) / (
            image_rel.replace("/images/", "/labels/", 1).rsplit(".", 1)[0] + ".txt"
        )
        gt_boxes, gt_labels = _read_gt_boxes(label_path, w, h)
        _draw_boxes(img, gt_boxes, gt_labels, color=(0, 200, 0))

        pred = model.predict(str(img_path), conf=conf, verbose=False)[0]
        boxes, labels = [], []
        for b in pred.boxes:
            boxes.append(tuple(int(v) for v in b.xyxy[0].tolist()))
            cid = int(b.cls[0].item())
            name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else cid
            labels.append(f"P:{name} {float(b.conf[0].item()):.2f}")
        _draw_boxes(img, boxes, labels, color=(0, 0, 220), label_below=True)

        out = output_dir / img_path.name
        cv2.imwrite(str(out), img)
        saved.append(out)

    return saved
```

Note: `numpy` is imported for parity with the original module's type hints; drop the import if ruff flags it as unused.

- [ ] **Step 4: Run tests to verify they pass**

Run (from WSL): `.venv/bin/python -m pytest tests/test_experiments_plots.py -v`
Expected: PASS — 3 passed

- [ ] **Step 5: Lint and commit**

```bash
.venv/bin/python -m ruff check src/spinexr/experiments/plots.py tests/test_experiments_plots.py --fix
.venv/bin/python -m ruff format src/spinexr/experiments/plots.py tests/test_experiments_plots.py
git add src/spinexr/experiments/plots.py tests/test_experiments_plots.py
git commit -m "feat(experiments): qualitative overlays refuse any destination but qualitative/"
```

---

### Task 7: CLI — `scripts/experiment.py`

**Files:**
- Create: `scripts/experiment.py`
- Test: `tests/test_experiment_cli.py`

**Interfaces:**
- Consumes: everything from Tasks 1-5.
- Produces: `run` and `eval` subcommands. (`report` and `leaderboard` land in PR 2.)

- [ ] **Step 1: Write the failing test**

Create `tests/test_experiment_cli.py`:

```python
"""CLI surface. --dry-run must resolve and validate without touching a GPU."""

import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / "experiment.py"), *args],
        capture_output=True,
        text=True,
        cwd=REPO,
    )


class TestDryRun:
    def test_prints_the_resolved_config_without_training(self, tmp_dir):
        cfg = tmp_dir / "E999.yaml"
        cfg.write_text(
            yaml.safe_dump(
                {
                    "framework": "ultralytics",
                    "model": {"arch": "yolo11s.pt"},
                    "data": {"yaml": "configs/data.yaml", "root": "data"},
                    "train": {"epochs": 1},
                }
            )
        )

        result = _run_cli("run", "--config", str(cfg), "--dry-run")

        assert result.returncode == 0, result.stderr
        assert "epochs" in result.stdout
        assert "E999" in result.stdout

    def test_unknown_key_fails_with_a_clear_message(self, tmp_dir):
        cfg = tmp_dir / "E998.yaml"
        cfg.write_text(yaml.safe_dump({"framework": "ultralytics", "traln": {}}))

        result = _run_cli("run", "--config", str(cfg), "--dry-run")

        assert result.returncode != 0
        assert "traln" in (result.stdout + result.stderr)
```

- [ ] **Step 2: Run test to verify it fails**

Run (from WSL): `.venv/bin/python -m pytest tests/test_experiment_cli.py -v`
Expected: FAIL — the script does not exist

- [ ] **Step 3: Write the CLI**

Create `scripts/experiment.py`:

```python
#!/usr/bin/env python3
"""Run and evaluate SpineXR experiments.

    python scripts/experiment.py run --config configs/experiments/E001_....yaml
    python scripts/experiment.py run --config ... --seed 43
    python scripts/experiment.py run --config ... --dry-run
    python scripts/experiment.py eval --run <run_id> --split val

`report` and `leaderboard` arrive in PR 2.
"""

import json
from datetime import datetime
from pathlib import Path

import typer
import yaml

from spinexr.constants import PROJECT_ROOT
from spinexr.experiments.adapters import get_adapter
from spinexr.experiments.coco import get_or_build
from spinexr.experiments.config import ConfigError, resolve_config
from spinexr.experiments.evaluate import evaluate_predictions, write_metrics
from spinexr.experiments.run import (
    RunDir,
    create_run,
    git_state,
    split_hashes,
    update_manifest,
    write_manifest,
)
from spinexr.utils import set_seed

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

app = typer.Typer(add_completion=False)


@app.command()
def run(
    config: Path = typer.Option(None, "--config", "-c", help="Experiment config YAML."),
    seed: int = typer.Option(None, help="Override train.seed — use for a second seed."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Resolve and validate only."),
    resume: str = typer.Option(None, "--resume", help="Run id to continue."),
) -> None:
    """Train one experiment into a fresh run directory."""
    if resume:
        typer.echo("--resume arrives with the W&B continuity port; not in this PR.", err=True)
        raise typer.Exit(2)
    if config is None:
        typer.echo("--config is required.", err=True)
        raise typer.Exit(2)

    try:
        cfg = resolve_config(config, configs_root=PROJECT_ROOT / "configs")
    except ConfigError as exc:
        typer.echo(f"Config error: {exc}", err=True)
        raise typer.Exit(2) from exc

    if seed is not None:
        cfg["train"]["seed"] = seed

    if dry_run:
        typer.echo(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        return

    commit, dirty = git_state(PROJECT_ROOT)
    name = cfg["meta"]["name"]
    run_dir = create_run(name, root=EXPERIMENTS_DIR, commit=commit, dirty=dirty)
    run_dir.config_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))

    write_manifest(
        run_dir,
        experiment=name,
        framework=cfg["framework"],
        seed=cfg["train"].get("seed"),
        git_commit=commit,
        git_dirty=dirty,
        splits_sha256=split_hashes(SPLITS_DIR),
    )
    typer.echo(f"Run: {run_dir.path}")

    set_seed(int(cfg["train"].get("seed", 42)))
    started = datetime.now()
    try:
        get_adapter(cfg["framework"])().fit(cfg, run_dir)
    except Exception as exc:
        update_manifest(run_dir, status="failed", error=repr(exc))
        typer.echo(f"Training failed; manifest marked failed: {exc}", err=True)
        raise
    update_manifest(
        run_dir,
        status="done",
        finished_at=datetime.now().astimezone().isoformat(),
        duration_s=int((datetime.now() - started).total_seconds()),
    )
    typer.echo("Done. Next: python scripts/experiment.py eval --run <run_id> --split val")


@app.command("eval")
def evaluate_cmd(
    run_id: str = typer.Option(..., "--run", help="Run id under experiments/runs/."),
    split: str = typer.Option("val", help="val or test."),
) -> None:
    """Score a finished run with the shared evaluator."""
    run_dir = RunDir(EXPERIMENTS_DIR / "runs" / run_id)
    if not run_dir.manifest_path.exists():
        typer.echo(f"No such run: {run_dir.path}", err=True)
        raise typer.Exit(2)

    cfg = yaml.safe_load(run_dir.config_path.read_text())
    pred_path = get_adapter(cfg["framework"])().predict(cfg, run_dir, split)
    gt_path = get_or_build(split, splits_dir=SPLITS_DIR, data_root=PROJECT_ROOT / "data")

    metrics = evaluate_predictions(gt_path, pred_path, split=split)
    write_metrics(metrics, run_dir.eval_dir / f"{split}_metrics.json")

    if split == "test":
        manifest = json.loads(run_dir.manifest_path.read_text())
        update_manifest(run_dir, test_eval_count=manifest.get("test_eval_count", 0) + 1)

    g = metrics["global"]
    typer.echo(f"mAP@0.5 {g['map50']:.4f}   mAP@0.5:0.95 {g['map50_95']:.4f}")


if __name__ == "__main__":
    app()
```

- [ ] **Step 4: Run test to verify it passes**

Run (from WSL): `.venv/bin/python -m pytest tests/test_experiment_cli.py -v`
Expected: PASS — 2 passed

- [ ] **Step 5: Lint and commit**

```bash
.venv/bin/python -m ruff check scripts/experiment.py tests/test_experiment_cli.py --fix
.venv/bin/python -m ruff format scripts/experiment.py tests/test_experiment_cli.py
git add scripts/experiment.py tests/test_experiment_cli.py
git commit -m "feat(experiments): experiment CLI with run and eval"
```

---

### Task 8: Config files — base, models, experiments

**Files:**
- Create: `configs/base/default.yaml`, `configs/models/yolo11s_p2.yaml`, `configs/models/rtdetr_l.yaml`, `configs/experiments/E000_smoke.yaml`, `configs/experiments/E001_yolo11s_p2_baseline.yaml`
- Read (do not delete yet): `configs/train_yolo11s_p2.yaml`, `configs/train_rt_detr.yaml`

**Interfaces:**
- Consumes: the namespace schema from Task 1.
- Produces: config files the CLI can resolve.

- [ ] **Step 1: Write the base config**

Create `configs/base/default.yaml`. Move the augmentation block **and its explanatory comments verbatim** from `configs/train_yolo11s_p2.yaml` (the medical-conservative policy: no colour jitter, no vertical flip, no erasing, no mosaic — including the paragraph explaining that none of the 7 VinDr classes carries a left/right label, which is why `fliplr: 0.5` is free signal).

```yaml
# Shared defaults for every SpineXR experiment.
#
# One base file, not two: `extends:` takes a single parent, so a second base
# file could never enter the chain.

data:
    root: data
    yaml: configs/data.yaml
    imgsz: 1024
    cache: ram
    workers: 4
    limit_train_images: null

train:
    seed: 42
    batch: 8
    device: 0
    amp: true
    plots: true
    save_period: 10

    # --- Augmentation: medical-conservative policy ----------------------
    # (paste the full commented block from configs/train_yolo11s_p2.yaml here)
    hsv_h: 0.0
    hsv_s: 0.0
    hsv_v: 0.2
    degrees: 8.0
    translate: 0.15
    scale: 0.4
    shear: 0.0
    perspective: 0.0
    flipud: 0.0
    fliplr: 0.5
    erasing: 0.0
    mosaic: 0.0
    mixup: 0.0
    multi_scale: false
```

- [ ] **Step 2: Write the model configs**

Create `configs/models/yolo11s_p2.yaml` — move the optimiser, loss weights, and **every rationale comment** from `configs/train_yolo11s_p2.yaml`, especially the `freeze: 10` paragraph (BN drift at batch=8 with ~1 in 10 batches containing zero positives for Vertebral collapse) and the `mixup: 0.0` paragraph. That reasoning is not reconstructible; losing it is a regression.

```yaml
extends: base/default.yaml
framework: ultralytics
model:
    arch: configs/yolo11s-p2.yaml
train:
    epochs: 120
    patience: 25
    freeze: 10           # <- keep the full explanation from the old config
    optimizer: AdamW
    lr0: 0.0003
    lrf: 0.01
    weight_decay: 0.001
    warmup_epochs: 3
    warmup_momentum: 0.8
    cos_lr: true
    nbs: 64
    box: 7.5
    cls: 1.0
    dfl: 1.5
```

Create `configs/models/rtdetr_l.yaml` the same way from `configs/train_rt_detr.yaml`.

- [ ] **Step 3: Write the experiment configs**

```yaml
# configs/experiments/E001_yolo11s_p2_baseline.yaml
extends: models/yolo11s_p2.yaml
meta:
    name: yolo11s_p2_baseline
    hypothesis: >
        A stride-4 P2 head raises AP50 on the small rare classes (Foraminal
        stenosis, Osteophytes) without costing head-class accuracy.
```

```yaml
# configs/experiments/E000_smoke.yaml
extends: models/yolo11s_p2.yaml
meta:
    name: smoke
    description: >
        Toolchain smoke only. Verifies config -> run dir -> adapter ->
        predictions -> evaluator end to end. NOT a benchmarked pipeline;
        never cite its numbers.
data:
    limit_train_images: 500
train:
    epochs: 3
```

- [ ] **Step 4: Verify every config resolves**

Run (from WSL):
```bash
for f in configs/experiments/*.yaml; do
  .venv/bin/python scripts/experiment.py run --config "$f" --dry-run > /dev/null && echo "OK  $f"
done
```
Expected: `OK` for every file. A `ConfigError` here means a namespace typo.

- [ ] **Step 5: Commit**

```bash
git add configs/base configs/models configs/experiments
git commit -m "feat(configs): base/model/experiment chain, rationale comments carried over"
```

---

### Task 9: Turn off offline oversampling by default

**Files:**
- Modify: `scripts/split_dataset.py:126` (the `max_oversample` typer option default)
- Test: `tests/test_splitter.py` (add one test; the four existing oversample tests keep passing unchanged)

**Interfaces:**
- Consumes: nothing.
- Produces: a `train.txt` with no duplicated lines by default.

**Why not delete the function:** `compute_image_oversample_factors()` already documents `max_dup=1` as the disable switch, and its docstring carries the reasoning for sqrt-vs-linear weighting. The goal is not to ban oversampling but to stop it applying *silently and to only one framework*. Default off means all three adapters see identical data; anyone who wants to study oversampling turns it on explicitly, and the resulting `splits_sha256` change makes the comparison guard fire.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_splitter.py`:

```python
def test_oversampling_is_off_by_default():
    """Duplicated train.txt lines silently class-balance Ultralytics only.

    The Ultralytics adapter reads train.txt directly; mmdet and HF read COCO
    JSON. With duplication on by default the frameworks would train on
    materially different class distributions on a 46x-imbalanced dataset,
    which breaks the cross-framework comparison the whole runner exists for.
    """
    import inspect

    from scripts.split_dataset import main

    default = inspect.signature(main).parameters["max_oversample"].default
    assert default.default == 1, "max_oversample must default to 1 (oversampling off)"
```

If `scripts` is not importable as a package, assert against the file text instead:

```python
def test_oversampling_is_off_by_default():
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "scripts" / "split_dataset.py"
    text = src.read_text()
    assert "max_oversample: int = typer.Option(\n        1," in text or "typer.Option(1," in text
```

- [ ] **Step 2: Run test to verify it fails**

Run (from WSL): `.venv/bin/python -m pytest tests/test_splitter.py -k oversampling_is_off -v`
Expected: FAIL — default is currently 8

- [ ] **Step 3: Flip the default**

In `scripts/split_dataset.py`, change the `max_oversample` option default from `8` to `1` and extend its help text:

```python
    max_oversample: int = typer.Option(
        1,
        help=(
            "Max per-image duplication factor for offline class balancing. "
            "Default 1 = OFF. Duplication is read only by the Ultralytics "
            "adapter (which consumes train.txt directly); mmdet and HF read "
            "COCO JSON and would not see it, so turning this on makes the "
            "frameworks train on different class distributions. Class balance "
            "belongs in per-model loss weighting instead."
        ),
    ),
```

- [ ] **Step 4: Run the full splitter suite**

Run (from WSL): `.venv/bin/python -m pytest tests/test_splitter.py -v`
Expected: PASS — including the four pre-existing `compute_image_oversample_factors` tests, which pass an explicit `max_dup` and are unaffected.

- [ ] **Step 5: Regenerate the splits and record the new hashes**

Run (from WSL):
```bash
.venv/bin/python scripts/split_dataset.py
wc -l data/splits/train.txt        # expect 6720, previously 12313
sort -u data/splits/train.txt | wc -l   # expect the same 6720
```

- [ ] **Step 6: Commit**

```bash
git add scripts/split_dataset.py tests/test_splitter.py
git commit -m "fix(split): oversampling off by default so all frameworks see one dataset"
```

---

### Task 10: GATE — one real run end to end

**Files:** none (verification only)

This gate exists because the spec forbids deleting the old path until a real run has completed on the new one. Design errors in the config and adapter layers only surface when actual training flows through them.

- [ ] **Step 1: Smoke run**

Run (from WSL, GPU required):
```bash
.venv/bin/python scripts/experiment.py run --config configs/experiments/E000_smoke.yaml
```
Expected: a new directory under `experiments/runs/`, with `manifest.json` (`status: done`), `config.resolved.yaml`, `train_metrics.jsonl`, and `weights/best.pt`.

- [ ] **Step 2: Verify the manifest and the metrics log**

```bash
RUN=$(ls -t experiments/runs | head -1)
cat "experiments/runs/$RUN/manifest.json"
head -2 "experiments/runs/$RUN/train_metrics.jsonl"
```
Expected: manifest has `git_commit`, `splits_sha256`, `env`, `protocol_version: 1`, `test_eval_count: 0`. Every JSONL line has `epoch` and `val_map50`.

- [ ] **Step 3: Evaluate on val**

```bash
.venv/bin/python scripts/experiment.py eval --run "$RUN" --split val
cat "experiments/runs/$RUN/eval/val_metrics.json"
```
Expected: a printed mAP line, and a metrics file with `global` and all 7 classes under `per_class`.

- [ ] **Step 4: Confirm nothing heavy or restricted is stageable**

```bash
git status --porcelain experiments/ | head -20
git check-ignore -v "experiments/runs/$RUN/weights/best.pt"
```
Expected: `weights/`, `framework/`, `qualitative/` and `*_predictions.json` all ignored; `manifest.json`, `config.resolved.yaml`, `train_metrics.jsonl`, `eval/val_metrics.json` staged as normal files.

> Step 4 depends on the `experiments/.gitignore` written in Task 12. If running Task 10 first, create that file now — it is four lines and blocks a restricted-data leak.

- [ ] **Step 5: Record the result**

Do not commit run artefacts from the smoke run. Report the observed mAP and any surprises before proceeding to Task 11.

---

### Task 11: Rewrite `tests/test_pipeline_preflight.py`

**Files:**
- Modify: `tests/test_pipeline_preflight.py` (390 lines)

This is the largest hidden work item in the migration and is deliberately its own task. The file currently imports `_per_class_metrics`, `_select_model_class` and `_make_metrics_log_callback` from `spinexr.training.train` (lines 177, 197, 213, 221, 251, 282, 305) — all of which disappear in Task 12.

- [ ] **Step 1: Inventory what the file actually asserts**

Run (from WSL): `.venv/bin/python -m pytest tests/test_pipeline_preflight.py -v --collect-only`

Classify each test into: (a) config-shape checks — rewrite against `resolve_config`; (b) GPU/environment checks — keep unchanged; (c) checks on deleted helpers — port to the new equivalents (`_select_model_class` → `adapters.ultralytics._model_class`, `_make_metrics_log_callback` → `make_metrics_callback`); (d) checks made obsolete by the new design — delete, with the reason in the commit message.

- [ ] **Step 2: Rewrite category (a) against the new configs**

Replace assertions that open `configs/train_*.yaml` with assertions that `resolve_config` succeeds on every file in `configs/experiments/` and that required namespaces are present.

- [ ] **Step 3: Port category (c)**

`_per_class_metrics` has no successor — per-class numbers now come from `evaluate.py`, which Task 4 already covers. Delete those tests rather than porting them.

- [ ] **Step 4: Run the suite**

Run (from WSL): `.venv/bin/python -m pytest tests/test_pipeline_preflight.py -v`
Expected: PASS, with GPU-dependent tests skipped on a CPU-only machine.

- [ ] **Step 5: Commit**

```bash
git add tests/test_pipeline_preflight.py
git commit -m "test: rewrite preflight around the experiment runner API"
```

---

### Task 12: Cut over — delete the old path

**Files:**
- Delete: `scripts/train.py`, `scripts/evaluate.py`, `src/spinexr/training/` (3 files), `configs/train_yolo11s_p2.yaml`, `configs/train_rt_detr.yaml`, `configs/train_sparse_rcnn.yaml`
- Create: `experiments/.gitignore`
- Modify: `.gitignore`, `Makefile`, `pyproject.toml`, `src/spinexr/constants.py`, `scripts/sanity_overfit.py`, `src/modal_app/app.py:338`

- [ ] **Step 1: Confirm the gate passed**

Task 10 must be complete. Do not proceed otherwise.

- [ ] **Step 2: Write `experiments/.gitignore`**

```
runs/*/weights/
runs/*/framework/
runs/*/qualitative/
runs/*/eval/*_predictions.json
```

- [ ] **Step 3: Update the root `.gitignore`**

Remove the blanket `runs/` line (it would shadow `experiments/runs/`). Keep `*.pt`, `wandb/`, `mlruns/`, `weights/`, and the `/results/` rule added in `ca73521`.

- [ ] **Step 4: Update `constants.py`**

Replace `RUNS_DIR = PROJECT_ROOT / "runs"` with `EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"`. Update the sole consumer, `scripts/sanity_overfit.py`, to write into `EXPERIMENTS_DIR / "_sanity"`.

- [ ] **Step 5: Update `pyproject.toml`**

Move `pycocotools>=2.0.7` and `matplotlib>=3.7.0` from `[dev]` into the core `dependencies` list (the evaluator and plots need them at runtime). Add extras:

```toml
mmdet = ["mmdet>=3.3.0"]
hf = ["transformers>=4.40.0", "timm>=1.0.0"]
```

Do not add jinja2.

- [ ] **Step 6: Update the Makefile**

Delete `train`, `train-list`, `train-baseline`, `train-yolo11s-p2`, `train-rt-detr`, `eval` and the `_print_banner` define. Add:

```make
exp: ## Run an experiment — REQUIRES CONFIG=configs/experiments/E00x.yaml
	@if [ -z "$(CONFIG)" ]; then \
		echo "CONFIG= is required. Example:"; \
		echo "  make exp CONFIG=configs/experiments/E001_yolo11s_p2_baseline.yaml"; \
		exit 2; \
	fi
	$(PYTHON) scripts/experiment.py run --config $(CONFIG)
```

Update `clean` to remove `experiments/runs` instead of `runs`.

- [ ] **Step 7: Update the Modal weights path**

`src/modal_app/app.py:338` — change the default from `runs/spinexr/weights/best.pt` to `experiments/runs/<run_id>/weights/best.pt` and update the usage comment at line 336.

- [ ] **Step 8: Delete the old path**

```bash
git rm scripts/train.py scripts/evaluate.py
git rm -r src/spinexr/training
git rm configs/train_yolo11s_p2.yaml configs/train_rt_detr.yaml configs/train_sparse_rcnn.yaml
```

- [ ] **Step 9: Verify nothing still references the deleted modules**

Run (from WSL):
```bash
grep -rn "spinexr.training\|scripts/train.py\|scripts/evaluate.py\|configs/train_" \
  src/ scripts/ tests/ Makefile pyproject.toml || echo "CLEAN"
```
Expected: `CLEAN`. Remaining hits in `docs/` are handled in Task 13.

- [ ] **Step 10: Run the whole suite**

Run (from WSL): `.venv/bin/python -m pytest tests/ -q && .venv/bin/python -m ruff check src/ scripts/ tests/`
Expected: exactly the 4 known `TestPreprocessForYolo` failures and no others (see Global Constraints), plus no lint errors. A fifth failure is a regression introduced by this PR — stop and fix it.

- [ ] **Step 11: Commit**

```bash
git add -A
git commit -m "refactor: cut over to the experiment runner, delete the single-model path"
```

---

### Task 13: Documentation

**Files:**
- Modify: `docs/training.md`, `docs/config.md`, `docs/metrics.md`, `docs/train_yaml_explained.md`, `docs/smoke_test.md`, `README.md` (sections 4 and 6), `data/README.md` if it mentions oversampling

- [ ] **Step 1: Rewrite `docs/training.md`**

Replace the three-pipeline/`make train-*` structure with: config chain, `make exp CONFIG=...`, the run directory layout, and where numbers come from. State plainly that per-epoch `val_map50` is the framework's own number and never a citable figure.

- [ ] **Step 2: Rewrite `docs/config.md` and `docs/train_yaml_explained.md`**

Document the five namespaces, the single-parent chain, and guardrail G1. `docs/train_yaml_explained.md:195` currently says results land in `runs/spinexr_yolo11s_v2/` — replace with the new run-id scheme.

- [ ] **Step 3: Update `docs/metrics.md`**

State that every headline number comes from pycocotools via `evaluate.py`, and why that differs from Ultralytics' own mAP. Document the frozen protocol and `PROTOCOL_VERSION`.

- [ ] **Step 4: Update `README.md` sections 4 and 6**

Section 4: replace the three `make train-*` targets with `make exp`. Section 6: update the project-structure tree with `src/spinexr/experiments/` and `experiments/`.

- [ ] **Step 5: Verify no stale references remain**

Run (from WSL):
```bash
grep -rn "make train-\|scripts/train.py\|scripts/evaluate.py\|configs/train_\|spinexr.training" \
  docs/ README.md || echo "CLEAN"
```
Expected: `CLEAN` (docs/superpowers/ is exempt — the spec and this plan quote the old names deliberately).

- [ ] **Step 6: Commit**

```bash
git add docs/ README.md
git commit -m "docs: rewrite training and config docs around the experiment runner"
```

---

## Self-Review

**Spec coverage.** §3.1 configs → Task 8. §3.2 run layout + §3.4 run id + §3.5 manifest → Task 2, `.gitignore` in Task 12. §3.3 patient-data boundary → Task 6 (guard + tests), Task 12 (gitignore). §3.6 oversampling → Task 9. §4 config composition → Task 1. §4.4 frozen protocol → Task 1 Step 3. §5.1 adapter Protocol + §5.2 three conventions + §5.5 metrics schema → Tasks 3 and 5. §5.3 GT cache → Task 3. §6 core evaluator → Task 4 (error analysis is PR 2, per §13). §10 CLI → Task 7. §11 migration → Tasks 11–13. §12 tests → distributed across every task.

**Deliberately deferred to PR 2, matching spec §13:** `report.py`, the six critique rules, `leaderboard.py`, confusion matrix, FN-by-area buckets, per-class P/R at the operating threshold, and the two committed plots. `--resume` is stubbed to exit 2 in Task 7 rather than half-implemented, because porting the W&B id-continuity logic belongs with the report/W&B work in PR 2.

**Type consistency.** `RunDir` properties used in Tasks 5–7 match Task 2's definition. `image_id_for` (Task 3) is imported by the adapter (Task 5) and pins the same convention the GT builder uses. `PROTOCOL` keys `score_threshold` / `max_det` are used identically in Tasks 4 and 5. `get_or_build(split, splits_dir, data_root)` has the same signature in Tasks 3 and 7. `make_metrics_callback` is named identically in Tasks 5 and 11.

**Known rough edge.** Task 5's `predict` runs one image at a time; on 1669 val images this is slow but correct. Batching is a PR 2 optimisation, not a correctness issue — and doing it now would risk the coordinate-space convention the whole comparison rests on.
