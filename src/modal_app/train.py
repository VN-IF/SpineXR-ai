"""Run SpineXR experiments on a Modal GPU, driven from the local terminal.

Why Modal rather than a notebook platform: `modal run` streams container logs
straight back to the local shell, so a training run is an ordinary command
whose output can be read, diffed and reasoned about in place. The local
machine's GPU is a 4 GB RTX 3050 whose driver predates the installed torch
build, so `torch.cuda.is_available()` is False there.

The container runs THE SAME command as a local run:

    python scripts/experiment.py run --config configs/experiments/E00x.yaml

No parallel training path exists. `configs/`, `src/` and `scripts/` are
shipped into /workspace so that `spinexr.constants.PROJECT_ROOT`, which is
derived from the source file's location, resolves to /workspace exactly as it
resolves to the repo root locally. Two Volumes supply the parts too big or too
valuable to bake into an image: the dataset, and the run directories.

Usage:
    modal run src/modal_app/train.py::upload_dataset      # once, ~2.3 GB
    modal run src/modal_app/train.py::train --config configs/experiments/E000_smoke.yaml
    modal run src/modal_app/train.py::download_runs       # pull results back for git

Cost note: the free tier is $30/month, roughly 50 T4-hours. A full 120-epoch
E001 is an estimated 10-12 of those, so check `modal app list` and stop
anything you are not watching.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

# Build artefacts that must not be shipped, and must not be hashed: the
# interpreter rewrites .pyc files as it imports, which races Modal's directory
# hash and fails the build.
_NOISE = ["**/__pycache__", "**/*.pyc", "**/*.egg-info", "**/.pytest_cache", "**/.ruff_cache"]

# ---------------------------------------------------------------------------
# Image — mirrors the local training environment
# ---------------------------------------------------------------------------
# Python 3.11 matches pyproject's requires-python. libgl1/libglib2.0-0 are
# needed because ultralytics pulls non-headless opencv transitively, which
# wants libGL.so.1 at import time; the inference image needs the same and for
# the same reason (see app.py).
train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "git")
    .pip_install(
        # Pinned exactly, not floated. The first T4 run resolved 8.4.136 while
        # the laptop had 8.4.38, and the two disagree on the shape of
        # trainer.tloss -- which silently produced an empty metrics file. For a
        # benchmark the risk is worse than a lost log: two models compared
        # across a library upgrade differ by more than their architecture.
        #
        # torch is deliberately NOT pinned: Modal resolves the build matching
        # its CUDA driver, and forcing a version risks a container that cannot
        # see the GPU at all -- the exact failure this file exists to escape.
        # It floats (2.13.0 here vs 2.11.0 locally), but identically for every
        # run through this image, so the comparison set stays internally
        # consistent. Each manifest records the resolved version.
        "ultralytics==8.4.38",
        "pycocotools>=2.0.7",
        "matplotlib>=3.7.0",
        "opencv-python-headless>=4.8.0",
        "numpy>=1.24.0,<2.0",
        "Pillow>=10.0.0",
        "pyyaml>=6.0",
        "typer>=0.9.0",
        "tqdm>=4.65.0",
    )
    .env({"PYTHONPATH": "/workspace/src"})
    # add_local_* must come LAST: Modal refuses any build step after them, so
    # that local edits attach at container start instead of rebuilding the
    # image. Ship the repo into /workspace -- PROJECT_ROOT is
    # Path(src/spinexr/constants.py).parents[2], so with the source at
    # /workspace/src/spinexr/constants.py it resolves to /workspace, exactly
    # the relationship the file has to the repo root locally.
    #
    # __pycache__ is excluded because the interpreter rewrites .pyc files while
    # Modal is hashing the directory, failing the build with "modified during
    # build process".
    .add_local_dir("src", remote_path="/workspace/src", ignore=_NOISE)
    .add_local_dir("configs", remote_path="/workspace/configs", ignore=_NOISE)
    .add_local_dir("scripts", remote_path="/workspace/scripts", ignore=_NOISE)
)

# ---------------------------------------------------------------------------
# Volumes
# ---------------------------------------------------------------------------
# Dataset: data/interim (converted JPGs + YOLO labels) and data/splits. NOT
# data/raw -- the 37 GB of DICOMs exist only to be converted, and `make
# convert` already did that locally. 2.3 GB travels instead of 37 GB.
dataset_volume = modal.Volume.from_name("spinexr-dataset", create_if_missing=True)
DATA_MOUNT = "/workspace/data"

# Run directories. Kept on a Volume rather than written into the image so a
# preempted or timed-out run leaves its manifest and checkpoints behind --
# a run that vanishes teaches nobody anything.
experiments_volume = modal.Volume.from_name("spinexr-experiments", create_if_missing=True)
EXPERIMENTS_MOUNT = "/workspace/experiments"

app = modal.App("spinexr-train")

# 24 h is Modal's per-call ceiling. A 120-epoch E001 is estimated at 10-12 h,
# so it fits in one call. Anything longer, or anything preempted, continues
# with `experiment.py run --resume <run_id>`, which reads last.pt from the
# experiments Volume -- which is why run directories live there rather than
# inside the image.
TRAIN_TIMEOUT_S = 24 * 60 * 60


@app.function(
    image=train_image,
    gpu="T4",
    volumes={DATA_MOUNT: dataset_volume, EXPERIMENTS_MOUNT: experiments_volume},
    timeout=TRAIN_TIMEOUT_S,
)
def run_experiment(
    config_rel: str, seed: int | None = None, git: tuple[str, bool] | None = None
) -> str:
    """Run one experiment inside the container and return its run id.

    Deliberately shells out to the same CLI a developer runs locally. Calling
    the library functions directly would be marginally tidier and would create
    a second code path that could drift from the one everybody tests.
    """
    import os

    import torch

    # The container has no .git, so provenance has to be handed in or every
    # cloud run records git_commit="unknown" -- losing the one thing the
    # manifest exists to carry.
    if git is not None:
        os.environ["SPINEXR_GIT_COMMIT"], dirty = git[0], git[1]
        os.environ["SPINEXR_GIT_DIRTY"] = "1" if dirty else "0"

    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    before = _existing_run_ids()

    cmd = ["python", "scripts/experiment.py", "run", "--config", config_rel]
    if seed is not None:
        cmd += ["--seed", str(seed)]

    result = subprocess.run(cmd, cwd="/workspace", check=False)

    # Commit before raising: a failed run still wrote a manifest saying why,
    # and losing that is losing the measurement.
    experiments_volume.commit()

    new = _existing_run_ids() - before
    run_id = sorted(new)[-1] if new else ""

    if result.returncode != 0:
        raise RuntimeError(f"experiment.py exited {result.returncode} (run_id={run_id or 'none'})")
    return run_id


@app.function(
    image=train_image,
    gpu="T4",
    volumes={DATA_MOUNT: dataset_volume, EXPERIMENTS_MOUNT: experiments_volume},
    timeout=TRAIN_TIMEOUT_S,
)
def run_eval(run_id: str, split: str = "val") -> str:
    """Score a finished run with the shared evaluator, on the GPU."""
    cmd = ["python", "scripts/experiment.py", "eval", "--run", run_id, "--split", split]
    result = subprocess.run(cmd, cwd="/workspace", check=False)
    experiments_volume.commit()
    if result.returncode != 0:
        raise RuntimeError(f"eval exited {result.returncode}")

    metrics = Path(EXPERIMENTS_MOUNT) / "runs" / run_id / "eval" / f"{split}_metrics.json"
    return metrics.read_text() if metrics.exists() else "{}"


def _existing_run_ids() -> set[str]:
    runs = Path(EXPERIMENTS_MOUNT) / "runs"
    return {p.name for p in runs.iterdir() if p.is_dir()} if runs.is_dir() else set()


@app.function(image=train_image, timeout=600)
def preflight(config_rel: str) -> str:
    """CPU-only check that the container is wired correctly. Costs ~nothing.

    Runs before spending GPU minutes or uploading 2.3 GB, and answers the
    questions that would otherwise fail expensively: does the image build, is
    the repo laid out so PROJECT_ROOT resolves to /workspace, and does the
    config chain resolve inside the container.
    """
    from spinexr.constants import PROJECT_ROOT

    lines = [f"PROJECT_ROOT: {PROJECT_ROOT}"]
    if str(PROJECT_ROOT) != "/workspace":
        lines.append("  ^ WRONG — run dirs and splits would resolve to the wrong place")

    for probe in ("configs/data.yaml", "scripts/experiment.py", config_rel):
        lines.append(f"{'ok  ' if Path('/workspace', probe).exists() else 'MISS'} {probe}")

    result = subprocess.run(
        ["python", "scripts/experiment.py", "run", "--config", config_rel, "--dry-run"],
        cwd="/workspace",
        capture_output=True,
        text=True,
        check=False,
    )
    lines.append(f"dry-run exit: {result.returncode}")
    lines.append((result.stdout or result.stderr)[-700:])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Local entrypoints — orchestration glue, runs on the laptop
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def upload_dataset(data_dir: str = "data") -> None:
    """Upload data/interim and data/splits to the dataset Volume. ~2.3 GB, once.

    data/raw is deliberately excluded: 37 GB of DICOMs that training never
    reads, because `make convert` already turned them into data/interim.
    """
    root = Path(data_dir)
    interim, splits = root / "interim", root / "splits"
    for required in (interim, splits):
        if not required.is_dir():
            print(f"Missing {required} — run `make data` first.")
            return

    print(f"Uploading {interim} and {splits} (data/raw is skipped on purpose) ...")
    with dataset_volume.batch_upload(force=True) as batch:
        batch.put_directory(str(interim), "/interim")
        batch.put_directory(str(splits), "/splits")
    print("Done. Volume 'spinexr-dataset' now holds interim/ and splits/.")


def _local_git() -> tuple[str, bool]:
    """Read git state on the laptop, to be stamped into the container's manifest."""
    import subprocess as sp

    def _run(*args):
        return sp.run(["git", *args], capture_output=True, text=True, check=False).stdout.strip()

    commit = _run("rev-parse", "--short=7", "HEAD") or "unknown"
    return commit, bool(_run("status", "--porcelain"))


@app.local_entrypoint()
def check(config: str = "configs/experiments/E000_smoke.yaml") -> None:
    """CPU-only wiring check. Run this before upload_dataset or train."""
    print(preflight.remote(config))


@app.local_entrypoint()
def train(config: str, seed: int = -1) -> None:
    """Train one experiment on a T4. Logs stream back to this terminal."""
    run_id = run_experiment.remote(config, None if seed < 0 else seed, _local_git())
    print(f"\nrun_id: {run_id}")
    print(f"Next:  modal run src/modal_app/train.py::evaluate --run-id {run_id}")


@app.local_entrypoint()
def evaluate(run_id: str, split: str = "val") -> None:
    """Score a finished run and print its metrics JSON."""
    print(run_eval.remote(run_id, split))


@app.local_entrypoint()
def download_runs(target: str = "experiments/runs") -> None:
    """Copy run directories back so git can track the scientific record.

    Heavy artefacts are skipped rather than downloaded and then ignored:
    weights/ and framework/ can be hundreds of MB per run and are excluded by
    experiments/.gitignore anyway.
    """
    skip = ("/weights/", "/framework/", "/qualitative/", "_predictions.json")
    target_root = Path(target)
    copied = 0

    for entry in experiments_volume.iterdir("/runs", recursive=True):
        if entry.type != modal.volume.FileEntryType.FILE:
            continue
        if any(marker in entry.path for marker in skip):
            continue
        dest = target_root / Path(entry.path).relative_to("runs")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            for chunk in experiments_volume.read_file(entry.path):
                f.write(chunk)
        copied += 1

    print(f"Downloaded {copied} files into {target_root}/ (weights and raw outputs skipped).")
