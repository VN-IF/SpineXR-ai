"""Run directories and their manifests.

A run directory is immutable once created: re-running a config produces a new
directory rather than overwriting an old one. Disk is cheaper than a lost
result.

Every manifest field is write-once except `test_eval_count`, which
`eval --split test` increments. That counter is what stops the official test
split from silently degrading into a second validation set: score thirty
architectures on it and pick the best, and the number you publish is inflated
by the selection itself.

There is no `killed` status. A process ended by OOM, a reboot or Ctrl-C runs
no code, so nothing could ever write it. Runs therefore start at `running`
and stay there until something finishes them; the leaderboard renders a
stale `running` manifest as presumed dead.
"""

import hashlib
import importlib.metadata
import json
import os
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

    @property
    def experiment_config_path(self) -> Path:
        """The leaf experiment file as written, not the merged result.

        With a single-parent chain this file IS the diff against its parent,
        which is why the report can print it verbatim instead of running a
        config-diffing engine over the resolved config.
        """
        return self.path / "experiment.yaml"

    @property
    def notes_path(self) -> Path:
        """Human commentary. Generated code must never open this for writing."""
        return self.path / "NOTES.md"

    @property
    def report_path(self) -> Path:
        return self.path / "REPORT.md"

    @property
    def last_checkpoint(self) -> Path:
        """Where ultralytics writes its rolling checkpoint; what resume reads."""
        return self.framework_dir / "train" / "weights" / "last.pt"


def open_run(run_id: str, root: Path) -> RunDir:
    """Return an existing run directory, or raise."""
    run = RunDir(Path(root) / "runs" / run_id)
    if not run.manifest_path.exists():
        raise FileNotFoundError(f"No such run: {run_id} (looked in {run.path})")
    return run


def assert_resumable(run: RunDir, commit: str, allow_commit_change: bool = False) -> None:
    """Refuse a resume that would quietly produce something other than a resume.

    Two refusals, both because the failure is otherwise invisible.

    Without a checkpoint there is nothing to continue from, and ultralytics
    would cheerfully start from scratch — burning the same hours and leaving a
    manifest that claims a history the weights do not have.

    At a different commit, the epochs after the resume come from different code
    than the run id names. That is a reproducibility hole in the one artefact
    whose entire purpose is reproducibility, so it is refused unless someone
    says explicitly that they meant it.
    """
    if not run.last_checkpoint.exists():
        raise FileNotFoundError(
            f"Cannot resume {run.path.name}: no last.pt at {run.last_checkpoint}. "
            "Nothing to continue from — start a new run instead."
        )

    recorded = json.loads(run.manifest_path.read_text()).get("git_commit")
    if recorded and recorded != commit and not allow_commit_change:
        raise ValueError(
            f"Cannot resume {run.path.name}: started at commit {recorded}, HEAD is "
            f"{commit}. Later epochs would come from different code than the run id "
            "names. Pass --allow-commit-change if that is deliberate."
        )


def git_state(repo: Path) -> tuple[str, bool]:
    """Return (short commit sha, dirty flag). ('unknown', True) outside a repo.

    `SPINEXR_GIT_COMMIT` / `SPINEXR_GIT_DIRTY` override the lookup. That is for
    remote execution: a Modal container receives the repo as shipped files with
    no `.git`, so asking git there returns "unknown" and every cloud run
    records no provenance at all — which is the one thing the manifest exists
    to carry. The launcher knows the commit it shipped and passes it in.
    """
    env_commit = os.environ.get("SPINEXR_GIT_COMMIT")
    if env_commit:
        return env_commit, os.environ.get("SPINEXR_GIT_DIRTY", "0") == "1"

    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, check=True
            )
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            return None
        return out.stdout.strip()

    commit = _git("rev-parse", "--short=7", "HEAD")
    if commit is None:
        return "unknown", True
    return commit, bool(_git("status", "--porcelain"))


def make_run_id(
    name: str, commit: str, dirty: bool, existing: set[str], seed: int | None = None
) -> str:
    """Build a sortable, self-describing run id.

    The `-dirty` marker matters: without it the id advertises a commit that
    does not describe the code that actually ran.

    The seed is in the id because the `existing` check below CANNOT see across
    Modal containers. Two containers share a Volume but not a view of it --
    neither sees the other's directories until it commits -- so `existing` is
    empty in both. Seed 42 and seed 1337 of one config, launched in the same
    minute at the same commit, computed one identical id and both trainings
    pointed at the same folder. That happened on 2026-09-10; one run was
    killed before the two could overwrite each other on commit.

    Residual, deliberately not solved here: the same config at the same seed
    launched twice within one minute still collides. That is a re-run of an
    identical experiment, so losing one loses no measurement -- unlike two
    different seeds, which is the case this project depends on for its error
    bars.
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    sha = f"{commit}-dirty" if dirty else commit
    seed_part = f"s{seed}__" if seed is not None else ""
    run_id = f"{stamp}__{name}__{seed_part}{sha}"
    if run_id not in existing:
        return run_id
    n = 2
    while f"{run_id}-{n}" in existing:
        n += 1
    return f"{run_id}-{n}"


def create_run(
    name: str,
    root: Path,
    commit: str = "unknown",
    dirty: bool = True,
    seed: int | None = None,
) -> RunDir:
    """Create a fresh run directory under `root`. Never overwrites."""
    runs_root = Path(root) / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in runs_root.iterdir() if p.is_dir()}

    run = RunDir(runs_root / make_run_id(name, commit, dirty, existing, seed))
    for directory in (run.weights_dir, run.eval_dir, run.qualitative_dir, run.plots_dir):
        directory.mkdir(parents=True)
    return run


def split_hashes(splits_dir: Path) -> dict[str, str]:
    """sha256 of each split file that exists.

    A missing split is omitted rather than recorded as an empty hash — the
    absence is information, and a fake value would compare equal to another
    fake value.
    """
    out: dict[str, str] = {}
    for name in ("train", "val", "test"):
        path = Path(splits_dir) / f"{name}.txt"
        if path.exists():
            out[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def preprocessing_fingerprint(interim_dir: Path) -> dict | None:
    """The fingerprint of the images this run trained on, for the manifest.

    splits_sha256 hashes the path LIST, so it cannot see a change in the
    pixels. Without this, re-running conversion with different CLAHE
    settings produces runs that compare as if they shared a dataset.
    """
    from spinexr.data.provenance import read_fingerprint

    return read_fingerprint(interim_dir)


def _env() -> dict[str, str]:
    """Library and hardware versions, collected generically. Never fatal."""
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
