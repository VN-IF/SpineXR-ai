#!/usr/bin/env python3
"""Run and evaluate SpineXR experiments.

    python scripts/experiment.py run --config configs/experiments/E001_....yaml
    python scripts/experiment.py run --config ... --seed 43
    python scripts/experiment.py run --config ... --dry-run
    python scripts/experiment.py run --resume <run_id>
    python scripts/experiment.py eval --run <run_id> --split val
    python scripts/experiment.py report --run <run_id>
    python scripts/experiment.py leaderboard

Four commands, deliberately. There is no `compare` or `list`: at this scale
`ls experiments/runs/` and the leaderboard already answer both, and eight
subcommands for sixty runs is furniture.

`eval` regenerates the charts and REPORT.md as it goes. Leaving that to a
second command people must remember is how a run ends up with numbers nobody
ever reads.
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
from spinexr.experiments.leaderboard import scan_runs, write_leaderboard
from spinexr.experiments.plots import save_aggregate_plots
from spinexr.experiments.report import write_report
from spinexr.experiments.run import (
    RunDir,
    assert_resumable,
    create_run,
    git_state,
    open_run,
    preprocessing_fingerprint,
    split_hashes,
    update_manifest,
    write_manifest,
)
from spinexr.utils import set_seed

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"

app = typer.Typer(add_completion=False)


@app.command()
def run(
    config: Path | None = typer.Option(None, "--config", "-c", help="Experiment config YAML."),
    seed: int | None = typer.Option(None, help="Override train.seed — for a second seed."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Resolve and validate only."),
    resume: str | None = typer.Option(None, "--resume", help="Run id to continue."),
    allow_commit_change: bool = typer.Option(
        False, help="Permit resuming at a different commit than the run started at."
    ),
) -> None:
    """Train one experiment into a fresh run directory."""
    if resume:
        _resume_run(resume, allow_commit_change)
        return
    if config is None:
        typer.echo("--config is required. See configs/experiments/.", err=True)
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
    run_dir = create_run(
        name,
        root=EXPERIMENTS_DIR,
        commit=commit,
        dirty=dirty,
        seed=int(cfg["train"]["seed"]),
    )
    run_dir.config_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    # The leaf file too, not only the merged result: with a single-parent
    # chain it is the diff against the parent, and the report prints it.
    run_dir.experiment_config_path.write_text(Path(config).read_text())

    write_manifest(
        run_dir,
        experiment=name,
        # The critique rule that compares against a baseline reads this from the
        # manifest, not from the config -- a run must stay self-describing after
        # its config file has moved on. Without it that rule silently never fires.
        baseline=cfg["meta"].get("baseline"),
        framework=cfg["framework"],
        seed=cfg["train"].get("seed"),
        git_commit=commit,
        git_dirty=dirty,
        splits_sha256=split_hashes(SPLITS_DIR),
        preprocessing=preprocessing_fingerprint(INTERIM_DIR),
    )
    typer.echo(f"Run: {run_dir.path}")

    set_seed(int(cfg["train"].get("seed", 42)))
    started = datetime.now()
    try:
        get_adapter(cfg["framework"])().fit(cfg, run_dir)
    except Exception as exc:
        # A failed run still deserves a record: "OOM at batch=8 imgsz=1024" is
        # a scientific result, and a run that vanishes teaches nobody anything.
        update_manifest(run_dir, status="failed", error=repr(exc))
        typer.echo(f"Training failed; manifest marked failed: {exc}", err=True)
        raise

    update_manifest(
        run_dir,
        status="done",
        finished_at=datetime.now().astimezone().isoformat(),
        duration_s=int((datetime.now() - started).total_seconds()),
    )
    typer.echo(f"Done. Next: python scripts/experiment.py eval --run {run_dir.path.name}")


def _resume_run(run_id: str, allow_commit_change: bool) -> None:
    """Continue an interrupted run in place.

    The config is reloaded from the run's own config.resolved.yaml rather than
    re-resolved from configs/: the files on disk may have moved since, and a
    resume must continue the run that exists, not the one the repo would
    produce today.
    """
    commit, dirty = git_state(PROJECT_ROOT)
    try:
        run_dir = open_run(run_id, root=EXPERIMENTS_DIR)
        assert_resumable(run_dir, commit=commit, allow_commit_change=allow_commit_change)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc

    cfg = yaml.safe_load(run_dir.config_path.read_text())
    update_manifest(run_dir, status="running", resumed_at=datetime.now().astimezone().isoformat())
    typer.echo(f"Resuming {run_id} from {run_dir.last_checkpoint}")

    set_seed(int(cfg["train"].get("seed", 42)))
    started = datetime.now()
    try:
        get_adapter(cfg["framework"])().fit(cfg, run_dir, resume=True)
    except Exception as exc:
        update_manifest(run_dir, status="failed", error=repr(exc))
        typer.echo(f"Resume failed; manifest marked failed: {exc}", err=True)
        raise

    update_manifest(
        run_dir,
        status="done",
        finished_at=datetime.now().astimezone().isoformat(),
        duration_s=int((datetime.now() - started).total_seconds()),
    )
    typer.echo(f"Done. Next: python scripts/experiment.py eval --run {run_id}")


@app.command("eval")
def evaluate_cmd(
    run_id: str = typer.Option(..., "--run", help="Run id under experiments/runs/."),
    split: str = typer.Option("val", help="val or test."),
) -> None:
    """Score a finished run with the shared evaluator."""
    run_dir = RunDir(EXPERIMENTS_DIR / "runs" / run_id)
    if not run_dir.manifest_path.exists():
        typer.echo(f"No such run: {run_id} (looked in {run_dir.path})", err=True)
        raise typer.Exit(2)

    cfg = yaml.safe_load(run_dir.config_path.read_text())
    pred_path = get_adapter(cfg["framework"])().predict(cfg, run_dir, split)
    gt_path = get_or_build(split, splits_dir=SPLITS_DIR, data_root=PROJECT_ROOT / "data")

    metrics = evaluate_predictions(gt_path, pred_path, split=split)
    write_metrics(metrics, run_dir.eval_dir / f"{split}_metrics.json")

    if split == "test":
        # Counted per run; the test-discipline rule sums across every run of
        # the experiment. Scoring thirty architectures on the official test
        # split and keeping the best inflates the published number by the
        # selection itself.
        manifest = json.loads(run_dir.manifest_path.read_text())
        update_manifest(run_dir, test_eval_count=manifest.get("test_eval_count", 0) + 1)

    # Charts and the report come with the evaluation. Making them a second
    # command people must remember is how a run ends up with numbers nobody
    # ever reads.
    _refresh_record(run_dir)

    metrics_global = metrics["global"]
    typer.echo(
        f"mAP@0.5 {metrics_global['map50']:.4f}   mAP@0.5:0.95 {metrics_global['map50_95']:.4f}"
    )
    typer.echo(f"Report: {run_dir.report_path}")


def _peers(run_id: str) -> list[tuple[dict, dict]]:
    """Every other run, as (manifest, metrics), for the rules that need context.

    C1 needs to know whether anyone was measured on different data, C5 needs
    the baseline's seeds, and C6 needs the experiment's total test spend. None
    of those can be answered from one run alone.
    """
    return [
        (r["manifest"], r["metrics"])
        for r in scan_runs(EXPERIMENTS_DIR)
        if r["path"].name != run_id
    ]


def _refresh_record(run_dir: RunDir) -> None:
    """Redraw the charts and regenerate REPORT.md for a run.

    Both are derived, so both are safe to overwrite. NOTES.md is not touched.
    """
    import json as _json

    metrics_path = run_dir.eval_dir / "val_metrics.json"
    metrics = _json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    train_metrics = []
    if run_dir.train_metrics_path.exists():
        train_metrics = [
            _json.loads(line)
            for line in run_dir.train_metrics_path.read_text().splitlines()
            if line.strip()
        ]

    save_aggregate_plots(run_dir.plots_dir, metrics, train_metrics)
    write_report(run_dir, peers=_peers(run_dir.path.name))


@app.command()
def report(
    run_id: str = typer.Option(..., "--run", help="Run id under experiments/runs/."),
) -> None:
    """Regenerate a run's charts and REPORT.md. Never touches NOTES.md."""
    try:
        run_dir = open_run(run_id, root=EXPERIMENTS_DIR)
    except FileNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc

    _refresh_record(run_dir)
    typer.echo(f"Wrote {run_dir.report_path}")


@app.command()
def leaderboard() -> None:
    """Regenerate LEADERBOARD.md from every run's manifest."""
    typer.echo(f"Wrote {write_leaderboard(EXPERIMENTS_DIR)}")


if __name__ == "__main__":
    app()
