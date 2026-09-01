# Experiment Infrastructure PR 2 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn a finished run from a folder of numbers into a readable, self-critiquing record, and make the comparison across runs exist.

**Architecture:** `evaluate.py` gains error analysis (confusion matrix with a background column, FN by bbox-area bucket, per-class P/R). `report.py` renders REPORT.md with f-strings and carries six critique rules. `plots.py` gains three aggregate charts. `leaderboard.py` derives LEADERBOARD.md by scanning manifests. `--resume` comes first because Modal caps a call at 24 h and cheap GPU hours are interruptible.

**Tech Stack:** Python 3.10–3.11, pycocotools, matplotlib, typer, pytest, ruff.

**Spec:** [docs/superpowers/specs/2026-08-28-experiment-infrastructure-design.md](../specs/2026-08-28-experiment-infrastructure-design.md) — sections 6.2, 7, 8, 9, 10.

## Global Constraints

- **Run tests and linters from WSL.** `.venv/bin/*` shebangs point at `/mnt/d/...`:
  ```bash
  wsl.exe -e bash -lc 'cd /mnt/d/Documents/INSA_Lyon/INSA_4A/4IF2/Projects_4IF/SPINEXR_AI_AGENT/SpineXR-ai && ./.venv/bin/python -m pytest tests/ -q'
  ```
- **Known-red baseline: 4 pre-existing failures** in `tests/test_modal_preprocessing.py::TestPreprocessForYolo`, fixed by `c437e5f` on another branch. Every "run the suite" step means *no failures beyond those four*. Baseline at the start of PR 2: `4 failed, 268 passed, 8 skipped`.
- **Never edit files under `src/` while a `modal run` is in flight** — Modal hashes the directory and fails the build.
- Ruff: line-length 100, target py311, rules `E,F,I,N,UP,B,A,SIM`.
- Only `evaluate.py` may produce a citable number. `train_metrics.jsonl`'s `val_map50` is the framework's own and is for convergence diagnosis only.
- `plots/` holds aggregate charts only. Anything with patient pixels goes to `qualitative/`, which `save_qualitative_samples` already enforces.

## Decision taken before starting: W&B is dropped, not implemented

The spec says `run.py` owns the W&B lifecycle and that `--resume` must port the run-id continuity logic. **Neither exists.** PR 1 deleted `src/spinexr/training/`, and nothing in the new code imports `wandb`; the package survives only as an unused `[training]` extra in `pyproject.toml`.

Two ways out. Implementing W&B adds an external service and an account requirement for a five-person student team, on a dataset under a restricted licence. Dropping it costs the live loss curve — which was the spec's stated reason for committing only two plots.

**Decision: drop W&B, and render the convergence curve as a third tracked plot.** The data is already in `train_metrics.jsonl`; drawing it costs ~15 lines, needs no account, and puts the curve in the run folder where the report can reference it. Task 8 removes W&B from the spec, the docs and `pyproject.toml`.

This also simplifies `--resume` to what it should have been: point ultralytics at `last.pt`.

---

### Task 1: `--resume`

**Files:**
- Modify: `src/spinexr/experiments/run.py`, `src/spinexr/experiments/adapters/ultralytics.py`, `scripts/experiment.py`
- Test: `tests/test_experiments_run.py`, `tests/test_experiments_adapters.py`

**Interfaces:**
- Produces: `open_run(run_id: str, root: Path) -> RunDir`, `RunDir.last_checkpoint -> Path`, `UltralyticsAdapter.fit(cfg, run, resume=False)`.

**Why first:** Modal caps a function call at 24 h and the cheap GPU hours are interruptible. A 10–12 h E001 that dies at hour 9 without resume costs a large share of a month's budget.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_experiments_run.py — append
class TestResume:
    """Resume must refuse more often than it accepts.

    A resume that silently starts from scratch looks like a resume, costs the
    same hours, and produces a run whose manifest claims a history it does not
    have.
    """

    def test_open_run_returns_the_existing_directory(self, tmp_dir):
        from spinexr.experiments.run import create_run, open_run

        made = create_run("m", root=tmp_dir)
        assert open_run(made.path.name, root=tmp_dir).path == made.path

    def test_open_run_raises_for_an_unknown_id(self, tmp_dir):
        from spinexr.experiments.run import open_run

        with pytest.raises(FileNotFoundError, match="nope"):
            open_run("nope", root=tmp_dir)

    def test_last_checkpoint_points_into_the_framework_dir(self, tmp_dir):
        from spinexr.experiments.run import create_run

        run = create_run("m", root=tmp_dir)
        ckpt = run.last_checkpoint
        assert ckpt.name == "last.pt"
        assert run.framework_dir in ckpt.parents

    def test_resume_refuses_when_no_checkpoint_exists(self, tmp_dir):
        from spinexr.experiments.run import assert_resumable, create_run

        run = create_run("m", root=tmp_dir)
        with pytest.raises(FileNotFoundError, match="last.pt"):
            assert_resumable(run, commit="abc1234")

    def test_resume_refuses_when_the_commit_changed(self, tmp_dir):
        """Epochs after the resume would come from different code than the
        run id advertises."""
        import json

        from spinexr.experiments.run import assert_resumable, create_run, write_manifest

        run = create_run("m", root=tmp_dir)
        run.last_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        run.last_checkpoint.write_bytes(b"x")
        write_manifest(run, git_commit="aaaaaaa")

        with pytest.raises(ValueError, match="commit"):
            assert_resumable(run, commit="bbbbbbb")
        assert json.loads(run.manifest_path.read_text())["git_commit"] == "aaaaaaa"

    def test_resume_allowed_when_commit_matches(self, tmp_dir):
        from spinexr.experiments.run import assert_resumable, create_run, write_manifest

        run = create_run("m", root=tmp_dir)
        run.last_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        run.last_checkpoint.write_bytes(b"x")
        write_manifest(run, git_commit="aaaaaaa")

        assert_resumable(run, commit="aaaaaaa")  # must not raise
```

- [ ] **Step 2: Run to verify they fail**

`pytest tests/test_experiments_run.py -k Resume -v` → ImportError on `open_run`.

- [ ] **Step 3: Implement in `run.py`**

Add to `RunDir`:
```python
    @property
    def last_checkpoint(self) -> Path:
        """Ultralytics writes here; resume reads it."""
        return self.framework_dir / "train" / "weights" / "last.pt"
```

```python
def open_run(run_id: str, root: Path) -> RunDir:
    """Return an existing run directory, or raise."""
    run = RunDir(Path(root) / "runs" / run_id)
    if not run.manifest_path.exists():
        raise FileNotFoundError(f"No such run: {run_id} (looked in {run.path})")
    return run


def assert_resumable(run: RunDir, commit: str, allow_commit_change: bool = False) -> None:
    """Refuse a resume that would silently produce something else.

    Two refusals. Without a checkpoint there is nothing to continue, and
    ultralytics would happily start from scratch under an id that claims
    otherwise. And resuming at a different commit means the later epochs came
    from different code than the run id advertises -- a reproducibility hole
    in the artefact whose whole purpose is reproducibility.
    """
    if not run.last_checkpoint.exists():
        raise FileNotFoundError(
            f"Cannot resume {run.path.name}: no {run.last_checkpoint.name} at "
            f"{run.last_checkpoint}. Nothing to continue from."
        )
    recorded = json.loads(run.manifest_path.read_text()).get("git_commit")
    if recorded and recorded != commit and not allow_commit_change:
        raise ValueError(
            f"Cannot resume {run.path.name}: it was started at commit {recorded}, "
            f"HEAD is {commit}. Later epochs would come from different code than "
            "the run id names. Pass --allow-commit-change if that is intended."
        )
```

- [ ] **Step 4: Adapter accepts resume**

`UltralyticsAdapter.fit(self, cfg, run, resume=False)`. When resuming, ultralytics needs the CHECKPOINT as the model, not the base architecture — `YOLO("yolo11s.pt")` plus `resume=True` is a silent no-op:

```python
        arch = cfg["model"]["arch"]
        model_source = str(run.last_checkpoint) if resume else arch
        model = _model_class(arch)(model_source)
        ...
        model.train(..., resume=resume, **cfg["train"])
```

- [ ] **Step 5: CLI**

Replace the `--resume` stub in `scripts/experiment.py`: resolve the run, `assert_resumable`, reload `config.resolved.yaml` (never re-resolve the config — the file on disk may have changed since), set status back to `running`, call `fit(..., resume=True)`. Add `--allow-commit-change`.

- [ ] **Step 6: Run tests, lint, commit**

---

### Task 2: Error analysis in `evaluate.py`

**Files:** Modify `src/spinexr/experiments/evaluate.py`; test `tests/test_experiments_evaluate.py`

**Interfaces:**
- Produces: adds to the metrics dict — `confusion` (7+1 square matrix, last row/col `background`), `fn_by_area` (`{class: {small, medium, large}}`), and `precision`/`recall` inside each `per_class` entry.

**Why this shape:** these three answer the question that decides the next architecture. Rare-class GT that ends in the background column means the detector never found it — a two-stage class-agnostic detector attacks that. GT that ends in another lesion's column means it was found and misnamed — a classifier stage attacks that. The measured class sizes say the rare classes are *large* (Vertebral collapse 89% large, 0% small), so a finer stride is not the answer either way.

- [ ] **Step 1: Failing tests** — synthetic GT/pred with known answers:

```python
class TestConfusionMatrix:
    def test_a_correct_detection_lands_on_the_diagonal(self, tmp_dir, gt_file): ...
    def test_a_missed_gt_lands_in_the_background_column(self, tmp_dir, gt_file): ...
    def test_a_wrong_class_lands_off_diagonal(self, tmp_dir, gt_file): ...
    def test_a_spurious_prediction_lands_in_the_background_row(self, tmp_dir, gt_file): ...
    def test_axes_are_labelled_with_background_last(self, tmp_dir, gt_file): ...

class TestFalseNegativesByArea:
    def test_a_missed_large_box_is_counted_as_large(self, tmp_dir, gt_file): ...
    def test_buckets_use_coco_thresholds(self, tmp_dir, gt_file): ...
    def test_every_class_appears_even_with_no_misses(self, tmp_dir, gt_file): ...
```

Matching rule: greedy, IoU ≥ 0.5, highest score first, each GT matched at most once. Score threshold for the matrix is the operating threshold (0.25), NOT the protocol's 0.001 — at eval-grade confidence every image carries hundreds of low-score boxes and the matrix becomes unreadable. State that in the docstring: the matrix is a diagnostic, and its threshold is a legibility choice, exactly as it is for qualitative overlays.

- [ ] **Steps 2–5:** verify fail, implement, verify pass, lint, commit.

---

### Task 3: Six critique rules in `report.py`

**Files:** Create `src/spinexr/experiments/report.py`; test `tests/test_experiments_report.py`

**Interfaces:**
- Produces: `Verdict(level: str, rule: str, message: str)`, `critique(metrics, manifest, train_metrics, peers) -> list[Verdict]`.

| Rule | Level | Fires when |
|---|---|---|
| C1 | FAIL | a peer being compared has a different `splits_sha256` **or** `preprocessing.content_sha256` |
| C2 | WARN | >50% of a class's GT lands in the background column |
| C3 | WARN | best epoch < 20% of the schedule |
| C4 | WARN | best epoch is the last one |
| C5 | NOTE | \|Δ mAP50 vs baseline\| < spread across seeds, or fewer than 2 seeds |
| C6 | WARN | this experiment's runs have `test_eval_count` summing above 1 |

~90 lines, one test each. No plugin framework, no uniform signature beyond what the six need.

**C1 must compare both hashes** — a path list is byte-identical after a CLAHE change.

**C6 sums across every run sharing `meta.name`**, since three seeds evaluated on test spend the experiment's test budget three times.

**Graceful degradation is a requirement, not a nicety:** a failed run has no `eval/` and possibly an empty `train_metrics.jsonl`. C2–C5 must return nothing rather than raise; the spec promises a failed run still gets a REPORT.md, and "OOM at batch=8" is a result.

---

### Task 4: `REPORT.md`

**Files:** Modify `src/spinexr/experiments/report.py`; test `tests/test_experiments_report.py`

**Interfaces:** `render_report(run: RunDir, peers: list[dict]) -> str`, `write_report(run, peers) -> Path`.

Seven sections per spec §7: header · the experiment config verbatim (with a single-parent chain the file IS the diff) · provenance · results with Δ vs `meta.baseline` · plots · critique · a pointer to `NOTES.md`.

f-strings and `textwrap`, no jinja2. `NOTES.md` is created empty if absent and **never** rewritten — that separation is why regeneration cannot lose human commentary.

---

### Task 5: Three plots

**Files:** Modify `src/spinexr/experiments/plots.py`; test `tests/test_experiments_plots.py`

`save_aggregate_plots(run) -> list[Path]` writing exactly three PNGs into `plots/`: confusion matrix heatmap, per-class AP50 bar, and convergence (loss + val_map50 per epoch). The third replaces what the spec sent to W&B.

Matplotlib `Agg` backend, `metadata={"Software": None}` so a redraw of unchanged data does not churn git. Guard: refuse to write outside `plots/`, mirroring the qualitative guard.

---

### Task 6: `leaderboard.py`

**Files:** Create `src/spinexr/experiments/leaderboard.py`; test `tests/test_experiments_leaderboard.py`

`scan_runs(root) -> list[dict]`, `render_leaderboard(runs) -> str`, `write_leaderboard(root) -> Path`.

Derived entirely from `experiments/runs/*/manifest.json` plus each run's `eval/val_metrics.json` — no registry file, so five people on five branches never conflict. Group by `meta.name`; `mean ± std` from two seeds up. One table per `protocol_version`. A `running` manifest older than 12 h renders as `presumed dead`. Runs failing C1 appear but are not ranked. Baseline resolution compares **mean to mean**, or the latest run when a group has one seed — never best-of-N against a mean.

The published Sparse R-CNN figure (Cao et al., MICCAI 2021, 33.15%) is a constant string in this module, labelled `[published — not reproduced]`.

---

### Task 7: CLI `report` and `leaderboard`

**Files:** Modify `scripts/experiment.py`, `Makefile`; test `tests/test_experiment_cli.py`

`experiment.py report --run <id>` and `experiment.py leaderboard`. `eval` gains a call to `save_aggregate_plots` and `write_report` so a normal evaluation leaves a readable record without a second command. `make leaderboard`.

---

### Task 8: Remove W&B, update spec and docs

**Files:** `pyproject.toml`, `docs/superpowers/specs/...`, `docs/training.md`, `docs/metrics.md`, `src/modal_app/train.py`

Delete the `[training]` extra (its only member is wandb, which nothing imports). Rewrite the spec's §7 and §10 W&B claims to say the convergence plot is tracked instead, and record why in the change log. Drop `WANDB_MODE=disabled` from the Modal image, which exists only to silence a library that is no longer installed.

---

## Self-Review

**Spec coverage:** §6.2 error analysis → Task 2 · §7 REPORT.md → Tasks 4, 5 · §8 six rules → Task 3 · §9 leaderboard → Task 6 · §10 `--resume` and CLI → Tasks 1, 7. §7's "loss curves go to W&B" is deliberately overridden — see the decision above, applied in Tasks 5 and 8.

**Ordering:** resume is first because it is the only task that protects GPU spend, and the budget is ~4 full runs a month. Task 2 precedes Task 3 because four of the six rules read its output. Task 8 is last because it edits documents the earlier tasks change.

**Deferred to PR 3:** mmdet and hf adapters, and with them the Sparse R-CNN reproduction that makes the Δ column mean anything.
