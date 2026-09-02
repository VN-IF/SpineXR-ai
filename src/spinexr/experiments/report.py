"""REPORT.md, and the six critique rules it carries.

The rules are here rather than in their own module because this is their only
consumer. There is no plugin framework and no uniform signature beyond what
the six actually need: nobody is writing rule plugins, and a registry for six
functions is furniture.

Nine rules were designed and three were cut in review. The cut ones all shared
a defect: they fired on essentially every run. A warning with a 100% rate is
not a warning, it is the per-class table restated as a sentence, and people
stop reading it by the third run -- which then costs the rules that matter.

Every rule abstains rather than raises. A failed run has no eval output and
possibly no epochs at all, and the spec promises it still gets a REPORT.md:
"OOM at batch=8 imgsz=1024" is a scientific result, and a run that vanishes
teaches nobody anything.
"""

import statistics
from dataclasses import dataclass

RULE_NAMES = ("C1", "C2", "C3", "C4", "C5", "C6")

# Below this many epochs, "best epoch is early" and "best epoch is last" are
# both true of almost any curve and mean nothing by either. A 3-epoch smoke
# would trip both and teach nothing.
MIN_EPOCHS_FOR_CONVERGENCE_RULES = 5

# Which recorded metric decides "best epoch", most authoritative first.
# mAP50-95 is what ultralytics calls `fitness` and what it ranks checkpoints
# by, so it names the epoch whose weights were actually evaluated. mAP50 is
# the fallback for runs recorded before that field existed -- judging them by
# the wrong metric is still better than refusing to judge them at all.
SELECTION_METRICS = ("val_map50_95", "val_map50")


def selection_metric(train_metrics: list[dict]) -> str:
    """The best available criterion for `best epoch` in this run's records."""
    return next(
        (k for k in SELECTION_METRICS if any(k in e for e in train_metrics)),
        SELECTION_METRICS[-1],
    )


# Fraction of the schedule under which a peak counts as suspiciously early.
EARLY_PEAK_FRACTION = 0.2

# Fraction of a class's ground truth that may land in the background column
# before the class counts as collapsed.
COLLAPSE_FRACTION = 0.5


@dataclass(frozen=True)
class Verdict:
    level: str  # FAIL | WARN | NOTE
    rule: str
    message: str


def _data_identity(manifest: dict) -> tuple:
    """What must match for two runs to be comparable at all.

    Both hashes, not one. `splits_sha256` covers the path LIST; re-running
    conversion with a different CLAHE clip limit leaves every split file
    byte-identical while every pixel behind it changes.
    """
    splits = manifest.get("splits_sha256") or {}
    preprocessing = (manifest.get("preprocessing") or {}).get("content_sha256")
    return (tuple(sorted(splits.items())), preprocessing)


def _c1_data_mismatch(manifest: dict, peers: list[tuple[dict, dict]]) -> list[Verdict]:
    mine = _data_identity(manifest)
    offenders = [p["run_id"] for p, _ in peers if _data_identity(p) != mine]
    if not offenders:
        return []
    return [
        Verdict(
            "FAIL",
            "C1",
            "NOT COMPARABLE — these runs were measured on different data: "
            f"{', '.join(sorted(offenders))}. Either the split files or the "
            "converted images differ from this run's.",
        )
    ]


def _c2_class_collapse(metrics: dict) -> list[Verdict]:
    confusion = metrics.get("confusion")
    if not confusion:
        return []
    axes, matrix = confusion["axes"], confusion["matrix"]
    collapsed = []
    for i, name in enumerate(axes[:-1]):
        total = sum(matrix[i])
        if total and matrix[i][-1] / total > COLLAPSE_FRACTION:
            collapsed.append(f"{name} ({matrix[i][-1]}/{total} to background)")
    if not collapsed:
        return []
    return [
        Verdict(
            "WARN",
            "C2",
            "Class collapse — most ground truth for these classes was never "
            f"detected at all: {'; '.join(collapsed)}. Global mAP can look "
            "healthy while this is happening, because one head class can carry it.",
        )
    ]


def _best_epoch(train_metrics: list[dict]) -> int | None:
    key = selection_metric(train_metrics)
    usable = [e for e in train_metrics if key in e]
    if len(usable) < MIN_EPOCHS_FOR_CONVERGENCE_RULES:
        return None
    return _argmax_selection(train_metrics)


def _argmax_selection(train_metrics: list[dict]) -> int | None:
    """Best epoch with no minimum-length gate.

    The report shows this for every run, including a 3-epoch smoke where the
    convergence RULES must abstain. Two callers, two different questions:
    "which epoch was best" always has an answer; "is this curve suspicious"
    does not.
    """
    key = selection_metric(train_metrics)
    usable = [e for e in train_metrics if key in e]
    return max(range(len(usable)), key=lambda i: usable[i][key]) if usable else None


def _convergence_line(train_metrics: list[dict]) -> str:
    """State the best epoch AND the criterion, because they can disagree.

    E001's best val_map50 was its final epoch while best.pt held epoch 31's
    weights: ultralytics ranks checkpoints by mAP50-95, not mAP50. The old
    line named the former and said nothing about which metric it used, so a
    reader concluded the model was still improving and that the evaluated
    weights were the last ones. Neither was true.
    """
    best = _argmax_selection(train_metrics)
    if best is None:
        return "_No epochs recorded._"

    total = len(train_metrics)
    key = selection_metric(train_metrics)
    if key == "val_map50_95":
        note = (
            "This is the metric the framework ranks checkpoints by, so these are "
            "the weights the figures above were computed from."
        )
    else:
        note = (
            "This run predates `val_map50_95`, which is what the framework actually "
            "ranks checkpoints by, so this is **not** necessarily the epoch that "
            "produced the evaluated weights."
        )
    return f"Best epoch **{best}** of {total}, by `{key}`. {note}"


def _c3_c4_convergence(train_metrics: list[dict]) -> list[Verdict]:
    best = _best_epoch(train_metrics)
    if best is None:
        return []
    total = len(train_metrics)
    out = []
    if best < EARLY_PEAK_FRACTION * total:
        out.append(
            Verdict(
                "WARN",
                "C3",
                f"Peaked at epoch {best} of {total}. The learning rate may be too "
                "high, or most of this schedule is being spent getting worse.",
            )
        )
    if best == total - 1:
        # On a run recorded before val_map50_95, "best" is mAP50 while the
        # framework selected its checkpoint by mAP50-95. The two can disagree
        # by most of the schedule -- E001's mAP50 peaked at the final epoch
        # while best.pt held epoch 31 of 101 -- so the rule states its
        # evidence instead of a conclusion it cannot support.
        caveat = (
            ""
            if selection_metric(train_metrics) == "val_map50_95"
            else " Judged by `val_map50`: this run has no `val_map50_95`, which is what "
            "the framework ranks checkpoints by, so the evaluated weights may come from "
            "a much earlier epoch."
        )
        out.append(
            Verdict(
                "WARN",
                "C4",
                f"Best epoch is the last one ({best}). The run had not converged; "
                f"a longer schedule would probably still be improving.{caveat}",
            )
        )
    return out


def _c5_variance(metrics: dict, manifest: dict, peers: list[tuple[dict, dict]]) -> list[Verdict]:
    baseline_name = (manifest.get("meta") or {}).get("baseline") or manifest.get("baseline")
    if not baseline_name:
        return []
    mine = (metrics.get("global") or {}).get("map50")
    if mine is None:
        return []

    # Grouped by SEED, not by run. Two runs of one seed differ only by
    # nondeterminism, so treating them as two samples produces a near-zero
    # spread -- which would wave through exactly the deltas this rule exists
    # to catch.
    by_seed: dict[object, list[float]] = {}
    for p, m in peers:
        score = (m.get("global") or {}).get("map50")
        if p.get("experiment") == baseline_name and score is not None:
            by_seed.setdefault(p.get("seed"), []).append(score)
    baseline_scores = [statistics.fmean(v) for v in by_seed.values()]

    if len(baseline_scores) < 2:
        return [
            Verdict(
                "NOTE",
                "C5",
                "No variance estimate: the baseline has fewer than two seeds, so "
                "any delta reported against it could be seed noise. Run a second "
                "seed before concluding anything.",
            )
        ]

    spread = statistics.stdev(baseline_scores)
    delta = abs(mine - statistics.fmean(baseline_scores))
    if delta < spread:
        return [
            Verdict(
                "NOTE",
                "C5",
                f"Delta of {delta * 100:.2f} pp is smaller than the baseline's own "
                f"seed spread of {spread * 100:.2f} pp. Not a result yet.",
            )
        ]
    return []


def _c6_test_discipline(manifest: dict, peers: list[tuple[dict, dict]]) -> list[Verdict]:
    experiment = manifest.get("experiment")
    total = manifest.get("test_eval_count", 0) + sum(
        p.get("test_eval_count", 0) for p, _ in peers if p.get("experiment") == experiment
    )
    if total <= 1:
        return []
    return [
        Verdict(
            "WARN",
            "C6",
            f"This experiment has been scored on the test split {total} times. "
            "The official test set is a one-shot budget per experiment: scoring "
            "repeatedly and keeping the best inflates the published number by "
            "the selection itself. Model choice belongs on val.",
        )
    ]


def critique(
    metrics: dict,
    manifest: dict,
    train_metrics: list[dict],
    peers: list[tuple[dict, dict]],
) -> list[Verdict]:
    """Run the six rules. `peers` is [(manifest, metrics), ...] for other runs."""
    return [
        *_c1_data_mismatch(manifest, peers),
        *_c2_class_collapse(metrics),
        *_c3_c4_convergence(train_metrics),
        *_c5_variance(metrics, manifest, peers),
        *_c6_test_discipline(manifest, peers),
    ]


# ---------------------------------------------------------------------------
# REPORT.md
#
# f-strings and textwrap, not jinja2: a template file living apart from the
# code that fills it buys nothing at this size, and it would be a new core
# dependency.
#
# NOTES.md is a SEPARATE file this module never opens for writing. An earlier
# design kept human commentary inside REPORT.md between markers and asked the
# generator to preserve it -- a two-way merge on a generated file, with edge
# cases (missing marker, duplicated marker, marker inside a code fence, text
# written outside the block) that all end the same way: somebody's writing is
# gone. A file the generator cannot open cannot be lost to a regeneration bug.
# ---------------------------------------------------------------------------

LEVEL_ICON = {"FAIL": "🛑", "WARN": "⚠️", "NOTE": "ℹ️"}


def _fmt(value, spec: str = ".4f") -> str:
    return format(value, spec) if isinstance(value, int | float) else "—"


def _results_table(metrics: dict) -> str:
    per_class = metrics.get("per_class") or {}
    if not per_class:
        return "_No evaluation on record for this run._"

    fn = metrics.get("fn_by_area") or {}
    header = (
        "| Class | GT | AP@50 | AP@75 | P | R | missed S/M/L |\n|---|---:|---:|---:|---:|---:|---|"
    )
    rows = []
    for name, row in sorted(per_class.items(), key=lambda kv: -kv[1].get("gt_count", 0)):
        buckets = fn.get(name, {})
        missed = "/".join(str(buckets.get(k, 0)) for k in ("small", "medium", "large"))
        rows.append(
            f"| {name} | {row.get('gt_count', 0)} | {_fmt(row.get('ap50'))} | "
            f"{_fmt(row.get('ap75'))} | {_fmt(row.get('precision'), '.3f')} | "
            f"{_fmt(row.get('recall'), '.3f')} | {missed} |"
        )
    return "\n".join([header, *rows])


def _confusion_table(metrics: dict) -> str:
    confusion = metrics.get("confusion")
    if not confusion:
        # Say WHICH kind of absence this is. "The model found nothing" and
        # "this run was scored before the analysis existed" look identical in
        # an empty section, and only one of them is about the model.
        if metrics and metrics.get("schema_version", 0) < 2:
            return (
                f"_Not available: this run was scored under metrics schema v"
                f"{metrics.get('schema_version')}, before the error analysis existed. "
                "Re-run `experiment.py eval` to produce it._"
            )
        return "_Not computed._"
    axes, matrix = confusion["axes"], confusion["matrix"]
    head = r"| actual \ predicted | " + " | ".join(axes) + " |"
    sep = "|---" * (len(axes) + 1) + "|"
    rows = [
        f"| **{axes[i]}** | " + " | ".join(str(v) for v in matrix[i]) + " |"
        for i in range(len(axes))
    ]
    note = (
        f"\n\nRows are ground truth, columns are predictions, at conf="
        f"{confusion.get('conf', '?')}. Reading a row answers the question that "
        "matters: of this class's boxes, where did they go. The last column is "
        "ground truth that was never detected at all."
    )
    return "\n".join([head, sep, *rows]) + note


def _critique_section(verdicts: list[Verdict]) -> str:
    if not verdicts:
        return (
            "No rule fired. That is not a claim the run is good — only that "
            "nothing the six rules can see went wrong."
        )
    return "\n".join(
        f"- {LEVEL_ICON.get(v.level, '')} **{v.level} {v.rule}** — {v.message}" for v in verdicts
    )


def render_report(
    *,
    manifest: dict,
    metrics: dict,
    train_metrics: list[dict],
    verdicts: list[Verdict],
    experiment_yaml: str,
) -> str:
    """Render REPORT.md. Pure: everything it needs is passed in."""
    global_metrics = metrics.get("global") or {}
    env = manifest.get("env") or {}
    preprocessing = manifest.get("preprocessing") or {}
    splits = manifest.get("splits_sha256") or {}
    status = manifest.get("status", "unknown")

    failure = ""
    if manifest.get("error"):
        failure = (
            f"\n> **This run did not finish.** `{manifest['error']}`\n>\n"
            "> Kept deliberately: a run that dies tells you something a missing "
            "run does not. An OOM at a given batch size and image size is a "
            "measurement of the hardware envelope.\n"
        )

    return f"""# {manifest.get("experiment", "?")} — `{manifest.get("run_id", "?")}`

**Status:** {status} · **Protocol:** v{manifest.get("protocol_version", "?")} · \
**Seed:** {manifest.get("seed", "?")} · **Duration:** {manifest.get("duration_s", "?")}s
{failure}
## 1. The experiment

With a single-parent config chain, this file is the whole diff against its parent.

```yaml
{experiment_yaml.rstrip()}
```

## 2. Provenance

| | |
|---|---|
| Commit | `{manifest.get("git_commit", "?")}`{" (dirty)" if manifest.get("git_dirty") else ""} |
| Split hashes | {", ".join(f"{k}=`{v[:8]}`" for k, v in sorted(splits.items())) or "—"} |
| Preprocessing | `{str(preprocessing.get("content_sha256", "—"))[:8]}` \
{preprocessing.get("params", "")} |
| Hardware | {env.get("gpu", "CPU")} |
| Versions | {", ".join(f"{k}={v}" for k, v in sorted(env.items()) if k != "gpu") or "—"} |

Both hashes matter. The split files list paths, so they stay byte-identical when
preprocessing changes underneath them.

## 3. Results

**mAP@0.5 = {_fmt(global_metrics.get("map50"))}** · \
mAP@0.5:0.95 = {_fmt(global_metrics.get("map50_95"))} · \
AP_small = {_fmt(global_metrics.get("ap_small"))} · \
AP_large = {_fmt(global_metrics.get("ap_large"))}

{_results_table(metrics)}

Every number here comes from `evaluate.py` via pycocotools. The `val_map50` in
`train_metrics.jsonl` is the framework's own and is for convergence only.

## 4. Confusion

{_confusion_table(metrics)}

## 5. Convergence

{_convergence_line(train_metrics)}
See `plots/` for the curve, and `train_metrics.jsonl` for the numbers.

## 6. Critique

{_critique_section(verdicts)}

## 7. Notes

Human commentary lives in `NOTES.md`, which this report never touches.
"""


def write_report(run, peers: list[tuple[dict, dict]]) -> "object":
    """Gather what the run holds, render, and write. Creates NOTES.md if absent."""
    import json as _json

    manifest = _json.loads(run.manifest_path.read_text())

    metrics_path = run.eval_dir / "val_metrics.json"
    metrics = _json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    train_metrics = []
    if run.train_metrics_path.exists():
        for line in run.train_metrics_path.read_text().splitlines():
            if line.strip():
                train_metrics.append(_json.loads(line))

    experiment_yaml = (
        run.experiment_config_path.read_text()
        if run.experiment_config_path.exists()
        else "# experiment.yaml not recorded for this run"
    )

    verdicts = critique(metrics, manifest, train_metrics, peers)
    run.report_path.write_text(
        render_report(
            manifest=manifest,
            metrics=metrics,
            train_metrics=train_metrics,
            verdicts=verdicts,
            experiment_yaml=experiment_yaml,
        )
    )

    # Created empty, never rewritten. This is the only interaction this module
    # has with NOTES.md, and it is why regeneration cannot lose anything.
    if not run.notes_path.exists():
        run.notes_path.write_text(
            f"# Notes — {manifest.get('run_id', '?')}\n\n"
            "_Yours. REPORT.md is regenerated freely; this file is never touched._\n"
        )
    return run.report_path
