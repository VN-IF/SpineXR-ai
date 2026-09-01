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
    usable = [e for e in train_metrics if "val_map50" in e]
    if len(usable) < MIN_EPOCHS_FOR_CONVERGENCE_RULES:
        return None
    return max(range(len(usable)), key=lambda i: usable[i]["val_map50"])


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
        out.append(
            Verdict(
                "WARN",
                "C4",
                f"Best epoch is the last one ({best}). The run had not converged; "
                "a longer schedule would probably still be improving.",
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

    baseline_scores = [
        (m.get("global") or {}).get("map50")
        for p, m in peers
        if p.get("experiment") == baseline_name and (m.get("global") or {}).get("map50") is not None
    ]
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
