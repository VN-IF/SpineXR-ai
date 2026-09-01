"""LEADERBOARD.md — derived from the runs, never stored.

An earlier design kept an append-only `registry.jsonl` under version control.
That is a merge-conflict generator: five people on five branches all appending
to one file conflict on every merge. Here there is no shared writable file at
all. Everything is recomputed from `experiments/runs/*/manifest.json` and each
run's eval metrics, so a conflict on this file is resolved by regenerating it.

Two things the table refuses to do, both because they would quietly produce a
wrong ranking:

It never mixes protocol versions. Two runs measured under different evaluation
protocols are two different measurements, so they get separate tables rather
than adjacent rows.

It never ranks a run measured on different data. Such a run is still shown --
a row that vanishes makes people wonder where it went -- but it is marked and
excluded, so it cannot win a comparison it never entered.
"""

import json
import statistics
import time
from pathlib import Path

# A run whose manifest still says "running" this long after its last write is
# almost certainly gone. Nothing can write "killed": a process ended by OOM, a
# reboot or Ctrl-C executes no code, so this is what a death looks like from
# outside.
STALE_AFTER_SECONDS = 12 * 60 * 60

# Any experiment whose name starts with "smoke" is a wiring or capacity
# check, not a measurement. Matched as a PREFIX rather than the exact token
# so that smoke_capacity, smoke_e001 and friends are covered too -- the
# first version required exactly "__smoke__" and would have silently let
# every variant onto the leaderboard.
#
# These runs' numbers are explicitly not citable, and experiments/.gitignore
# already keeps them out of the record. A table that ranks one, or a
# critique rule that treats one as a baseline seed, would be reading a
# number the project has declared meaningless.
SMOKE_MARKER = "__smoke"

PUBLISHED_BASELINE = {
    "name": "Sparse R-CNN (ResNet-50)",
    "map50": 0.3315,
    "citation": "Cao et al., MICCAI 2021",
}


def scan_runs(root: Path, include_smoke: bool = False) -> list[dict]:
    """Every run directory holding a manifest, paired with its eval metrics.

    A run without metrics is kept, not dropped: a failed or not-yet-evaluated
    run still belongs in the record.

    Smoke runs are excluded by default — they verify wiring and their
    numbers are explicitly not citable, so they must not be ranked and must
    not become a baseline seed for the significance rule.
    """
    runs_root = Path(root) / "runs"
    if not runs_root.is_dir():
        return []

    out = []
    for directory in sorted(runs_root.iterdir()):
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            continue
        if not include_smoke and SMOKE_MARKER in directory.name:
            continue
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            continue

        metrics_path = directory / "eval" / "val_metrics.json"
        metrics = {}
        if metrics_path.is_file():
            try:
                metrics = json.loads(metrics_path.read_text())
            except json.JSONDecodeError:
                metrics = {}

        out.append(
            {
                "path": directory,
                "manifest": manifest,
                "metrics": metrics,
                "mtime": manifest_path.stat().st_mtime,
            }
        )
    return out


def _data_identity(manifest: dict) -> tuple:
    splits = manifest.get("splits_sha256") or {}
    return (
        tuple(sorted(splits.items())),
        (manifest.get("preprocessing") or {}).get("content_sha256"),
    )


def _reference_identity(runs: list[dict]) -> tuple | None:
    """The data most runs were measured on. Majority rules, deliberately.

    Picking the newest or the first would let one stray run redefine what
    "comparable" means for everything else.
    """
    counts: dict[tuple, int] = {}
    for run in runs:
        counts[_data_identity(run["manifest"])] = counts.get(_data_identity(run["manifest"]), 0) + 1
    return max(counts, key=lambda k: counts[k]) if counts else None


def _score(run: dict) -> float | None:
    value = (run["metrics"].get("global") or {}).get("map50")
    return float(value) if isinstance(value, int | float) else None


def _status(run: dict, now: float) -> str:
    status = run["manifest"].get("status", "unknown")
    if status == "running" and now - run["mtime"] > STALE_AFTER_SECONDS:
        return "presumed dead"
    return status


def _group(runs: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for run in runs:
        groups.setdefault(run["manifest"].get("experiment", "?"), []).append(run)
    return groups


def _summarise(group: list[dict]) -> tuple[float | None, float | None, int]:
    """(mean, spread, distinct seeds).

    Spread is computed across DISTINCT SEEDS, not across runs. Two runs of the
    same seed differ only by nondeterminism, so their spread is near zero --
    and a near-zero spread is exactly what would let a meaningless delta pass
    the significance check. Counting runs instead of seeds fails in the
    dangerous direction.

    None below two seeds: there is nothing to estimate from, and a fabricated
    zero would read as certainty.
    """
    by_seed: dict[object, list[float]] = {}
    for run in group:
        score = _score(run)
        if score is not None:
            by_seed.setdefault(run["manifest"].get("seed"), []).append(score)

    if not by_seed:
        return None, None, 0

    per_seed = [statistics.fmean(v) for v in by_seed.values()]
    mean = statistics.fmean(per_seed)
    spread = statistics.stdev(per_seed) if len(per_seed) > 1 else None
    return mean, spread, len(per_seed)


def _render_table(groups: dict[str, list[dict]], reference: tuple | None, now: float) -> str:
    rows = []
    for name, group in groups.items():
        mean, spread, seeds = _summarise(group)
        comparable = all(_data_identity(r["manifest"]) == reference for r in group)
        statuses = {_status(r, now) for r in group}

        if mean is None:
            score = "—"
        elif spread is None:
            score = f"{mean:.3f}"
        else:
            score = f"{mean:.3f} ± {spread:.3f}"

        notes = []
        if not comparable:
            notes.append("C1 measured on different data — not ranked")
        if "presumed dead" in statuses:
            notes.append("presumed dead")
        if "failed" in statuses:
            notes.append("failed")

        rows.append(
            {
                "name": name,
                "seeds": seeds,
                "score": score,
                "sort": mean if (mean is not None and comparable) else float("-inf"),
                "ranked": comparable and mean is not None,
                "notes": "; ".join(notes),
            }
        )

    rows.sort(key=lambda r: -r["sort"])
    ranked = [r for r in rows if r["ranked"]]
    best = ranked[0]["sort"] if ranked else None

    lines = [
        "| Experiment | Seeds | mAP@0.5 | Δ vs best | Notes |",
        "|---|---:|---|---:|---|",
    ]
    for row in rows:
        if row["ranked"] and best is not None:
            delta = f"{(row['sort'] - best) * 100:+.2f} pp"
        else:
            delta = "—"
        lines.append(
            f"| {row['name']} | {row['seeds']} | {row['score']} | {delta} | {row['notes']} |"
        )
    return "\n".join(lines)


def render_leaderboard(runs: list[dict], now: float | None = None) -> str:
    """One table per protocol version, plus the published reference figure."""
    now = time.time() if now is None else now
    published = PUBLISHED_BASELINE

    header = [
        "# Leaderboard",
        "",
        "Derived from `experiments/runs/*/manifest.json`. Regenerate with "
        "`make leaderboard`; never edit by hand.",
        "",
        "Every figure here comes from `evaluate.py` via pycocotools. The "
        "`val_map50` in `train_metrics.jsonl` is the framework's own number and "
        "is not comparable across frameworks.",
        "",
    ]

    if not runs:
        header.append("_No runs recorded yet._")
        return "\n".join(header) + "\n"

    by_protocol: dict[int, list[dict]] = {}
    for run in runs:
        by_protocol.setdefault(run["manifest"].get("protocol_version", 0), []).append(run)

    body = []
    for version in sorted(by_protocol):
        group_runs = by_protocol[version]
        body += [
            f"## Protocol version {version}",
            "",
            _render_table(_group(group_runs), _reference_identity(group_runs), now),
            "",
        ]

    body += [
        "---",
        "",
        f"**{published['name']} — mAP@0.5 = {published['map50'] * 100:.2f}%** "
        f"({published['citation']}). _Published figure, not reproduced here._ "
        "It becomes a real row once the mmdet adapter can run it on this split, "
        "under this protocol.",
        "",
    ]
    return "\n".join(header + body)


def write_leaderboard(root: Path) -> Path:
    """Regenerate LEADERBOARD.md from whatever runs exist."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    out = root / "LEADERBOARD.md"
    out.write_text(render_leaderboard(scan_runs(root)))
    return out
