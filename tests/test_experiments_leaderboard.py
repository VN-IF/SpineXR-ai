"""LEADERBOARD.md is derived, never stored.

No registry file exists, so five people on five branches cannot conflict over
it. Everything comes from scanning experiments/runs/*/manifest.json and each
run's eval metrics; a merge conflict here is resolved by regenerating.
"""

import json
import os
import time

from spinexr.experiments.leaderboard import (
    PUBLISHED_BASELINE,
    STALE_AFTER_SECONDS,
    render_leaderboard,
    scan_runs,
    write_leaderboard,
)


def _make_run(
    root,
    run_id,
    *,
    experiment,
    map50=None,
    seed=42,
    status="done",
    protocol_version=1,
    splits="t",
    preprocessing="p",
    test_eval_count=0,
    baseline=None,
):
    run = root / "runs" / run_id
    (run / "eval").mkdir(parents=True)
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "experiment": experiment,
                "baseline": baseline,
                "status": status,
                "seed": seed,
                "protocol_version": protocol_version,
                "splits_sha256": {"train": splits},
                "preprocessing": {"content_sha256": preprocessing},
                "test_eval_count": test_eval_count,
            }
        )
    )
    if map50 is not None:
        (run / "eval" / "val_metrics.json").write_text(
            json.dumps({"global": {"map50": map50, "map50_95": map50 / 2}, "per_class": {}})
        )
    return run


class TestScan:
    def test_finds_runs_and_pairs_them_with_their_metrics(self, tmp_dir):
        _make_run(tmp_dir, "r1", experiment="a", map50=0.3)

        runs = scan_runs(tmp_dir)

        assert len(runs) == 1
        assert runs[0]["metrics"]["global"]["map50"] == 0.3

    def test_ignores_a_directory_without_a_manifest(self, tmp_dir):
        (tmp_dir / "runs" / "junk").mkdir(parents=True)
        _make_run(tmp_dir, "r1", experiment="a", map50=0.3)

        assert len(scan_runs(tmp_dir)) == 1

    def test_a_run_without_metrics_is_kept(self, tmp_dir):
        """A failed or unevaluated run must still be visible, not silently
        dropped -- a run that vanishes teaches nobody anything."""
        _make_run(tmp_dir, "r1", experiment="a", status="failed")

        assert len(scan_runs(tmp_dir)) == 1

    def test_returns_nothing_when_no_runs_exist(self, tmp_dir):
        assert scan_runs(tmp_dir) == []


class TestGroupingAndStatistics:
    def test_two_seeds_are_reported_as_mean_and_spread(self, tmp_dir):
        _make_run(tmp_dir, "r1", experiment="a", map50=0.30, seed=1)
        _make_run(tmp_dir, "r2", experiment="a", map50=0.34, seed=2)

        text = render_leaderboard(scan_runs(tmp_dir))

        assert "0.320" in text and "±" in text
        assert "| 2 |" in text or " 2 " in text

    def test_a_single_seed_shows_its_value_without_a_spread(self, tmp_dir):
        _make_run(tmp_dir, "r1", experiment="a", map50=0.30)

        text = render_leaderboard(scan_runs(tmp_dir))

        assert "0.300" in text
        assert "±" not in text.split("0.300")[1].split("\n")[0]

    def test_experiments_are_ranked_by_score(self, tmp_dir):
        _make_run(tmp_dir, "low", experiment="low", map50=0.10)
        _make_run(tmp_dir, "high", experiment="high", map50=0.50)

        text = render_leaderboard(scan_runs(tmp_dir))

        assert text.index("high") < text.index("low")


class TestProtocolVersionsAreNeverMixed:
    def test_each_version_gets_its_own_table(self, tmp_dir):
        _make_run(tmp_dir, "r1", experiment="a", map50=0.30, protocol_version=1)
        _make_run(tmp_dir, "r2", experiment="b", map50=0.40, protocol_version=2)

        text = render_leaderboard(scan_runs(tmp_dir))

        assert "Protocol version 1" in text and "Protocol version 2" in text


class TestComparabilityIsEnforced:
    def test_a_run_on_different_data_is_shown_but_not_ranked(self, tmp_dir):
        """C1's job, applied to the table: visible, so nobody wonders where it
        went; unranked, so it cannot win a comparison it never entered."""
        _make_run(tmp_dir, "r1", experiment="a", map50=0.30)
        _make_run(tmp_dir, "r2", experiment="b", map50=0.30)
        _make_run(tmp_dir, "odd", experiment="odd", map50=0.99, preprocessing="DIFFERENT")

        text = render_leaderboard(scan_runs(tmp_dir))

        assert "odd" in text
        assert "C1" in text
        assert text.index("| a") < text.index("| odd") or text.index("odd") > text.index("0.300")

    def test_differing_preprocessing_alone_is_enough_to_flag(self, tmp_dir):
        """Split files list paths, so a CLAHE change leaves them identical."""
        _make_run(tmp_dir, "r1", experiment="a", map50=0.30)
        _make_run(tmp_dir, "r2", experiment="b", map50=0.30)
        _make_run(tmp_dir, "odd", experiment="odd", map50=0.31, preprocessing="OTHER")

        assert "C1" in render_leaderboard(scan_runs(tmp_dir))


class TestPresumedDead:
    def test_a_stale_running_manifest_is_marked(self, tmp_dir):
        """Nothing can write 'killed': an OOM or a reboot runs no code. A run
        stuck at 'running' is how that looks from outside."""
        run = _make_run(tmp_dir, "r1", experiment="a", status="running")
        old = time.time() - STALE_AFTER_SECONDS - 60
        os.utime(run / "manifest.json", (old, old))

        assert "presumed dead" in render_leaderboard(scan_runs(tmp_dir))

    def test_a_fresh_running_manifest_is_not_marked(self, tmp_dir):
        _make_run(tmp_dir, "r1", experiment="a", status="running")

        assert "presumed dead" not in render_leaderboard(scan_runs(tmp_dir))


class TestPublishedBaseline:
    def test_the_published_figure_is_shown_and_labelled_unreproduced(self, tmp_dir):
        _make_run(tmp_dir, "r1", experiment="a", map50=0.30)

        text = render_leaderboard(scan_runs(tmp_dir))

        assert "33.15" in text
        assert "not reproduced" in text.lower()
        assert PUBLISHED_BASELINE["citation"] in text


class TestWrite:
    def test_writes_leaderboard_at_the_root(self, tmp_dir):
        _make_run(tmp_dir, "r1", experiment="a", map50=0.30)

        path = write_leaderboard(tmp_dir)

        assert path.name == "LEADERBOARD.md" and path.exists()

    def test_regenerating_is_stable(self, tmp_dir):
        """A conflict on a derived file is resolved by regenerating, so
        regeneration must not itself produce a diff."""
        _make_run(tmp_dir, "r1", experiment="a", map50=0.30)

        first = write_leaderboard(tmp_dir).read_text()
        second = write_leaderboard(tmp_dir).read_text()

        assert first == second

    def test_an_empty_directory_still_produces_a_file(self, tmp_dir):
        assert write_leaderboard(tmp_dir).exists()


class TestSpreadIsAcrossSeedsNotRuns:
    """Two runs of one seed differ only by nondeterminism.

    Counting them as two samples yields a near-zero spread, which would wave
    through exactly the deltas the significance check exists to catch. Found
    on real data: three smoke runs, all seed 42, reported as "2 seeds".
    """

    def test_repeat_runs_of_one_seed_count_as_one_seed(self, tmp_dir):
        _make_run(tmp_dir, "r1", experiment="a", map50=0.30, seed=42)
        _make_run(tmp_dir, "r2", experiment="a", map50=0.31, seed=42)

        text = render_leaderboard(scan_runs(tmp_dir))

        assert "| 1 |" in text
        assert "±" not in text

    def test_two_distinct_seeds_do_produce_a_spread(self, tmp_dir):
        _make_run(tmp_dir, "r1", experiment="a", map50=0.30, seed=42)
        _make_run(tmp_dir, "r2", experiment="a", map50=0.34, seed=43)

        text = render_leaderboard(scan_runs(tmp_dir))

        assert "| 2 |" in text and "±" in text


class TestSmokeRunsAreNotResults:
    """A smoke run verifies wiring; its own config says never to cite it.

    Found on real data: the leaderboard ranked `smoke` at 0.000, and the same
    run would have been available to the significance rule as a baseline seed.
    experiments/.gitignore already keeps these out of the record; the table has
    to agree with that, or the two disagree about what counts as a result.
    """

    def test_smoke_runs_are_excluded_by_default(self, tmp_dir):
        _make_run(tmp_dir, "20260901-1520__smoke__abc1234", experiment="smoke", map50=0.0)
        _make_run(tmp_dir, "20260901-1600__real__abc1234", experiment="real", map50=0.30)

        runs = scan_runs(tmp_dir)

        assert [r["manifest"]["experiment"] for r in runs] == ["real"]

    def test_they_can_be_asked_for_explicitly(self, tmp_dir):
        _make_run(tmp_dir, "20260901-1520__smoke__abc1234", experiment="smoke", map50=0.0)

        assert len(scan_runs(tmp_dir, include_smoke=True)) == 1

    def test_a_smoke_run_never_reaches_the_table(self, tmp_dir):
        _make_run(tmp_dir, "20260901-1520__smoke__abc1234", experiment="smoke", map50=0.0)

        assert "smoke" not in render_leaderboard(scan_runs(tmp_dir))
