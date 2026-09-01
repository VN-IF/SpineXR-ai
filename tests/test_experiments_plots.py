"""Patient pixels may only ever be written into qualitative/.

The dataset is under the PhysioNet Restricted Health Data License and git does
not forget. Rather than test that a PNG "did not come from patient pixels" --
which cannot be verified, and whose green tick would only stop people thinking
-- the invariant is enforced where the pixels are written.
"""

import pytest

from spinexr.experiments.plots import (
    PlotDestinationError,
    QualitativeDestinationError,
    save_aggregate_plots,
    save_qualitative_samples,
)


def _call(tmp_dir, output_dir):
    return save_qualitative_samples(
        weights_path=tmp_dir / "best.pt",
        data_root=tmp_dir,
        split_file=tmp_dir / "val.txt",
        output_dir=output_dir,
    )


class TestDestinationGuard:
    def test_refuses_the_plots_directory(self, tmp_dir):
        """plots/ is git-tracked; an overlay there would be a licence breach."""
        bad = tmp_dir / "runs" / "r1" / "plots"
        bad.mkdir(parents=True)

        with pytest.raises(QualitativeDestinationError, match="qualitative"):
            _call(tmp_dir, bad)

    def test_refuses_the_run_root_itself(self, tmp_dir):
        run_root = tmp_dir / "runs" / "r1"
        run_root.mkdir(parents=True)

        with pytest.raises(QualitativeDestinationError):
            _call(tmp_dir, run_root)

    def test_refuses_a_lookalike_name(self, tmp_dir):
        """'qualitative_backup' is not covered by the gitignore rule."""
        bad = tmp_dir / "runs" / "r1" / "qualitative_backup"
        bad.mkdir(parents=True)

        with pytest.raises(QualitativeDestinationError):
            _call(tmp_dir, bad)

    def test_guard_runs_before_any_file_is_written(self, tmp_dir):
        bad = tmp_dir / "runs" / "r1" / "plots"
        bad.mkdir(parents=True)

        with pytest.raises(QualitativeDestinationError):
            _call(tmp_dir, bad)

        assert list(bad.iterdir()) == []

    def test_accepts_a_qualitative_directory(self, tmp_dir):
        """Guard passes; the empty split then yields no images rather than raising."""
        good = tmp_dir / "runs" / "r1" / "qualitative"
        good.mkdir(parents=True)
        (tmp_dir / "val.txt").write_text("")

        assert _call(tmp_dir, good) == []


# ---------------------------------------------------------------------------
# Aggregate charts. These are the only images allowed into git, which is why
# they carry no pixels from the dataset -- see the destination guard above.
# ---------------------------------------------------------------------------

METRICS = {
    "per_class": {
        "Osteophytes": {"ap50": 0.52, "gt_count": 2503},
        "Vertebral collapse": {"ap50": 0.04, "gt_count": 64},
    },
    "confusion": {
        "axes": ["Osteophytes", "Vertebral collapse", "background"],
        "matrix": [[1200, 3, 1300], [0, 5, 59], [400, 20, 0]],
        "conf": 0.25,
    },
}
EPOCHS = [
    {"epoch": i, "val_map50": 0.05 * i, "losses": {"box_loss": 3.0 - 0.1 * i, "cls_loss": 9.0}}
    for i in range(10)
]


class TestAggregatePlots:
    def _plots_dir(self, tmp_dir, name="r1"):
        directory = tmp_dir / "runs" / name / "plots"
        directory.mkdir(parents=True)
        return directory

    def test_writes_three_charts(self, tmp_dir):
        out = save_aggregate_plots(self._plots_dir(tmp_dir), METRICS, EPOCHS)

        assert len(out) == 3
        assert all(p.suffix == ".png" and p.exists() for p in out)

    def test_refuses_a_destination_outside_plots(self, tmp_dir):
        """Mirrors the qualitative guard in the other direction: charts belong
        in the git-tracked directory and nowhere else."""
        bad = tmp_dir / "runs" / "r1" / "qualitative"
        bad.mkdir(parents=True)

        with pytest.raises(PlotDestinationError, match="plots"):
            save_aggregate_plots(bad, METRICS, EPOCHS)

    def test_skips_the_confusion_chart_when_there_is_no_matrix(self, tmp_dir):
        metrics = {k: v for k, v in METRICS.items() if k != "confusion"}

        out = save_aggregate_plots(self._plots_dir(tmp_dir), metrics, EPOCHS)

        assert not any("confusion" in p.name for p in out)

    def test_skips_convergence_when_no_epochs_were_recorded(self, tmp_dir):
        out = save_aggregate_plots(self._plots_dir(tmp_dir), METRICS, [])

        assert not any("convergence" in p.name for p in out)

    def test_a_failed_run_with_nothing_to_draw_produces_nothing(self, tmp_dir):
        """Must not raise. A failed run still gets a report, which links here."""
        assert save_aggregate_plots(self._plots_dir(tmp_dir), {}, []) == []

    def test_redrawing_identical_data_produces_identical_bytes(self, tmp_dir):
        """Otherwise every regeneration churns git with a new binary blob for
        an image that looks exactly the same."""
        first = save_aggregate_plots(self._plots_dir(tmp_dir, "r1"), METRICS, EPOCHS)
        before = {p.name: p.read_bytes() for p in first}

        second = save_aggregate_plots(self._plots_dir(tmp_dir, "r2"), METRICS, EPOCHS)
        after = {p.name: p.read_bytes() for p in second}

        assert before.keys() == after.keys()
        for name in before:
            assert before[name] == after[name], f"{name} is not byte-stable across redraws"
