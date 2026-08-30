"""Patient pixels may only ever be written into qualitative/.

The dataset is under the PhysioNet Restricted Health Data License and git
does not forget. Rather than test that a PNG "did not come from patient
pixels" -- which cannot be verified, and whose green tick would only stop
people thinking -- the invariant is enforced where the pixels are written.
"""

import pytest

from spinexr.experiments.plots import QualitativeDestinationError, save_qualitative_samples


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
