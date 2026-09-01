"""REPORT.md rendering.

The report is regenerated freely, so the one thing it must never do is destroy
what a human wrote. That is why NOTES.md is a separate file the generator does
not open, rather than a marked block inside the generated one.
"""

import pytest

from spinexr.experiments.report import Verdict, render_report, write_report
from spinexr.experiments.run import create_run, write_manifest

MANIFEST = {
    "run_id": "20260901-1000__yolo11s_p2_baseline__aaaaaaa",
    "experiment": "yolo11s_p2_baseline",
    "baseline": "sparse_rcnn",
    "framework": "ultralytics",
    "status": "done",
    "protocol_version": 1,
    "seed": 42,
    "git_commit": "aaaaaaa",
    "git_dirty": False,
    "splits_sha256": {"train": "abc123", "val": "def456"},
    "preprocessing": {"content_sha256": "ppp999", "params": {"clahe_clip_limit": 2.0}},
    "env": {"gpu": "Tesla T4", "torch": "2.13.0", "ultralytics": "8.4.38"},
    "duration_s": 43200,
    "test_eval_count": 0,
}

METRICS = {
    "global": {"map50": 0.358, "map50_95": 0.191, "ap_small": 0.10, "ap_large": 0.40},
    "per_class": {
        "Osteophytes": {
            "ap50": 0.52,
            "ap75": 0.3,
            "gt_count": 2503,
            "precision": 0.6,
            "recall": 0.5,
        },
        "Vertebral collapse": {
            "ap50": 0.04,
            "ap75": 0.0,
            "gt_count": 64,
            "precision": 0.1,
            "recall": 0.05,
        },
    },
    "fn_by_area": {
        "Osteophytes": {"small": 100, "medium": 50, "large": 2},
        "Vertebral collapse": {"small": 0, "medium": 5, "large": 55},
    },
    "confusion": {
        "axes": ["Osteophytes", "Vertebral collapse", "background"],
        "matrix": [[1200, 3, 1300], [0, 5, 59], [400, 20, 0]],
        "conf": 0.25,
    },
}

EXPERIMENT_YAML = """extends: models/yolo11s_p2.yaml
meta:
    name: yolo11s_p2_baseline
    hypothesis: >
        A stride-4 P2 head raises AP50 on OSTEOPHYTES.
"""


def _render(**over):
    kwargs = {
        "manifest": MANIFEST,
        "metrics": METRICS,
        "train_metrics": [{"epoch": i, "val_map50": 0.1 * i} for i in range(10)],
        "verdicts": [],
        "experiment_yaml": EXPERIMENT_YAML,
    }
    kwargs.update(over)
    return render_report(**kwargs)


class TestSections:
    def test_header_names_the_run_and_its_status(self):
        text = _render()

        assert MANIFEST["run_id"] in text
        assert "done" in text

    def test_hypothesis_is_shown(self):
        assert "stride-4 P2 head raises AP50" in _render()

    def test_experiment_config_appears_verbatim(self):
        """With a single-parent chain this file IS the diff against the parent,
        so printing it is cheaper and clearer than a config-diffing engine."""
        text = _render()

        assert "extends: models/yolo11s_p2.yaml" in text

    def test_provenance_shows_the_commit_and_both_data_hashes(self):
        text = _render()

        assert "aaaaaaa" in text
        assert "abc123" in text  # splits
        assert "ppp999" in text  # preprocessing content

    def test_results_table_lists_every_class_with_its_gt_count(self):
        text = _render()

        assert "Osteophytes" in text and "2503" in text
        assert "Vertebral collapse" in text and "64" in text

    def test_confusion_matrix_is_rendered(self):
        text = _render()

        assert "background" in text

    def test_missed_boxes_by_size_are_shown(self):
        """The reading that separates a resolution problem from a scarcity one."""
        text = _render()

        assert "large" in text.lower()

    def test_notes_are_pointed_at_not_inlined(self):
        assert "NOTES.md" in _render()


class TestCritiqueSection:
    def test_verdicts_appear_with_their_level_and_rule(self):
        verdicts = [Verdict("FAIL", "C1", "runs measured on different data")]

        text = _render(verdicts=verdicts)

        assert "FAIL" in text and "C1" in text and "different data" in text

    def test_a_clean_run_says_so_rather_than_showing_an_empty_section(self):
        text = _render(verdicts=[])

        assert "critique" in text.lower()


class TestDegradedRuns:
    def test_a_failed_run_with_no_metrics_renders(self):
        """The spec promises a failed run still gets a REPORT.md: 'OOM at
        batch=8' is a result, and a run that vanishes teaches nobody anything."""
        text = _render(
            manifest={**MANIFEST, "status": "failed", "error": "CUDA OOM"},
            metrics={},
            train_metrics=[],
        )

        assert "failed" in text
        assert "CUDA OOM" in text

    def test_rendering_is_deterministic(self):
        """Regeneration must not churn git with cosmetic diffs."""
        assert _render() == _render()


class TestWriteReportProtectsHumanNotes:
    def _run(self, tmp_dir):
        run = create_run("m", root=tmp_dir)
        write_manifest(run, **MANIFEST)
        run.config_path.write_text("framework: ultralytics\n")
        run.experiment_config_path.write_text(EXPERIMENT_YAML)
        return run

    def test_creates_notes_when_absent(self, tmp_dir):
        run = self._run(tmp_dir)

        write_report(run, peers=[])

        assert run.notes_path.exists()

    def test_never_overwrites_existing_notes(self, tmp_dir):
        """The whole reason NOTES.md is a separate file. A marked block inside
        a generated file is a two-way merge, and every edge case in it loses
        someone's writing."""
        run = self._run(tmp_dir)
        run.notes_path.write_text("Vertebral collapse is collapsing. Try loss weighting.")

        write_report(run, peers=[])
        write_report(run, peers=[])

        assert "Try loss weighting" in run.notes_path.read_text()

    def test_report_is_written_and_overwritten_freely(self, tmp_dir):
        run = self._run(tmp_dir)

        first = write_report(run, peers=[])
        before = first.read_text()
        second = write_report(run, peers=[])

        assert first == second
        assert second.read_text() == before

    def test_missing_eval_does_not_prevent_a_report(self, tmp_dir):
        run = self._run(tmp_dir)

        assert write_report(run, peers=[]).exists()


@pytest.mark.parametrize("missing", ["confusion", "fn_by_area", "per_class"])
def test_each_optional_metrics_block_may_be_absent(missing):
    metrics = {k: v for k, v in METRICS.items() if k != missing}

    assert _render(metrics=metrics)
