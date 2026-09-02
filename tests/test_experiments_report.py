"""The six critique rules.

Each exists because it changes a decision. Rules that fire on every run were
deliberately cut in review -- a warning with a 100% rate is the per-class
table restated as a sentence.
"""

import pytest

from spinexr.experiments.report import (
    MIN_EPOCHS_FOR_CONVERGENCE_RULES,
    critique,
    render_report,
)

RULE_NAMES_EXPECTED = ["C1", "C2", "C3", "C4", "C5", "C6"]


def _manifest(**over):
    base = {
        "run_id": "20260901-1000__m__aaaaaaa",
        "experiment": "m",
        "status": "done",
        "protocol_version": 1,
        "seed": 42,
        "git_commit": "aaaaaaa",
        "splits_sha256": {"train": "t", "val": "v", "test": "s"},
        "preprocessing": {"content_sha256": "p"},
        "test_eval_count": 0,
    }
    base.update(over)
    return base


def _metrics(map50=0.30, classes=None, confusion=None):
    classes = classes or {"Osteophytes": 0.4, "Vertebral collapse": 0.05}
    m = {
        "global": {"map50": map50},
        "per_class": {n: {"ap50": v, "gt_count": 10} for n, v in classes.items()},
        "fn_by_area": {n: {"small": 0, "medium": 0, "large": 0} for n in classes},
    }
    if confusion is not None:
        m["confusion"] = confusion
    return m


def _epochs(values):
    return [{"epoch": i, "val_map50": v, "losses": {}} for i, v in enumerate(values)]


def _diverging_curve():
    """mAP50 climbs to a peak at the last epoch; mAP50-95 peaks at the first.

    This is E001's shape, not a contrivance: its best val_map50 was the final
    epoch while best.pt came from epoch 31.
    """
    pairs = [(0.1, 0.09)] + [(0.2, 0.05)] * 8 + [(0.9, 0.04)]
    return [
        {"epoch": i, "val_map50": a, "val_map50_95": b, "losses": {}}
        for i, (a, b) in enumerate(pairs)
    ]


def _messages(verdicts, rule):
    return [v.message for v in verdicts if v.rule == rule]


def _levels(verdicts, rule):
    return [v.level for v in verdicts if v.rule == rule]


class TestC1DataMismatch:
    def test_fires_when_a_peer_used_different_splits(self):
        peer = _manifest(run_id="other", splits_sha256={"train": "DIFFERENT"})

        v = critique(_metrics(), _manifest(), _epochs([0.1] * 10), peers=[(peer, _metrics())])

        assert _levels(v, "C1") == ["FAIL"]

    def test_fires_when_only_the_preprocessing_differs(self):
        """A split file lists PATHS, so a CLAHE change leaves it byte-identical.
        This is the case the older single-hash rule could not see."""
        peer = _manifest(run_id="other", preprocessing={"content_sha256": "DIFFERENT"})

        v = critique(_metrics(), _manifest(), _epochs([0.1] * 10), peers=[(peer, _metrics())])

        assert _levels(v, "C1") == ["FAIL"]

    def test_silent_when_peers_match(self):
        peer = _manifest(run_id="other")

        v = critique(_metrics(), _manifest(), _epochs([0.1] * 10), peers=[(peer, _metrics())])

        assert _levels(v, "C1") == []

    def test_names_the_offending_run(self):
        peer = _manifest(run_id="the-odd-one", splits_sha256={"train": "X"})

        v = critique(_metrics(), _manifest(), _epochs([0.1] * 10), peers=[(peer, _metrics())])

        assert "the-odd-one" in next(x.message for x in v if x.rule == "C1")


class TestC2ClassCollapse:
    def _confusion(self, missed, found):
        return {
            "axes": ["Osteophytes", "Vertebral collapse", "background"],
            "matrix": [[10, 0, 0], [0, found, missed], [0, 0, 0]],
        }

    def test_fires_when_most_of_a_class_lands_in_background(self):
        v = critique(
            _metrics(confusion=self._confusion(missed=9, found=1)),
            _manifest(),
            _epochs([0.1] * 10),
            peers=[],
        )

        assert _levels(v, "C2") == ["WARN"]
        assert "Vertebral collapse" in next(x.message for x in v if x.rule == "C2")

    def test_silent_when_most_of_the_class_is_found(self):
        v = critique(
            _metrics(confusion=self._confusion(missed=1, found=9)),
            _manifest(),
            _epochs([0.1] * 10),
            peers=[],
        )

        assert _levels(v, "C2") == []

    def test_silent_without_a_confusion_matrix(self):
        """A failed run has no eval output; the rule must abstain, not raise."""
        v = critique(_metrics(), _manifest(), _epochs([0.1] * 10), peers=[])

        assert _levels(v, "C2") == []


class TestC3AndC4Convergence:
    def test_c3_fires_when_the_best_epoch_is_very_early(self):
        curve = _epochs([0.9] + [0.1] * 19)

        v = critique(_metrics(), _manifest(), curve, peers=[])

        assert _levels(v, "C3") == ["WARN"]

    def test_c4_fires_when_the_best_epoch_is_the_last(self):
        curve = _epochs([0.1 * i for i in range(20)])

        v = critique(_metrics(), _manifest(), curve, peers=[])

        assert _levels(v, "C4") == ["WARN"]

    def test_c4_is_silent_when_the_selection_metric_peaked_early(self):
        """mAP50 peaking last is not "best epoch is last" if mAP50-95 -- the
        metric ultralytics ranks checkpoints by -- peaked at the start."""
        v = critique(_metrics(), _manifest(), _diverging_curve(), peers=[])

        assert _levels(v, "C4") == []

    def test_c3_judges_the_selection_metric_not_map50(self):
        """The other half of the same curve: an early peak in mAP50-95 is an
        early peak, however healthy mAP50 looks at the end."""
        v = critique(_metrics(), _manifest(), _diverging_curve(), peers=[])

        assert _levels(v, "C3") == ["WARN"]

    def test_falls_back_to_map50_when_the_run_predates_map50_95(self):
        """Runs recorded before that field existed must still be judged."""
        v = critique(_metrics(), _manifest(), _epochs([0.1 * i for i in range(20)]), peers=[])

        assert _levels(v, "C4") == ["WARN"]

    def test_c4_admits_when_it_judged_by_the_fallback_metric(self):
        """On a run with no val_map50_95, C4 cannot know whether the last
        epoch produced the evaluated weights, so it must not imply it does.

        E001 is exactly this case: C4 announced "the run had not converged"
        while best.pt held epoch 31 of 101.
        """
        v = critique(_metrics(), _manifest(), _epochs([0.1 * i for i in range(20)]), peers=[])

        assert "val_map50_95" in _messages(v, "C4")[0]

    def test_neither_fires_on_a_healthy_curve(self):
        curve = _epochs([0.1, 0.2, 0.3, 0.5, 0.8, 0.9, 0.85, 0.86, 0.84, 0.83])

        v = critique(_metrics(), _manifest(), curve, peers=[])

        assert _levels(v, "C3") == [] and _levels(v, "C4") == []

    def test_both_abstain_on_a_run_too_short_to_judge(self):
        """A 3-epoch smoke would trip both rules and mean nothing by either."""
        curve = _epochs([0.1] * (MIN_EPOCHS_FOR_CONVERGENCE_RULES - 1))

        v = critique(_metrics(), _manifest(), curve, peers=[])

        assert _levels(v, "C3") == [] and _levels(v, "C4") == []

    def test_both_abstain_when_no_epochs_were_recorded(self):
        v = critique(_metrics(), _manifest(), [], peers=[])

        assert _levels(v, "C3") == [] and _levels(v, "C4") == []


class TestConvergenceSection:
    """The Convergence section must name the epoch that produced the weights.

    On E001 it named epoch 100 -- the best val_map50 -- while best.pt carried
    epoch 31. The section and the evaluated checkpoint disagreed by 69 epochs,
    and nothing in the report said so.
    """

    def _render(self, curve):
        return render_report(
            manifest=_manifest(),
            metrics=_metrics(),
            train_metrics=curve,
            verdicts=[],
            experiment_yaml="meta: {name: m}",
        )

    def test_names_the_epoch_chosen_by_the_selection_metric(self):
        assert "Best epoch **0** of 10" in self._render(_diverging_curve())

    def test_says_which_metric_chose_it(self):
        assert "val_map50_95" in self._render(_diverging_curve())


class TestC5Variance:
    def test_notes_that_one_seed_cannot_estimate_variance(self):
        base = _manifest(run_id="b", experiment="base")

        v = critique(
            _metrics(map50=0.35),
            _manifest(baseline="base"),
            _epochs([0.1] * 10),
            peers=[(base, _metrics(map50=0.30))],
        )

        assert _levels(v, "C5") == ["NOTE"]
        assert "seed" in next(x.message for x in v if x.rule == "C5").lower()

    def test_fires_when_the_delta_is_inside_the_seed_spread(self):
        """+0.4pp against a baseline whose own seeds span 4pp is not a result."""
        peers = [
            (_manifest(run_id="b1", experiment="base", seed=1), _metrics(map50=0.28)),
            (_manifest(run_id="b2", experiment="base", seed=2), _metrics(map50=0.32)),
        ]

        v = critique(
            _metrics(map50=0.304), _manifest(baseline="base"), _epochs([0.1] * 10), peers=peers
        )

        assert _levels(v, "C5") == ["NOTE"]

    def test_silent_when_the_delta_clears_the_spread(self):
        peers = [
            (_manifest(run_id="b1", experiment="base", seed=1), _metrics(map50=0.299)),
            (_manifest(run_id="b2", experiment="base", seed=2), _metrics(map50=0.301)),
        ]

        v = critique(
            _metrics(map50=0.50), _manifest(baseline="base"), _epochs([0.1] * 10), peers=peers
        )

        assert _levels(v, "C5") == []

    def test_silent_when_no_baseline_is_declared(self):
        v = critique(_metrics(), _manifest(), _epochs([0.1] * 10), peers=[])

        assert _levels(v, "C5") == []


class TestC6TestSetDiscipline:
    def test_silent_on_the_first_test_evaluation(self):
        v = critique(_metrics(), _manifest(test_eval_count=1), _epochs([0.1] * 10), peers=[])

        assert _levels(v, "C6") == []

    def test_fires_when_the_experiment_has_spent_test_twice(self):
        """Three seeds each scored on test spend the experiment's budget three
        times; the count is per experiment, not per run."""
        peer = _manifest(run_id="seed2", test_eval_count=1)

        v = critique(
            _metrics(),
            _manifest(test_eval_count=1),
            _epochs([0.1] * 10),
            peers=[(peer, _metrics())],
        )

        assert _levels(v, "C6") == ["WARN"]

    def test_does_not_count_a_different_experiment(self):
        peer = _manifest(run_id="other", experiment="something-else", test_eval_count=5)

        v = critique(
            _metrics(),
            _manifest(test_eval_count=1),
            _epochs([0.1] * 10),
            peers=[(peer, _metrics())],
        )

        assert _levels(v, "C6") == []


class TestFailedRunsStillProduceVerdicts:
    def test_a_failed_run_with_no_eval_does_not_raise(self):
        """The spec promises a failed run still gets a REPORT.md -- 'OOM at
        batch=8' is a result. Every rule must abstain rather than explode."""
        verdicts = critique({}, _manifest(status="failed"), [], peers=[])

        assert isinstance(verdicts, list)

    def test_verdict_levels_are_from_the_known_set(self):
        peer = _manifest(run_id="other", splits_sha256={"train": "X"})

        verdicts = critique(
            _metrics(), _manifest(), _epochs([0.1] * 10), peers=[(peer, _metrics())]
        )

        assert {v.level for v in verdicts} <= {"FAIL", "WARN", "NOTE"}


class TestRulesFireOnManifestsTheCliActuallyWrites:
    """A rule that cannot fire is worse than no rule: the report implies a
    check that is not happening.

    An earlier version of this file asserted only that each rule NAME appeared
    in a tuple. That passed while C5 was dead, because the CLI never wrote the
    `baseline` field C5 reads -- a green test over a rule that could not fire.
    These build the manifest the way scripts/experiment.py builds it.
    """

    def _cli_manifest(self, **over):
        """Exactly the keys scripts/experiment.py passes to write_manifest."""
        base = {
            "run_id": "20260901-1000__m__aaaaaaa",
            "experiment": "m",
            "baseline": None,
            "framework": "ultralytics",
            "seed": 42,
            "git_commit": "aaaaaaa",
            "git_dirty": False,
            "splits_sha256": {"train": "t"},
            "preprocessing": {"content_sha256": "p"},
            "status": "done",
            "protocol_version": 1,
            "test_eval_count": 0,
        }
        base.update(over)
        return base

    def test_c5_fires_from_the_baseline_field_the_cli_writes(self):
        peers = [
            (self._cli_manifest(run_id="b1", experiment="base", seed=1), _metrics(map50=0.28)),
            (self._cli_manifest(run_id="b2", experiment="base", seed=2), _metrics(map50=0.32)),
        ]

        v = critique(
            _metrics(map50=0.301),
            self._cli_manifest(baseline="base"),
            _epochs([0.1] * 10),
            peers=peers,
        )

        assert _levels(v, "C5") == ["NOTE"]

    def test_cli_writes_the_baseline_field(self):
        """Reads the source, because the failure was that this field was absent."""
        import inspect
        import pathlib

        source = (
            pathlib.Path(inspect.getfile(critique)).parents[3] / "scripts" / "experiment.py"
        ).read_text()
        assert 'baseline=cfg["meta"].get("baseline")' in source, (
            "the CLI must record meta.baseline in the manifest, or C5 can never fire"
        )

    @pytest.mark.parametrize("rule", RULE_NAMES_EXPECTED)
    def test_rule_name_is_registered(self, rule):
        from spinexr.experiments.report import RULE_NAMES

        assert rule in RULE_NAMES
