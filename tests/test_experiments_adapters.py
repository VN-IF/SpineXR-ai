"""Adapter registry, and the contract every adapter must satisfy."""

import json
from pathlib import Path

import pytest
import yaml

from spinexr.experiments.adapters import get_adapter, register
from spinexr.experiments.adapters.ultralytics import (
    _model_class,
    make_metrics_callback,
    materialize_data_yaml,
)
from spinexr.experiments.run import create_run


class TestRegistry:
    def test_ultralytics_is_registered(self):
        assert get_adapter("ultralytics") is not None

    def test_unknown_framework_raises_naming_what_is_available(self):
        with pytest.raises(KeyError, match="nope"):
            get_adapter("nope")

    def test_register_adds_a_new_framework(self):
        @register("dummy_for_test")
        class _Dummy:
            framework = "dummy_for_test"

        assert get_adapter("dummy_for_test") is _Dummy


class TestModelDispatch:
    def test_rtdetr_arch_selects_rtdetr(self):
        assert _model_class("rtdetr-l.pt").__name__ == "RTDETR"

    def test_yolo_arch_selects_yolo(self):
        assert _model_class("yolo11s.pt").__name__ == "YOLO"

    def test_dispatch_is_case_insensitive(self):
        assert _model_class("RTDETR-L.pt").__name__ == "RTDETR"


class TestDatasetMaterialisation:
    """Ultralytics 8.4 leaves a bare relative path-list entry VERBATIM.

    Only a leading "./" is rewritten (to the txt file's parent); anything else
    is resolved against the current working directory. The repo's splits hold
    lines like `interim/images/train/x.jpg` while the images live under
    `data/interim/...`, so from the repo root ultralytics discards every image
    as corrupt -- and does not fail. It trains on nothing and reports success.
    """

    def _dataset(self, tmp_dir, n_lines):
        for split in ("train", "val"):
            (tmp_dir / "interim" / "images" / split).mkdir(parents=True, exist_ok=True)
        splits = tmp_dir / "splits"
        splits.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val"):
            lines = [f"interim/images/{split}/img{i}.jpg" for i in range(n_lines)]
            (splits / f"{split}.txt").write_text("\n".join(lines) + "\n")
        source = tmp_dir / "data.yaml"
        source.write_text(
            yaml.safe_dump({"path": ".", "train": "splits/train.txt", "val": "splits/val.txt"})
        )
        return source

    def test_entries_are_rewritten_as_absolute_paths(self, tmp_dir):
        source = self._dataset(tmp_dir, 4)
        run = create_run("m", root=tmp_dir)

        result = materialize_data_yaml({"yaml": source}, run)

        spec = yaml.safe_load(result.read_text())
        lines = Path(spec["train"]).read_text().strip().splitlines()
        assert all(Path(line).is_absolute() for line in lines), lines

    def test_val_is_rewritten_too(self, tmp_dir):
        source = self._dataset(tmp_dir, 4)
        run = create_run("m", root=tmp_dir)

        result = materialize_data_yaml({"yaml": source}, run)

        spec = yaml.safe_load(result.read_text())
        assert Path(Path(spec["val"]).read_text().splitlines()[0]).is_absolute()

    def test_limit_truncates_train_only(self, tmp_dir):
        source = self._dataset(tmp_dir, 10)
        run = create_run("m", root=tmp_dir)

        result = materialize_data_yaml({"yaml": source, "limit_train_images": 3}, run)

        spec = yaml.safe_load(result.read_text())
        assert len(Path(spec["train"]).read_text().strip().splitlines()) == 3
        assert len(Path(spec["val"]).read_text().strip().splitlines()) == 10

    def test_output_lives_inside_the_run_not_in_data_splits(self, tmp_dir):
        source = self._dataset(tmp_dir, 4)
        run = create_run("m", root=tmp_dir)

        result = materialize_data_yaml({"yaml": source, "limit_train_images": 3}, run)

        assert run.framework_dir in result.parents
        assert sorted(p.name for p in (tmp_dir / "splits").iterdir()) == ["train.txt", "val.txt"]


class TestTrainMetricsContract:
    """Every adapter must emit epoch and val_map50.

    The convergence rules (best epoch too early, best epoch is last) read
    exactly these two fields. An adapter that named them differently would
    make those rules silently never fire -- the worst kind of failure, since
    the report would look complete.
    """

    def test_callback_writes_the_required_fields(self, tmp_dir):
        log = tmp_dir / "train_metrics.jsonl"

        class _Trainer:
            epoch = 3
            loss_names = ["box_loss", "cls_loss"]
            tloss = None
            metrics = {"metrics/mAP50(B)": 0.42}

        make_metrics_callback(log)(_Trainer())

        entry = json.loads(log.read_text().splitlines()[0])
        assert entry["epoch"] == 3
        assert entry["val_map50"] == pytest.approx(0.42)

    def test_callback_records_the_metric_that_selects_the_checkpoint(self, tmp_dir):
        """Ultralytics ranks checkpoints by `fitness`, which is mAP50-95 in 8.4.x.

        Without this field the report cannot name the epoch whose weights were
        actually evaluated. On E001 the best val_map50 was the final epoch
        while best.pt carried epoch 31's weights, and the report asserted the
        former -- a reader would conclude the model was still improving and
        that the evaluated checkpoint was the last one. Both were wrong.
        """
        log = tmp_dir / "train_metrics.jsonl"

        class _Trainer:
            epoch = 3
            loss_names = ["box_loss"]
            tloss = None
            metrics = {"metrics/mAP50(B)": 0.42, "metrics/mAP50-95(B)": 0.19}

        make_metrics_callback(log)(_Trainer())

        entry = json.loads(log.read_text().splitlines()[0])
        assert entry["val_map50_95"] == pytest.approx(0.19)

    def test_losses_are_recorded_when_present(self, tmp_dir):
        log = tmp_dir / "train_metrics.jsonl"

        class _Trainer:
            epoch = 0
            loss_names = ["box_loss", "cls_loss"]
            tloss = [1.5, 0.8]
            metrics = {"metrics/mAP50(B)": 0.1}

        make_metrics_callback(log)(_Trainer())

        entry = json.loads(log.read_text().splitlines()[0])
        assert entry["losses"] == {"box_loss": 1.5, "cls_loss": 0.8}

    def test_one_line_is_appended_per_epoch(self, tmp_dir):
        log = tmp_dir / "train_metrics.jsonl"
        callback = make_metrics_callback(log)

        for epoch in range(3):
            callback(type("T", (), {"epoch": epoch, "tloss": None, "metrics": {}})())

        assert [json.loads(x)["epoch"] for x in log.read_text().splitlines()] == [0, 1, 2]

    def test_a_repeated_epoch_replaces_rather_than_appends(self, tmp_dir):
        """Ultralytics fires this hook again for the last epoch at final val.

        The observed smoke run wrote 4 lines for 3 epochs. A duplicate epoch
        would corrupt the best-epoch calculation the convergence rules rest
        on, and the later call carries the completed validation numbers.
        """
        log = tmp_dir / "train_metrics.jsonl"
        callback = make_metrics_callback(log)

        callback(type("T", (), {"epoch": 2, "tloss": None, "metrics": {}})())
        callback(
            type("T", (), {"epoch": 2, "tloss": None, "metrics": {"metrics/mAP50(B)": 0.31}})()
        )

        entries = [json.loads(x) for x in log.read_text().splitlines()]
        assert [e["epoch"] for e in entries] == [2]
        assert entries[0]["val_map50"] == pytest.approx(0.31)

    def test_tloss_as_a_mapping_still_records_losses(self, tmp_dir):
        """ultralytics 8.4.136 gives tloss as a mapping, 8.4.38 as a tensor.

        Iterating a mapping yields its KEYS, so the first implementation tried
        float('box_loss') on the newer version.
        """
        log = tmp_dir / "train_metrics.jsonl"

        class _Trainer:
            epoch = 1
            loss_names = ["box_loss", "cls_loss"]
            tloss = {"box_loss": 1.25, "cls_loss": 0.5}
            metrics = {"metrics/mAP50(B)": 0.2}

        make_metrics_callback(log)(_Trainer())

        entry = json.loads(log.read_text().splitlines()[0])
        assert entry["losses"] == {"box_loss": 1.25, "cls_loss": 0.5}

    def test_broken_losses_do_not_lose_the_mandatory_fields(self, tmp_dir):
        """The regression that produced no metrics file at all on a T4 run.

        losses is optional; epoch and val_map50 are what the convergence rules
        read. An optional field must never be able to destroy a required one.
        """
        log = tmp_dir / "train_metrics.jsonl"

        class _Trainer:
            epoch = 7
            loss_names = ["box_loss"]
            tloss = ["box_loss"]  # nonsense: strings where numbers belong
            metrics = {"metrics/mAP50(B)": 0.33}

        make_metrics_callback(log)(_Trainer())

        entry = json.loads(log.read_text().splitlines()[0])
        assert entry["epoch"] == 7
        assert entry["val_map50"] == pytest.approx(0.33)
        assert entry["losses"] == {}

    def test_never_raises_when_the_trainer_misbehaves(self, tmp_dir):
        """A logging failure must never kill a multi-hour training run."""

        class _Exploding:
            @property
            def metrics(self):
                raise RuntimeError("boom")

        make_metrics_callback(tmp_dir / "m.jsonl")(_Exploding())


class TestBatchedPredictPairing:
    """Batching must not decouple a result from its image.

    Predictions carry an image_id derived from the path, so if batched results
    were paired with the wrong paths every box would be attributed to the
    wrong image -- and mAP would drop without a single error being raised.
    """

    def test_batch_constant_is_positive(self):
        from spinexr.experiments.adapters.ultralytics import PREDICT_BATCH

        assert PREDICT_BATCH >= 1

    def test_chunking_covers_every_image_exactly_once(self):
        from spinexr.experiments.adapters.ultralytics import PREDICT_BATCH

        images = [f"img{i}.jpg" for i in range(1669)]  # the real val split size
        seen = []
        for start in range(0, len(images), PREDICT_BATCH):
            seen.extend(images[start : start + PREDICT_BATCH])

        assert seen == images

    def test_zip_is_strict_so_a_length_mismatch_cannot_pass_silently(self):
        import inspect

        from spinexr.experiments.adapters import ultralytics as mod

        source = inspect.getsource(mod.UltralyticsAdapter.predict)
        assert "strict=True" in source, (
            "pairing chunk with results must use strict=True; a silent length "
            "mismatch would attribute boxes to the wrong images"
        )


class TestMissingMetricIsLoud:
    """A missing mAP key must complain, not quietly record 0.0.

    Reading an absent key as 0.0 produces a flat, entirely plausible curve
    that means "not measured", and the convergence rules would then draw
    conclusions from it. Every silent failure in this project has looked
    exactly like a legitimate value.
    """

    def test_absent_key_logs_a_warning_naming_what_was_available(self, tmp_dir, caplog):
        import logging as _logging

        log = tmp_dir / "train_metrics.jsonl"

        class _Trainer:
            epoch = 0
            tloss = None
            metrics = {"metrics/precision(B)": 0.5}  # real metrics, wrong key

        with caplog.at_level(_logging.WARNING):
            make_metrics_callback(log)(_Trainer())

        assert "metrics/mAP50(B)" in caplog.text
        assert "metrics/precision(B)" in caplog.text

    def test_warning_fires_once_not_every_epoch(self, tmp_dir, caplog):
        import logging as _logging

        callback = make_metrics_callback(tmp_dir / "m.jsonl")

        with caplog.at_level(_logging.WARNING):
            for epoch in range(5):
                callback(
                    type("T", (), {"epoch": epoch, "tloss": None, "metrics": {"other": 1.0}})()
                )

        assert caplog.text.count("absent from trainer.metrics") == 1

    def test_no_warning_when_the_key_is_present(self, tmp_dir, caplog):
        import logging as _logging

        class _Trainer:
            epoch = 0
            tloss = None
            metrics = {"metrics/mAP50(B)": 0.4}

        with caplog.at_level(_logging.WARNING):
            make_metrics_callback(tmp_dir / "m.jsonl")(_Trainer())

        assert "absent from trainer.metrics" not in caplog.text


class TestPretrainedTransferActuallyHappens:
    """A .yaml architecture is randomly initialised.

    yolo11s_p2 sets freeze:10 to protect COCO BatchNorm statistics -- which
    presupposes COCO weights. Without a transfer the config would freeze a
    RANDOM backbone for 120 epochs: about ten GPU-hours, a quarter of the
    monthly budget, producing a number that means nothing while looking like a
    successful run. The old config described the transfer as a manual step and
    nothing performed it.
    """

    def test_no_config_freezes_a_randomly_initialised_backbone(self):
        """A .pt arch arrives pretrained; a .yaml arch does not.

        Only the second case can freeze random tensors, so only it needs an
        explicit transfer. rtdetr-l.pt is the counterexample that made the
        first version of this rule wrong.
        """
        from pathlib import Path

        import yaml as _yaml

        configs = Path(__file__).resolve().parents[1] / "configs" / "models"
        for path in sorted(configs.glob("*.yaml")):
            spec = _yaml.safe_load(path.read_text())
            model = spec.get("model") or {}
            if not (spec.get("train") or {}).get("freeze"):
                continue
            arch = str(model.get("arch", ""))
            assert arch.endswith((".pt", ".pth")) or model.get("init_weights"), (
                f"{path.name} freezes layers over a layer-spec arch with no "
                "init_weights: the frozen backbone would stay random"
            )

    def test_the_adapter_transfers_weights_when_asked(self, tmp_dir):
        """Guards the wiring, not ultralytics: asserts fit() calls .load()."""
        import inspect

        from spinexr.experiments.adapters import ultralytics as mod

        source = inspect.getsource(mod.UltralyticsAdapter.fit)
        assert "init_weights" in source and ".load(" in source

    def test_transfer_is_skipped_on_resume(self, tmp_dir):
        """Resuming must continue from the checkpoint, not re-seed from COCO."""
        import inspect

        from spinexr.experiments.adapters import ultralytics as mod

        source = inspect.getsource(mod.UltralyticsAdapter.fit)
        assert "not resume" in source
