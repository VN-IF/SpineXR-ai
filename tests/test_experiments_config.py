"""Config chain resolution for the experiment runner."""

import pytest
import yaml

from spinexr.experiments.config import ConfigError, resolve_config


def _write(root, rel, data):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def _minimal(**extra):
    base = {
        "framework": "ultralytics",
        "model": {"arch": "yolo11s.pt"},
        "data": {"yaml": "configs/data.yaml"},
        "train": {"epochs": 100},
    }
    base.update(extra)
    return base


class TestChainResolution:
    def test_child_overrides_parent_and_inherits_the_rest(self, tmp_dir):
        _write(tmp_dir, "base/default.yaml", _minimal(train={"epochs": 100, "lr0": 0.001}))
        child = _write(
            tmp_dir,
            "experiments/E001.yaml",
            {"extends": "base/default.yaml", "train": {"epochs": 120}},
        )

        cfg = resolve_config(child, configs_root=tmp_dir)

        assert cfg["train"]["epochs"] == 120
        assert cfg["train"]["lr0"] == 0.001

    def test_three_level_chain_resolves_deepest_first(self, tmp_dir):
        _write(tmp_dir, "base/default.yaml", _minimal(train={"epochs": 100, "lr0": 0.001}))
        _write(
            tmp_dir,
            "models/yolo11s_p2.yaml",
            {"extends": "base/default.yaml", "train": {"epochs": 120}},
        )
        leaf = _write(
            tmp_dir,
            "experiments/E002.yaml",
            {"extends": "models/yolo11s_p2.yaml", "train": {"mixup": 0.15}},
        )

        cfg = resolve_config(leaf, configs_root=tmp_dir)

        assert cfg["train"] == {"epochs": 120, "lr0": 0.001, "mixup": 0.15}

    def test_extends_is_dropped_from_the_resolved_config(self, tmp_dir):
        _write(tmp_dir, "base/default.yaml", _minimal())
        child = _write(tmp_dir, "experiments/E001.yaml", {"extends": "base/default.yaml"})

        cfg = resolve_config(child, configs_root=tmp_dir)

        assert "extends" not in cfg


class TestGuardrailG1:
    def test_unknown_top_level_key_is_rejected(self, tmp_dir):
        path = _write(tmp_dir, "experiments/E001.yaml", _minimal(traln={"epochs": 1}))

        with pytest.raises(ConfigError, match="traln"):
            resolve_config(path, configs_root=tmp_dir)

    def test_missing_required_namespace_is_rejected(self, tmp_dir):
        path = _write(tmp_dir, "experiments/E001.yaml", {"model": {"arch": "x"}})

        with pytest.raises(ConfigError, match="framework"):
            resolve_config(path, configs_root=tmp_dir)


class TestCycleDetection:
    def test_self_reference_raises(self, tmp_dir):
        path = _write(tmp_dir, "experiments/E001.yaml", {"extends": "experiments/E001.yaml"})

        with pytest.raises(ConfigError, match="[Cc]ycle"):
            resolve_config(path, configs_root=tmp_dir)

    def test_two_node_cycle_raises(self, tmp_dir):
        _write(tmp_dir, "a.yaml", {"extends": "b.yaml"})
        path = _write(tmp_dir, "b.yaml", {"extends": "a.yaml"})

        with pytest.raises(ConfigError, match="[Cc]ycle"):
            resolve_config(path, configs_root=tmp_dir)

    def test_extends_as_a_list_is_rejected_with_guidance(self, tmp_dir):
        _write(tmp_dir, "base/default.yaml", _minimal())
        path = _write(
            tmp_dir,
            "experiments/E001.yaml",
            {"extends": ["base/default.yaml", "base/other.yaml"]},
        )

        with pytest.raises(ConfigError, match="single path"):
            resolve_config(path, configs_root=tmp_dir)


class TestMetaName:
    def test_name_defaults_to_filename_stem(self, tmp_dir):
        path = _write(tmp_dir, "experiments/E001_yolo11s_p2.yaml", _minimal())

        cfg = resolve_config(path, configs_root=tmp_dir)

        assert cfg["meta"]["name"] == "E001_yolo11s_p2"

    def test_explicit_name_wins(self, tmp_dir):
        path = _write(
            tmp_dir, "experiments/E001.yaml", _minimal(meta={"name": "yolo11s_p2_baseline"})
        )

        cfg = resolve_config(path, configs_root=tmp_dir)

        assert cfg["meta"]["name"] == "yolo11s_p2_baseline"
