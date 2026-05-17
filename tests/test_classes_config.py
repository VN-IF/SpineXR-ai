"""Drift-detection tests: configs/classes.yaml is the single source of truth.

These tests fail loudly if classes.yaml diverges from data.yaml or from the
constants module. Adding/renaming a class is then a one-place edit instead of
a silent multi-file drift hazard.
"""

import yaml

from spinexr.constants import (
    CLASS_NAMES,
    CLASS_NAMES_FR,
    CLASS_NAMES_VN,
    CONFIGS_DIR,
    LESION_CLASSES,
    NUM_CLASSES,
)


def _load_classes_yaml() -> list[dict]:
    with open(CONFIGS_DIR / "classes.yaml") as f:
        return sorted((yaml.safe_load(f) or {})["classes"], key=lambda c: c["id"])


def _load_data_yaml() -> dict:
    with open(CONFIGS_DIR / "data.yaml") as f:
        return yaml.safe_load(f) or {}


class TestClassesYamlSchema:
    def test_ids_are_contiguous_from_zero(self):
        entries = _load_classes_yaml()
        assert [c["id"] for c in entries] == list(range(len(entries)))

    def test_every_class_has_en_vn_fr(self):
        for c in _load_classes_yaml():
            assert c.get("en"), f"class {c['id']} missing 'en'"
            assert c.get("vn"), f"class {c['id']} missing 'vn'"
            assert c.get("fr"), f"class {c['id']} missing 'fr'"


class TestClassesYamlVsDataYaml:
    def test_class_count_matches_nc(self):
        entries = _load_classes_yaml()
        data_cfg = _load_data_yaml()
        assert data_cfg["nc"] == len(entries)

    def test_names_mapping_matches(self):
        entries = _load_classes_yaml()
        data_cfg = _load_data_yaml()
        expected = {c["id"]: c["en"] for c in entries}
        assert data_cfg["names"] == expected, (
            "configs/data.yaml `names:` drifted from configs/classes.yaml. "
            "Update data.yaml to match (or update classes.yaml first)."
        )


class TestClassesYamlVsConstants:
    def test_lesion_classes_matches(self):
        entries = _load_classes_yaml()
        expected = {c["en"]: c["id"] for c in entries}
        assert LESION_CLASSES == expected

    def test_class_names_en_matches(self):
        entries = _load_classes_yaml()
        assert CLASS_NAMES == [c["en"] for c in entries]

    def test_class_names_vn_matches(self):
        entries = _load_classes_yaml()
        assert CLASS_NAMES_VN == [c["vn"] for c in entries]

    def test_class_names_fr_matches(self):
        entries = _load_classes_yaml()
        assert CLASS_NAMES_FR == [c["fr"] for c in entries]

    def test_num_classes_matches(self):
        assert NUM_CLASSES == len(_load_classes_yaml())
