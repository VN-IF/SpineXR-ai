"""Run directory identity and manifest provenance."""

import json
import re

from spinexr.experiments import PROTOCOL_VERSION
from spinexr.experiments.run import (
    create_run,
    make_run_id,
    split_hashes,
    update_manifest,
    write_manifest,
)

RUN_ID_RE = re.compile(r"^\d{8}-\d{4}__[\w.-]+__[0-9a-f]{7}(-dirty)?(-\d+)?$")


class TestRunId:
    def test_shape_is_timestamp_name_sha(self):
        run_id = make_run_id("yolo11s_p2", commit="c437e5f", dirty=False, existing=set())

        assert RUN_ID_RE.match(run_id), run_id
        assert "__yolo11s_p2__" in run_id
        assert run_id.endswith("c437e5f")

    def test_dirty_tree_is_marked(self):
        """A dirty sha names a commit that does not describe the code that ran."""
        run_id = make_run_id("yolo11s_p2", commit="c437e5f", dirty=True, existing=set())

        assert run_id.endswith("c437e5f-dirty")

    def test_collision_gets_a_suffix(self):
        first = make_run_id("m", commit="abc1234", dirty=False, existing=set())
        second = make_run_id("m", commit="abc1234", dirty=False, existing={first})

        assert second != first
        assert second.startswith(first)

    def test_second_collision_keeps_counting(self):
        first = make_run_id("m", commit="abc1234", dirty=False, existing=set())
        second = make_run_id("m", commit="abc1234", dirty=False, existing={first})
        third = make_run_id("m", commit="abc1234", dirty=False, existing={first, second})

        assert third not in {first, second}


class TestCreateRun:
    def test_creates_the_full_subdirectory_layout(self, tmp_dir):
        run = create_run("yolo11s_p2", root=tmp_dir)

        for d in (run.weights_dir, run.eval_dir, run.qualitative_dir, run.plots_dir):
            assert d.is_dir()

    def test_never_overwrites_an_existing_run(self, tmp_dir):
        a = create_run("yolo11s_p2", root=tmp_dir)
        b = create_run("yolo11s_p2", root=tmp_dir)

        assert a.path != b.path
        assert a.path.is_dir() and b.path.is_dir()


class TestManifest:
    def test_write_then_read_round_trip(self, tmp_dir):
        run = create_run("m", root=tmp_dir)

        write_manifest(run, experiment="m", framework="ultralytics", seed=42)
        data = json.loads(run.manifest_path.read_text())

        assert data["experiment"] == "m"
        assert data["status"] == "running"
        assert data["protocol_version"] == PROTOCOL_VERSION
        assert data["test_eval_count"] == 0

    def test_status_starts_running_so_a_killed_run_leaves_a_trace(self, tmp_dir):
        """An OOM or reboot writes nothing; the row must already exist."""
        run = create_run("m", root=tmp_dir)

        write_manifest(run, experiment="m", framework="ultralytics", seed=42)

        assert json.loads(run.manifest_path.read_text())["status"] == "running"

    def test_update_preserves_other_fields(self, tmp_dir):
        run = create_run("m", root=tmp_dir)
        write_manifest(run, experiment="m", framework="ultralytics", seed=42)

        update_manifest(run, status="done", duration_s=120)
        data = json.loads(run.manifest_path.read_text())

        assert data["status"] == "done"
        assert data["duration_s"] == 120
        assert data["seed"] == 42


class TestSplitHashes:
    def test_hash_changes_when_a_split_changes(self, tmp_dir):
        splits = tmp_dir / "splits"
        splits.mkdir()
        for name in ("train", "val", "test"):
            (splits / f"{name}.txt").write_text("a.jpg\n")

        before = split_hashes(splits)
        (splits / "train.txt").write_text("a.jpg\nb.jpg\n")
        after = split_hashes(splits)

        assert before["val"] == after["val"]
        assert before["train"] != after["train"]

    def test_missing_split_is_omitted_rather_than_faked(self, tmp_dir):
        splits = tmp_dir / "splits"
        splits.mkdir()
        (splits / "train.txt").write_text("a.jpg\n")

        hashes = split_hashes(splits)

        assert set(hashes) == {"train"}


class TestGitStateOverride:
    """Remote execution has no .git, and provenance is the manifest's job.

    A Modal container receives the repo as shipped files. Without an override
    every cloud run recorded git_commit="unknown" and a run id ending
    "unknown-dirty" -- observed on the first real T4 run.
    """

    def test_env_override_wins(self, monkeypatch, tmp_dir):
        from spinexr.experiments.run import git_state

        monkeypatch.setenv("SPINEXR_GIT_COMMIT", "abc1234")
        monkeypatch.setenv("SPINEXR_GIT_DIRTY", "0")

        assert git_state(tmp_dir) == ("abc1234", False)

    def test_env_override_carries_the_dirty_flag(self, monkeypatch, tmp_dir):
        from spinexr.experiments.run import git_state

        monkeypatch.setenv("SPINEXR_GIT_COMMIT", "abc1234")
        monkeypatch.setenv("SPINEXR_GIT_DIRTY", "1")

        assert git_state(tmp_dir) == ("abc1234", True)

    def test_no_override_falls_back_to_asking_git(self, monkeypatch, tmp_dir):
        from spinexr.experiments.run import git_state

        monkeypatch.delenv("SPINEXR_GIT_COMMIT", raising=False)

        commit, _ = git_state(tmp_dir)
        assert commit == "unknown"  # tmp_dir is not a repo
