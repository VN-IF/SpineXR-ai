"""CLI surface. --dry-run must resolve and validate without touching a GPU."""

import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / "experiment.py"), *args],
        capture_output=True,
        text=True,
        cwd=REPO,
    )


def _config(tmp_dir, name, **overrides):
    data = {
        "framework": "ultralytics",
        "model": {"arch": "yolo11s.pt"},
        "data": {"yaml": "configs/data.yaml", "root": "data"},
        "train": {"epochs": 1},
    }
    data.update(overrides)
    path = tmp_dir / name
    path.write_text(yaml.safe_dump(data))
    return path


class TestDryRun:
    def test_prints_the_resolved_config_without_training(self, tmp_dir):
        cfg = _config(tmp_dir, "E999.yaml")

        result = _run_cli("run", "--config", str(cfg), "--dry-run")

        assert result.returncode == 0, result.stderr
        assert "epochs" in result.stdout
        assert "E999" in result.stdout

    def test_creates_no_run_directory(self, tmp_dir):
        cfg = _config(tmp_dir, "E997.yaml")
        before = (
            set((REPO / "experiments" / "runs").glob("*"))
            if (REPO / "experiments" / "runs").exists()
            else set()
        )

        _run_cli("run", "--config", str(cfg), "--dry-run")

        after = (
            set((REPO / "experiments" / "runs").glob("*"))
            if (REPO / "experiments" / "runs").exists()
            else set()
        )
        assert before == after


class TestValidationErrors:
    def test_unknown_key_fails_with_a_clear_message(self, tmp_dir):
        cfg = tmp_dir / "E998.yaml"
        cfg.write_text(yaml.safe_dump({"framework": "ultralytics", "traln": {}}))

        result = _run_cli("run", "--config", str(cfg), "--dry-run")

        assert result.returncode != 0
        assert "traln" in (result.stdout + result.stderr)

    def test_missing_config_flag_is_rejected(self):
        result = _run_cli("run", "--dry-run")

        assert result.returncode != 0
        assert "--config" in (result.stdout + result.stderr)

    def test_resume_refuses_an_unknown_run_naming_it(self):
        """Refusing loudly is the whole contract: a resume that quietly starts
        over costs the same GPU hours and lies about what the weights are."""
        result = _run_cli("run", "--resume", "no-such-run-id")

        assert result.returncode != 0
        assert "no-such-run-id" in (result.stdout + result.stderr)


class TestEval:
    def test_unknown_run_is_rejected(self):
        result = _run_cli("eval", "--run", "nonexistent-run-id")

        assert result.returncode != 0
        assert "nonexistent-run-id" in (result.stdout + result.stderr)


class TestReportAndLeaderboardCommands:
    def test_report_refuses_an_unknown_run(self):
        result = _run_cli("report", "--run", "no-such-run")

        assert result.returncode != 0
        assert "no-such-run" in (result.stdout + result.stderr)

    def test_leaderboard_writes_the_file(self):
        result = _run_cli("leaderboard")

        assert result.returncode == 0, result.stderr
        assert (REPO / "experiments" / "LEADERBOARD.md").exists()

    def test_the_four_commands_are_registered(self):
        result = _run_cli("--help")

        for command in ("run", "eval", "report", "leaderboard"):
            assert command in result.stdout
