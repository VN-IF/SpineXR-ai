"""Tests for the smoke-test response validator (AI-13).

We don't exercise the HTTP path itself in unit tests (that's what the smoke
test IS — a live integration check against a real Modal deploy). What we
DO test is the response-shape guard so a malformed payload doesn't silently
look like a passing smoke test.
"""

# scripts/ isn't on the test pythonpath; add it explicitly so we can import
# the validator. Avoiding a sys.path hack via the conftest because this
# is the only test file that needs scripts/ on the path.
import sys
from pathlib import Path

import pytest
import typer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from smoke_test import validate_response  # noqa: E402


class TestValidateResponse:
    def test_passes_on_status_ok_with_matching_run_id(self):
        # The happy path — endpoint returned status=ok and the run_id we sent.
        validate_response({"status": "ok", "run_id": "abc"}, expected_run_id="abc")

    def test_fails_on_status_error(self):
        # status=error means the Modal endpoint caught an exception and POSTed
        # to callback_error_url. HTTP 200 is misleading here — smoke test
        # must treat it as failure.
        with pytest.raises(typer.Exit) as exc:
            validate_response(
                {"status": "error", "run_id": "abc"}, expected_run_id="abc"
            )
        assert exc.value.exit_code == 1

    def test_fails_on_missing_status(self):
        with pytest.raises(typer.Exit):
            validate_response({"run_id": "abc"}, expected_run_id="abc")

    def test_fails_on_run_id_mismatch(self):
        # If the endpoint echoed back a different run_id we sent, something
        # is wrong with request routing or our payload — surface loud.
        with pytest.raises(typer.Exit):
            validate_response(
                {"status": "ok", "run_id": "xyz"}, expected_run_id="abc"
            )
