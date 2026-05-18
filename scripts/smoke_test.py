#!/usr/bin/env python3
"""Smoke-test a deployed Modal inference endpoint (AI-13).

POSTs a sample payload to /predict and verifies the endpoint accepts +
processes the request end-to-end. Because the Modal endpoint runs the full
pipeline synchronously (download S3 → preprocess → YOLO → POST callback)
and only THEN returns 200 with {"status": "ok"}, a successful smoke test
verifies every step except backend callback receipt.

Callback URLs in the test payload point at httpbin.org/anything by default
— a free echo service. The result_json gets POSTed there and is discarded;
we don't validate the callback body itself in this smoke test (see the
integration test in tests/ for that).

Usage:
    python scripts/smoke_test.py \\
        --endpoint-url https://USER--spinexr-inference-staging-...predict.modal.run \\
        --token "$BACKEND_SERVICE_TOKEN" \\
        --s3-key cases/test/uploads/sample.jpg
"""

import sys
from typing import Any

import httpx
import typer

DEFAULT_CALLBACK_URL = "https://httpbin.org/anything"
DEFAULT_CALLBACK_ERROR_URL = "https://httpbin.org/anything"

app = typer.Typer(add_completion=False)


def validate_response(payload: dict[str, Any], expected_run_id: str) -> None:
    """Raise typer.Exit if the response shape isn't what /predict promises.

    Shape contract (from src/modal_app/app.py::SpineXRInference.predict):
        Success: {"status": "ok",    "run_id": <str>}
        Failure: {"status": "error", "run_id": <str>}
    A 200 with status="error" still passes basic HTTP, but means the
    pipeline hit an exception (S3 NoSuchKey, model crash, etc.) and posted
    to callback_error_url. We treat that as smoke-test failure too.
    """
    status = payload.get("status")
    run_id = payload.get("run_id")
    if status != "ok":
        typer.echo(f"FAIL: endpoint returned status={status!r}, body={payload}", err=True)
        raise typer.Exit(code=1)
    if run_id != expected_run_id:
        typer.echo(
            f"FAIL: run_id mismatch — sent {expected_run_id!r}, got {run_id!r}",
            err=True,
        )
        raise typer.Exit(code=1)


@app.command()
def main(
    endpoint_url: str = typer.Option(..., help="Full URL of the deployed /predict endpoint."),
    token: str = typer.Option(..., help="BACKEND_SERVICE_TOKEN value."),
    s3_key: str = typer.Option(..., help="S3 key of an image the bucket already contains."),
    callback_url: str = typer.Option(
        DEFAULT_CALLBACK_URL, help="Where the endpoint posts the result_json. Default: echo service."
    ),
    callback_error_url: str = typer.Option(
        DEFAULT_CALLBACK_ERROR_URL, help="Where the endpoint posts {error_message} on failure."
    ),
    run_id: str = typer.Option(
        "smoke-test-run", help="Logical run identifier — appears in Modal logs + Pinecone."
    ),
    timeout: float = typer.Option(
        60.0, help="HTTP timeout. Matches the Modal function timeout."
    ),
) -> None:
    """Send one request, assert status=ok in the response."""
    body = {
        "run_id": run_id,
        "s3_key": s3_key,
        "callback_url": callback_url,
        "callback_error_url": callback_error_url,
    }
    headers = {"Authorization": f"Bearer {token}"}

    typer.echo(f"POST {endpoint_url}")
    typer.echo(f"  body.s3_key  = {s3_key}")
    typer.echo(f"  body.run_id  = {run_id}")

    try:
        resp = httpx.post(endpoint_url, json=body, headers=headers, timeout=timeout)
    except httpx.RequestError as e:
        typer.echo(f"FAIL: HTTP transport error: {e}", err=True)
        raise typer.Exit(code=1) from e

    typer.echo(f"  -> HTTP {resp.status_code}")
    if resp.status_code != 200:
        typer.echo(f"FAIL: non-200 response: {resp.text[:500]}", err=True)
        raise typer.Exit(code=1)

    payload = resp.json()
    validate_response(payload, expected_run_id=run_id)
    typer.echo(f"OK: {payload}")


if __name__ == "__main__":
    app()
    sys.exit(0)
