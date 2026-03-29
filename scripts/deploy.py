#!/usr/bin/env python3
"""Deploy SpineXR model to Modal.com.

Usage:
    python scripts/deploy.py --upload-weights        # Upload weights to Modal volume
    python scripts/deploy.py --deploy                # Deploy the application
    python scripts/deploy.py --serve                 # Start dev server with hot reload
"""

import subprocess
import sys
from pathlib import Path

import typer

app = typer.Typer()

MODAL_APP_PATH = "src/spinexr/deploy/modal_app.py"


@app.command()
def main(
    upload_weights: bool = typer.Option(False, help="Upload model weights to Modal volume"),
    weights_path: str = typer.Option("runs/spinexr/weights/best.pt", help="Path to weights file"),
    deploy: bool = typer.Option(False, help="Deploy to Modal.com (production)"),
    serve: bool = typer.Option(False, help="Start dev server with hot reload"),
) -> None:
    """Deploy SpineXR to Modal.com serverless GPU."""
    if upload_weights:
        typer.echo(f"Uploading weights from {weights_path} ...")
        result = subprocess.run(
            ["modal", "run", MODAL_APP_PATH, "--local-path", weights_path],
            check=True,
        )
        typer.echo("Weights uploaded!")

    if deploy:
        typer.echo("Deploying to Modal.com ...")
        result = subprocess.run(["modal", "deploy", MODAL_APP_PATH], check=True)
        typer.echo("Deployed!")

    if serve:
        typer.echo("Starting dev server ...")
        subprocess.run(["modal", "serve", MODAL_APP_PATH])

    if not any([upload_weights, deploy, serve]):
        typer.echo("No action specified. Use --help for options.")


if __name__ == "__main__":
    app()
