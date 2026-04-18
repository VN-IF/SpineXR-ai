#!/usr/bin/env python3
"""Verify SHA256 checksums of files under data/raw/ against SHA256SUMS.txt.

Usage:
    python scripts/verify_checksums.py
    python scripts/verify_checksums.py --fast   # hash only annotations + license, skip 10k DICOMs
"""

import hashlib
import sys

import typer
from tqdm import tqdm

from spinexr.constants import RAW_DIR

app = typer.Typer()

CHUNK_SIZE = 1 << 20  # 1 MiB


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


@app.command()
def main(
    fast: bool = typer.Option(False, help="Skip DICOM files (only verify annotations + docs)"),
) -> None:
    sums_file = RAW_DIR / "SHA256SUMS.txt"
    if not sums_file.exists():
        typer.echo(f"✗ {sums_file} not found.")
        raise typer.Exit(1)

    entries = []
    for line in sums_file.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel_path = line.split(maxsplit=1)
        if fast and rel_path.endswith(".dicom"):
            continue
        entries.append((expected_hash, rel_path))

    missing, mismatched = [], []
    for expected_hash, rel_path in tqdm(entries, desc="Verifying", unit="file"):
        target = RAW_DIR / rel_path
        if not target.exists():
            missing.append(rel_path)
            continue
        if sha256_of(target) != expected_hash:
            mismatched.append(rel_path)

    typer.echo(
        f"\nChecked: {len(entries)}  |  Missing: {len(missing)}  |  Mismatched: {len(mismatched)}"
    )
    if missing:
        typer.echo("\nMissing files (first 10):")
        for p in missing[:10]:
            typer.echo(f"  - {p}")
    if mismatched:
        typer.echo("\nMismatched files (first 10):")
        for p in mismatched[:10]:
            typer.echo(f"  - {p}")

    if missing or mismatched:
        sys.exit(1)
    typer.echo("\n✓ All checksums match.")


if __name__ == "__main__":
    app()
