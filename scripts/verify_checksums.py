#!/usr/bin/env python3
"""Verify SHA256 checksums of files under data/raw/ against SHA256SUMS.txt.

Usage:
    python scripts/verify_checksums.py
    python scripts/verify_checksums.py --fast   # hash only annotations + license, skip 10k DICOMs
"""

import hashlib
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import typer
from tqdm import tqdm

from spinexr.constants import RAW_DIR

app = typer.Typer()


def sha256_of(path: Path) -> str:
    """Compute SHA256 of a file using hashlib's optimized file_digest (Py3.11+)."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _verify_one(entry: tuple[str, str], raw_dir: Path) -> tuple[str, str]:
    """Worker: return (rel_path, status) where status is 'ok', 'missing', or 'mismatched'."""
    expected_hash, rel_path = entry
    target = raw_dir / rel_path
    if not target.exists():
        return rel_path, "missing"
    if sha256_of(target) != expected_hash:
        return rel_path, "mismatched"
    return rel_path, "ok"


@app.command()
def main(
    fast: bool = typer.Option(False, help="Skip DICOM files (only verify annotations + docs)"),
    workers: int | None = typer.Option(
        None, help="Parallel worker processes (default: os.cpu_count(), set 1 for sequential)"
    ),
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

    n_workers = workers if workers is not None else (os.cpu_count() or 1)
    n_workers = max(1, min(n_workers, len(entries)))

    missing, mismatched = [], []
    worker = partial(_verify_one, raw_dir=RAW_DIR)
    chunksize = max(1, len(entries) // (n_workers * 16))

    desc = f"Verifying ({n_workers} workers)"
    if n_workers == 1:
        results_iter = (worker(e) for e in entries)
        pool = None
    else:
        pool = Pool(processes=n_workers)
        results_iter = pool.imap(worker, entries, chunksize=chunksize)

    try:
        for rel_path, status in tqdm(results_iter, total=len(entries), desc=desc, unit="file"):
            if status == "missing":
                missing.append(rel_path)
            elif status == "mismatched":
                mismatched.append(rel_path)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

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
