"""Adapter registry.

An adapter trains a model and emits raw predictions. It must NOT compute
metrics — that belongs to `evaluate.py` alone, so that numbers from different
frameworks are produced by the same code rather than by three different
definitions of mAP.

The Protocol has two methods, deliberately. An earlier draft had a third,
`describe_postprocess()`, whose only job was copying NMS settings into a
manifest field nothing read — and the same information already sits in
`config.resolved.yaml` in the same directory.

Framework imports happen lazily inside methods, so a missing mmdet or
transformers install never breaks `import spinexr`.
"""

from pathlib import Path
from typing import Protocol, runtime_checkable

_ADAPTERS: dict[str, type] = {}


@runtime_checkable
class Adapter(Protocol):
    framework: str

    def fit(self, cfg: dict, run) -> None:
        """Train. Write checkpoints under run.weights_dir and one JSON line
        per epoch to run.train_metrics_path. Returns nothing."""

    def predict(self, cfg: dict, run, split: str) -> Path:
        """Write COCO-format detections for `split` and return the path."""


def register(name: str):
    """Class decorator registering an adapter under a `framework:` value."""

    def _wrap(cls):
        _ADAPTERS[name] = cls
        return cls

    return _wrap


def get_adapter(name: str):
    """Look up a registered adapter class, importing built-ins on first use."""
    if not _ADAPTERS:
        from spinexr.experiments.adapters import ultralytics  # noqa: F401

    if name not in _ADAPTERS:
        raise KeyError(f"Unknown framework {name!r}. Registered: {sorted(_ADAPTERS)}")
    return _ADAPTERS[name]
