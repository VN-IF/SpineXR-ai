"""Resolve an experiment config through its single-parent inheritance chain.

`extends:` takes ONE path, relative to the configs root. The chain is walked
to its root, then merged child-over-parent. Single parent rather than a list
is deliberate: the layering we actually want

    base/default.yaml -> models/<arch>.yaml -> experiments/E001.yaml -> E002.yaml

is a chain, not a lattice. Multiple inheritance would need a documented
resolution order, which is exactly what makes Hydra's defaults list hard to
reason about — and this project rejected Hydra partly on those grounds.
"""

from pathlib import Path
from typing import Any

import yaml

# `extends` is structural: it is consumed during resolution and stripped
# from the result, so it never reaches a framework.
REQUIRED_NAMESPACES = {"framework", "model", "data", "train"}
OPTIONAL_NAMESPACES = {"meta"}
TOP_LEVEL_KEYS = REQUIRED_NAMESPACES | OPTIONAL_NAMESPACES | {"extends"}


class ConfigError(ValueError):
    """Raised for any malformed or unresolvable experiment config."""


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` onto `base`, returning a new dict."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load(path: Path) -> dict:
    if not path.exists():
        raise ConfigError(f"Config not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config must be a mapping, got {type(data).__name__}: {path}")
    return data


def _chain(path: Path, configs_root: Path) -> list[dict]:
    """Return each config in the chain, furthest ancestor first."""
    chain: list[dict] = []
    seen: list[Path] = []
    current: Path | None = path.resolve()

    while current is not None:
        if current in seen:
            trail = " -> ".join(p.name for p in [*seen, current])
            raise ConfigError(f"Cycle in extends chain: {trail}")
        seen.append(current)

        data = _load(current)
        chain.append(data)

        parent = data.get("extends")
        if parent is None:
            current = None
        elif isinstance(parent, list):
            raise ConfigError(
                f"{current.name}: `extends` takes a single path, not a list. "
                "Chain the configs instead: base -> model -> experiment."
            )
        else:
            current = (configs_root / parent).resolve()

    chain.reverse()
    return chain


def _validate(resolved: dict[str, Any], path: Path) -> None:
    unknown = set(resolved) - TOP_LEVEL_KEYS
    if unknown:
        raise ConfigError(
            f"{path.name}: unknown top-level key(s) {sorted(unknown)}. "
            f"Allowed: {sorted(TOP_LEVEL_KEYS)}. A typo here would be silently "
            "ignored by the framework — you would believe you had tested "
            "something you had not — so it is an error, not a warning."
        )
    missing = REQUIRED_NAMESPACES - set(resolved)
    if missing:
        raise ConfigError(f"{path.name}: missing required namespace(s) {sorted(missing)}")


def resolve_config(path: Path, configs_root: Path | None = None) -> dict:
    """Load `path`, merge its inheritance chain, validate, and return the result.

    `meta.name` defaults to the leaf config's filename stem. It is the key the
    leaderboard groups seeds by, so it must always exist — and two variants
    that share a name would be averaged together as if they were seeds of one
    experiment.
    """
    path = Path(path)
    configs_root = Path(configs_root) if configs_root is not None else path.parent.parent

    resolved: dict[str, Any] = {}
    for data in _chain(path, configs_root):
        resolved = _deep_merge(resolved, data)

    resolved.pop("extends", None)
    _validate(resolved, path)

    meta = resolved.setdefault("meta", {})
    meta.setdefault("name", path.stem)
    return resolved
