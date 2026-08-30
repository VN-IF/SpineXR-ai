"""Multi-model experiment infrastructure.

The evaluation protocol lives here rather than in `run.py` because three
modules read it: `run.py` stamps it into the manifest, `evaluate.py` writes
it into the metrics file, and adapters use it to filter predictions. Keeping
it in `run.py` would force adapters to import the module that orchestrates
them.

Only two values are frozen, and that is deliberate. Test-time augmentation
is not here because Ultralytics, MMDetection and HuggingFace implement it
differently — calling those "the same protocol" would be a lie. An NMS IoU
threshold is not here either, because it is meaningless for the DETR family,
which uses set prediction and no NMS at all: how a model produces its final
box set is a property of the model, recorded in the config, not a property
of the measurement.

Changing either value requires bumping PROTOCOL_VERSION. The leaderboard
groups runs by protocol version and never ranks across versions, so old
numbers keep their meaning instead of being silently recompared.
"""

PROTOCOL_VERSION: int = 1
PROTOCOL: dict[str, float | int] = {"score_threshold": 0.001, "max_det": 300}
