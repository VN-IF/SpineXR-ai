# Architecture definitions — a framework's schema, not ours

Files here are written in the schema of the framework that consumes them, and
are passed through untouched. Our config validation does not apply: `G1`
(unknown top-level key is an error) guards `base/`, `models/` and
`experiments/`, which the experiment runner parses. Nothing here is checked.

They live in their own directory because `configs/yolo11s-p2.yaml` used to sit
one level above `configs/models/yolo11s_p2.yaml`, distinguished only by a
hyphen against an underscore, while being an entirely different kind of file —
a layer list for Ultralytics versus our five-namespace recipe. Editing the
wrong one is silent: changing `nc:` in a layer spec passes every check we have.

MMDetection model configs (`.py`) belong here too when the mmdet adapter lands.

`configs/data.yaml` is also Ultralytics-schema but stays at the root: its
`path: ../data` is resolved relative to the file's own location, and nothing
else is named `data.yaml`, so it causes no confusion.
