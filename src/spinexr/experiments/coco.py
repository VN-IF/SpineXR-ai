"""Build the shared COCO ground truth every model is scored against.

One ground truth file per split, used by every framework. The evaluator reads
it; the mmdet and hf adapters will also read it as their training input. The
Ultralytics adapter trains from `configs/data.yaml` directly but is still
SCORED against this file, so all three end up measured against identical
boxes.
"""

import hashlib
import json
from pathlib import Path

from PIL import Image

from spinexr.constants import CLASS_NAMES


def image_id_for(rel_path: str) -> int:
    """Stable positive integer id derived from the image's relative path.

    pycocotools requires integer ids. Seven bytes of sha256 is always positive
    and always fits in int64.

    Deriving the id from the path rather than from position in the split file
    matters because line order changes whenever the split is regenerated.

    NEVER use Python's built-in hash(): it is salted by PYTHONHASHSEED and so
    differs between processes, meaning predictions written by one run would
    match no ground truth in the next -- producing mAP 0.0 with no error
    raised anywhere. Note that `spinexr.utils.set_seed` assigns
    os.environ["PYTHONHASHSEED"] at runtime, which does NOT re-seed the
    already-running interpreter; it is not a fix for this.
    """
    digest = hashlib.sha256(rel_path.encode("utf-8")).digest()
    return int.from_bytes(digest[:7], "big")


def _label_path_for(image_rel: str, data_root: Path) -> Path:
    label_rel = image_rel.replace("/images/", "/labels/", 1).rsplit(".", 1)[0] + ".txt"
    return data_root / label_rel


def build_coco_gt(split_file: Path, data_root: Path) -> dict:
    """Convert a YOLO path-list split into a COCO detection ground truth dict.

    Duplicate lines are collapsed. `train.txt` carries repeated paths whenever
    offline oversampling is enabled, and counting an image several times would
    inflate the ground truth against which everything is scored.

    Images with a missing or empty label file are kept as negatives — they are
    valid samples, and dropping them would flatter every model's precision.
    """
    data_root = Path(data_root)
    seen: set[str] = set()
    images: list[dict] = []
    annotations: list[dict] = []

    for raw in Path(split_file).read_text().splitlines():
        image_rel = raw.strip()
        if not image_rel or image_rel in seen:
            continue
        seen.add(image_rel)

        with Image.open(data_root / image_rel) as im:
            width, height = im.size
        img_id = image_id_for(image_rel)
        images.append({"id": img_id, "file_name": image_rel, "width": width, "height": height})

        label_path = _label_path_for(image_rel, data_root)
        if not label_path.exists():
            continue
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
            abs_w, abs_h = bw * width, bh * height
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": img_id,
                    "category_id": int(parts[0]),
                    "bbox": [
                        round((cx - bw / 2) * width, 2),
                        round((cy - bh / 2) * height, 2),
                        round(abs_w, 2),
                        round(abs_h, 2),
                    ],
                    "area": round(abs_w * abs_h, 2),
                    "iscrowd": 0,
                }
            )

    return {
        "images": images,
        "annotations": annotations,
        # 0-based, matching configs/classes.yaml. COCO conventionally starts at
        # 1; an off-by-one here shifts every per-class AP onto a neighbouring
        # class while global mAP still looks entirely plausible.
        "categories": [{"id": i, "name": name} for i, name in enumerate(CLASS_NAMES)],
    }


def get_or_build(split: str, splits_dir: Path, data_root: Path) -> Path:
    """Return the cached COCO ground truth for `split`, building it if needed.

    The cache filename carries the split's own hash, so regenerating the
    splits can never leave a stale ground truth to be read by mistake.
    """
    splits_dir = Path(splits_dir)
    split_file = splits_dir / f"{split}.txt"
    sha8 = hashlib.sha256(split_file.read_bytes()).hexdigest()[:8]
    cache = splits_dir / f"coco_{split}__{sha8}.json"

    if not cache.exists():
        cache.write_text(json.dumps(build_coco_gt(split_file, data_root=data_root)))
    return cache
