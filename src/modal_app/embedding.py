"""Backbone-feature embedding extractor for SpineXR similar-case retrieval (AI-11).

Captures intermediate activations from a YOLO backbone layer via a forward
hook, then global-average-pools the spatial dimensions and L2-normalizes.
The result is a fixed-dim vector suitable for cosine-similarity search in
Pinecone.

Why a hook instead of `model.predict(..., embed=[layer])`:
    ultralytics' `embed=` parameter returns ONLY the embedding tensor — it
    does not also return detection results. Doing detection + embedding via
    two separate predict() calls would double the GPU forward-pass cost
    (~200-500 ms each on T4). Registering a forward hook on the desired
    layer lets us capture the intermediate features during the SAME forward
    pass that computes detections.

Default layer index = 9: empirically this is the bottom of the backbone /
top of the neck for YOLOv8/v11 architectures — late enough to be semantic,
early enough that it hasn't yet been collapsed into bbox-regression heads.
"""

import numpy as np

DEFAULT_EMBEDDING_LAYER = 9


def pool_and_normalize(features) -> np.ndarray:
    """Pool spatial dims with GAP and L2-normalize → 1-D float32 vector.

    Handles input as either:
      * torch.Tensor on CPU or CUDA (4-D `(B, C, H, W)` or 2-D `(B, C)`)
      * numpy.ndarray of the same shapes

    A zero-norm input (degenerate forward pass — all-dead activations) is
    returned as-is (zero vector). Pinecone accepts zero vectors; cosine
    similarity is undefined against them but won't crash the upsert.
    """
    if hasattr(features, "detach"):  # torch.Tensor duck-typing
        features = features.detach().cpu().numpy()
    features = np.asarray(features)

    if features.ndim == 4:  # (B, C, H, W) -> GAP over H, W
        features = features.mean(axis=(2, 3))
    if features.ndim == 2:  # (B, C) -> take first batch
        features = features[0]
    if features.ndim != 1:
        raise ValueError(
            f"Expected 4-D (B,C,H,W) or 2-D (B,C) features, got shape {features.shape}"
        )

    norm = float(np.linalg.norm(features))
    if norm > 0:
        features = features / norm
    return features.astype(np.float32)


def predict_with_embedding(
    model,
    image_array,
    *,
    layer_idx: int = DEFAULT_EMBEDDING_LAYER,
    **predict_kwargs,
):
    """Run YOLO predict once and return (results, embedding).

    Registers a forward hook on `model.model.model[layer_idx]` so the
    intermediate activation is captured during the same forward pass that
    produces detections. The hook is always removed (try/finally), so a
    crash inside predict doesn't leak the hook onto the next request.

    Args:
        model:           Loaded ultralytics YOLO instance.
        image_array:     Preprocessed input (same shape model.predict accepts).
        layer_idx:       Index into `model.model.model` (the nn.Sequential
                         body of the detection model). DEFAULT_EMBEDDING_LAYER
                         targets the late backbone for YOLOv8/v11.
        **predict_kwargs: Forwarded to `model.predict` (conf, iou, verbose,
                          etc).

    Returns:
        (results, embedding) where `results` is the list returned by
        `model.predict(...)` and `embedding` is a 1-D float32 numpy array.

    Raises:
        RuntimeError if the hook didn't fire (wrong `layer_idx`, or the
        model architecture doesn't expose layers via `model.model.model`).
    """
    captured: dict = {}

    def _hook(_module, _inputs, output):
        captured["features"] = output

    layer = model.model.model[layer_idx]
    handle = layer.register_forward_hook(_hook)
    try:
        results = model.predict(image_array, **predict_kwargs)
    finally:
        handle.remove()

    if "features" not in captured:
        raise RuntimeError(
            f"Forward hook on layer {layer_idx} never fired — model architecture "
            "may not expose layers via `model.model.model`, or predict skipped "
            "this layer."
        )
    embedding = pool_and_normalize(captured["features"])
    return results, embedding


def probe_embedding_dim(model, *, layer_idx: int = DEFAULT_EMBEDDING_LAYER) -> int:
    """Run a single dummy forward pass to learn the embedding dimension.

    Used at container start (@modal.enter) to size the Pinecone index
    correctly without having to hardcode a per-model constant. Cost is
    one ~200-500 ms forward pass amortized over the container lifetime.
    """
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    _, embedding = predict_with_embedding(
        model, dummy, layer_idx=layer_idx, verbose=False
    )
    return int(embedding.shape[0])
