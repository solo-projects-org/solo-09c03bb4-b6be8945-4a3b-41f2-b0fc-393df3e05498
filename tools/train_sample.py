# -*- coding: utf-8 -*-
"""Deterministic small sample for the single-step training API.

The sample is deliberately constructed to exercise every rule of the task:

* **工件交错 (interleaved workpieces)**: crop request order is
  A, B, A, C, B, D, D, C, E across 5 workpieces.
* **含同分 (exact ties)**: crops 0 and 2 are byte-identical duplicate views
  of workpiece ``WP-A`` at the same geometry; crops 1 and 4 are duplicate
  views of ``WP-B``. With identical feature vectors their initial logits are
  exactly equal, so the tie-break must pick the earlier request window
  (indices 0 and 1).
* **整窗越界 (whole-window out of bounds)**: crop 5 (``WP-D``) is
  ``(-16,-16,16,16)`` on a 32x32 frame -> the rectangle touches the frame
  only at the corner convention ``x+w=0`` with all source coordinates < 0,
  so it is an invalid view; crop 6 is the valid ``WP-D`` view.
* **部分越界 (partial OOB, still valid)**: crop 7 (``WP-C``) at (20,20) on
  a 32x32 frame crosses the right/bottom edge; OOB pixels are exact zeros.
* **行尾填充 (stride padding)**: frame ``tf-b`` has 40-byte strides for a
  32-wide frame with ``0xAA/0xDE`` padding garbage.
* **短尾批 (short-tail micro-batch)**: M=9 crops; ``K=4`` gives micro-batch
  sizes ``[4, 4, 1]``; ``K=1`` gives nine size-1 batches.

Everything is generated from the fixed seed ``20261208`` with the Python
standard library only (weights use ``random.Random`` gaussian draws), so the
same request can be dumped to ``fixtures/train_sample_request.json`` and
replayed against any running API.
"""
from __future__ import annotations

import base64
import random
from typing import Any

SEED = 20261208
CROP_W = CROP_H = 16
FEATURE_DIM = 3 * CROP_H * CROP_W  # 768

# Workpiece labels (workpiece-level only; no per-view labels exist).
LABELS: dict[str, int] = {
    "WP-A": 1,
    "WP-B": 0,
    "WP-C": 1,
    "WP-D": 0,
    "WP-E": 1,
}

# (crop_index, frame_id, workpiece_id, x, y) -- width/height are CROP_*.
CROP_SPEC: list[tuple[int, str, str, int, int]] = [
    (0, "tf-a", "WP-A", 2, 2),     # A view 1 (tied with crop 2)
    (1, "tf-a", "WP-B", 10, 4),    # B view 1 (tied with crop 4)
    (2, "tf-a", "WP-A", 2, 2),     # A duplicate of crop 0 -> tie, earlier wins
    (3, "tf-b", "WP-C", 0, 0),     # C aligned view
    (4, "tf-a", "WP-B", 10, 4),    # B duplicate of crop 1 -> tie, earlier wins
    (5, "tf-b", "WP-D", -16, -16), # D whole-window OOB -> invalid
    (6, "tf-b", "WP-D", 4, 4),     # D only valid view -> selected
    (7, "tf-b", "WP-C", 20, 20),   # C partial OOB (crosses 32x32 edge)
    (8, "tf-a", "WP-E", 6, 30),    # E single view
]

# Expected selection facts (independent of the numeric weights for the
# tie/validity cases; C's winner depends on the deterministic scores).
EXPECTED_TIE_WINNERS = {"WP-A": 0, "WP-B": 1}
EXPECTED_ONLY_VIEW = {"WP-D": 6, "WP-E": 8}
EXPECTED_WP_ORDER = ["WP-A", "WP-B", "WP-C", "WP-D", "WP-E"]
EXPECTED_VALID_INDICES = {
    "WP-A": [0, 2],
    "WP-B": [1, 4],
    "WP-C": [3, 7],
    "WP-D": [6],
    "WP-E": [8],
}


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _make_frame_a() -> tuple[bytes, bytes]:
    """48x48 frame, tight strides, smooth deterministic Y/UV patterns."""
    w = h = 48
    y_stride = uv_stride = w
    y = bytearray(h * y_stride)
    for row in range(h):
        for col in range(w):
            y[row * y_stride + col] = 30 + (row * 7 + col * 19) % 200
    uv = bytearray((h // 2) * uv_stride)
    for cr in range(h // 2):
        for cc in range(w // 2):
            u = 128 + ((cr * 5 + cc * 11) % 80) - 40
            v = 128 + ((cr * 13 + cc * 3) % 80) - 40
            uv[cr * uv_stride + 2 * cc] = u & 0xFF
            uv[cr * uv_stride + 2 * cc + 1] = v & 0xFF
    return bytes(y), bytes(uv)


def _make_frame_b() -> tuple[bytes, bytes]:
    """32x32 frame with 40-byte Y/UV strides and garbage padding bytes."""
    w = h = 32
    y_stride = uv_stride = 40
    y = bytearray(h * y_stride)
    for row in range(h):
        for col in range(w):
            y[row * y_stride + col] = 24 + (row * 11 + col * 23 + 5) % 210
        y[row * y_stride + w:row * y_stride + y_stride] = b"\xAA" * (
            y_stride - w
        )
    uv = bytearray((h // 2) * uv_stride)
    for cr in range(h // 2):
        for cc in range(w // 2):
            u = 128 + ((cr * 7 + cc * 13) % 90) - 45
            v = 128 + ((cr * 3 + cc * 17) % 90) - 45
            uv[cr * uv_stride + 2 * cc] = u & 0xFF
            uv[cr * uv_stride + 2 * cc + 1] = v & 0xFF
        uv[cr * uv_stride + w:cr * uv_stride + uv_stride] = b"\xDE" * (
            uv_stride - w
        )
    return bytes(y), bytes(uv)


def initial_weights() -> list[float]:
    """Deterministic small float64 head weights (768 entries)."""
    rng = random.Random(SEED)
    return [rng.gauss(0.0, 0.02) for _ in range(FEATURE_DIM)]


def build_sample(k: int = 4, *, lr: float = 0.1, bias: float = 0.05) -> dict[str, Any]:
    """Build the full JSON request body for the training endpoint."""
    y_a, uv_a = _make_frame_a()
    y_b, uv_b = _make_frame_b()
    frames = [
        {
            "frame_id": "tf-a",
            "width": 48,
            "height": 48,
            "y_stride": 48,
            "uv_stride": 48,
            "y": _b64(y_a),
            "uv": _b64(uv_a),
        },
        {
            "frame_id": "tf-b",
            "width": 32,
            "height": 32,
            "y_stride": 40,
            "uv_stride": 40,
            "y": _b64(y_b),
            "uv": _b64(uv_b),
        },
    ]
    crops = [
        {
            "frame_id": frame_id,
            "workpiece_id": wp,
            "x": x,
            "y": y,
            "width": CROP_W,
            "height": CROP_H,
        }
        for _idx, frame_id, wp, x, y in CROP_SPEC
    ]
    return {
        "frames": frames,
        "crops": crops,
        "labels": dict(LABELS),
        "weights": initial_weights(),
        "bias": bias,
        "learning_rate": lr,
        "micro_batch_k": k,
        # Also exercise an alias on one field? Keep canonical names here;
        # alias acceptance is covered by tests directly.
        "sample_seed": SEED,
        "sample_name": "interleaved-tie-oob-short-tail",
    }


def build_rollback_cases() -> dict[str, dict[str, Any]]:
    """Small request variants used to exercise atomic rollback paths."""
    base = build_sample(k=2)
    import copy

    missing_label = copy.deepcopy(base)
    del missing_label["labels"]["WP-D"]

    no_valid_view = copy.deepcopy(base)
    # Replace WP-D's only valid crop (index 6) with another whole-OOB window.
    no_valid_view["crops"][6]["x"] = -32
    no_valid_view["crops"][6]["y"] = -32  # 16x16 at (-32,-32) fully outside

    bad_weights = copy.deepcopy(base)
    bad_weights["weights"] = bad_weights["weights"][:-3]

    bad_k = copy.deepcopy(base)
    bad_k["micro_batch_k"] = 0

    return {
        "missing_label": missing_label,
        "no_valid_view": no_valid_view,
        "bad_weights": bad_weights,
        "bad_k": bad_k,
    }


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent.parent
                    / "fixtures" / "train_sample_request.json"),
    )
    args = parser.parse_args()
    payload = build_sample(k=args.k)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"wrote {out} ({len(payload['crops'])} crops, "
          f"{len(payload['labels'])} workpieces, K={args.k})")
