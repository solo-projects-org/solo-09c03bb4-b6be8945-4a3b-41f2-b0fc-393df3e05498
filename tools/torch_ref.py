# -*- coding: utf-8 -*-
"""Independent CPU-PyTorch full-batch reference for the training step.

This is the oracle used by ``tools/verify_train_parity.py`` and
``tests/test_train_torch_parity.py``. It re-implements, with eager PyTorch
float64 ops and the *full* batch (no micro-batches, no temp spill):

  NV12 planes -> per-crop RGB/255 float64 flattened vectors (channel-major
  order) -> initial-head logits -> per-workpiece argmax over valid views
  (first max on ties, whole-window-OOB excluded) -> mean BCE over
  workpieces -> one float64 SGD step with equal workpiece weight.

The API under test uses NumPy + raw file spill; agreement is required to
within 1e-6 absolute for both the loss and every new parameter.
"""
from __future__ import annotations

import base64
from typing import Any

import torch
import torch.nn.functional as F


def _decode_frame(frame: dict[str, Any]) -> dict[str, Any]:
    y = torch.frombuffer(
        bytearray(base64.b64decode(frame["y"])), dtype=torch.uint8
    ).reshape(frame["height"], frame["y_stride"])
    uv = torch.frombuffer(
        bytearray(base64.b64decode(frame["uv"])), dtype=torch.uint8
    ).reshape(frame["height"] // 2, frame["uv_stride"])
    return {**frame, "y_t": y, "uv_t": uv}


def crop_features_torch(
    frames_by_id: dict[str, dict[str, Any]],
    crop: dict[str, Any],
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Return the flattened RGB vector (3*H*W,) for one crop."""
    fr = frames_by_id[crop["frame_id"]]
    W, H = int(fr["width"]), int(fr["height"])
    w, h = int(crop["width"]), int(crop["height"])
    x0, y0 = int(crop["x"]), int(crop["y"])

    xs = torch.arange(x0, x0 + w, dtype=torch.int64)
    ys = torch.arange(y0, y0 + h, dtype=torch.int64)
    sx, sy = torch.meshgrid(xs, ys, indexing="xy")

    valid = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H)
    sx_c = sx.clamp(0, W - 1)
    sy_c = sy.clamp(0, H - 1)

    yv = fr["y_t"][sy_c, sx_c].to(dtype)
    cx = sx_c // 2
    cy = sy_c // 2
    u = fr["uv_t"][cy, cx * 2].to(dtype) - 128.0
    v = fr["uv_t"][cy, cx * 2 + 1].to(dtype) - 128.0

    y_adj = 1.164 * (yv - 16.0)
    r = torch.clamp(y_adj + 1.596 * v, 0.0, 255.0) / 255.0
    g = torch.clamp(y_adj - 0.392 * u - 0.813 * v, 0.0, 255.0) / 255.0
    b = torch.clamp(y_adj + 2.017 * u, 0.0, 255.0) / 255.0

    rgb = torch.stack([r, g, b], dim=0)  # (3, h, w)
    rgb = torch.where(valid.unsqueeze(0), rgb, torch.zeros_like(rgb))
    return rgb.reshape(-1)


def torch_full_batch_reference(sample: dict[str, Any]) -> dict[str, Any]:
    """Compute the canonical full-batch result for a sample request dict."""
    torch.set_num_threads(max(1, torch.get_num_threads()))
    frames_by_id = {f["frame_id"]: _decode_frame(f) for f in sample["frames"]}
    crops = sample["crops"]
    m = len(crops)
    ch, cw = int(crops[0]["height"]), int(crops[0]["width"])
    dim = 3 * ch * cw

    x_all = torch.empty((m, dim), dtype=torch.float64)
    for j, crop in enumerate(crops):
        x_all[j] = crop_features_torch(frames_by_id, crop)

    w0 = torch.tensor([float(v) for v in sample["weights"]], dtype=torch.float64)
    b0 = float(sample.get("bias", 0.0))
    lr = float(sample["learning_rate"])
    labels_map = {str(k): int(v) for k, v in sample["labels"].items()}

    # Workpiece order = first appearance.
    wp_order: list[str] = []
    for c in crops:
        wp = str(c["workpiece_id"])
        if wp not in wp_order:
            wp_order.append(wp)

    selected: list[int] = []
    scores: list[float] = []
    valid_indices: dict[str, list[int]] = {}
    for wp in wp_order:
        cand: list[int] = []
        for j, c in enumerate(crops):
            if str(c["workpiece_id"]) != wp:
                continue
            fr = frames_by_id[c["frame_id"]]
            W, H = int(fr["width"]), int(fr["height"])
            x, y, w, h = int(c["x"]), int(c["y"]), int(c["width"]), int(c["height"])
            fully_out = x + w <= 0 or x >= W or y + h <= 0 or y >= H
            if not fully_out:
                cand.append(j)
        valid_indices[wp] = cand
        z = x_all[cand] @ w0 + b0
        # torch.argmax returns the FIRST occurrence of the maximum -> tie
        # goes to the earlier request window, exactly as required.
        best_local = int(torch.argmax(z))
        selected.append(cand[best_local])
        scores.append(float(z[best_local]))

    p = len(wp_order)
    y = torch.tensor([float(labels_map[wp]) for wp in wp_order], dtype=torch.float64)
    x_sel = x_all[selected]
    z_sel = x_sel @ w0 + b0

    # Equal weight per workpiece: mean over the P selected views.
    loss = float(F.binary_cross_entropy_with_logits(z_sel, y, reduction="mean"))
    err = torch.sigmoid(z_sel) - y
    grad_w = (err.unsqueeze(1) * x_sel).sum(dim=0) / p
    grad_b = float(err.sum() / p)
    w_new = w0 - lr * grad_w
    b_new = b0 - lr * grad_b

    return {
        "loss": loss,
        "weights_new": w_new.detach().numpy().astype("float64"),
        "bias_new": b_new,
        "gradient_bias": grad_b,
        "selected_crop_indices": selected,
        "scores": scores,
        "wp_order": wp_order,
        "valid_indices": valid_indices,
        "feature_dim": dim,
        "torch_version": torch.__version__,
    }
