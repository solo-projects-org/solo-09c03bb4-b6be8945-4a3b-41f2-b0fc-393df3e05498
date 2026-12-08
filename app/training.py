"""Single-step training API: per-workpiece best-view selection + one float64
SGD step on a flattened-RGB linear head.

Pipeline (all arithmetic in float64)
-------------------------------------
1. The shared :func:`app.service.validate_frames_crops` checks the old JSON
   NV12 envelope (unique frame ids, even dimensions, stride/plane lengths,
   equal crop sizes, frame references).
2. Training inputs are validated *before any conversion or temp file is
   created*: every workpiece appearing in ``crops`` must have a 0/1 label,
   the initial weight vector must have exactly ``3*H*W`` finite entries,
   ``bias``/``learning_rate``/``K`` must be well-formed.
3. A crop is a **valid view** iff its rectangle overlaps the frame at all.
   A window whose whole rectangle lies outside the frame
   (``x+w<=0 or x>=W or y+h<=0 or y>=H``) is excluded ("整窗越界不计").
   Partially crossing windows stay valid: out-of-frame pixels follow the
   documented conversion semantics and are exact zeros.
4. Crops are converted in micro-batches of at most ``K``. The converted
   float64 feature vectors (flattened channel-major RGB, the same order as
   ``NCHW`` ``[3,H,W].reshape(-1)``) stay resident as one micro-batch block
   (at most ``K`` images) and are immediately spilled as raw float64 files
   under a per-request temporary directory. While a micro-batch is resident
   we score every valid view with the *initial* head and keep the best
   candidate per workpiece. Crops are visited in request order and the best
   is replaced only on a strictly larger score, so an exact tie keeps the
   earlier request window.
5. If any labeled workpiece has no valid view (or a label was missing), the
   whole step is rejected with :class:`BatchRejected` and no parameters are
   returned / persisted; the temp directory is never created for the
   pre-check failures and is always removed afterwards.
6. Selected vectors are read back from the spill in ``K``-sized groups and
   the equal-workpiece-weight BCE gradient is accumulated in float64. One
   SGD update yields the new weights/bias. Loss is the mean per-workpiece
   BCE on the selected views.

The module is deliberately independent of PyTorch: the PyTorch full-batch
reference lives in ``tools/torch_ref.py`` and is only used by the parity
verification.
"""
from __future__ import annotations

import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from .native import PlaneFrame
from .schemas import (
    SelectedViewOut,
    TrainMetricsOut,
    TrainStepRequest,
    TrainStepResponse,
)
from .service import BatchRejected, validate_frames_crops

#: Feature dtype for the training path. The SGD step is explicitly float64.
FEATURE_DTYPE = np.float64
FEATURE_ITEMSIZE = np.dtype(FEATURE_DTYPE).itemsize

#: Temporary spill root override (defaults to the system temp directory).
TRAIN_TMP_ROOT = os.environ.get("NV12_TRAIN_TMPDIR") or None


# ---------------------------------------------------------------------------
# NV12 -> flattened RGB float64 (same pixel semantics as app/reference.py, but
# evaluated in float64 and written directly into a caller-provided vector)
# ---------------------------------------------------------------------------

def convert_crop_f64_into(
    frame: PlaneFrame,
    x0: int,
    y0: int,
    w: int,
    h: int,
    out: np.ndarray,
) -> None:
    """Write the crop's flattened RGB vector into ``out``.

    ``out`` is either shape ``(3*h*w,)`` or ``(3, h, w)`` float64; the feature
    order is channel-major (all R row-major, then G, then B), identical to
    flattening an ``NCHW`` ``[1,3,h,w]`` tensor with C order.

    Mapping/colour rules are the documented ones shared with the C++ kernel:
    UV pair at ``floor(sx/2), floor(sy/2)`` of the *selected source
    coordinate* (odd origins are not even-aligned), stride-aware addressing
    (padding bytes never indexed), BT.601 limited range with the standard
    coefficients, clamp to ``[0,255]``, divide by 255; out-of-frame pixels
    are exact zeros in all three channels.
    """
    out3 = out.reshape(3, h, w) if out.shape != (3, h, w) else out

    y_plane = np.frombuffer(frame.y, dtype=np.uint8).reshape(
        frame.height, frame.y_stride
    )
    uv_plane = np.frombuffer(frame.uv, dtype=np.uint8).reshape(
        frame.height // 2, frame.uv_stride
    )

    xs = np.arange(x0, x0 + w, dtype=np.int64)
    ys = np.arange(y0, y0 + h, dtype=np.int64)
    sx, sy = np.meshgrid(xs, ys, indexing="xy")  # both (h, w)

    valid = (sx >= 0) & (sx < frame.width) & (sy >= 0) & (sy < frame.height)
    # Clamped coordinates are only used to gather real plane bytes for the
    # out-of-frame positions; those colours are discarded by the zero mask.
    sx_c = np.clip(sx, 0, frame.width - 1)
    sy_c = np.clip(sy, 0, frame.height - 1)

    yv = y_plane[sy_c, sx_c].astype(FEATURE_DTYPE)
    cx = sx_c // 2
    cy = sy_c // 2
    u = uv_plane[cy, cx * 2].astype(FEATURE_DTYPE) - 128.0
    v = uv_plane[cy, cx * 2 + 1].astype(FEATURE_DTYPE) - 128.0

    y_adj = 1.164 * (yv - 16.0)
    r = np.clip(y_adj + 1.596 * v, 0.0, 255.0) / 255.0
    g = np.clip(y_adj - 0.392 * u - 0.813 * v, 0.0, 255.0) / 255.0
    b = np.clip(y_adj + 2.017 * u, 0.0, 255.0) / 255.0

    out3[0] = r
    out3[1] = g
    out3[2] = b
    # Exact zero fill for every out-of-frame pixel (all channels).
    if not valid.all():
        out3[:, ~valid] = 0.0


def window_fully_outside(
    x: int, y: int, w: int, h: int, frame_width: int, frame_height: int
) -> bool:
    """True iff the whole crop rectangle is outside the frame rectangle."""
    return x + w <= 0 or x >= frame_width or y + h <= 0 or y >= frame_height


# ---------------------------------------------------------------------------
# Numerically stable BCE / sigmoid in float64 (same formula family as
# torch.nn.functional.binary_cross_entropy_with_logits)
# ---------------------------------------------------------------------------

def stable_sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=FEATURE_DTYPE)
    out = np.empty_like(z)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def stable_bce(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-element BCE with logits, stable log-sum-exp formulation."""
    z = np.asarray(z, dtype=FEATURE_DTYPE)
    y = np.asarray(y, dtype=FEATURE_DTYPE)
    return np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))


# ---------------------------------------------------------------------------
# Training-input normalization with structured whole-step errors
# ---------------------------------------------------------------------------

def _as_label(value: Any, workpiece_id: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        label = value
    elif isinstance(value, float) and math.isfinite(value) and float(value).is_integer():
        label = int(value)
    elif isinstance(value, str) and value.strip() in ("0", "1"):
        label = int(value.strip())
    else:
        raise BatchRejected(
            "LABEL_VALUE_INVALID",
            f"工件 {workpiece_id} 的标签必须是 0 或 1，收到 {value!r}",
            {"workpiece_id": workpiece_id, "value": value},
        )
    if label not in (0, 1):
        raise BatchRejected(
            "LABEL_VALUE_INVALID",
            f"工件 {workpiece_id} 的标签必须是 0 或 1，收到 {label}",
            {"workpiece_id": workpiece_id, "value": label},
        )
    return label


def normalize_labels(raw: Any, workpiece_order: list[str]) -> dict[str, int]:
    """Accept ``{wp: 0|1}`` or ``[{workpiece_id, label}]`` and require every
    workpiece that appears in crops to carry a label."""
    if raw is None:
        raise BatchRejected(
            "LABELS_REQUIRED",
            "训练请求必须包含 labels：每件工件一个 0/1 标签"
            "（对象 {workpiece_id: 0|1} 或列表 [{workpiece_id, label}]）；整步退回",
        )

    mapping: dict[str, Any] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            mapping[str(key)] = value
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                raise BatchRejected(
                    "BAD_LABELS",
                    "labels 列表的每一项必须是 {workpiece_id, label} 对象",
                    {"item": item},
                )
            wid = item.get("workpiece_id", item.get("id", item.get("workpiece")))
            lab = item.get("label", item.get("y", item.get("target")))
            if wid is None:
                raise BatchRejected(
                    "BAD_LABELS",
                    f"标签项缺少 workpiece_id: {item!r}",
                    {"item": item},
                )
            mapping[str(wid)] = lab
    else:
        raise BatchRejected(
            "BAD_LABELS",
            "labels 必须是 {workpiece_id: 0|1} 对象或 "
            "[{workpiece_id, label}] 列表",
            {"type": type(raw).__name__},
        )

    labels: dict[str, int] = {}
    first_error: BatchRejected | None = None
    for wp in workpiece_order:
        if wp not in mapping:
            continue
        try:
            labels[wp] = _as_label(mapping[wp], wp)
        except BatchRejected as exc:
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error

    missing = [wp for wp in workpiece_order if wp not in labels]
    if missing:
        raise BatchRejected(
            "LABEL_MISSING",
            f"工件 {missing} 缺少 0/1 标签；按题意整步退回，不产生新参数",
            {"missing_workpiece_ids": missing,
             "known_label_ids": sorted(mapping.keys())},
        )
    return labels


def normalize_weight_vector(raw: Any, dim: int) -> np.ndarray:
    if raw is None:
        raise BatchRejected(
            "WEIGHTS_REQUIRED",
            f"训练请求必须包含线性分类头初始权重 weights：长度 {dim} 的浮点列表"
            "（= 3*crop_height*crop_width，展平 RGB）",
            {"expected_dim": dim},
        )
    if not isinstance(raw, (list, tuple)):
        raise BatchRejected(
            "WEIGHTS_INVALID",
            "weights 必须是浮点列表（展平的线性头权重）",
            {"type": type(raw).__name__, "expected_dim": dim},
        )
    try:
        w = np.asarray(raw, dtype=FEATURE_DTYPE)
    except (TypeError, ValueError) as exc:
        raise BatchRejected(
            "WEIGHTS_INVALID", f"weights 包含无法解析为 float64 的元素: {exc}",
            {"expected_dim": dim},
        ) from exc
    if w.shape != (dim,):
        raise BatchRejected(
            "WEIGHTS_SHAPE_MISMATCH",
            f"初始权重长度 {w.shape[0]} 与展平 RGB 维度 {dim} "
            f"(3*H*W={dim}) 不一致；整步退回",
            {"expected_dim": dim, "actual_len": int(w.shape[0])},
        )
    if not np.all(np.isfinite(w)):
        raise BatchRejected(
            "WEIGHTS_INVALID", "初始权重必须全部为有限值（不能含 NaN/Inf）",
            {"expected_dim": dim},
        )
    return w


def normalize_scalar(raw: Any, name: str, *, default: float | None = None,
                     required: bool = False, nonneg: bool = False) -> float:
    if raw is None:
        if required:
            raise BatchRejected(
                f"{name.upper()}_REQUIRED",
                f"训练请求必须包含 {name}",
            )
        return float(default)  # type: ignore[arg-type]
    if isinstance(raw, bool):
        value = float(int(raw))
    elif isinstance(raw, (int, float)):
        value = float(raw)
    elif isinstance(raw, str):
        try:
            value = float(raw.strip())
        except ValueError as exc:
            raise BatchRejected(
                f"{name.upper()}_INVALID", f"{name} 不是合法数值: {raw!r}"
            ) from exc
    else:
        raise BatchRejected(
            f"{name.upper()}_INVALID", f"{name} 必须是标量数值，收到 {raw!r}"
        )
    if not math.isfinite(value):
        raise BatchRejected(
            f"{name.upper()}_INVALID", f"{name} 必须是有限值，收到 {raw!r}"
        )
    if nonneg and value < 0.0:
        raise BatchRejected(
            f"{name.upper()}_INVALID", f"{name} 必须 >= 0，收到 {value}"
        )
    return value


def normalize_k(raw: Any, n_crops: int) -> int:
    if raw is None:
        return n_crops  # single micro-batch when K is omitted
    if isinstance(raw, bool):
        k = int(raw)
    elif isinstance(raw, int):
        k = raw
    elif isinstance(raw, float) and math.isfinite(raw) and float(raw).is_integer():
        k = int(raw)
    elif isinstance(raw, str) and raw.strip().lstrip("+").isdigit():
        k = int(raw.strip())
    else:
        raise BatchRejected(
            "K_INVALID", f"微批上限 K 必须是正整数，收到 {raw!r}",
        )
    if k < 1:
        raise BatchRejected(
            "K_INVALID", f"微批上限 K 必须 >= 1，收到 {k}",
        )
    return k


# ---------------------------------------------------------------------------
# Core execution (no HTTP/Pydantic dependency; reused by the parity tool and
# pytest with plain Python/NumPy inputs)
# ---------------------------------------------------------------------------

def execute_training_step(
    frames: list[PlaneFrame],
    crop_refs: list[tuple[int, int, int, int, int]],
    crop_workpiece_ids: list[str],
    labels: dict[str, int],
    w0: np.ndarray,
    b0: float,
    lr: float,
    k: int,
    tmp_root: str | Path | None = TRAIN_TMP_ROOT,
) -> dict[str, Any]:
    """Run the full selection + micro-batched SGD step.

    Returns a dict with loss, new parameters (float64 arrays/float),
    per-workpiece selections and the recorded memory/conversion/temp metrics.
    Raises :class:`BatchRejected` for the atomic rollback cases.
    """
    t_start = time.perf_counter()
    n_crops = len(crop_refs)
    if n_crops == 0:
        raise BatchRejected("EMPTY_CROPS", "crops 不能为空")
    cw = crop_refs[0][3]
    ch = crop_refs[0][4]
    dim = 3 * ch * cw
    w0 = np.asarray(w0, dtype=FEATURE_DTYPE).reshape(-1)
    if w0.shape[0] != dim:
        raise BatchRejected(
            "WEIGHTS_SHAPE_MISMATCH",
            f"权重维度 {w0.shape[0]} != 3*H*W={dim}",
            {"expected_dim": dim, "actual_len": int(w0.shape[0])},
        )

    # Workpiece order = first appearance in the request crops.
    wp_order: list[str] = []
    wp_pos: dict[str, int] = {}
    for wp in crop_workpiece_ids:
        if wp not in wp_pos:
            wp_pos[wp] = len(wp_order)
            wp_order.append(wp)
    n_wp = len(wp_order)
    y_vec = np.array([float(labels[wp]) for wp in wp_order], dtype=FEATURE_DTYPE)

    # Geometry-only validity ("整窗越界不计") before any conversion / temp IO.
    valid_indices: list[list[int]] = [[] for _ in range(n_wp)]
    crop_valid = [False] * n_crops
    for j, (fi, x, y, w, h) in enumerate(crop_refs):
        frame = frames[fi]
        outside = window_fully_outside(x, y, w, h, frame.width, frame.height)
        crop_valid[j] = not outside
        if not outside:
            valid_indices[wp_pos[crop_workpiece_ids[j]]].append(j)

    no_view = [wp_order[i] for i in range(n_wp) if not valid_indices[i]]
    if no_view:
        raise BatchRejected(
            "NO_VALID_VIEW",
            f"有标签工件 {no_view} 的全部裁窗均整窗越界（与帧矩形无交集）；"
            "按题意整步退回，不转换、不写临时文件、不给新参数",
            {
                "workpiece_ids": no_view,
                "valid_crop_indices": {
                    wp: valid_indices[i] for i, wp in enumerate(wp_order)
                },
            },
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="nv12-train-", dir=tmp_root))
    resident_peak_bytes = 0
    temp_peak_bytes = 0
    conversion_count = 0
    microbatch_sizes: list[int] = []
    best_score = np.full(n_wp, -np.inf, dtype=FEATURE_DTYPE)
    best_crop = np.full(n_wp, -1, dtype=np.int64)

    def _temp_dir_bytes() -> int:
        return sum(
            p.stat().st_size for p in tmp_dir.iterdir() if p.is_file()
        )

    try:
        # ---- Stage A: micro-batched conversion + scoring + spill ----------
        for start in range(0, n_crops, k):
            batch_idx = list(range(start, min(start + k, n_crops)))
            b = len(batch_idx)
            microbatch_sizes.append(b)

            # One resident block of at most K converted crop vectors.
            batch = np.empty((b, dim), dtype=FEATURE_DTYPE)
            for t, j in enumerate(batch_idx):
                fi, x, y, w, h = crop_refs[j]
                convert_crop_f64_into(frames[fi], x, y, w, h, batch[t])
                conversion_count += 1
            resident_peak_bytes = max(resident_peak_bytes, int(batch.nbytes))

            # Scores against the INITIAL head, float64.
            logits = batch @ w0 + b0

            for t, j in enumerate(batch_idx):
                if not crop_valid[j]:
                    continue
                pi = wp_pos[crop_workpiece_ids[j]]
                score = float(logits[t])
                # Request order is ascending j and replacement is strict, so
                # an exact tie keeps the earliest window in the request.
                if score > best_score[pi]:
                    best_score[pi] = score
                    best_crop[pi] = j

            # Spill the micro-batch pixels as raw little-endian? native f8
            # (the deployment target is x86_64 Linux; round-trip is exact).
            for t, j in enumerate(batch_idx):
                (tmp_dir / f"crop-{j:06d}.f64").write_bytes(
                    batch[t].tobytes()
                )

            del batch
            temp_peak_bytes = max(temp_peak_bytes, _temp_dir_bytes())

        selected = [int(best_crop[i]) for i in range(n_wp)]
        if any(j < 0 for j in selected):  # defensive; NO_VALID_VIEW above
            raise BatchRejected(
                "NO_VALID_VIEW",
                "存在没有任何有效视角的工件；整步退回",
                {"selected": selected},
            )

        # ---- Stage B: selected-view gradients in K-sized groups -----------
        grad_w = np.zeros(dim, dtype=FEATURE_DTYPE)
        grad_b = 0.0
        bce_per_wp = np.zeros(n_wp, dtype=FEATURE_DTYPE)

        for g0 in range(0, n_wp, k):
            pis = list(range(g0, min(g0 + k, n_wp)))
            group = np.empty((len(pis), dim), dtype=FEATURE_DTYPE)
            for t, pi in enumerate(pis):
                j = selected[pi]
                group[t] = np.frombuffer(
                    (tmp_dir / f"crop-{j:06d}.f64").read_bytes(),
                    dtype=FEATURE_DTYPE,
                )
            resident_peak_bytes = max(resident_peak_bytes, int(group.nbytes))

            z = group @ w0 + b0
            err = stable_sigmoid(z) - y_vec[pis]
            bce_per_wp[pis] = stable_bce(z, y_vec[pis])
            # Equal weight per workpiece: sum of per-workpiece outer products,
            # accumulated across groups, then divided by n_wp once.
            grad_w += err @ group
            grad_b += float(err.sum())
            del group

        loss = float(bce_per_wp.sum() / n_wp)
        grad_w_mean = grad_w / n_wp
        grad_b_mean = grad_b / n_wp
        w_new = w0 - lr * grad_w_mean
        b_new = float(b0 - lr * grad_b_mean)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        temp_file_count = len(list(tmp_dir.iterdir()))

        selections = [
            {
                "workpiece_id": wp_order[i],
                "label": int(labels[wp_order[i]]),
                "crop_index": selected[i],
                "score": float(best_score[i]),
                "valid_crop_indices": list(valid_indices[i]),
            }
            for i in range(n_wp)
        ]
        metrics = {
            "micro_batch_k": k,
            "total_crops": n_crops,
            "total_workpieces": n_wp,
            "crop_shape": [ch, cw],
            "feature_dim": dim,
            "microbatch_count": len(microbatch_sizes),
            "microbatch_sizes": microbatch_sizes,
            "conversion_count": conversion_count,
            "crop_resident_peak_bytes": int(resident_peak_bytes),
            "temp_file_peak_bytes": int(temp_peak_bytes),
            "temp_file_count": int(temp_file_count),
            "temp_dir": str(tmp_dir),
            "elapsed_ms": float(elapsed_ms),
        }
        return {
            "loss": loss,
            "w_new": w_new,
            "b_new": b_new,
            "grad_bias": float(grad_b_mean),
            "w0": w0,
            "b0": float(b0),
            "lr": lr,
            "wp_order": wp_order,
            "labels": dict(labels),
            "selections": selections,
            "selected_crop_indices": selected,
            "metrics": metrics,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Pydantic adapter used by the FastAPI route
# ---------------------------------------------------------------------------

def process_train_step(req: TrainStepRequest) -> TrainStepResponse:
    frames, crop_refs, crop_w, crop_h = validate_frames_crops(req)
    crop_wp_ids = [c.workpiece_id for c in req.crops]

    wp_order: list[str] = []
    seen: set[str] = set()
    for wp in crop_wp_ids:
        if wp not in seen:
            seen.add(wp)
            wp_order.append(wp)

    labels = normalize_labels(req.labels, wp_order)
    dim = 3 * crop_h * crop_w
    w0 = normalize_weight_vector(req.weights, dim)
    b0 = normalize_scalar(req.bias, "bias", default=0.0)
    lr = normalize_scalar(req.learning_rate, "learning_rate", required=True,
                          nonneg=True)
    k = normalize_k(req.micro_batch_k, len(req.crops))

    result = execute_training_step(
        frames=frames,
        crop_refs=crop_refs,
        crop_workpiece_ids=crop_wp_ids,
        labels=labels,
        w0=w0,
        b0=b0,
        lr=lr,
        k=k,
    )

    metrics = result["metrics"]
    selected_views = [
        SelectedViewOut(
            workpiece_id=sel["workpiece_id"],
            label=sel["label"],
            crop_index=sel["crop_index"],
            crop_index_1based=sel["crop_index"] + 1,
            score=sel["score"],
            valid_crop_indices=sel["valid_crop_indices"],
            num_valid_views=len(sel["valid_crop_indices"]),
        )
        for sel in result["selections"]
    ]
    metrics_out = TrainMetricsOut(
        precision="float64",
        micro_batch_k=metrics["micro_batch_k"],
        total_crops=metrics["total_crops"],
        total_workpieces=metrics["total_workpieces"],
        crop_shape=metrics["crop_shape"],
        feature_dim=metrics["feature_dim"],
        microbatch_count=metrics["microbatch_count"],
        microbatch_sizes=metrics["microbatch_sizes"],
        conversion_count=metrics["conversion_count"],
        crop_resident_peak_bytes=metrics["crop_resident_peak_bytes"],
        crop_resident_peak_mib=round(
            metrics["crop_resident_peak_bytes"] / (1024 * 1024), 6
        ),
        temp_file_peak_bytes=metrics["temp_file_peak_bytes"],
        temp_file_peak_mib=round(
            metrics["temp_file_peak_bytes"] / (1024 * 1024), 6
        ),
        temp_file_count=metrics["temp_file_count"],
        temp_dir=metrics["temp_dir"],
        elapsed_ms=round(metrics["elapsed_ms"], 4),
    )

    return TrainStepResponse(
        loss=result["loss"],
        labels=result["labels"],
        workpiece_ids=result["wp_order"],
        selected_crop_indices=result["selected_crop_indices"],
        selected_views=selected_views,
        weights=[float(v) for v in result["w_new"]],
        bias=float(result["b_new"]),
        initial_bias=result["b0"],
        learning_rate=result["lr"],
        gradient_bias=result["grad_bias"],
        metrics=metrics_out,
    )
