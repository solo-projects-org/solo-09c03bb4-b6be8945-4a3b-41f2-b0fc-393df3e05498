"""Request/response schemas for the NV12 batch crop API.

Transport note: ``FrameIn.y`` / ``FrameIn.uv`` are raw NV12 plane bytes.
Over JSON they are carried as standard base64 strings (Pydantic encodes and
decodes ``bytes`` as base64). The multipart endpoint instead uploads the same
raw planes as file parts plus a JSON ``meta`` field.
"""
from __future__ import annotations

import base64
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


def _decode_plane_bytes(value: object) -> bytes:
    """Accept either a standard base64 string (JSON transport) or raw bytes
    (multipart file parts already read into memory)."""
    if isinstance(value, str):
        text = "".join(value.split())
        text += "=" * (-len(text) % 4)  # tolerate missing padding
        try:
            return base64.b64decode(text, validate=True)
        except Exception as exc:  # binascii.Error / ValueError
            raise ValueError(f"NV12 平面字段不是合法 base64: {exc}") from exc
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    raise ValueError("NV12 平面字段必须是 base64 字符串或原始字节")


class FrameIn(BaseModel):
    frame_id: str = Field(min_length=1, max_length=128, description="带帧号 (unique)")
    width: int = Field(gt=0, description="帧宽，必须为偶数")
    height: int = Field(gt=0, description="帧高，必须为偶数")
    y_stride: int = Field(gt=0, description="Y 平面每行字节步长 (>= width)")
    uv_stride: int = Field(gt=0, description="UV 平面每行字节步长 (>= width)")
    y: bytes = Field(description="Y 平面原始字节，长度须等于 height*y_stride")
    uv: bytes = Field(description="UV 平面原始字节，长度须等于 (height/2)*uv_stride")

    @field_validator("y", "uv", mode="before")
    @classmethod
    def _decode_plane(cls, value: object) -> bytes:
        return _decode_plane_bytes(value)


class CropIn(BaseModel):
    frame_id: str = Field(min_length=1, max_length=128, description="裁窗所属帧号")
    workpiece_id: str = Field(min_length=1, max_length=128, description="工件号，随结果按序回传")
    x: int = Field(description="裁窗左上角 x（原帧坐标，允许奇数/越界）")
    y: int = Field(description="裁窗左上角 y（原帧坐标，允许奇数/越界）")
    width: int = Field(gt=0, description="裁窗宽；同一批所有裁窗必须等大")
    height: int = Field(gt=0, description="裁窗高；同一批所有裁窗必须等大")


class BatchRequest(BaseModel):
    frames: list[FrameIn] = Field(min_length=1)
    crops: list[CropIn] = Field(min_length=1)


class BatchResponse(BaseModel):
    ok: bool = True
    batch_size: int
    channels: int = 3
    layout: str = "NCHW"
    color_order: str = "RGB"
    dtype: str = "float32"
    crop_shape: list[int] = Field(description="[height, width] of each crop")
    tensor_shape: list[int] = Field(description="[N, 3, H, W]")
    workpiece_ids: list[str] = Field(
        description="工件号，顺序与 tensor 第 0 维（裁窗请求顺序）一致"
    )
    tensor_b64: str = Field(description="base64 编码的原始 float32 小端 NCHW 张量字节")
    tensor_bytes: int
    native_ms: float = Field(description="C++ 融合内核调用本身的墙钟耗时（毫秒，不含 HTTP/Base64/封送）")
    conversion: str = (
        "BT.601 limited-range; clamp RGB to [0,255]; divide by 255; "
        "out-of-frame pixels are exactly 0"
    )


# ---------------------------------------------------------------------------
# Single-step training API (view selection + one float64 SGD step)
# ---------------------------------------------------------------------------

class TrainStepRequest(BaseModel):
    """Same NV12 JSON envelope as ``BatchRequest`` plus the training inputs.

    The training-specific fields are accepted under several common names so
    the endpoint is tolerant of callers that use ``lr``/``K``/``w`` etc.
    Semantic validation (missing labels, bad weight length, no valid view,
    ...) happens in :mod:`app.training` and raises the unified
    ``BatchRejected`` error envelope (HTTP 400, whole step rolled back).
    """

    frames: list[FrameIn] = Field(min_length=1)
    crops: list[CropIn] = Field(min_length=1)

    # Raw on purpose: app.training.normalize_* produces structured 400 errors
    # for bad labels/weights/hyper-parameters instead of Pydantic 422s.
    labels: Any = Field(
        default=None,
        description="每件工件的 0/1 标签：{workpiece_id: 0|1} 或 "
                    "[{workpiece_id, label}]（也接受 workpiece_labels/y）",
    )
    weights: Any = Field(
        default=None,
        description="线性分类头初始权重，展平 RGB 裁片向量，长度 3*H*W，float64 语义",
    )
    bias: Any = Field(default=None, description="线性头初始偏置（标量，默认 0）")
    learning_rate: Any = Field(default=None, description="SGD 学习率（也接受 lr/eta）")
    micro_batch_k: Any = Field(
        default=None,
        description="微批上限 K：一次最多转换 K 个裁窗；缺省取裁窗总数（单微批）",
    )

    @model_validator(mode="before")
    @classmethod
    def _accept_field_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        def first_present(*names: str) -> Any:
            for name in names:
                if name in data and data[name] is not None:
                    return data[name]
            return None

        normalized = dict(data)
        if normalized.get("labels") is None:
            normalized["labels"] = first_present(
                "labels", "workpiece_labels", "label_map", "y_labels", "y"
            )
        if normalized.get("weights") is None:
            normalized["weights"] = first_present(
                "weights", "weight", "initial_weights", "head_weights",
                "linear_weights", "w", "W",
            )
        if normalized.get("bias") is None:
            normalized["bias"] = first_present("bias", "bias0", "intercept", "b", "B")
        if normalized.get("learning_rate") is None:
            normalized["learning_rate"] = first_present(
                "learning_rate", "lr", "eta", "learn_rate"
            )
        if normalized.get("micro_batch_k") is None:
            normalized["micro_batch_k"] = first_present(
                "micro_batch_k", "microbatch_k", "micro_batch_size",
                "batch_k", "k", "K",
            )
        return normalized


class SelectedViewOut(BaseModel):
    workpiece_id: str
    label: int
    crop_index: int = Field(
        description="选中视角在请求 crops 中的 0-based 序号（同分取最前者）"
    )
    crop_index_1based: int
    score: float = Field(description="初始线性头在该选中窗上的 logit（float64）")
    valid_crop_indices: list[int] = Field(
        description="该工件全部有效（非整窗越界）裁窗的 0-based 序号，按请求顺序"
    )
    num_valid_views: int


class TrainMetricsOut(BaseModel):
    precision: str = "float64"
    micro_batch_k: int
    total_crops: int
    total_workpieces: int
    crop_shape: list[int] = Field(description="[height, width] 等大裁窗")
    feature_dim: int = Field(description="3*H*W 展平 RGB 维度")
    microbatch_count: int = Field(description="转换微批数 = ceil(total_crops / K)")
    microbatch_sizes: list[int] = Field(
        description="每个转换微批的窗数；最后一个即短尾批（如 K=4, M=9 -> [4,4,1]）"
    )
    conversion_count: int = Field(description="裁窗转换总数（每个裁窗恰好转换一次）")
    crop_resident_peak_bytes: int = Field(
        description="驻留的训练裁片像素缓冲峰值字节数（微批块/回填选中块，<= K 张）"
    )
    crop_resident_peak_mib: float
    temp_file_peak_bytes: int = Field(
        description="临时目录中已落盘裁片文件的峰值总字节数（原始 float64 向量）"
    )
    temp_file_peak_mib: float
    temp_file_count: int = Field(description="峰值时刻临时裁片文件数（= 裁窗总数）")
    temp_dir: str = Field(description="本次请求使用的临时目录（请求结束后已删除）")
    elapsed_ms: float = Field(description="训练步核心墙钟耗时（毫秒）")


class TrainStepResponse(BaseModel):
    ok: bool = True
    endpoint: str = "single-step-view-selection-linear-sgd"
    loss: float = Field(
        description="按工件等权的二元交叉熵（选中视角、初始头计算、float64 稳定公式）"
    )
    loss_reduction: str = "mean over workpieces (equal workpiece weight)"
    labels: dict[str, int]
    workpiece_ids: list[str] = Field(
        description="工件顺序：按其在请求 crops 中首次出现的顺序"
    )
    selected_crop_indices: list[int] = Field(
        description="每件选中窗的 0-based 请求序号，与 workpiece_ids 对齐"
    )
    selected_views: list[SelectedViewOut]
    weights: list[float] = Field(description="一次 float64 SGD 后的新权重 W'")
    bias: float = Field(description="一次 float64 SGD 后的新偏置 b'")
    initial_bias: float
    learning_rate: float
    gradient_bias: float = Field(description="按工件等权的偏置梯度（float64）")
    metrics: TrainMetricsOut
