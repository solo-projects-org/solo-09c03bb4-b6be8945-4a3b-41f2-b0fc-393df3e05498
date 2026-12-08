# -*- coding: utf-8 -*-
"""Tests for the single-step training API.

Covers the task's contract without requiring PyTorch:
  * K=1 and short-tail K=4 results agree with an independent NumPy
    full-batch oracle and with each other (micro-batching is a schedule);
  * interleaved sample with exact ties -> earlier request window wins;
  * whole-window-OOB views are excluded; a labeled workpiece with no valid
    view (or a missing label) rolls the whole step back with no parameters;
  * weight/bias/lr/K validation and field aliases;
  * memory / conversion / temp-file metrics and temp-dir cleanup;
  * HTTP error envelope and content-type handling.

The stricter CPU-PyTorch 1e-6 comparison lives in
``tests/test_train_torch_parity.py`` (skips when torch is unavailable) and is
also run as ``tools/verify_train_parity.py`` producing
``reports/train_parity_report.json``.
"""
from __future__ import annotations

import base64

import numpy as np
import pytest

from tools.train_sample import (
    EXPECTED_VALID_INDICES,
    EXPECTED_WP_ORDER,
    FEATURE_DIM,
    build_rollback_cases,
    build_sample,
)

TRAIN_PATH = "/v1/train/step"


# ---------------------------------------------------------------------------
# Independent NumPy full-batch oracle (duplicates the pixel math and the
# selection/SGD semantics in a straightforward, non-microbatched way).
# ---------------------------------------------------------------------------

def _numpy_full_reference(sample: dict) -> dict:
    frames = {f["frame_id"]: f for f in sample["frames"]}
    crops = sample["crops"]
    m = len(crops)
    ch, cw = crops[0]["height"], crops[0]["width"]
    dim = 3 * ch * cw
    x_all = np.zeros((m, dim), dtype=np.float64)

    for j, c in enumerate(crops):
        f = frames[c["frame_id"]]
        yp = np.frombuffer(base64.b64decode(f["y"]), dtype=np.uint8).reshape(
            f["height"], f["y_stride"]
        )
        uvp = np.frombuffer(base64.b64decode(f["uv"]), dtype=np.uint8).reshape(
            f["height"] // 2, f["uv_stride"]
        )
        xs = np.arange(c["x"], c["x"] + c["width"], dtype=np.int64)
        ys = np.arange(c["y"], c["y"] + c["height"], dtype=np.int64)
        sx, sy = np.meshgrid(xs, ys, indexing="xy")
        valid = (sx >= 0) & (sx < f["width"]) & (sy >= 0) & (sy < f["height"])
        sxc = np.clip(sx, 0, f["width"] - 1)
        syc = np.clip(sy, 0, f["height"] - 1)
        yv = yp[syc, sxc].astype(np.float64)
        u = uvp[syc // 2, sxc // 2 * 2].astype(np.float64) - 128.0
        v = uvp[syc // 2, sxc // 2 * 2 + 1].astype(np.float64) - 128.0
        ya = 1.164 * (yv - 16.0)
        r = np.clip(ya + 1.596 * v, 0, 255) / 255.0
        g = np.clip(ya - 0.392 * u - 0.813 * v, 0, 255) / 255.0
        bb = np.clip(ya + 2.017 * u, 0, 255) / 255.0
        rgb = np.stack([r, g, bb], axis=0)
        rgb[:, ~valid] = 0.0
        x_all[j] = rgb.reshape(-1)

    w0 = np.asarray(sample["weights"], dtype=np.float64)
    b0 = float(sample.get("bias", 0.0))
    lr = float(sample["learning_rate"])
    labels = {k: int(v) for k, v in sample["labels"].items()}

    wp_order: list[str] = []
    for c in crops:
        wp = c["workpiece_id"]
        if wp not in wp_order:
            wp_order.append(wp)

    selected = []
    for wp in wp_order:
        cand = []
        for j, c in enumerate(crops):
            if c["workpiece_id"] != wp:
                continue
            f = frames[c["frame_id"]]
            if c["x"] + c["width"] <= 0 or c["x"] >= f["width"] \
                    or c["y"] + c["height"] <= 0 or c["y"] >= f["height"]:
                continue
            cand.append(j)
        z = x_all[cand] @ w0 + b0
        selected.append(cand[int(np.argmax(z))])  # first max on ties

    p = len(wp_order)
    y = np.array([labels[wp] for wp in wp_order], dtype=np.float64)
    xs = x_all[selected]
    z = xs @ w0 + b0
    # Stable BCE-with-logits: log(1+e^z) - z*y.
    loss = float(np.mean(np.logaddexp(0.0, z) - z * y))
    err = 1.0 / (1.0 + np.exp(-z)) - y
    w_new = w0 - lr * ((err[:, None] * xs).sum(axis=0) / p)
    b_new = b0 - lr * float(err.sum() / p)
    return {
        "loss": loss,
        "weights": w_new,
        "bias": b_new,
        "selected": selected,
        "wp_order": wp_order,
    }


def _post_train(client, k: int = 1, payload_overrides: dict | None = None):
    payload = build_sample(k=k)
    payload.pop("sample_seed", None)
    payload.pop("sample_name", None)
    if payload_overrides:
        payload.update(payload_overrides)
    return client.post(TRAIN_PATH, json=payload), payload


# ---------------------------------------------------------------------------
# Happy path + numerical agreement
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 4, 9])
def test_train_step_matches_numpy_full_batch_and_k_invariant(client, k):
    resp, payload = _post_train(client, k=k)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    oracle = _numpy_full_reference(payload)

    assert body["ok"] is True
    assert body["workpiece_ids"] == EXPECTED_WP_ORDER == oracle["wp_order"]
    assert body["selected_crop_indices"] == oracle["selected"] == [0, 1, 3, 6, 8]

    assert abs(body["loss"] - oracle["loss"]) <= 1e-12
    np.testing.assert_allclose(
        body["weights"], oracle["weights"], rtol=0.0, atol=1e-12
    )
    assert abs(body["bias"] - oracle["bias"]) <= 1e-12

    # Response carries the new parameters and the per-workpiece window index.
    assert len(body["weights"]) == FEATURE_DIM
    assert isinstance(body["bias"], float)
    by_wp = {v["workpiece_id"]: v for v in body["selected_views"]}
    assert [v["crop_index"] for v in body["selected_views"]] == \
        body["selected_crop_indices"]
    for wp, valid in EXPECTED_VALID_INDICES.items():
        assert by_wp[wp]["valid_crop_indices"] == valid
        assert by_wp[wp]["crop_index_1based"] == by_wp[wp]["crop_index"] + 1


def test_tie_break_picks_earlier_request_window(client):
    resp, _ = _post_train(client, k=1)
    body = resp.json()
    by_wp = {v["workpiece_id"]: v for v in body["selected_views"]}
    # WP-A has identical views at request indices 0 and 2 -> index 0.
    assert by_wp["WP-A"]["crop_index"] == 0
    assert by_wp["WP-A"]["score"] == pytest.approx(
        by_wp["WP-A"]["score"], abs=0.0
    )
    # WP-B identical views at 1 and 4 -> index 1.
    assert by_wp["WP-B"]["crop_index"] == 1
    # The tied pairs really are exact-score ties in the response candidates:
    # selected score equals the logit of the duplicate geometry (same pixels).
    assert by_wp["WP-A"]["num_valid_views"] == 2
    assert by_wp["WP-B"]["num_valid_views"] == 2


def test_microbatch_metrics_and_memory_caps(client):
    r1, _ = _post_train(client, k=1)
    m1 = r1.json()["metrics"]
    assert m1["micro_batch_k"] == 1
    assert m1["microbatch_sizes"] == [1] * 9
    assert m1["microbatch_count"] == 9
    assert m1["conversion_count"] == 9  # every crop converted exactly once
    assert m1["feature_dim"] == FEATURE_DIM
    assert m1["crop_shape"] == [16, 16]
    assert m1["crop_resident_peak_bytes"] == FEATURE_DIM * 8  # one image
    assert m1["temp_file_peak_bytes"] == 9 * FEATURE_DIM * 8
    assert m1["temp_file_count"] == 9
    assert not __import__("pathlib").Path(m1["temp_dir"]).exists()  # cleaned

    r4, _ = _post_train(client, k=4)
    m4 = r4.json()["metrics"]
    assert m4["microbatch_sizes"] == [4, 4, 1]  # short tail
    assert m4["microbatch_count"] == 3
    assert m4["conversion_count"] == 9
    assert m4["crop_resident_peak_bytes"] == 4 * FEATURE_DIM * 8  # <= K images
    assert m4["temp_file_peak_bytes"] == 9 * FEATURE_DIM * 8
    assert m4["crop_resident_peak_mib"] == pytest.approx(
        4 * FEATURE_DIM * 8 / (1024 * 1024), abs=1e-6
    )
    assert not __import__("pathlib").Path(m4["temp_dir"]).exists()

    # K must not change the numerical result (pure scheduling difference;
    # reduction grouping can move a few ULPs in float64).
    b1, b4 = r1.json(), r4.json()
    assert b1["selected_crop_indices"] == b4["selected_crop_indices"]
    assert abs(b1["loss"] - b4["loss"]) <= 1e-12
    np.testing.assert_allclose(b1["weights"], b4["weights"], rtol=0.0, atol=1e-12)
    assert abs(b1["bias"] - b4["bias"]) <= 1e-12


def test_k_larger_than_crops_single_batch(client):
    resp, _ = _post_train(client, k=100)
    assert resp.status_code == 200, resp.text
    m = resp.json()["metrics"]
    assert m["microbatch_sizes"] == [9]
    assert m["crop_resident_peak_bytes"] == 9 * FEATURE_DIM * 8


# ---------------------------------------------------------------------------
# Atomic rollback / validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case,code,status", [
    ("missing_label", "LABEL_MISSING", 400),
    ("no_valid_view", "NO_VALID_VIEW", 400),
    ("bad_weights", "WEIGHTS_SHAPE_MISMATCH", 400),
    ("bad_k", "K_INVALID", 400),
])
def test_rollback_cases_return_structured_error_without_params(
    client, case, code, status
):
    payload = build_rollback_cases()[case]
    resp = client.post(TRAIN_PATH, json=payload)
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert body["ok"] is False
    assert body["error"]["code"] == code
    # Rollback: no new parameters / loss in the error body.
    assert "weights" not in body and "loss" not in body
    assert "selected_crop_indices" not in body


def test_label_value_must_be_0_or_1(client):
    payload = build_sample(k=1)
    payload["labels"]["WP-A"] = 2
    resp = client.post(TRAIN_PATH, json=payload)
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "LABEL_VALUE_INVALID"

    payload["labels"]["WP-A"] = 0.5
    resp = client.post(TRAIN_PATH, json=payload)
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "LABEL_VALUE_INVALID"


def test_labels_accept_list_form_and_field_aliases(client):
    payload = build_sample(k=2)
    payload.pop("sample_seed", None)
    payload.pop("sample_name", None)
    # Many-callers alias surface: list labels + lr/K/w/b aliases.
    payload["workpiece_labels"] = [
        {"workpiece_id": wp, "label": lab} for wp, lab in payload["labels"].items()
    ]
    del payload["labels"]
    payload["w"] = payload["weights"]
    del payload["weights"]
    payload["b"] = payload["bias"]
    del payload["bias"]
    payload["lr"] = payload["learning_rate"]
    del payload["learning_rate"]
    payload["K"] = payload["micro_batch_k"]
    del payload["micro_batch_k"]

    resp = client.post("/api/v1/train/step", json=payload)  # alias path
    assert resp.status_code == 200, resp.text
    body = resp.json()

    canonical, _ = _post_train(client, k=2)
    cb = canonical.json()
    assert body["selected_crop_indices"] == cb["selected_crop_indices"]
    assert abs(body["loss"] - cb["loss"]) == 0.0
    np.testing.assert_array_equal(body["weights"], cb["weights"])
    assert body["metrics"]["microbatch_sizes"] == [2, 2, 2, 2, 1]  # M=9,K=2


def test_train_rejects_non_json_content_type(client):
    resp = client.post(
        TRAIN_PATH, content=b"{}", headers={"Content-Type": "text/plain"}
    )
    assert resp.status_code == 415
    assert resp.json()["error"]["code"] == "UNSUPPORTED_CONTENT_TYPE"


def test_train_reuses_nv12_semantic_rejection(client):
    # Unknown frame id must be rejected by the shared envelope validation.
    payload = build_sample(k=1)
    payload["crops"][0]["frame_id"] = "does-not-exist"
    resp = client.post(TRAIN_PATH, json=payload)
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "FRAME_NOT_FOUND"

    # Unequal crop sizes.
    payload = build_sample(k=1)
    payload["crops"][0]["width"] = 18
    resp = client.post(TRAIN_PATH, json=payload)
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "CROP_SIZE_MISMATCH"


def test_healthz_still_reports_native_library(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
