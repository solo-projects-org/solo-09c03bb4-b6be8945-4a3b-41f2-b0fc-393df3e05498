# -*- coding: utf-8 -*-
"""Required CPU-PyTorch full-batch parity for the training step.

Runs the interleaved/tie/OOB sample for K=1 and the short-tail K=4 config
through :func:`app.training.process_train_step` and compares loss and every
new parameter against ``tools.torch_ref`` (eager CPU PyTorch float64
full-batch). The task's acceptance bound is 1e-6 absolute per item.

Skipped automatically when PyTorch is not installed (the service and the
rest of the suite do not depend on torch). The standalone evidence run is
``python tools/verify_train_parity.py`` -> ``reports/train_parity_report.json``.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # noqa: F841

from app.schemas import TrainStepRequest  # noqa: E402
from app.training import process_train_step  # noqa: E402
from tools.train_sample import build_sample  # noqa: E402
from tools.torch_ref import torch_full_batch_reference  # noqa: E402

ABS_TOL = 1e-6


@pytest.mark.parametrize("k", [1, 4])
def test_train_step_matches_cpu_pytorch_full_batch(k):
    sample = build_sample(k=k)
    oracle = torch_full_batch_reference(sample)
    resp = process_train_step(TrainStepRequest.model_validate(sample))

    assert abs(resp.loss - oracle["loss"]) <= ABS_TOL, (
        f"K={k} loss diff {abs(resp.loss - oracle['loss'])}"
    )
    w_api = np.asarray(resp.weights, dtype=np.float64)
    w_diff = np.abs(w_api - oracle["weights_new"])
    assert w_diff.max() <= ABS_TOL, (
        f"K={k} max weight abs diff {w_diff.max()} "
        f"at index {int(w_diff.argmax())}"
    )
    assert abs(resp.bias - oracle["bias_new"]) <= ABS_TOL
    assert resp.selected_crop_indices == oracle["selected_crop_indices"]
    assert resp.selected_crop_indices == [0, 1, 3, 6, 8]


def test_k1_and_short_tail_k4_agree_with_each_other():
    r1 = process_train_step(TrainStepRequest.model_validate(build_sample(k=1)))
    r4 = process_train_step(TrainStepRequest.model_validate(build_sample(k=4)))
    assert r1.selected_crop_indices == r4.selected_crop_indices
    assert abs(r1.loss - r4.loss) <= ABS_TOL
    np.testing.assert_allclose(
        r1.weights, r4.weights, atol=ABS_TOL, rtol=0.0
    )
    assert abs(r1.bias - r4.bias) <= ABS_TOL
    assert r1.metrics.microbatch_sizes == [1] * 9
    assert r4.metrics.microbatch_sizes == [4, 4, 1]
