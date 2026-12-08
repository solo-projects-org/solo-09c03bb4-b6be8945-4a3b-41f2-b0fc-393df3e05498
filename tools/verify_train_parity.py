#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end numerical parity verification for the single-step training API.

Runs the deterministic interleaved/tie/OOB sample from ``tools.train_sample``
with:

  * K = 1          -> nine size-1 conversion micro-batches
  * K = 4          -> micro-batch sizes [4, 4, 1] (short tail)

and compares the service result against the CPU-PyTorch *full-batch*
reference in ``tools.torch_ref``. The contract:

  * loss absolute difference                       <= 1e-6
  * every new weight / new bias absolute difference <= 1e-6
  * selected workpiece window indices match exactly
  * tie cases select the earlier request window (WP-A -> 0, WP-B -> 1)

It also exercises the atomic rollback scenarios (missing label, labeled
workpiece with no valid view, bad weight length, bad K) and records the
crop-resident peak, total conversion count and temp-file peak from the
response metrics.

Modes:
  python tools/verify_train_parity.py                 # in-process TestClient
  python tools/verify_train_parity.py --base-url http://127.0.0.1:8000
  python tools/verify_train_parity.py --report reports/train_parity_report.json

The API itself never imports torch; torch is only used by this verification
tool and the optional torch pytest.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from tools.train_sample import (  # noqa: E402
    EXPECTED_ONLY_VIEW,
    EXPECTED_TIE_WINNERS,
    EXPECTED_VALID_INDICES,
    EXPECTED_WP_ORDER,
    build_rollback_cases,
    build_sample,
)
from tools.torch_ref import torch_full_batch_reference  # noqa: E402

THRESHOLD = 1e-6
TRAIN_PATH = "/v1/train/step"


# ---------------------------------------------------------------------------
# Transport: in-process TestClient or real HTTP
# ---------------------------------------------------------------------------

class Runner:
    def post(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        raise NotImplementedError


class TestClientRunner(Runner):
    def __init__(self) -> None:
        from fastapi.testclient import TestClient
        from app.main import app

        self._cm = TestClient(app)
        self.client = self._cm.__enter__()

    def close(self) -> None:
        self._cm.__exit__(None, None, None)

    def post(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        resp = self.client.post(TRAIN_PATH, json=payload)
        return resp.status_code, resp.json()


class HttpRunner(Runner):
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def post(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{TRAIN_PATH}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def compare_against_torch(
    resp: dict[str, Any], oracle: dict[str, Any], k: int
) -> dict[str, Any]:
    w_api = np.asarray(resp["weights"], dtype=np.float64)
    w_torch = oracle["weights_new"]
    w_diff = np.abs(w_api - w_torch)
    loss_diff = abs(float(resp["loss"]) - float(oracle["loss"]))
    bias_diff = abs(float(resp["bias"]) - float(oracle["bias_new"]))
    sel_api = list(resp["selected_crop_indices"])
    sel_torch = list(oracle["selected_crop_indices"])

    checks = {
        "loss_abs_diff": loss_diff,
        "max_weight_abs_diff": float(w_diff.max()),
        "weight_diff_count_gt_threshold": int((w_diff > THRESHOLD).sum()),
        "bias_abs_diff": bias_diff,
        "selected_indices_match": sel_api == sel_torch,
        "selected_api": sel_api,
        "selected_torch": sel_torch,
        "loss_api": float(resp["loss"]),
        "loss_torch": float(oracle["loss"]),
        "bias_api": float(resp["bias"]),
        "bias_torch": float(oracle["bias_new"]),
        "weights_len": int(w_api.shape[0]),
    }
    checks["pass"] = (
        loss_diff <= THRESHOLD
        and checks["max_weight_abs_diff"] <= THRESHOLD
        and bias_diff <= THRESHOLD
        and sel_api == sel_torch
    )

    # Task-specific semantic invariants on top of the numerical parity.
    by_wp = {v["workpiece_id"]: v for v in resp["selected_views"]}
    semantic_notes: list[str] = []
    if resp["workpiece_ids"] != EXPECTED_WP_ORDER:
        checks["pass"] = False
        semantic_notes.append(
            f"workpiece order {resp['workpiece_ids']} != {EXPECTED_WP_ORDER}"
        )
    for wp, expected_idx in EXPECTED_TIE_WINNERS.items():
        got = by_wp[wp]["crop_index"]
        if got != expected_idx:
            checks["pass"] = False
            semantic_notes.append(
                f"tie-break {wp}: selected {got}, expected earlier {expected_idx}"
            )
    for wp, expected_idx in EXPECTED_ONLY_VIEW.items():
        got = by_wp[wp]["crop_index"]
        if got != expected_idx:
            checks["pass"] = False
            semantic_notes.append(
                f"only-view {wp}: selected {got}, expected {expected_idx}"
            )
    for wp, expected_valid in EXPECTED_VALID_INDICES.items():
        got_valid = by_wp[wp]["valid_crop_indices"]
        if got_valid != expected_valid:
            checks["pass"] = False
            semantic_notes.append(
                f"valid indices {wp}: {got_valid} != {expected_valid}"
            )

    m = resp["metrics"]
    expected_sizes = (
        [1] * 9 if k == 1 else [4, 4, 1] if k == 4 else None
    )
    if expected_sizes is not None and m["microbatch_sizes"] != expected_sizes:
        checks["pass"] = False
        semantic_notes.append(
            f"K={k} microbatch sizes {m['microbatch_sizes']} "
            f"!= {expected_sizes}"
        )
    if m["conversion_count"] != 9:
        checks["pass"] = False
        semantic_notes.append(
            f"conversion_count={m['conversion_count']} != 9"
        )
    dim = m["feature_dim"]
    expected_resident = min(k, 9) * dim * 8
    if m["crop_resident_peak_bytes"] < dim * 8 or \
            m["crop_resident_peak_bytes"] > k * dim * 8:
        # Gradient groups also cap at K; the observed peak must be within the
        # K-image bound and at least one image.
        checks["pass"] = False
        semantic_notes.append(
            f"resident peak {m['crop_resident_peak_bytes']} outside "
            f"[dim*8={dim*8}, K*dim*8={k*dim*8}]"
        )
    if k == 1 and m["crop_resident_peak_bytes"] != dim * 8:
        checks["pass"] = False
        semantic_notes.append(
            f"K=1 resident peak should be exactly one crop "
            f"{dim * 8}, got {m['crop_resident_peak_bytes']}"
        )
    if k == 4 and m["crop_resident_peak_bytes"] != 4 * dim * 8:
        checks["pass"] = False
        semantic_notes.append(
            f"K=4 resident peak should be exactly 4 crops "
            f"{4 * dim * 8}, got {m['crop_resident_peak_bytes']}"
        )
    expected_temp_peak = 9 * dim * 8
    if m["temp_file_peak_bytes"] != expected_temp_peak:
        checks["pass"] = False
        semantic_notes.append(
            f"temp peak {m['temp_file_peak_bytes']} != "
            f"{expected_temp_peak} (9 float64 crops)"
        )
    if m["temp_file_count"] != 9:
        checks["pass"] = False
        semantic_notes.append(
            f"temp_file_count={m['temp_file_count']} != 9"
        )
    if Path(m["temp_dir"]).exists():
        checks["pass"] = False
        semantic_notes.append(f"temp dir was not cleaned: {m['temp_dir']}")

    checks["semantic_notes"] = semantic_notes
    checks["metrics"] = m
    return checks


def run_rollback_checks(runner: Runner) -> list[dict[str, Any]]:
    cases = build_rollback_cases()
    expected_codes = {
        "missing_label": "LABEL_MISSING",
        "no_valid_view": "NO_VALID_VIEW",
        "bad_weights": "WEIGHTS_SHAPE_MISMATCH",
        "bad_k": "K_INVALID",
    }
    results = []
    for name, payload in cases.items():
        status, body = runner.post(payload)
        code = body.get("error", {}).get("code") if isinstance(body, dict) else None
        ok = status == 400 and code == expected_codes[name]
        results.append({
            "case": name,
            "http_status": status,
            "error_code": code,
            "expected_code": expected_codes[name],
            "rolled_back": ok and "weights" not in body and "loss" not in body,
            "pass": ok,
            "message": body.get("error", {}).get("message", "")
            if isinstance(body, dict) else str(body)[:200],
        })
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=None,
                        help="if set, POST to a live server; otherwise use "
                             "FastAPI TestClient in-process")
    parser.add_argument("--report", default=str(ROOT / "reports"
                                                / "train_parity_report.json"))
    parser.add_argument("--dump-fixture",
                        default=str(ROOT / "fixtures" / "train_sample_request.json"),
                        help="write the K=4 sample request JSON here")
    args = parser.parse_args()

    started = time.time()
    oracle = torch_full_batch_reference(build_sample(k=4))
    print(f"[parity] torch {oracle['torch_version']} full-batch reference: "
          f"loss={oracle['loss']:.12f} selected={oracle['selected_crop_indices']}")

    runner: Runner
    mode: str
    if args.base_url:
        runner = HttpRunner(args.base_url)
        mode = f"http:{args.base_url}"
        print(f"[parity] transport = live HTTP {args.base_url}")
    else:
        runner = TestClientRunner()
        mode = "testclient"
        print("[parity] transport = in-process FastAPI TestClient")

    run_results: dict[str, Any] = {}
    all_pass = True
    try:
        for k in (1, 4):
            payload = build_sample(k=k)
            status, body = runner.post(payload)
            if status != 200:
                print(f"[parity] K={k} HTTP {status}: {json.dumps(body, ensure_ascii=False)[:800]}")
                run_results[f"K={k}"] = {"pass": False, "http_status": status,
                                         "body": body}
                all_pass = False
                continue
            verdict = compare_against_torch(body, oracle, k)
            run_results[f"K={k}"] = verdict
            all_pass &= bool(verdict["pass"])
            m = verdict["metrics"]
            print(
                f"[parity] K={k}: PASS={verdict['pass']} "
                f"loss_diff={verdict['loss_abs_diff']:.3e} "
                f"max_w_diff={verdict['max_weight_abs_diff']:.3e} "
                f"bias_diff={verdict['bias_abs_diff']:.3e} "
                f"sel={verdict['selected_api']} "
                f"microbatches={m['microbatch_sizes']} "
                f"resident_peak={m['crop_resident_peak_bytes']}B "
                f"conversions={m['conversion_count']} "
                f"temp_peak={m['temp_file_peak_bytes']}B"
            )
            for note in verdict["semantic_notes"]:
                print(f"[parity]   NOTE: {note}")

        rollback = run_rollback_checks(runner)
        for r in rollback:
            all_pass &= bool(r["pass"])
            print(f"[rollback] {r['case']}: status={r['http_status']} "
                  f"code={r['error_code']} pass={r['pass']}")
    finally:
        if isinstance(runner, TestClientRunner):
            runner.close()

    # Dump the canonical K=4 request for the curl/example workflow.
    if args.dump_fixture:
        dump_path = Path(args.dump_fixture)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        dump_path.write_text(
            json.dumps(build_sample(k=4), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[parity] wrote K=4 sample request -> {dump_path}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "task": "single-step training API vs CPU PyTorch full-batch",
        "mode": mode,
        "threshold_abs": THRESHOLD,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": oracle["torch_version"],
        },
        "sample": {
            "seed": 20261208,
            "frames": 2,
            "crops": 9,
            "workpieces": 5,
            "crop_shape": [16, 16],
            "feature_dim": oracle["feature_dim"],
            "design": "interleaved A B A C B D D C E; exact ties A@0/2, B@1/4; "
                      "WP-D crop5 whole-OOB; WP-C crop7 partial-OOB; tf-b stride padding",
        },
        "torch_reference": {
            "loss": oracle["loss"],
            "bias_new": oracle["bias_new"],
            "gradient_bias": oracle["gradient_bias"],
            "selected_crop_indices": oracle["selected_crop_indices"],
            "scores": oracle["scores"],
        },
        "runs": run_results,
        "rollback": rollback,
        "elapsed_wall_s": round(time.time() - started, 3),
        "status": "PASS" if all_pass else "FAIL",
    }

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"[parity] report -> {report_path}")
    print(f"[parity] OVERALL: {report['status']}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
