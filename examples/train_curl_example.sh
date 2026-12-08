#!/usr/bin/env bash
# Call the single-step training API with the deterministic interleaved /
# tie / OOB sample (K=4 -> micro-batch sizes [4,4,1], short tail).
#
# Usage:
#   bash examples/train_curl_example.sh
#   BASE_URL=http://localhost:8000 bash examples/train_curl_example.sh
#
# For K=1 (nine size-1 micro-batches) either edit the JSON's micro_batch_k or
# use the stdlib client:
#   python3 examples/train_step_example.py --k 1
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
SAMPLE="$ROOT/fixtures/train_sample_request.json"
RESP="$ROOT/reports/train_api_response.json"
mkdir -p "$ROOT/reports"

echo "== GET $BASE_URL/healthz =="
curl -sS --fail "$BASE_URL/healthz"
echo

echo "== POST $BASE_URL/v1/train/step (sample K=4) =="
curl -sS --fail -X POST "$BASE_URL/v1/train/step" \
  -H 'Content-Type: application/json' \
  --data-binary @"$SAMPLE" \
  -o "$RESP"
echo "response saved to $RESP"

python3 - "$RESP" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
print("loss:", f"{r['loss']:.12f}")
print("new bias:", f"{r['bias']:.12f}", " initial bias:", r["initial_bias"])
print("selected_crop_indices:", r["selected_crop_indices"],
      " workpiece_ids:", r["workpiece_ids"])
for v in r["selected_views"]:
    print(f"  {v['workpiece_id']:6s} label={v['label']} "
          f"crop_index={v['crop_index']:2d} score={v['score']:+.6f} "
          f"valid={v['valid_crop_indices']}")
m = r["metrics"]
print("microbatch_sizes:", m["microbatch_sizes"],
      " conversions:", m["conversion_count"])
print("resident_peak_bytes:", m["crop_resident_peak_bytes"],
      " temp_peak_bytes:", m["temp_file_peak_bytes"],
      " temp_files:", m["temp_file_count"])
print("new weights first 6:", [round(x, 6) for x in r["weights"][:6]])
PY

echo
echo "== rollback demo: missing label must return HTTP 400 LABEL_MISSING =="
python3 - "$SAMPLE" <<'PY' > "$ROOT/reports/train_rollback_request.json"
import json, sys
p = json.load(open(sys.argv[1], encoding="utf-8"))
del p["labels"]["WP-D"]
print(json.dumps(p))
PY
curl -sS -o "$ROOT/reports/train_rollback_response.json" -w "HTTP %{http_code}\n" \
  -X POST "$BASE_URL/v1/train/step" \
  -H 'Content-Type: application/json' \
  --data-binary @"$ROOT/reports/train_rollback_request.json" || true
python3 -c "import json; r=json.load(open('$ROOT/reports/train_rollback_response.json')); print('error code:', r['error']['code'], '|', r['error']['message'][:120])"
