#!/usr/bin/env bash
# Smoke-test a running Chasm deployment end to end through its public URL.
#
#   scripts/smoke_test.sh [base-url]        (default http://localhost:8080)
#
# Loads the sample datasets, runs an analysis, waits for it, checks the scores are present and in
# range, downloads the PDF and a CSV export, then deletes the analysis. Requires curl and python3.
set -euo pipefail

BASE="${1:-http://localhost:8080}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

fail() { echo "SMOKE FAIL: $*" >&2; exit 1; }
json() { python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }
api() { curl -fsS --max-time 60 "$@"; }

echo "→ health"
api "$BASE/api/health" | json "d['status']" | grep -qx ok || fail "health is not ok"

echo "→ web app"
curl -fsS --max-time 30 "$BASE/" | grep -qi "<div id=\"root\"" || fail "index.html not served"
curl -fsS --max-time 30 "$BASE/statistics" | grep -qi "<div id=\"root\"" || fail "SPA fallback missing"

echo "→ sample data"
api -X POST "$BASE/api/datasets/samples" > "$TMP/samples.json"
REAL=$(json "next(x['id'] for x in d if x['original_filename']=='customers_real.csv')" < "$TMP/samples.json")
SYNTH=$(json "next(x['id'] for x in d if x['original_filename']=='customers_synthetic_flawed.csv')" < "$TMP/samples.json")

echo "→ schema match"
api -X POST "$BASE/api/datasets/schema-match" -H 'Content-Type: application/json' \
  -d "{\"real_dataset_id\":\"$REAL\",\"synthetic_dataset_id\":\"$SYNTH\"}" > "$TMP/match.json"
MAPPING=$(json "json.dumps(d['suggested_mapping'])" < "$TMP/match.json")

echo "→ analysis"
api -X POST "$BASE/api/analyses" -H 'Content-Type: application/json' -d "{
  \"name\": \"Smoke test\", \"real_dataset_id\": \"$REAL\", \"synthetic_dataset_id\": \"$SYNTH\",
  \"column_mapping\": $MAPPING, \"normalize_categories\": true, \"target_column\": \"churn\",
  \"subgroup_column\": \"gender\", \"models\": [\"linear\", \"random_forest\"], \"compute_shap\": false
}" > "$TMP/created.json"
ID=$(json "d['id']" < "$TMP/created.json")

STATUS=pending
for _ in $(seq 1 120); do
  STATUS=$(api "$BASE/api/analyses/$ID/status" | json "d['status']")
  [ "$STATUS" = completed ] || [ "$STATUS" = failed ] && break
  sleep 2
done
[ "$STATUS" = completed ] || fail "analysis ended as '$STATUS'"

api "$BASE/api/analyses/$ID" > "$TMP/detail.json"
python3 - "$TMP/detail.json" <<'PY' || fail "result checks"
import json, sys
d = json.load(open(sys.argv[1]), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
for key in ("fidelity_score", "coverage_score", "utility_score"):
    assert d[key] is not None and 0 <= d[key] <= 100, (key, d[key])
assert d["privacy_risk"] in ("low", "medium", "high"), d["privacy_risk"]
bad = {k: v for k, v in d["results"]["module_status"].items() if v["status"] != "completed"}
assert not bad, bad
print(f"   fidelity {d['fidelity_score']}, coverage {d['coverage_score']}, utility {d['utility_score']}, "
      f"privacy {d['privacy_risk']}")
PY

echo "→ reports"
api "$BASE/api/analyses/$ID/report" -o "$TMP/report.pdf"
head -c 4 "$TMP/report.pdf" | grep -q "%PDF" || fail "PDF report"
api "$BASE/api/analyses/$ID/report?format=csv&kind=features" | head -1 | grep -q "^column," || fail "CSV export"

echo "→ insights (deterministic)"
api -X POST "$BASE/api/analyses/$ID/insights" -H 'Content-Type: application/json' -d '{"use_llm": false}' \
  | json "d['source']" | grep -qx deterministic || fail "insights"

echo "→ cleanup"
curl -fsS -X DELETE "$BASE/api/analyses/$ID" -o /dev/null -w '%{http_code}' | grep -qx 204 || fail "delete"

echo "SMOKE OK ($BASE)"
