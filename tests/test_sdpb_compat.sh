#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VERIFY_BIN="${3:-}"
COMPAT="$ROOT/scripts/sdpb-compat"
export SDP0_BIN="${2:-$ROOT/build/sdp0}"

W="$(mktemp -d "${TMPDIR:-/tmp}/sdp0_dropin_test.XXXXXX")"
trap 'rm -rf "$W"' EXIT

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

extract_iters() {
  awk '$1 ~ /^[0-9]+$/ && $2 ~ /^[0-9]+(:[0-9]+)*$/ { last=$1 } END { print last+0 }' "$1"
}

verify_output() {
  if [[ -n "$VERIFY_BIN" ]]; then
    "$VERIFY_BIN" --pmp "$ROOT/tests/data/T0_tiny.pmp.json" \
      --y "$1/y.txt" --out "$1/out.txt" --tol 1e-25 >/dev/null
  fi
}

# 1. SDPB arguments with a multi-word launcher, --maxSharedMemory, and --noFinalCheckpoint
"$COMPAT/sdp0-launch" srun --mpi=pmix -n 2 "$COMPAT/sdp0-as-pmp2sdp" \
  --precision 512 -i "$ROOT/tests/data/T0_tiny.pmp.json" -o "$W/sdp"

"$COMPAT/sdp0-launch" srun --mpi=pmix -n 2 "$COMPAT/sdp0-as-sdpb" \
  -s "$W/sdp" -o "$W/out_cold" --precision 512 --maxIterations 500 \
  --dualityGapThreshold 1e-30 --primalErrorThreshold 1e-30 --dualErrorThreshold 1e-30 \
  --writeSolution y --maxSharedMemory 4G --noFinalCheckpoint \
  > "$W/cold.log" 2>&1

grep -q '2 threads' "$W/cold.log" || fail "SDP0_THREADS=2 not propagated by sdp0-launch"
grep -q 'ignoring SDPB-specific flag --maxSharedMemory' "$W/cold.log" || fail "expected warning for --maxSharedMemory"
grep -q 'terminateReason = "found primal-dual optimal solution";' "$W/out_cold/out.txt" || fail "cold run not optimal"
COLD_ITERS="$(extract_iters "$W/cold.log")"
[[ "$COLD_ITERS" -eq 151 ]] || fail "expected 151 cold iters, got $COLD_ITERS"
verify_output "$W/out_cold"
echo "[PASS] Drop-in cold run via sdp0-launch srun --mpi=pmix -n 2 ($COLD_ITERS iters)"

# 2. Save a checkpoint at iteration 60 with -c, then hot-start with -i
"$COMPAT/sdp0-launch" -n 2 "$COMPAT/sdp0-as-sdpb" \
  -s "$W/sdp" -o "$W/out_part" --precision 512 --maxIterations 60 \
  --dualityGapThreshold 1e-30 --primalErrorThreshold 1e-30 --dualErrorThreshold 1e-30 \
  --writeSolution y -c "$W/ckpt" > "$W/part.log" 2>&1

grep -q 'terminateReason = "maxIterations exceeded";' "$W/out_part/out.txt" || fail "partial run should hit maxIterations"
[[ -f "$W/ckpt/checkpoint.sdp0" ]] || fail "checkpoint.sdp0 not created"

"$COMPAT/sdp0-launch" -n 2 "$COMPAT/sdp0-as-sdpb" \
  -s "$W/sdp" -o "$W/out_hot_i" --precision 512 --maxIterations 500 \
  --dualityGapThreshold 1e-30 --primalErrorThreshold 1e-30 --dualErrorThreshold 1e-30 \
  --writeSolution y --noFinalCheckpoint -i "$W/ckpt" > "$W/hot_i.log" 2>&1

grep -q 'terminateReason = "found primal-dual optimal solution";' "$W/out_hot_i/out.txt" || fail "hot-start (-i) not optimal"
HOT_I_ITERS="$(extract_iters "$W/hot_i.log")"
[[ "$HOT_I_ITERS" -lt "$COLD_ITERS" ]] || fail "hot-start (-i) did not reduce iterations ($HOT_I_ITERS vs $COLD_ITERS)"
verify_output "$W/out_hot_i"
echo "[PASS] Drop-in hot-start via -i ($HOT_I_ITERS iters < $COLD_ITERS cold iters)"

# 3. Auto-load existing -c checkpoint without -i (as in SDPB)
cp -R "$W/ckpt" "$W/ckpt_c"
"$COMPAT/sdp0-launch" -n 2 "$COMPAT/sdp0-as-sdpb" \
  -s "$W/sdp" -o "$W/out_hot_c" --precision 512 --maxIterations 500 \
  --dualityGapThreshold 1e-30 --primalErrorThreshold 1e-30 --dualErrorThreshold 1e-30 \
  --writeSolution y -c "$W/ckpt_c" > "$W/hot_c.log" 2>&1

grep -q 'terminateReason = "found primal-dual optimal solution";' "$W/out_hot_c/out.txt" || fail "hot-start (-c) not optimal"
HOT_C_ITERS="$(extract_iters "$W/hot_c.log")"
[[ "$HOT_C_ITERS" -eq "$HOT_I_ITERS" ]] || fail "auto-loaded -c iter count ($HOT_C_ITERS) != -i ($HOT_I_ITERS)"
verify_output "$W/out_hot_c"
echo "[PASS] Drop-in auto-load existing -c checkpoint ($HOT_C_ITERS iters)"

# 4. Non-SDP0 (foreign SDPB) checkpoint MUST exit non-zero on both -i and -c
mkdir -p "$W/foreign_ckpt"
echo "1 1" > "$W/foreign_ckpt/y.txt"
echo "dummy sdpb checkpoint" > "$W/foreign_ckpt/checkpoint.0"

if "$COMPAT/sdp0-as-sdpb" -s "$W/sdp" -o "$W/out_bad1" --precision 512 --noFinalCheckpoint -i "$W/foreign_ckpt" >/dev/null 2>&1; then
  fail "foreign checkpoint via -i must exit non-zero"
fi
if "$COMPAT/sdp0-as-sdpb" -s "$W/sdp" -o "$W/out_bad2" --precision 512 -c "$W/foreign_ckpt" >/dev/null 2>&1; then
  fail "foreign checkpoint via -c must exit non-zero"
fi
echo "[PASS] Non-SDP0 foreign checkpoint rejected with non-zero exit (-i and -c)"

# 5. Structure hash mismatch MUST exit non-zero
"$COMPAT/sdp0-as-pmp2sdp" --precision 512 -i "$ROOT/tests/data/T0_exact.pmp.json" -o "$W/sdp_exact"
if "$COMPAT/sdp0-as-sdpb" -s "$W/sdp_exact" -o "$W/out_bad3" --precision 512 --noFinalCheckpoint -i "$W/ckpt" >/dev/null 2>&1; then
  fail "structure hash mismatch checkpoint must exit non-zero"
fi
echo "[PASS] Checkpoint structure hash mismatch rejected with non-zero exit"

# 6. Invalid flags exit 2. Infeasible termination writes out.txt and exits 0.
set +e
"$COMPAT/sdp0-as-sdpb" -s "$W/sdp" -o "$W/out_bad4" --bogusOption 42 >/dev/null 2>&1
RC_UNKNOWN=$?
set -e
[[ "$RC_UNKNOWN" -eq 2 ]] || fail "unknown flag expected exit 2, got $RC_UNKNOWN"

expect_usage_error() {
  local code=0
  "$SDP0_BIN" "$@" >"$W/bad_args.log" 2>&1 || code=$?
  [[ "$code" -eq 2 ]] || fail "$* expected exit 2, got $code"
  grep -Fq -- "$1" "$W/bad_args.log" || fail "expected an error naming $1"
}
expect_usage_error --precision 512bits
expect_usage_error --precision 0
expect_usage_error --maxRuntime nan
expect_usage_error --threads

"$COMPAT/sdp0-as-pmp2sdp" --precision 512 -i "$ROOT/tests/data/T4_infeas_tiny.pmp.json" -o "$W/sdp_infeas"
"$COMPAT/sdp0-launch" -n 2 "$COMPAT/sdp0-as-sdpb" \
  -s "$W/sdp_infeas" -o "$W/out_infeas" --precision 512 --maxIterations 500 \
  --dualityGapThreshold 1e-30 --primalErrorThreshold 1e-30 --dualErrorThreshold 1e-30 \
  --writeSolution y --noFinalCheckpoint > "$W/infeas.log" 2>&1
grep -q 'terminateReason = "maxComplementarity exceeded";' "$W/out_infeas/out.txt" || fail "infeasible out.txt mismatch"
echo "[PASS] Unknown flag exit=2 and infeasible normal termination exit=0"

echo "All SDPB adapter and checkpoint tests passed!"
