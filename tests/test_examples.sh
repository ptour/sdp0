#!/usr/bin/env bash
# Runs the documented examples and compares the results with known values.
# Usage: test_examples.sh <source_dir> <work_dir> <sdp0> [<sdp0-verify>]
set -euo pipefail
SRC="$1"; TMP="$2"; SDP0="$3"; VERIFY="${4:-}"
rm -rf "$TMP"; mkdir -p "$TMP"

# solve <name> <input> <expected leading digits of the optimum>
solve() {
  local name="$1" input="$2" expect="$3" out="$TMP/$1"
  "$SDP0" --input "$input" -o "$out" --precision 512 --noCompress --writeSolution y,X \
    --verbosity 0 2>/dev/null
  grep -q 'found primal-dual optimal solution' "$out/out.txt" \
    || { echo "FAIL $name: not optimal"; exit 1; }
  local dual; dual="$(sed -n 's/^dualObjective *= *\([^;]*\);/\1/p' "$out/out.txt")"
  [[ "$dual" == "$expect"* ]] \
    || { echo "FAIL $name: dualObjective $dual does not start with $expect"; exit 1; }
  if [[ -n "$VERIFY" ]]; then
    "$VERIFY" --pmp "$input" --y "$out/y.txt" --out "$out/out.txt" --X "$out/X.txt" \
      --tol 0 --max-bracket-width 1e-25 >"$TMP/$name.verify" 2>&1 \
      || { echo "FAIL $name: no rigorous bracket of width 1e-25"; tail -5 "$TMP/$name.verify"; exit 1; }
  fi
  echo "PASS $name: $expect..."
}

# Exact optimum 2.
solve interval "$SRC/examples/interval.pmp.json" 1.99999999999999999999999999999
# Exact optimum 1/sqrt(2).
solve three_blocks "$SRC/examples/three_blocks.pmp.json" 0.70710678118654752440084436210
# Maximize 3x+4y on the nonnegative unit disk. Exact optimum 5.
solve disk "$SRC/examples/disk.pmp.json" 4.9999999999999999999999999999
