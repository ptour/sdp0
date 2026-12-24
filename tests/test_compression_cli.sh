#!/usr/bin/env bash
# The exact maximum is 3. Merging nearby rows shifts it despite a tiny solver gap.
set -euo pipefail
solver=$1
verify=${2:-}
pmp="$(dirname "$0")/data/near_rows.pmp.json"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

solve() {
  local name=$1 input=$2
  shift 2
  "$solver" -i "$input" -o "$tmp/$name" "$@" >"$tmp/$name.log" 2>"$tmp/$name.err"
  grep -q 'found primal-dual optimal solution' "$tmp/$name/out.txt"
  grep -q 'Certification: unchecked' "$tmp/$name.log"
}
solve raw "$pmp"
grep -q '"compression_mode": "none"' "$tmp/raw/sdp0_meta.json"
solve tol "$pmp" --compressMode tol
grep -q 'compression can change' "$tmp/tol.err"
grep -q '3.0000025' "$tmp/tol/out.txt"
if [[ -n $verify ]]; then
  check() {
    "$verify" --pmp "$pmp" --out "$tmp/$1/out.txt" --y "$tmp/$1/y.txt" --tol 0
  }
  check raw
  code=0
  check tol || code=$?
  [[ $code == 1 ]]
fi
"$solver" --convert-pmp "$pmp" "$tmp/raw.sdp0"
solve binary "$tmp/raw.sdp0"
cmp "$tmp/raw/y.txt" "$tmp/binary/y.txt"
"$solver" --convert-pmp "$pmp" "$tmp/tol.sdp0" --compressMode tol 2>"$tmp/convert.err"
grep -q 'compression can change' "$tmp/convert.err"
solve stored "$tmp/tol.sdp0"
grep -q 'loaded_sdp0' "$tmp/stored/sdp0_meta.json"
solve expanded "$tmp/tol.sdp0" --noCompress
grep -q 'cannot recover' "$tmp/expanded.err"
grep -q 'expanded_sdp0' "$tmp/expanded/sdp0_meta.json"
