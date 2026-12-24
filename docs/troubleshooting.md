# Troubleshooting

## Reading the termination reason

The termination summary and `terminateReason` in `out.txt` say why the solver stopped. Only the first one below means an optimum was found.

| `terminateReason` | Exit | Meaning | What to do |
|---|---:|---|---|
| `found primal-dual optimal solution` | 0 | Both errors and the duality gap are below their thresholds. | Use the result. Verify it if it supports a claim. |
| `found primal feasible solution`, `found dual feasible solution` | 0 | Stopped early because `--findPrimalFeasible` or `--findDualFeasible` was set. | Expected. |
| `primal feasible jump detected`, `dual feasible jump detected` | 0 | Stopped early because the corresponding `--detect…Jump` flag was set. | Expected. |
| `maxIterations exceeded`, `maxRuntime exceeded` | 0 | A limit was reached before convergence. | Resume from a checkpoint or raise the limit. If the gap has stalled, raise `--precision`. |
| `primal step too small`, `dual step too small` | 0 | The step fell below `--minPrimalStep` or `--minDualStep`. | Only occurs when those options are set. |
| `maxComplementarity exceeded` | 0 | The iterates diverged. This usually indicates an infeasible or unbounded problem. | Check the input. SDP0 does not produce an infeasibility certificate, so this is evidence, not proof. |
| `numerical failure: …` | 1 | A factorization failed at the working precision. | See below. |

Exit status 0 therefore does not mean "optimal". Scripts should read `terminateReason`.

## Numerical failures

- **`Schur block S_j not SPD`, `Cholesky … not SPD` late in a run, with a small gap already reached.** The thresholds ask for more accuracy than the working precision can deliver. Raise `--precision` or loosen the three thresholds. As a rule of thumb, a precision of $p$ bits supports thresholds down to about $10^{-0.15p}$; SDP0 warns at start-up when the thresholds are tighter than that.
- **`Schur complement Q not SPD (structurally redundant zero column(s) in B …)`.** A free variable appears in no constraint. Remove it from the problem; the message lists the first offending indices.
- **`Schur complement Q not SPD` without the structural note, early in a run.** The free variables are linearly dependent in the constraints, or nearly so. Remove redundant variables or raise `--precision`.
- **The same failure on the `crt` backend but not on `ref`.** Please report it with the input. `--backend ref` uses plain MPFR arithmetic and is the reference for small problems.

## The result changes with compression

Optional compression (`--compressMode tol`) merges coefficient rows that are proportional within a tolerance inferred from the digits in the input. On an ill-conditioned problem this can move the optimum by far more than the reported duality gap. If a result matters:

- solve once more from the original JSON with `--noCompress` and compare, or
- run `sdp0-verify` on the original JSON, which checks the solution against the uncompressed coefficients.

### Reproduce a misleading gap

The [near-row fixture](../tests/data/near_rows.pmp.json) maximizes $x$ with $-2 \le y \le -1$, $x+y \le 1$ and $x+1.000001y \le 2$. The first two inequalities imply $x \le 3$ and $(3,-2)$ is feasible.

```sh
./build/sdp0 -i tests/data/near_rows.pmp.json -o runs/original
./build/sdp0 -i tests/data/near_rows.pmp.json -o runs/approx --compressMode tol
./build/sdp0-verify --pmp tests/data/near_rows.pmp.json --tol 0 \
  --out runs/approx/out.txt --y runs/approx/y.txt
```

At 512 bits the default solve returns approximately 3. The second reports approximately 3.0000025 with a gap near 3.53e-31. The last command deliberately returns status 1 because that point violates the original input. The gap measures convergence on the modified problem. Increasing solver precision alone cannot repair the coefficient change.

## The run is slow or uses one core

- **Threads.** SDP0 uses one thread unless `--threads N` or `SDP0_THREADS` is set. Set `OPENBLAS_NUM_THREADS=1` (or the equivalent for your BLAS) so that BLAS threads do not compete with SDP0's own.
- **No OpenMP.** If CMake printed "OpenMP was not found", the build is single-threaded. On macOS install `libomp` and reconfigure. [Installation](../INSTALL.md)
- **Large JSON.** Convert once with `--convert-pmp` and solve the `.sdp0` file.
- **GPU.** `--backend gpu` pays off when the number of free variables is in the hundreds or more. If the coefficient data do not fit in device memory, SDP0 streams them from the host, which is slower.

## Nothing was written

Results are written only when `-o <dir>` is given. SDP0 warns at start-up otherwise.

## The checker rejects a solution

- **`PSD_TAU` or a negative eigenvalue bound with `--tol 0`.** The point is slightly infeasible, which is normal for a solve stopped at loose thresholds, or after compression. Tighten the thresholds, or solve with `--noCompress`.
- **Exit status 2 mentioning the pivot or `sdp0_meta.json`.** The checker could not tell which coordinate was eliminated. Pass `--meta` or `--pivot`. [Verification guide](../tools/verify/README.md)
