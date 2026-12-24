# Verify a solution with sdp0-verify

`sdp0-verify` is a separate command that checks a candidate solution against the original degree-zero PMP JSON. It uses Arb interval arithmetic on the input's decimal coefficients. Run it explicitly after a solve. [Build the checker](../../INSTALL.md#build-the-checker-on-its-own)

## Check a result

With `--pmp` and `--y`, the checker restores the eliminated normalization coordinate and checks every PSD block. A provably feasible point gives a rigorous lower bound on the PMP maximum. A positive feasibility tolerance can also accept a point with small violations relative to the block scale. That tolerance-only result is a diagnostic.

Supplying `--out` compares the reconstructed objective with `dualObjective`. Also supplying `--X` enables the upper-bound check. The checker corrects the identity residual in the primal matrices and verifies that the corrected matrices are positive semidefinite. The default Gram method uses all symmetric matrix entries. The optional `--l2-method subset` starts with fewer entries and can fall back to the Gram method.

## Require a certified interval

Run this command from the repository root after solving the three-block example. It requires both rigorous endpoints and an outward-rounded interval of width at most `1e-25`. [Worked solve](../../examples/README.md#2-mixed-scalar-and-matrix-constraints)

```sh
./build/sdp0-verify --pmp examples/three_blocks.pmp.json \
  --y runs/three-blocks/y.txt --out runs/three-blocks/out.txt \
  --X runs/three-blocks/X.txt --tol 0 --max-bracket-width 1e-25
```

Use `--require-bracket` to require both endpoints without a maximum width. `--max-bracket-width` implies it. Check for `RIGOROUS BRACKET` in the output.

## Identify the original input and outputs

When you supply `--out`, the checker normally reads `sdp0_meta.json` beside it. The sidecar gives the eliminated coordinate and binds the output files by hash. If it records a raw PMP digest, the checker compares that digest with the supplied JSON. Outputs from a `.sdp0` solve can have bound artifacts without a raw PMP digest.

For older outputs you can set the zero-based coordinate with `--pivot K`. This bypasses automatic sidecar discovery. To use a sidecar at another path, pass `--meta PATH`. The checker rejects an explicit pivot that contradicts supplied metadata. With neither metadata nor a pivot, it uses SDPB's largest-magnitude normalization rule and reports an input error if it cannot resolve the index at the chosen precision.

The checker also accepts `y.txt` from SDPB 3.1.0 degree-zero solves for feasibility checks. Start from symmetric PMP coefficients. Use `--symmetrize-pmp` only if you intend to verify the problem obtained by averaging the two triangles. [Output formats](../../docs/usage.md#read-and-verify-the-result)

## Options and exit status

| Option | Effect |
|---|---|
| `--tol REL` | Feasibility tolerance relative to each block's scale. The default is `1e-10`. Use `0` to require exact feasibility for the lower bound. |
| `--objtol REL` | Relative objective comparison tolerance when using `--out`. The default is `1e-25`. |
| `--prec BITS` | Checker arithmetic precision. The default is 1024 bits. |
| `--report FILE` | Write per-block diagnostics. |
| `--status-json FILE` | Write the verdict, bracket, and metadata-binding status for scripts. |

| Status | Meaning |
|---|---|
| 0 | All requested checks passed, including a bracket if required. |
| 1 | At least one requested mathematical check failed or could not be certified. |
| 2 | The input, arguments, or requested status report could not be processed. |

Run `sdp0-verify --help` for the full option list.
