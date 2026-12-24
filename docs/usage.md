# Using SDP0

## Input format

SDP0 maximizes `objective · z` subject to `normalization · z = 1` and positive semidefiniteness of every block in `PositiveMatrixWithPrefactorArray`. A 1×1 block is a scalar inequality.

- Give `objective` and `normalization` the same length, with at least two coordinates and a nonzero normalization vector.
- Use square, symmetric matrices. Every entry contains one polynomial per coordinate of `z`. For degree zero, write a single decimal coefficient such as `["-1"]` or `["0"]`. Decimal strings preserve the input digits for both the solver and checker.
- If a block includes a `prefactor`, use a positive `constant`, set `base` to 1, and give an empty `poles` array.

SDP0 eliminates the coordinate with the largest absolute normalization coefficient and chooses the first index on ties. The entries in `y.txt` represent the remaining coordinates in their original order. [Complete interval input](../examples/interval.pmp.json) · [Problem formulation](design.md#from-pmp-to-block-maps)

## Solve from JSON

Run the examples from the repository root after building. Use `-i` to select the input and `-o` to write the result to a directory.

```sh
./build/sdp0 -i examples/three_blocks.pmp.json -o runs/three-blocks \
  --precision 512 --noCompress --writeSolution y,X
```

| Option | Effect |
|---|---|
| `--precision BITS` | Set the working precision. The default is 512 bits. |
| `--threads N` | Set the CPU worker count. The default is `SDP0_THREADS` when set or one otherwise. |
| `--backend crt\|ref\|gpu` | Select tiled CPU, MPFR reference, or GPU. The default is `crt`. |
| `--compressMode tol\|strict\|none` | JSON defaults to `none`. Use `tol` or `strict` to opt in. `--noCompress` selects `none`. |
| `--writeSolution y,X` | Export the remaining coordinates and the primal matrices. The default is `y`. |
| `--verbosity 2` | Print timings for individual solver phases. |

Run `./build/sdp0 --help` for the full option list.

Environment variables:

| Variable | Effect |
|---|---|
| `SDP0_THREADS` | Default for `--threads`. |
| `SDP0_SCHUR_GROUP` | GPU backend only. Number of 256-row tiles accumulated between modular reductions, from 1 to 64. The default is 4. It changes speed, not the result. |
| `SDP0_CUDA_FORCE_STREAM` | GPU backend only. Set to 1 to stream coefficients from host memory even when they would fit on the device. Intended for testing. |

`--input` is the preferred spelling for the input file. `-i` is accepted as a synonym, but in the SDPB-style invocation with `-s` it names the initial checkpoint directory instead.

## Convert a reusable binary input

For large inputs or repeated solves, `--convert-pmp` writes one `.sdp0` file. Choose precision and compression during conversion and use the same precision when solving. Raising solver precision later cannot recover digits rounded during conversion.

```sh
mkdir -p runs
./build/sdp0 --convert-pmp examples/three_blocks.pmp.json runs/three-blocks.sdp0 \
  --precision 512 --noCompress
./build/sdp0 -i runs/three-blocks.sdp0 -o runs/converted --precision 512 --writeSolution y,X
```

Conversion defaults to uncompressed rows. Loading a binary preserves its stored rows by default. Both `tol` and `strict` use finite tolerances and can change the coefficients used in the solve. For an uncompressed reference, use `--noCompress` when solving or converting the original JSON. Applying it to an already compressed binary expands the stored approximation. Keep the original JSON for certification.

## Read and verify the result

| File | Contents |
|---|---|
| `out.txt` | Termination reason, primal and dual objectives, gap, and residuals. |
| `y.txt` | The header `N 1` and one value per remaining coordinate. |
| `X.txt` | The number of blocks followed by each block's dimension and full primal matrix in original PMP order and coordinates. Request it with `--writeSolution y,X`. |
| `sdp0_meta.json` | Eliminated coordinate, compression mode, input identity and output hashes. |

A solve can return exit status 0 after reaching an iteration or time limit. Read `terminateReason` in `out.txt`. An optimal solve reports `found primal-dual optimal solution`. [All termination reasons](troubleshooting.md#reading-the-termination-reason)

To certify a bound, run the checker with the original PMP JSON and the exported solution. [Worked certificate](../examples/README.md#2-mixed-scalar-and-matrix-constraints) · [Verification guide](../tools/verify/README.md)

### What the checker proves

With `--tol 0`, a feasible point proves a lower bound on the maximum. With `X.txt`, the checker can also prove an upper bound. A positive tolerance can accept small violations, so a tolerance-only pass is diagnostic. The checker works with the original decimal coefficients. It cannot recover digits lost when preparing the input.

JSON solves and conversions keep every coefficient row by default. Both `tol` and `strict` can change the problem. Keep the original JSON and [check the solution](../tools/verify/README.md) against it. Start fresh checkpoints when changing compression. SDP0 does not certify infeasibility.

The GPU backend accepts at most 256 coefficient rows per block after any compression. If a block exceeds that limit, use `--backend crt` to keep the original input unchanged.

## Resume a run

Use `-c` to write a checkpoint. SDP0 automatically resumes a matching checkpoint in that directory for the same input, compression settings, and precision. This example stops early in a fresh checkpoint directory and then resumes to convergence.

```sh
./build/sdp0 -i examples/interval.pmp.json -o runs/interval-partial \
  -c runs/interval-checkpoint --maxIterations 10
./build/sdp0 -i examples/interval.pmp.json -o runs/interval-resumed \
  -c runs/interval-checkpoint
```

## Use an existing SDPB workflow

The adapters in `scripts/sdpb-compat/` accept common SDPB arguments for degree-zero inputs. The `sdp0-as-pmp2sdp` adapter writes `problem.sdp0` into the selected directory. The `sdp0-launch` adapter maps a launcher process count to `SDP0_THREADS` for a single-node solve.

```sh
./scripts/sdpb-compat/sdp0-as-pmp2sdp -i examples/interval.pmp.json \
  -o runs/interval-sdp --precision 512 --noCompress
./scripts/sdpb-compat/sdp0-launch -n 2 ./scripts/sdpb-compat/sdp0-as-sdpb \
  -s runs/interval-sdp -o runs/interval-compat --precision 512
```

The adapters look for `build/sdp0` by default. Set `SDP0_BIN` to use a different build. With `-s`, the `sdp0-as-sdpb` adapter interprets `-i` as an initial SDP0 checkpoint directory. To switch from SDPB, preprocess the original JSON again with the adapter. SDPB's preprocessed directories and checkpoints use different formats. The adapters do not take SDPB's program names, so they never shadow an installed SDPB. If a pipeline calls `sdpb` and `pmp2sdp` by name, link those names to the adapters in a directory that comes first on that pipeline's `PATH`. [Compatibility scripts](../scripts/sdpb-compat/)
