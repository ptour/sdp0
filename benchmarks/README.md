# Performance and parity

## Public benchmark

The [pairwise example](../examples/README.md#4-pairwise-constraints-on-a-gpu) uses only synthetic data. With 32 variables and 496 two-by-two blocks, its exact optimum is $16\sqrt{2}$, about 22.627417.

We ran **SDP0 0.5.0-beta.1** on a Xeon Gold 5215 node with one A100 PCIe 40 GB. Both backends used the same executable, 512 bits, four host threads, one BLAS thread and no compression. Each timing below is the median of three separate processes. Solve times include input and output. Verification is timed separately on the CPU.

| Backend | Solve (s) | Verify (s) |
|---|---:|---:|
| CPU (CRT) | 8.6003 | 0.0687 |
| A100 | 6.0319 | 0.0606 |

All six certified intervals contained the exact optimum and had width below `3e-29`. The time ratio of 1.43× describes this input and machine. [Individual timings and interval widths](pairwise.csv)

From the repository root after a [GPU build](../INSTALL.md#quick-install), use a fresh output folder.

```sh
mkdir -p runs
python3 examples/pairwise.py runs/pairs32.json --size 32
python3 benchmarks/run.py runs/pairs32.json runs/pairs32-cpu --bin build-gpu --backend crt --bits 512 --threads 4 --repeat 3
python3 benchmarks/run.py runs/pairs32.json runs/pairs32-gpu --bin build-gpu --backend gpu --bits 512 --threads 4 --repeat 3
```

With a CPU-only build, use `--bin build` in the CPU command and skip the GPU command. Compare the three `solve_s` values in each `results.csv` and check `settings.json` for the input hash. The measured JSON had SHA-256 `4bc421693d6cb72f223bd6394d116942fdac44bc477d9f41e9c75ef2af848277`.

The remaining tables use private inputs. They document performance on other workloads and the historical comparison with SDPB. Those exact inputs are unavailable in this distribution.

## CPU and A100 results

**SDP0 0.5.0-beta.1**, 512 bits, no compression, error and gap thresholds `1e-30`. Both backends used the same executable on a Xeon Gold 5215 node with one A100 PCIe 40 GB, four host threads and one OpenBLAS thread. The build used GCC 11.5, CUDA 13.5, GMP 6.3, MPFR 4.2.1, FLINT 3.3.1 and OpenBLAS 0.3.31.

Times are median command wall times in seconds, including input and output. Every solve had a rigorous bracket on the original JSON. The separate CPU verification time is excluded. [Individual timings including optional compression](timings.csv)

| Variables | Blocks | Repetitions | CPU (s) | A100 (s) | CPU / A100 |
|---:|---:|---:|---:|---:|---:|
| 10 | 82 | 3 | 1.96 | 2.86 | 0.68× |
| 26 | 322 | 3 | 14.77 | 6.44 | 2.29× |
| 50 | 722 | 1 | 48.25 | 13.02 | 3.71× |

The smallest case finished faster on CPU. GPU startup and transfers are included. Compare backends on a representative input before choosing one.

### Measure your own input

For a larger public workload, follow the [GPU example](../examples/README.md#4-pairwise-constraints-on-a-gpu). Its optimum is known analytically.

From the repository root, use a fresh output directory for each experiment. The [runner](run.py) needs Python 3 and the two built programs.

```sh
python3 benchmarks/run.py examples/three_blocks.pmp.json runs/benchmark --repeat 3
```

The runner writes `settings.json`, `results.csv` and a log per repetition. It stops on failed convergence or certification. For GPU, add `--bin build-gpu --backend gpu` after the [optional GPU build](../INSTALL.md#optional-gpu-build). For a compression comparison, add `--mode none strict tol`. Check [the limitations of compression](../docs/troubleshooting.md#the-result-changes-with-compression) before using it.

## Experimental SDPB comparison

In December 2026 we compared the experimental CPU and GPU branches of SDPB with the **SDP0 development build 0.4.0** (`7a8d247`). SDP0 used its default `tol` compression. The SDP0 beta keeps all rows by default. These historical timings describe the tested builds and are separate from the [certified beta measurements](#cpu-and-a100-results).

[Download the measurements](sdpb-comparison.csv) · [SDPB credits and references](../README.md#credits-and-references) · [Upstream experimental branches](https://github.com/davidsd/sdpb/blob/master/docs/Experimental.md)

Each row below represents a single run per solver on the same degree-zero PMP. Both the primal and dual error thresholds and the duality gap threshold were `1e-10`. Each solver wrote `y`. **Solver seconds** are the integer runtimes reported in `out.txt`. They exclude the separate SDPB conversion step. Internal timers can cover different work, so we also give CPU wall times starting from JSON. Ratios divide experimental SDPB time by SDP0 time using the same timing convention.

### CPU · 512 bits

SDPB 3.1.0 and [`sdp-points` PR #359](https://github.com/davidsd/sdpb/pull/359) (`b245b61e`) each used 16 MPI ranks. SDP0 used the CRT backend with 16 threads. We solved each input from scratch, with no seed or opt-in two-set encoding. Each case was run on one node. The 122-variable case used two Xeon Silver 4110 processors. Inputs A and C ran on a different node. For D and E we ran the solvers sequentially on the same 16 cores with one BLAS thread per process, on three node types. We used GCC 11.5 and OpenBLAS 0.3.34 for SDPB and 0.3.30 for SDP0. We did not run SDPB 3.1.0 on D or E (—). Compare solvers within each row.

| Input | Variables | Iterations (3.1.0 / experimental / SDP0) | 3.1.0 (s) | sdp-points (s) | SDP0 (s) | Experimental / SDP0 |
|---|---:|---:|---:|---:|---:|---:|
| A | 50 | 222 / 220 / 220 | 775 | 634 | 331 | 1.92× |
| B | 122 | 244 / 244 / 244 | 646 | 505 | 321 | 1.57× |
| C | 290 | 306 / 304 / 304 | 1374 | 1275 | 586 | 2.18× |
| D | 626 | — / 276 / 276 | — | 1015 | 1074 | 0.95× |
| E | 1090 | — / 187 / 187 | — | 1132 | 1347 | 0.84× |
| D · EPYC 7282 | 626 | — / 276 / 276 | — | 1409 | 747 | 1.89× |
| E · EPYC 7282 | 1090 | — / 187 / 187 | — | 1517 | 990 | 1.53× |
| D · Xeon Silver 4210 | 626 | — / 276 / 276 | — | 2022 | 1114 | 1.82× |
| E · Xeon Silver 4210 | 1090 | — / 187 / 187 | — | 2170 | 1335 | 1.63× |

**CPU wall time from JSON**, in seconds (D and E on the Xeon Gold 5215 node). SDPB totals add the elapsed times of `pmp2sdp` and `sdpb`. SDP0 reads JSON in a single command. Input generation and independent verification are excluded.

| Input | 3.1.0 conversion + solve | sdp-points conversion + solve | SDP0 |
|---|---:|---:|---:|
| A | 303.15 + 780.43 = 1083.58 | 140.24 + 642.63 = 782.87 | 337.93 |
| B | 21.16 + 648.82 = 669.98 | 31.55 + 508.49 = 540.04 | 329.27 |
| C | 43.47 + 1379.24 = 1422.71 | 55.76 + 1280.02 = 1335.78 | 599.31 |
| D | — | 15.17 + 1016.68 = 1031.85 | 1085.12 |
| E | — | 17.11 + 1133.40 = 1150.51 | 1359.54 |

Rows D and E without a node name ran on Xeon Gold 5215. There, experimental SDPB was faster on D and E even including conversion; on the EPYC 7282 and Xeon Silver 4210 nodes SDP0 was faster. The hardware and block counts vary across cases, so these timings cannot establish a crossover point.

All 17 CPU solves reported primal-dual optimality. On D and E the two solvers agreed on both primal and dual objectives to relative differences below `2e-24`. For the 122-variable problem the three primal objectives agreed to at least 20 significant digits. Agreement between programs does not certify the input or the optimum.

### One A100 · 768 bits

We tested [`gpu-sdpa` PR #336](https://github.com/davidsd/sdpb/pull/336) (`20f3d26`) on an NVIDIA A100 SXM4 80 GB with 16 AMD host cores. **Local patch `7e4acb96`** guarded the SM90 cluster kernels and selected the branch's existing non-cluster fallback on SM80. This changes the execution path. The ratios cannot predict performance on H100 or H200 hardware.

SDPB converted the JSON with `pmp2sdp` and did not use direct SDPA input. SDPB used 16 ranks for conversion and one MPI rank with `--gpu` for the solve. The SDPB build used CUDA 13.2.1, GCC 12.2 and Open MPI 4.1.5. SDP0 used CUDA, 16 host threads and `SDP0_SCHUR_GROUP=4`.

`gpu-sdpa` groups blocks into chunks of `SDPB_GPU_CHUNK_BLOCKS` blocks (default 16; 0 means one chunk per block size). With thousands of small blocks this setting changed its time by 2–4×, so we give the default and the fastest value we tried. The ratio and peak device memory refer to the fastest setting.

| Input | Variables | Blocks | Iterations each | gpu-sdpa default (s) | gpu-sdpa fastest (s) | SDP0 (s) | Experimental / SDP0 | Peak device GB (SDPB / SDP0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 50 | 16,802 | 220 | 4073 | 962 (4096) | 158 | 6.1× | 15.2 / 0.7 |
| B | 122 | 6,002 | 244 | 1683 | 456 (256) | 72 | 6.3× | 4.5 / 0.7 |
| C | 290 | 6,002 | 304 | 2238 | 726 (0) | 113 | 6.4× | 24.2 / 1.1 |
| D | 626 | 3,302 | 276 | 1253 | 421 (0) | 139 | 3.0× | 19.5 / 1.6 |
| E | 1090 | 2,202 | 187 | 702 | 317 (0) | 213 | 1.5× | 16.1 / 2.4 |

Primal objectives agreed to approximately 20–22 significant digits on the first three problems and about 25 on D and E. Conversion took roughly 72, 43 and 38 seconds on A, B and C respectively. The CSV leaves unavailable wall times blank. Device memory was sampled once per second using `nvidia-smi` and can miss short peaks.

The ratio drops from about 6× on inputs A–C to 1.5× on input E. The variable count increases while the block count decreases. On E, factoring the Schur complement alone took 102 of SDP0's 213 seconds. These five points do not isolate the effect of problem size or establish a crossover.

### Run a matched comparison with the current beta

The following Bash commands illustrate how to compare solvers on the included three-block example. It is a small installation check. Substitute a representative JSON file for timing. Put the selected SDPB build on PATH, use a fresh output directory and keep the same input for each solver.

```bash
set -e
run=$(mktemp -d)
echo "$run"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cp examples/three_blocks.pmp.json "$run/input.json"
sha256sum "$run/input.json"
opts=(--precision 512 --dualityGapThreshold 1e-10 --primalErrorThreshold 1e-10
      --dualErrorThreshold 1e-10 --maxIterations 500 --verbosity 2 --writeSolution y)
time mpirun -n 1 pmp2sdp --precision 512 -i "$run/input.json" -o "$run/sdp"
time mpirun -n 1 sdpb -s "$run/sdp" -o "$run/sdpb" -c "$run/ck" \
  --noFinalCheckpoint "${opts[@]}"
for mode in none tol; do
  time ./build/sdp0 --input "$run/input.json" -o "$run/sdp0-$mode" \
    --threads 1 --backend crt --compressMode "$mode" "${opts[@]}"
done
```

For GPU runs use a compatible SDPB GPU build, change **both** precisions to 768, use one rank for this example and run `mpirun -n 1 sdpb --gpu`. Use a GPU build of SDP0 with `--backend gpu` and export `SDP0_SCHUR_GROUP=4`. Record the hardware, any patches, commits and actual compression mode. Check each `out.txt` for convergence and compare both objectives, gap, residuals and iterations before comparing time. Repeat on an idle node and report medians. To certify an SDP0 result, save `y,X` in a separate run and check the original JSON with [sdp0-verify](../tools/verify/README.md).

## Reproduce the parity check

Build the solver and checker and run the test from the repository root. The test reads the bundled SDPB 3.1.0 reference outputs, so no SDPB installation is required. [Build and test](../INSTALL.md#build-and-test)

```sh
OPENBLAS_NUM_THREADS=1 ctest --test-dir build -R '^parity_reg$' --output-on-failure
```

The test checks termination reasons, iteration counts, objectives, and per-iteration metrics at 512 bits. For each of the three inputs it runs the MPFR reference backend, the CPU CRT backend, and the CPU CRT backend with compression. When available, the checker tests feasibility and objective agreement within tolerance for the optimal cases and rejects the infeasible candidate. The checker suite also exercises rigorous two-sided brackets. [Test source](../tests/test_parity_reg.cpp) · [SDPB reference fixtures](../tests/data/sdpb_ref/)
