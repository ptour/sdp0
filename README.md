# SDP0

SDP0 is optimized for **semidefinite programs (SDPs)** with **degree-0 (constant) polynomial blocks**, a common structure in some numerical works in high-energy theoretical physics known as "S-matrix bootstrap".

It implements [SDPB](https://github.com/davidsd/sdpb)’s primal–dual algorithm in a setting specialized to S-matrix bootstrap and runs on multicore CPUs or NVIDIA GPUs via CUDA (see how to refer at the bottom of the page).

**[Install](INSTALL.md) · [Remote GPU](INSTALL.md#remote-installation-over-ssh) · [Examples](examples/README.md) · [Benchmarks](benchmarks/README.md) · [Command reference](docs/usage.md)**

SDP0 finds the largest value of a linear objective subject to matrix inequalities. You supply the matrices and the quantity to maximize. SDP0 returns a candidate solution, its objective value and an estimate of the numerical error. A separate program, `sdp0-verify`, can prove upper and lower bounds on the optimum.

For example, how large can $x$ be if the following matrix must have no negative eigenvalues?

```math
\begin{pmatrix}1 & x \\ x & 1\end{pmatrix}
```

Its eigenvalues are $1+x$ and $1-x$, so the answer is **1**. SDP0 handles many such conditions at once. The matrix entries can depend linearly on the unknowns. “Degree zero” means there is no additional polynomial variable.

More generally, SDP0 takes a vector of unknowns $z$, a linear objective $b$, a normalization vector $n$ and constant symmetric matrices $M_{j,a}$. It solves

```math
\max_z \; b^{\mathsf{T}}z
\qquad\text{subject to}\qquad
n^{\mathsf{T}}z=1, \quad \sum_a z_a M_{j,a} \succeq 0 \quad \text{for every block } j.
```

A one-by-one block represents an ordinary linear inequality. A larger block requires all its eigenvalues to be nonnegative. The [input guide](docs/usage.md#input-format) shows how the coefficients are stored in JSON.

## Install

From the repository root, choose one command.

| Target | Command |
|---|---|
| CPU | `./install.sh` |
| NVIDIA GPU on this machine | `./install.sh --gpu` |
| CPU over SSH | `./install.sh --remote --cpu` |
| NVIDIA GPU over SSH | `./install.sh --remote --gpu` |

The installer builds both programs, runs the tests and verifies a small example. On Linux it can build missing libraries with your approval. Run `./install.sh --remote` to choose CPU or GPU interactively. The [remote installer](INSTALL.md#remote-installation-over-ssh) asks for an SSH destination and a new folder, then sends the committed Git snapshot. For ZIP downloads or scheduled clusters, see [manual remote setup](INSTALL.md#manual-remote-gpu-setup).

[Installer options](INSTALL.md#installer-options) · [Manual installation](INSTALL.md#manual-installation)

## Usage

All three interfaces support CPU and NVIDIA GPU solves without an SDPB installation. They use the CPU by default. After `./install.sh --gpu`, select the GPU with `--backend gpu` on the command line, `backend="gpu"` in [Python](python/README.md#gpu-example) or `"Backend" -> "gpu"` in [Mathematica](mathematica/README.md#gpu-example). Verification runs on the CPU.

For a remote GPU, run Python or the Mathematica kernel on the GPU host. The installer uses SSH for setup only.

| Interface | First run |
|---|---|
| [Command line](docs/usage.md) | Run the example below with a JSON input file. |
| [Python](python/README.md) | Run `python3 python/demo.py` from the repository root or `python3 demo.py` from `python/`. |
| [Mathematica](mathematica/README.md) | Open [Example.nb](mathematica/Example.nb) and evaluate the cells in order with **Shift+Enter**. |

### Command-line example

After automatic installation, use the commands printed at the end of the installer. For a [remote install](INSTALL.md#remote-installation-over-ssh), connect first and use the exact directory you chose on the server.

For a manual CPU build, run the following from the source folder. For a manual GPU build, use `./build-gpu/sdp0` and add `--backend gpu`.

```sh
./build/sdp0 -i examples/three_blocks.pmp.json -o runs/first-matrix --writeSolution y,X
cat runs/first-matrix/out.txt
```

This example adds a third row and column to the matrix above and keeps the original constraint. The extra constraint lowers the maximum from 1 to $1/\sqrt{2}$. Look for `found primal-dual optimal solution` and an objective near **0.7071067811865475**.

| Try next | What it shows |
|---|---|
| [Interval](examples/README.md#1-find-the-end-of-an-interval) | How to encode a constant and two linear inequalities |
| [Three blocks](examples/README.md#2-mixed-scalar-and-matrix-constraints) | How to prove upper and lower bounds on the answer above |
| [Unit disk](examples/README.md#3-optimize-over-a-disk) | How to read the optimal values of two variables |
| [Pairwise constraints on GPU](examples/README.md#4-pairwise-constraints-on-a-gpu) | How to generate and solve a problem with 2,016 matrix blocks |

If your GPU is on another machine, follow the [remote GPU walkthrough](INSTALL.md#remote-installation-over-ssh).

## How does it compare with SDPB?

**[SDPB also has experimental CPU and GPU solvers](https://github.com/davidsd/sdpb/blob/master/docs/Experimental.md).** They include support for constant matrices. If you already use SDPB, see [`sdp-points` on CPU](https://github.com/davidsd/sdpb/pull/359) and [`gpu-sdpa` on GPU](https://github.com/davidsd/sdpb/pull/336).

SDP0 is an independent implementation of SDPB's primal–dual predictor–corrector algorithm. The main difference is how it stores the problem and computes each step.

- **One process.** SDP0 reads the original degree-zero JSON directly and uses CPU threads or one NVIDIA GPU. Existing SDPB workflows can use [command adapters](docs/usage.md#use-an-existing-sdpb-workflow). For positive-degree polynomials or distributed solves, use [SDPB](https://github.com/davidsd/sdpb). MPI support in SDP0 is planned for later.
- **Many small blocks.** To reduce memory use, SDP0 packs the coefficients together, batches scalar inequalities and assembles the dense Schur complement in tiles. The matrix still has one row and column per free variable and must fit on one machine.
- **Arbitrary precision.** The CPU and GPU implementations use modular arithmetic to turn large integer products into batches of ordinary matrix multiplications. See the [numerical design](docs/design.md) for the arithmetic assumptions and the MPFR reference backend.
- **Independent verification.** The standalone checker uses Arb interval arithmetic on the original JSON. It can certify a bound even when the solve used a different arithmetic backend.

### Measured solver time in seconds

These measurements used the **SDP0 development build 0.4.0**. The current beta is 0.5.0-beta.1. Each pair took the same number of iterations. The CPU runs used 512 bits and the A100 runs used 768 bits. CPU hardware varied by problem, so compare solvers within each row and platform.

| Variables | CPU · SDPB experimental (s) | CPU · SDP0 (s) | A100 · SDPB experimental (s) | A100 · SDP0 (s) |
|---:|---:|---:|---:|---:|
| 50 | 634 | 331 | 962 | 158 |
| 122 | 505 | 321 | 456 | 72 |
| 290 | 1275 | 586 | 726 | 113 |
| 626 | 1015 | 1074 | 421 | 139 |
| 1090 | 1132 | 1347 | 317 | 213 |

On CPU, SDP0 was faster on the first three inputs. On the last two, experimental SDPB was faster on the node shown (Xeon Gold 5215), and SDP0 was 1.5–1.9× faster on two other node types. On the A100, SDP0 was faster on all five. Each time comes from one run and excludes separate SDPB conversion. We patched SDPB to use its fallback kernel on the A100, and give its time at the fastest chunk setting we tried (`SDPB_GPU_CHUNK_BLOCKS`). SDP0 used approximate compression, which the current beta leaves off by default. [Benchmark details, current beta timings and data](benchmarks/README.md)

## Reading a result

Check the [termination reason](docs/troubleshooting.md#reading-the-termination-reason) in `out.txt`. A successful exit can also mean the iteration limit was reached. Numerical convergence alone does not prove a bound, and SDP0 cannot certify infeasibility.

Keep the original JSON. Both optional compression modes, `strict` and `tol`, can change coefficients. If the result needs a proof, save `y,X` and [verify it against the original input](tools/verify/README.md). See [what the checker proves](docs/usage.md#what-the-checker-proves) for the limits of that guarantee.

## Where to look

The solver lives in [src](src/) and [include](include/). The [checker](tools/verify/), [tests](tests/) and [benchmarks](benchmarks/) are separate. The [Python module](python/sdp0.py) and [Mathematica package](mathematica/SDP0.m) each have a working example in the same folder. For existing SDPB workflows, see the [command adapters](scripts/sdpb-compat/).

[Release notes](CHANGELOG.md) · [Reproduce a CPU and GPU benchmark](benchmarks/README.md#public-benchmark)

## Credits and references

SDP0 **0.5.0-beta.1** is specialized research software by Mehmet Asım Gümüş, Simon Metayer and Piotr Tourkine (alphabetical order). AI coding agents (Claude Code, Codex, Antigravity) wrote much of the implementation under the authors' direction. The authors selected the algorithms and validation criteria. The authors and AI agents have tested it extensively. Human code review is ongoing. To [report a discrepancy](.github/ISSUE_TEMPLATE.md), include a shareable input, commands, version and platform. [MIT license](LICENSE) · [Citation](CITATION.cff) · DOI [10.5281/zenodo.25601116](https://doi.org/10.5281/zenodo.25601116)

Please cite SDPB as well as SDP0. We thank the SDPB authors and contributors, including David Simmons-Duffin, Walter Landry and Vasiliy Dommes. For the experimental branches and their underlying work, we credit David Simmons-Duffin, Vasiliy Dommes and Antoine Tilloy for [`sdp-points` #359](https://github.com/davidsd/sdpb/pull/359), and Antoine Tilloy, Zechuan Zheng, Vasiliy Dommes and David Simmons-Duffin for [`gpu-sdpa` #336](https://github.com/davidsd/sdpb/pull/336).

- D. Simmons-Duffin, [A semidefinite program solver for the conformal bootstrap](https://arxiv.org/abs/1502.02033).
- W. Landry and D. Simmons-Duffin, [Scaling the semidefinite program solver SDPB](https://arxiv.org/abs/1909.09745).
- C.-H. Chang, V. Dommes et al., [section 3.3 on CRT–BLAS](https://arxiv.org/abs/2411.15300).
