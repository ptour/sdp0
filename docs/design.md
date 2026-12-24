# SDP0 design

For a problem with many small positivity constraints, SDP0 does the block-local work first. It combines the results into one dense Newton system with one row and column per free variable. This is the SDPB predictor–corrector method specialized to constant blocks. [SDPB paper](https://arxiv.org/abs/1502.02033)

```mermaid
flowchart TD
    PMP["Degree-zero PMP JSON"] --> Load["Eliminate normalization and pack coefficient maps"]
    Load --> Solve["Assemble and solve the Newton system"]
    Solve --> Output["Objectives, y.txt, and optional X.txt"]
    PMP -.-> Verify["Optional verification with Arb"]
    Output -.-> Verify
    Verify --> Bounds["Lower bound or two-sided bracket"]
```

## From PMP to block maps

The input defines an objective vector $b_{\mathrm{raw}}$, a normalization vector $n$, and symmetric coefficient matrices $M_{j,a}$. The problem is

$$
\max_z b_{\mathrm{raw}}^\mathsf{T} z
\quad\text{subject to}\quad
n^\mathsf{T} z=1,\qquad
M_j(z)=\sum_a z_a M_{j,a}\succeq 0\quad\text{for every block }j.
$$

SDP0 solves the normalization equation for the coordinate with the largest $|n_a|$, choosing the first on ties. The remaining coordinates form $y$. The upper-triangular entries of each block then take the form $c_j-B_j y$, with constant terms $c_j$ and coefficient map $B_j$. A 1×1 block contributes a row to a batch of scalar inequalities. The input can be prepared from JSON during a solve or saved in packed form as a single `.sdp0` file. [Problem representation](../include/sdp0/problem.hpp) · [Input format](usage.md#input-format)

## One predictor–corrector iteration

The primal variables are $(x,X)$ and the dual variables are $(y,Y)$. The matrices $X$ and $Y$ contain the cone blocks. Each iteration computes a search direction for all four variables while keeping the cone blocks positive definite.

1. **Measure progress.** Compute the primal and dual residuals, the objectives, the duality gap, and the barrier parameter from the current iterate.
2. **Form a smaller Newton system.** The search equations give a small positive-definite matrix $S_j$ for each block. Eliminating the block-local variables gives the Schur complement $Q=\sum_j B_j^\mathsf{T}S_j^{-1}B_j$. Scalar inequalities contribute weighted row products. The resulting dense $Q$ has one row and column per free coordinate.
3. **Solve twice with one factorization.** Factor $Q$ once. The predictor estimates the next step, and the corrector uses that estimate to form a new right-hand side. Each solve reuses the same factors, then recovers the full direction by back-substitution.
4. **Choose a step that preserves positivity.** Scalar inequalities give direct step bounds. For matrix blocks, SDP0 estimates the bound from the scaled Newton direction and checks positive definiteness with high-precision Cholesky before accepting the update.

The iteration stops when the feasibility and gap thresholds are met or a termination limit is reached. [Interior-point implementation](../src/ipm/ipm.cpp)

## Compression and high-precision arithmetic

Proportional rows within a block can be represented as $B_j=E_j\widetilde{B}_j$. Each row of $E_j$ selects and scales one representative row, or represents zero. With compression enabled, SDP0 uses the same representation for residuals, search directions, and Schur assembly. The compressed contribution is

$$
\widetilde{B}_j^\mathsf{T}(E_j^\mathsf{T}S_j^{-1}E_j)\widetilde{B}_j.
$$

Row detection uses finite tolerances. Even small coefficient changes can move the optimum of an ill-conditioned problem. For an uncompressed reference, start from the original PMP JSON and use `--noCompress`. [Compression implementation](../src/core/compression.cpp)

The original or compressed coefficient maps are packed into contiguous arrays with an exponent and a fixed number of limbs per value. During Schur assembly, SDP0 forms weighted rows in tiles and reuses the tile buffers.

For CRT–BLAS, SDP0 scales the columns by powers of two, rounds to integers, and computes products of their residues modulo small primes. The primes and accumulation lengths are chosen so the FP64 BLAS operations on the residues are exact integer operations. The Chinese Remainder Theorem then reconstructs the integer results, which are scaled back to the working precision. The scaling and rounding determine the accuracy of the reconstructed product.

What is exact and what is not:

- **Exact.** With primes $p<2^{23}$ and residues centered in $[-(p-1)/2,(p-1)/2]$, a product accumulated over $T$ rows satisfies $T\,((p-1)/2)^2+(p-1)/2\le 2^{53}$ for the tile sizes used, so every double-precision BLAS accumulation is an exact integer operation regardless of blocking or operation order. The build forbids fast-math and fused multiply-add in these files, and the GPU backend checks cuBLAS for integer exactness at start-up. The modulus is chosen larger than twice the largest possible integer result, so the reconstruction is exact as well.
- **Rounded.** Converting the weighted rows to fixed-point integers rounds them at the working precision plus guard bits. This is the same kind of rounding as any multiprecision floating-point product, and it is the only approximation in the Schur assembly. If a column scale predicted from the previous iteration turns out too small, the assembly is repeated with corrected scales.
- **Consequence.** The `crt` and `gpu` backends are not bit-identical to the plain MPFR backend `ref`, but agree with it to roughly the working precision; the test suite compares them, and compares `gpu` with `crt`. [Packed storage](../include/sdp0/packed.hpp) · [CRT implementation](../src/core/crt.cpp)

| Backend | Numerical work |
|---|---|
| `ref` | MPFR reference implementation for checking small problems. |
| `crt` | Default CPU backend. Assembles $Q$ in tiles and uses CRT-BLAS products in a recursive, equilibrated Cholesky factorization. |
| `gpu` | Uses cuBLAS and GPU kernels for the large matrix products and coefficient-map passes. Coefficients stay in device memory when they fit and stream in tiles otherwise. The host still runs the interior-point loop and solves the triangular systems. |

The configured precision is used by default. `--adaptivePrecision` allows the solver to form and factor the Newton system at lower precision early in the run, then increase precision as needed. [Backend interface](../include/sdp0/backend.hpp) · [CPU backend](../src/backend_cpu/crt_backend.cpp) · [GPU backend](../src/backend_cuda/cuda_backend.cu)

## From a numerical solution to a certified bound

SDP0 exports `y.txt` and, on request, primal matrices in `X.txt` in the input block order. The standalone verifier uses the original PMP. It reconstructs $z$ from $y$ and checks every block with Arb interval arithmetic. A feasible $z$ gives a lower bound on the maximum. The verifier can also correct the primal matrices and certify an upper bound. When both endpoints certify, their interval encloses the optimum of the original decimal problem. [Verifier guide](../tools/verify/README.md) · [Worked examples](../examples/README.md)
