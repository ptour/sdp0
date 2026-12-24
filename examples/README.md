# Four examples with known answers

[Build the CPU version](../INSTALL.md#build-and-test) first. Run these commands from the top of the project. The first three problems use the CPU and include the JSON input. The fourth generates a larger problem and runs it on an NVIDIA GPU.

| Example | What you learn | Exact maximum |
|---|---|---|
| [Interval](#1-find-the-end-of-an-interval) | Read a solution | 2 |
| [Three blocks](#2-mixed-scalar-and-matrix-constraints) | Verify both bounds | $1/\sqrt{2}$ |
| [Unit disk](#3-optimize-over-a-disk) | Encode two unknowns in a matrix | 5 |
| [Pairwise constraints](#4-pairwise-constraints-on-a-gpu) | Generate and solve 2,016 blocks on a GPU | $32\sqrt{2}$ |

## 1. Find the end of an interval

Maximize $x$ with $0 \le x \le 2$. The answer is **2**.

```sh
./build/sdp0 -i examples/interval.pmp.json -o runs/interval
cat runs/interval/out.txt
```

Look for `found primal-dual optimal solution` and an objective close to 2. A string of nines just below 2 is normal.

The [input](interval.pmp.json) writes the two inequalities as one-by-one matrices containing $x$ and $2-x$. To express the constant 2, the file uses two coordinates $(x,t)$ and fixes $t=1$.

| JSON field | Coefficients | Meaning |
|---|---|---|
| `objective` | `["1","0"]` | Maximize $x$ |
| `normalization` | `["0","1"]` | Set $t=1$ |
| First block | `["1"],["0"]` | $x \ge 0$ |
| Second block | `["-1"],["2"]` | $2t-x \ge 0$ |

In each block the nested arrays select the row, column, coordinate and polynomial power. The last array has one entry for degree zero. Use decimal strings to preserve the digits of your coefficients.

## 2. Mixed scalar and matrix constraints

The [second input](three_blocks.pmp.json) maximizes $x$ with $x\le 1$ and two positive semidefinite matrices.

```math
\begin{pmatrix}1&x\\x&1\end{pmatrix},
\qquad
\begin{pmatrix}1&x&0\\x&1&x\\0&x&1\end{pmatrix}
```

The first matrix allows $x$ up to 1. The smallest eigenvalue of the second is $1-\sqrt{2}|x|$, so the maximum falls to **$1/\sqrt{2} \approx 0.7071067811865475$**.

```sh
./build/sdp0 -i examples/three_blocks.pmp.json -o runs/three-blocks --writeSolution y,X
cat runs/three-blocks/out.txt
```

The extra option saves the matrices needed to verify the upper bound. Check both endpoints against the original input.

```sh
./build/sdp0-verify --pmp examples/three_blocks.pmp.json \
  --y runs/three-blocks/y.txt --out runs/three-blocks/out.txt \
  --X runs/three-blocks/X.txt --tol 0 --max-bracket-width 1e-25
```

Look for `RIGOROUS BRACKET` and `BRACKET WIDTH PASS`. The two bounds enclose the exact optimum and differ by at most $10^{-25}$.

## 3. Optimize over a disk

Suppose you can choose two nonnegative quantities $x,y$ with $x^2+y^2 \le 1$. What is the largest possible value of $3x+4y$?

The [input](disk.pmp.json) encodes the disk using a single matrix and adds one scalar block for each nonnegativity condition.

```math
\begin{pmatrix}1+x & y \\ y & 1-x\end{pmatrix} \succeq 0
```

The eigenvalues are $1 \pm \sqrt{x^2+y^2}$. The matrix therefore enforces exactly the disk constraint. The coordinates are $(x,y,t)$ with $t=1$. The upper-left entry uses coefficients $(1,0,1)$, the off-diagonal uses $(0,1,0)$ and the lower-right uses $(-1,0,1)$.

```sh
./build/sdp0 -i examples/disk.pmp.json -o runs/disk --writeSolution y,X
cat runs/disk/y.txt
./build/sdp0-verify --pmp examples/disk.pmp.json --out runs/disk/out.txt \
  --y runs/disk/y.txt --X runs/disk/X.txt --tol 0 --max-bracket-width 1e-25
```

After the `2 1` header, expect $x \approx 0.6$ and $y \approx 0.8$. Cauchy–Schwarz gives $3x+4y \le \sqrt{3^2+4^2}=5$, and $(3/5,4/5)$ attains it.

## 4. Pairwise constraints on a GPU

Start with the [GPU build](../INSTALL.md#optional-gpu-build) or follow the [remote GPU walkthrough](../INSTALL.md#remote-installation-over-ssh). This run uses one NVIDIA GPU. Python 3 generates the input using only its standard library.

Now maximize the sum of $n$ variables. For every pair $i<j$, use the disk matrix above with $x=x_i$ and $y=x_j$. At $n=64$ this gives 2,016 distinct two-by-two blocks. The [generator](pairwise.py) writes one block at a time and refuses to overwrite an existing file.

```sh
mkdir -p runs
python3 examples/pairwise.py runs/pairs.json --size 64
./build-gpu/sdp0 -i runs/pairs.json -o runs/pairs --backend gpu \
  --threads 4 --precision 512 --writeSolution y,X
./build-gpu/sdp0-verify --pmp runs/pairs.json --out runs/pairs/out.txt \
  --y runs/pairs/y.txt --X runs/pairs/X.txt --tol 0 --max-bracket-width 1e-20
```

Each pair satisfies $x_i+x_j \le \sqrt{2}$. Summing counts every variable $n-1$ times. Taking every variable equal to $1/\sqrt{2}$ attains the upper bound $n/\sqrt{2}$, about **45.254833995939** for 64 variables. The verifier runs on CPU.

On one A100 PCIe 40 GB with four host threads, a single 512-bit run took about 20 seconds including input and output. The checker returned `BRACKET WIDTH PASS` with width below `3.14e-29`. Use the bound to check your run. Timings depend on the machine.

For a small CPU check, generate a fresh file with `--size 4`, use the programs under `build/` and set `--backend crt`. Expect $2\sqrt{2}$. Doubling the number of variables roughly quadruples the block count and increases the JSON size about eightfold.

## Optional Python interface

The [Python demo](../python/demo.py) keeps only the two-by-two matrix from the second problem. Its optimum is 1. Use Python 3.10 or later with the standard library. The helper calls the same two programs and puts the constant coordinate first.

```sh
python3 python/demo.py
```

Run this command from the repository root. If you are already in `python/`, use `python3 demo.py`. The [Python guide](../python/README.md#gpu-example) shows how to select a GPU with `backend="gpu"` or use a custom build.

## Optional Mathematica interface

Open [Example.nb](../mathematica/Example.nb) in Mathematica. Evaluate the cells in order with **Shift+Enter**. The first cell loads the [package](../mathematica/SDP0.m) from the notebook folder. Both examples use the compiled solver and verifier directly.

```wolfram
Get[FileNameJoin[{NotebookDirectory[], "SDP0.m"}]]
```

To reproduce the second example, try the [unit disk](#3-optimize-over-a-disk). Each matrix in the list must be positive semidefinite. The last two matrices impose nonnegative coordinates.

```wolfram
Clear[x, y];
result = SDP0Solve[3 x + 4 y, {x, y}, {
  {{1 + x, y}, {y, 1 - x}},
  {{x}},
  {{y}}
}];
result["Objective"]
result["Bracket"]
result["Directory"]
```

Expect an objective near **5** and a rigorous interval containing 5. The objective and interval endpoints are strings to preserve the solver's digits. The directory contains the generated JSON, solution, logs and certificate.

Use affine expressions with integer coefficients and unassigned variables. For example, write a constraint with halves as an equivalent matrix multiplied by two. Machine reals and nonlinear terms are rejected. The helper uses uncompressed input and returns a `Failure` if the solve or certification fails.

By default, the package finds both binaries in `build/`, uses one CPU thread at 512 bits and creates a new temporary directory for each call. Append options after the list of matrices to customize a run. In the example notebook, define `root = DirectoryName[NotebookDirectory[]]` for the paths below.

| Option | Example |
|---|---|
| Save files in a new directory | `"Directory" -> FileNameJoin[{root, "runs", "disk-wl"}]` |
| Use installed tools | `"BinaryDirectory" -> FileNameJoin[{$HomeDirectory, ".local", "bin"}]` |
| Change precision or threads | `"PrecisionBits" -> 768, "Threads" -> 4` |
| Use a GPU on the kernel's machine | `"Backend" -> "gpu"` |

[Input and output reference](../docs/usage.md) · [Understanding the checker](../tools/verify/README.md)
