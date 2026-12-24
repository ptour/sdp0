# Install SDP0

Choose one route. Start in the SDP0 source folder.

| Where will SDP0 run? | Automatic | Manual |
|---|---|---|
| This computer, CPU | [`./install.sh`](#quick-install) | [CMake on CPU](#manual-installation) |
| This computer, NVIDIA GPU | [`./install.sh --gpu`](#quick-install) | [CMake for GPU](#optional-gpu-build) |
| Another machine, CPU | [`./install.sh --remote --cpu`](#remote-installation-over-ssh) | [Transfer](#1-send-the-source-from-your-laptop), then [build on CPU](#build-and-test) |
| Another machine, NVIDIA GPU | [`./install.sh --remote --gpu`](#remote-installation-over-ssh) from your laptop | [Transfer and build yourself](#manual-remote-gpu-setup) |

## Requirements

**Build (CPU)**

- A C++20 compiler and a build tool such as Make
- [CMake](https://cmake.org/) 3.20 or newer (3.24 or newer to detect the GPU architecture automatically)
- [GMP](https://gmplib.org/) and [MPFR](https://www.mpfr.org/)
- [FLINT](https://flintlib.org/) 3 or newer. The verifier uses its Arb module.
- A BLAS library with 32-bit integer arguments (LP64), such as [OpenBLAS](http://www.openblas.net/)
- OpenMP (optional, for multi-threading). On macOS, install `libomp`.

When the installer builds missing libraries, it uses GMP 6.3.0, MPFR 4.2.1, FLINT 3.3.1 and OpenBLAS 0.3.30.

**GPU build (optional):** a [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) with cuBLAS, a host compiler that it supports, and a compatible NVIDIA driver. The GPU backend has been tested on NVIDIA A100 cards only.

**Installer:** Bash and tar. To build missing libraries it also needs a C compiler, curl, gzip, sha256sum, m4, xz and several GB of temporary space. For the [remote installer](#remote-installation-over-ssh), your laptop needs Bash, Git and SSH, but no CUDA software.

**Interfaces (optional):** Python 3.10 or newer (standard library only) for the [Python interface](python/README.md), and Mathematica for the [Mathematica package](mathematica/README.md). SDP0 does not need SDPB, not even for the SDPB comparison test.

## Automatic installation

### Quick install

Open a Bash terminal in the folder containing `install.sh`. You need CMake 3.20 or newer, a C++20 compiler and a build tool such as Make. On macOS, install the [Homebrew dependencies](#macos-with-homebrew) first.

**CPU** — run this command on your computer.

```sh
./install.sh
```

**NVIDIA GPU** — instead, run this command in a shell with access to the GPU and CUDA Toolkit.

```sh
./install.sh --gpu
```

The installer builds both programs, runs the test suite, then solves and verifies a small example. Look for **REQUIRE-BRACKET PASS** and **Installation passed**. You can now [try the examples](examples/README.md). To use the commands from any folder in a new Bash session, run

```sh
source "$HOME/.local/opt/sdp0/env.sh"
sdp0 --version
```

The last lines of the installer show a complete first solve using the installed command. Expect a dual objective near **0.70710678**. Choose a new output directory to keep an earlier result.

The script leaves the CPU build in `build/` or the GPU build in `build-gpu/`. It installs both tools under `~/.local/opt/sdp0/bin` and writes `env.sh` under the same prefix. A new install to that prefix replaces the previous commands. It never uses sudo or changes your shell startup files.

### Remote installation over SSH

Use this route when SSH takes you directly to a Linux machine where you can compile and run programs. Your laptop needs Bash, Git, SSH and a Git checkout of SDP0. It needs no CUDA software. The server needs Bash, tar, CMake 3.20+, a C++20 compiler and Make. A GPU build also needs GPU access, the NVIDIA driver and CUDA Toolkit with cuBLAS.

**On your laptop**, run

```sh
./install.sh --remote
```

1. Choose **cpu** or **gpu**, then enter your **SSH destination**, such as `alice@gpu.example.org` or an alias from `~/.ssh/config`. SSH handles passwords and keys. Use an alias for custom ports or jump hosts.
2. Press Enter for **`sdp0-remote`** in your remote home directory, or enter a new path such as `/scratch/alice/sdp0`. The parent must exist. Choose a folder without spaces and leave several GB free. The installer uses this folder for temporary builds too.
3. Check the destination and type **y** to transfer the committed snapshot at `HEAD`. Git history, uncommitted changes and untracked files stay on your laptop. If the destination exists, the installer asks for a different folder and leaves the original untouched.
4. If asked, approve [building missing libraries](#if-libraries-are-missing). Leave the terminal open while the server compiles, tests the GPU build and verifies an example.

After **Installation passed**, copy the SSH command printed by the installer. For example, if your alias is `gpu`, run this on your laptop.

```sh
ssh gpu
```

**Wait for the server prompt** before copying the second block. The installer fills in your chosen directory and backend. For a GPU installation in the default folder, the block looks like this.

```sh
cd sdp0-remote &&
source opt/env.sh &&
sdp0 -i examples/three_blocks.pmp.json -o runs/first-example --backend gpu --writeSolution y,X &&
cat runs/first-example/out.txt
```

For a CPU installation the command uses `--backend crt`. Look for `found primal-dual optimal solution` and a dual objective near **0.70710678**. If the shell cannot find the example, check that you entered the directory named in the final instructions.

The source, build and installed programs stay on the server. In a new SSH session, repeat the `cd` and `source` commands. Try the [CPU examples](examples/README.md) or [solve a GPU example](#5-solve-and-verify-on-the-server).

**If the build stops after transfer**, connect to the server, enter the copied folder, [load the required modules](#find-cuda-and-the-libraries) and run the resume command printed by the installer from your remote home directory. No second upload is needed.

**Using a ZIP or a scheduler such as Slurm?** Follow the [manual transfer and GPU allocation steps](#manual-remote-gpu-setup). In the copied folder on the allocated machine, run `./install.sh` for CPU or `./install.sh --gpu` for GPU. The remote installer cannot request an allocation.

### Installer options

For SSH, `--remote` prompts for the device unless you specify `--cpu` or `--gpu`. You can also pass `--offline`, `--yes` and `--jobs` to the server. You always confirm the transfer. Use `--check` and `--prefix` directly on the build machine.

| Option | What it does |
|---|---|
| `--check` | Check dependencies and try CMake configuration in a temporary directory. No installation or downloads. |
| `--cpu` | Build and test on CPU. This is the local default. |
| `--gpu` | Build and test on one NVIDIA GPU. Load the CUDA Toolkit and get a GPU allocation first. |
| `--offline` | Use existing libraries only. Stop if anything is missing. |
| `--prefix "$HOME/opt/sdp0"` | Choose where to install `bin/`, `deps/` and `env.sh`. |
| `--jobs 2` | Limit parallel compilation. The default is four jobs, reduced for smaller Slurm allocations. |
| `--yes` | Approve the dependency downloads without a prompt, for example in a batch script. |

### If libraries are missing

First load any available modules or [set the library paths](#find-cuda-and-the-libraries). On Linux you can also answer **y** at the prompt. The installer downloads pinned sources over HTTPS and checks SHA-256 before unpacking. If any part of the arithmetic stack is missing, it builds GMP 6.3.0, MPFR 4.2.1 and FLINT 3.3.1 together. If BLAS is missing it builds OpenBLAS 0.3.30 without LAPACK or a Fortran compiler. The [build recipes](scripts/build-deps.sh) include the source URLs and checksums.

For source builds you need a C compiler, Make, curl, tar, gzip, sha256sum, and for the arithmetic stack, m4 and xz. Allow several GB of temporary space. Use paths without spaces for `TMPDIR` and the installation prefix when compiling dependencies. If space is limited, point `TMPDIR` to an existing writable work directory that allows executables. During each build the installer shows the current stage, elapsed time in that stage and a sample of the latest output every five seconds. “Waiting for build output” means the log has not grown since the last update. For the full output, run `tail -f` on the printed log path in another terminal on the build machine.

On a cluster without internet access, load the site's libraries and use `--offline`. The installer cannot install drivers, the CUDA Toolkit or a scheduler allocation. Reload site modules after reconnecting.

## Manual installation

Use this route to control the build yourself. Install the libraries first, then choose the [CPU](#build-and-test) or [GPU](#optional-gpu-build) build. For another machine, start with [manual remote GPU setup](#manual-remote-gpu-setup).

### Install dependencies

A CPU build needs a C++20 compiler, CMake 3.20 or newer, GMP, MPFR, FLINT, and a BLAS library with 32-bit integer arguments (LP64), such as OpenBLAS. The default build includes the verifier, which uses Arb from FLINT 3 or newer. The SDPB adapters and their integration test also use Bash.

#### Ubuntu 24.04 and Debian 13

```sh
sudo apt install build-essential cmake libgmp-dev libmpfr-dev libflint-dev libopenblas-dev
```

[Debian FLINT packages](https://packages.debian.org/trixie/libflint-dev)

#### macOS with Homebrew

Install the Xcode Command Line Tools for the C++ compiler, then install the libraries. If CMake cannot locate a dependency, add its installation prefix to `CMAKE_PREFIX_PATH`. [Homebrew FLINT](https://formulae.brew.sh/formula/flint) · [Homebrew OpenBLAS](https://formulae.brew.sh/formula/openblas)

```sh
brew install cmake gmp mpfr flint openblas libomp
```

AppleClang does not find Homebrew's OpenMP on its own. Add `-DOpenMP_ROOT=$(brew --prefix libomp)` to the configure command below, otherwise SDP0 is built single-threaded and CMake prints a warning.

### Build and test

Open a terminal in the folder containing `CMakeLists.txt`. Build `build/sdp0` and `build/sdp0-verify` and run the test suite.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
OPENBLAS_NUM_THREADS=1 ctest --test-dir build --output-on-failure
```

Check that CTest reports zero failures, then try the smallest input.

```sh
./build/sdp0 -i examples/interval.pmp.json -o runs/first
cat runs/first/out.txt
```

Look for `found primal-dual optimal solution` and an objective close to **2**. You can stop here or [solve and verify a matrix problem](examples/README.md#2-mixed-scalar-and-matrix-constraints).

### Build options

Build flags and environment variables start with `SDP0_`. If you tested an earlier development build, configure a fresh build directory. Regenerate binary inputs from the original JSON and start new checkpoints. This beta uses `.sdp0` files, new binary headers and `sdp0_meta.json`. Renaming an older binary file will not convert it.

The suite covers analytic optima, CPU backend agreement, checkpoints, binary input, compression, and certificate checks. The SDPB comparison uses saved reference outputs, so it needs no SDPB installation. [Parity check](benchmarks/README.md#reproduce-the-parity-check)

| Configure option | Effect |
|---|---|
| `-DSDP0_ENABLE_OPENMP=OFF` | Disable OpenMP. It is enabled by default when available. |
| `-DSDP0_BUILD_TESTS=OFF` | Build the commands without registering tests. |
| `-DSDP0_BUILD_VERIFIER=OFF` | Build the solver only. Solver regressions still run when tests are enabled. |

#### Build the checker on its own

Run these commands from the repository root. This build requires FLINT 3 with Arb, GMP, and MPFR. The tests use the shared example from the checkout.

```sh
cmake -S tools/verify -B build-verify -DCMAKE_BUILD_TYPE=Release
cmake --build build-verify --parallel 4
ctest --test-dir build-verify --output-on-failure
```

### Optional installation

Run the commands directly from the build directory or install them under a user-writable prefix.

```sh
cmake --install build --prefix "$HOME/.local"
"$HOME/.local/bin/sdp0" --version
"$HOME/.local/bin/sdp0-verify" --self-test
```

### Optional GPU build

Install a CUDA Toolkit with cuBLAS and a compatible host compiler. GPU execution also requires a compatible NVIDIA driver. Configure a separate build directory. With CMake 3.24 or newer the build targets the GPU of the build machine by default; set `CMAKE_CUDA_ARCHITECTURES` when building on a different machine. This example uses architecture 80 for an A100. The GPU backend has been tested on NVIDIA A100 cards only. [NVIDIA CUDA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release \
  -DSDP0_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build-gpu --parallel 4
./build-gpu/sdp0 -i examples/three_blocks.pmp.json -o runs/gpu-example --backend gpu
```

Try the [larger GPU example](examples/README.md#4-pairwise-constraints-on-a-gpu) once the small problem passes.

Run `OPENBLAS_NUM_THREADS=1 ctest --test-dir build-gpu --output-on-failure` on a machine with a supported NVIDIA GPU. Add `-E '^cuda$'` to run the host tests on a build machine without a GPU.

### Manual remote GPU setup

Use this route for ZIP downloads, login nodes, or custom environments. You need SSH on your laptop and the [build dependencies](#install-dependencies) plus the CUDA Toolkit on the GPU machine.

#### 1. Send the source from your laptop

Open a terminal **inside the SDP0 folder**, where you see `CMakeLists.txt`. Replace `you@host` with the SSH destination you normally use. A configured SSH alias works too.

```sh
remote=you@host
ssh "$remote" 'quota -s 2>/dev/null || true; df -h "$HOME"'
```

If your quota is full, even `mkdir` can fail while `df` shows free space. Free space or use a shared work directory visible to the compute nodes and adjust the paths below.

Choose **one** transfer method. Skip this step if you already copied the source. Use a new folder name if you want to keep an earlier copy.

**Git checkout.** Check that Git prints the SDP0 folder. If you see `not a git repository`, change into the checkout first. This transfers the committed files without Git history or local builds.

```sh
git rev-parse --show-toplevel &&
  git archive HEAD | ssh "$remote" 'mkdir "$HOME/sdp0-remote" && tar -xf - -C "$HOME/sdp0-remote"'
```

**ZIP download.** From inside the freshly extracted folder, run

```sh
scp -r "$PWD" "$remote:sdp0-remote"
```

Now connect from the same terminal.

```sh
ssh "$remote"
```

#### 2. Get a GPU shell on the server

If you have direct access to a GPU machine, continue to step 3. On a cluster with a scheduler, request one GPU before running the example. For instance, on Slurm your site may accept the following command, possibly with an account or partition added.

```sh
srun --gres=gpu:1 --cpus-per-task=4 --time=01:00:00 --pty bash
```

#### 3. Check the remote environment

Run the remaining steps **in the GPU shell**. Load your site's compiler, CUDA and library modules here if needed. These settings may need to be loaded again after reconnecting.

```sh
cd ~/sdp0-remote
nvidia-smi
nvcc --version
cmake --version
```

You should see a GPU, a CUDA compiler version and CMake 3.20 or newer. Seeing a GPU in `nvidia-smi` confirms driver access only. If needed, see [Find CUDA and the libraries](#find-cuda-and-the-libraries).

#### 4. Build on the server

With CMake 3.24 or newer the build targets the visible GPU. For older CMake or a separate build node, add the target architecture as in the [A100 example](#optional-gpu-build).

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DSDP0_ENABLE_CUDA=ON &&
  cmake --build build-gpu --parallel 4 &&
  ./build-gpu/sdp0 --version
```

**Wait for the SDP0 version before continuing.** If CMake stops at `GMP_INCLUDE_DIR`, `gmp.h`, MPFR, FLINT or BLAS, fix the [library paths](#find-cuda-and-the-libraries) and repeat this step. No need to transfer the source again.

#### 5. Solve and verify on the server

```sh
./build-gpu/sdp0 -i examples/three_blocks.pmp.json -o runs/first-gpu \
  --backend gpu --threads 4 --writeSolution y,X &&
  ./build-gpu/sdp0-verify --pmp examples/three_blocks.pmp.json \
  --out runs/first-gpu/out.txt --y runs/first-gpu/y.txt --X runs/first-gpu/X.txt \
  --tol 0 --require-bracket
```

Expect a certified interval around **0.70710678** and `REQUIRE-BRACKET PASS`. The solver uses one GPU and the checker uses the host CPU. Release your allocation when finished. For longer runs use your site's batch scheduler and the [larger GPU example](examples/README.md#4-pairwise-constraints-on-a-gpu).

To keep a local copy, run this optional command **on your laptop** in the original terminal after disconnecting. Use a fresh destination for each run.

```sh
mkdir -p runs && scp -r "$remote:sdp0-remote/runs/first-gpu" runs/
```

## Find CUDA and the libraries

**If your cluster uses modules**, run `module avail` and look for CUDA, GMP, MPFR, FLINT and OpenBLAS. Load the versions recommended by your site with `module load`. Module names vary. If a library is missing, ask your site for its development package or installation prefix. On a machine you administer, see [Install dependencies](#install-dependencies).

**If only the CUDA compiler is missing**, check for a toolkit under `CUDA_HOME` or the common Linux location below. Change the path if your site installed CUDA elsewhere.

```sh
cuda=${CUDA_HOME:-/usr/local/cuda}
ls "$cuda/bin/nvcc" && export PATH="$cuda/bin:$PATH"
nvcc --version
```

**If CMake cannot find an installed library**, give it the installation prefix. For instance, if `gmp.h` is at `~/deps/include/gmp.h`, the prefix is `$HOME/deps`. To look for headers under your home directory, try

```sh
find "$HOME" -name gmp.h -o -name mpfr.h -o -name arb.h -o -name libopenblas.so
```

The example below assumes GMP, MPFR and FLINT share a prefix and OpenBLAS has its own. **Replace the first two paths** with the actual locations. If all four share a prefix, use the same path for both. Add any other prefixes to `CMAKE_PREFIX_PATH` separated by colons.

```sh
deps="$HOME/deps"
blas="$HOME/opt/openblas"
export CMAKE_PREFIX_PATH="$deps:$blas${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export LD_LIBRARY_PATH="$deps/lib:$blas/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Use `lib64` wherever your installation uses it. Check the files before rebuilding.

```sh
ls "$deps/include/gmp.h" "$deps/include/mpfr.h" "$deps/include/flint/arb.h"
ldd "$blas/lib/libopenblas.so"
```

If `ldd` reports `libgfortran.so ... not found`, load the compiler runtime used to build OpenBLAS. If you know where the runtime is installed, you can instead prepend its directory, for example `export LD_LIBRARY_PATH="$HOME/opt/gcc/lib64:$LD_LIBRARY_PATH"`. Changing paths only helps when the files are installed.

Return to [step 3](#3-check-the-remote-environment). Once this works, save the variable assignments and exports you used in `~/sdp0-env.sh`. Run `source ~/sdp0-env.sh` in each new GPU shell.
