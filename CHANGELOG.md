# Release notes

## 0.5.0-beta.1

SDP0 solves degree-zero semidefinite programs on a multicore CPU or a single NVIDIA GPU. This beta includes a separate CPU verifier for rigorous bounds on the original JSON problem.

### Getting started

- [Install locally or over SSH](INSTALL.md). The installer tests the build, certifies a small example and prints a first solve for the selected machine.
- [Try the examples](examples/README.md) from the command line, Python or Mathematica.
- [Repeat the public benchmark](benchmarks/README.md#public-benchmark) with the same input on CPU and GPU.

### Changes since the 0.4.0 development build

- JSON input now keeps all rows by default. Both optional compression modes can change the coefficients. Verify important results against the original JSON.
- Regenerate binary inputs from JSON and start new checkpoints. Renaming files from older builds does not convert them.
- Use `--gpu` to install GPU support and `--backend gpu` to select it for a solve. CPU is the default.

### Scope

This beta supports constant matrix blocks and one process per solve. GPU testing has focused on NVIDIA A100 hardware. A successful process exit does not establish optimality. Check the [termination reason](docs/troubleshooting.md#reading-the-termination-reason). The [verifier](tools/verify/README.md) checks bounds on the optimum and cannot certify infeasibility.
