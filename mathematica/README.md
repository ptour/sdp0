# SDP0 in Mathematica

1. [Build the solver and verifier](../INSTALL.md#build-and-test) once.
2. Open [Example.nb](Example.nb) in Mathematica. Keep it beside [SDP0.m](SDP0.m).
3. Evaluate the input cells from top to bottom with **Shift+Enter**.

The first cell loads the package without changing your working directory.

```wolfram
Get[FileNameJoin[{NotebookDirectory[], "SDP0.m"}]]
```

The notebook solves two problems with exact optima **1** and **5**. Each call to `SDP0Solve` returns the numerical objective, a certified interval and the output directory. Both examples use the CPU.

For a notebook elsewhere, load the package with `Get["/absolute/path/to/SDP0.m"]`. See [solver options](../examples/README.md#optional-mathematica-interface) for other build locations, precision and GPU settings.

## GPU example

After [building with GPU support](../INSTALL.md#quick-install), load the package as above and evaluate this cell.

```wolfram
Clear[x];
result = SDP0Solve[x, {x}, {{{1, x}, {x, 1}}}, "Backend" -> "gpu"];
result["Bracket"]
```

The package finds both executables in `build-gpu/`. The solver uses the GPU and the verifier checks the interval on the CPU. Expect an interval containing **1**.

For a remote GPU, the Mathematica kernel must run on the GPU host. Load the package from a path visible to that kernel. The package does not open an SSH connection.
