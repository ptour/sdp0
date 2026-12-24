# SDP0 in Python

Use Python 3.10 or later. The interface uses only the standard library and calls the [SDP0 solver and verifier](../INSTALL.md#build-and-test).

From **this folder** (`python/`), run the [demo](demo.py).

```sh
python3 demo.py
```

From the **repository root**, use this command instead.

```sh
python3 python/demo.py
```

The demo maximizes $x$ subject to the matrix $\begin{pmatrix}1 & x \\ x & 1\end{pmatrix}$ being positive semidefinite. Expect an objective near **1** and a certified interval containing **1**.

To adapt the demo, start with `Problem([1])` for the objective $x$. Each matrix entry lists the constant first, followed by one coefficient per variable. For example, `[2, -3]` means $2-3x$. Use integers, decimal strings or `Decimal` values to avoid rounding through Python floats.

`solve()` writes the input and solution to a new directory. The demo prints its new folder under `runs/` each time, so you can run it repeatedly. Call `result.verify()` to certify the solution against the original input.

## GPU example

After [building with GPU support](../INSTALL.md#quick-install), start Python in the `python/` folder on the GPU machine. For a remote installation, connect to that machine first.

```python
from sdp0 import Problem

problem = Problem([1])
problem.add_psd_constraint([[[1, 0], [0, 1]],
                            [[0, 1], [1, 0]]])
result = problem.solve("gpu-run", backend="gpu")
print(result.objective)
print(result.verify())
```

Choose a fresh output folder for each run. The GPU solves the problem and the CPU verifies that the interval contains the optimum **1**.

## Custom build

The interface looks in `build-gpu/` for GPU runs. For CPU runs it checks `build/` first, then `build-gpu/`. It also searches `PATH`. For a custom build, pass `executable=` to each call.

```python
result = problem.solve("my-run", executable="/path/to/sdp0")
interval = result.verify(executable="/path/to/sdp0-verify")
```

[Python interface](sdp0.py) · [Examples](../examples/README.md#optional-python-interface)
