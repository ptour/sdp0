"""Maximize x subject to [[1,x],[x,1]] being positive semidefinite."""
from pathlib import Path
from uuid import uuid4

from sdp0 import Problem

problem = Problem([1])
problem.add_psd_constraint([[[1, 0], [0, 1]],
                            [[0, 1], [1, 0]]])
runs = Path(__file__).resolve().parents[1] / "runs"
try:
    result = problem.solve(runs / f"python-demo-{uuid4().hex[:8]}")
    interval = result.verify()
except FileNotFoundError as error:
    raise SystemExit(str(error)) from error
print("Numerical objective", result.objective)
print("Certified interval", interval)
print("Files", result.directory)
