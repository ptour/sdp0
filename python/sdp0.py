"""Small standard-library interface to the SDP0 command-line tools (Python 3.10+)."""
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
import shutil
import subprocess


def _tool(name, executable, backend="crt"):
    if executable is not None:
        return executable
    root = Path(__file__).resolve().parents[1]
    folders = ("build-gpu", "build-cuda") if backend in ("gpu", "cuda") else ("build", "build-gpu")
    for folder in folders:
        found = shutil.which(str(root / folder / name))
        if found:
            return found
    found = shutil.which(name)
    if not found:
        raise FileNotFoundError(
            f"Cannot find {name}. Build the requested tools as described in INSTALL.md "
            f"or pass executable='/path/to/{name}'.")
    return found


@dataclass(frozen=True)
class Result:
    directory: Path
    objective: Decimal
    precision: int
    backend: str = "crt"

    def verify(self, executable=None):
        """Require a rigorous interval for the original JSON or raise CalledProcessError."""
        executable = _tool("sdp0-verify", executable, self.backend)
        d = self.directory
        report = d / "certificate.json"
        subprocess.run([executable, "--pmp", d / "input.json", "--y", d / "y.txt",
                        "--out", d / "out.txt", "--X", d / "X.txt", "--tol", "0",
                        "--prec", str(self.precision), "--status-json", report,
                        "--require-bracket"], check=True, stdout=subprocess.DEVNULL)
        return json.loads(report.read_text())["bracket"]


def _decimal(value):
    if isinstance(value, (float, bool)):
        raise TypeError("Use a decimal string, Decimal or integer for each coefficient")
    number = Decimal(value)
    if not number.is_finite():
        raise ValueError("Coefficients must be finite")
    return str(number)


class Problem:
    """Maximize c.x with affine PSD blocks. Each entry is [constant, x1, ..., xn]."""

    def __init__(self, objective):
        self.objective = [_decimal(v) for v in objective]
        if not self.objective:
            raise ValueError("Provide at least one objective coefficient")
        self.blocks = []

    def add_psd_constraint(self, matrix):
        if not matrix or any(len(row) != len(matrix) for row in matrix):
            raise ValueError("Expected a nonempty square matrix")
        block = [[[[_decimal(v)] for v in entry] for entry in row] for row in matrix]
        for i, row in enumerate(block):
            for j, entry in enumerate(row):
                if len(entry) != len(self.objective) + 1:
                    raise ValueError("Expected one constant followed by a coefficient per variable")
                if entry != block[j][i]:
                    raise ValueError("Provide identical entries on both sides of the diagonal")
        self.blocks.append({"polynomials": block})

    def solve(self, directory, *, executable=None, precision=512, backend="crt", threads=1):
        if not self.blocks:
            raise ValueError("Add at least one constraint")
        executable = _tool("sdp0", executable, backend)
        pmp = {"objective": ["0", *self.objective],
               "normalization": ["1"] + ["0"] * len(self.objective),
               "PositiveMatrixWithPrefactorArray": self.blocks}
        d = Path(directory).resolve()
        d.mkdir(parents=True)
        (d / "input.json").write_text(json.dumps(pmp, indent=2) + "\n")
        with (d / "solve.log").open("w") as log:
            subprocess.run([executable, "-i", d / "input.json", "-o", d,
                            "--precision", str(precision), "--threads", str(threads),
                            "--backend", "cuda" if backend == "gpu" else backend, "--noCompress", "--writeSolution", "y,X"],
                           stdout=log, check=True)
        fields = {}
        for line in (d / "out.txt").read_text().splitlines():
            key, _, value = line.partition("=")
            fields[key.strip()] = value.strip().rstrip(";").strip('"')
        if fields["terminateReason"] != "found primal-dual optimal solution":
            raise RuntimeError(fields["terminateReason"])
        return Result(d, Decimal(fields["dualObjective"]), precision, backend)
