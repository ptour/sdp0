"""Run after building or installing both commands with python3 python/test_sdp0.py."""
from decimal import Decimal
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from sdp0 import Problem


class ModelingTests(unittest.TestCase):
    def test_bad_coefficients(self):
        for value in (0.1, True, "NaN", "Infinity"):
            with self.assertRaises((ValueError, TypeError)):
                Problem([value])

    def test_bad_blocks(self):
        problem = Problem([1])
        for block in ([], [[[1]]], [[[0, 1], [1, 0]]],
                      [[[1, 0], [0, 1]], [[0, 2], [1, 0]]]):
            with self.assertRaises(ValueError):
                problem.add_psd_constraint(block)

    def test_demo_from_both_directories(self):
        source = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / "python"
            package.mkdir()
            for name in ("demo.py", "sdp0.py"):
                shutil.copy(source / name, package)
            env = dict(os.environ, PATH="")
            missing = subprocess.run([sys.executable, "demo.py"], cwd=package,
                                     env=env, text=True, capture_output=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("INSTALL.md", missing.stderr)
            self.assertFalse((root / "runs").exists())
            (root / "build").mkdir()
            for name in ("sdp0", "sdp0-verify"):
                binary = source.parent / "build" / name
                if not binary.is_file():
                    binary = Path(shutil.which(name)).resolve()
                (root / "build" / name).symlink_to(binary)
            for cwd in (root, package, package):
                script = (package / "demo.py").relative_to(cwd)
                run = subprocess.run([sys.executable, script], cwd=cwd, env=env,
                                     check=True, text=True, capture_output=True)
                self.assertIn("Certified interval", run.stdout)
            self.assertEqual(len(list((root / "runs").glob("*/certificate.json"))), 3)
            self.assertFalse((package / "runs").exists())

    def test_interval(self):
        problem = Problem(["1"])
        problem.add_psd_constraint([[[0, 1]]])
        problem.add_psd_constraint([[[Decimal("2"), -1]]])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "first solve"
            solution = problem.solve(path)
            self.assertLess(abs(solution.objective - 2), Decimal("1e-25"))
            self.assertTrue(solution.verify()["rigorous"])
            with self.assertRaises(FileExistsError):
                problem.solve(path)


if __name__ == "__main__":
    unittest.main()
