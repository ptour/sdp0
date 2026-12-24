#!/usr/bin/env python3
"""Measure a fresh solve and check the original PMP on every repetition."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def cpu_model():
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def timed(command, log):
    with log.open("w") as stream:
        start = time.perf_counter()
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"{command[0].name} exited with {result.returncode}. See {log}")
        return round(time.perf_counter() - start, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="new directory for logs and results")
    parser.add_argument("--bin", type=Path, default=Path("build"))
    parser.add_argument("--backend", choices=["crt", "ref", "gpu", "cuda"], default="crt")
    parser.add_argument("--bits", type=int, default=512)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--mode", choices=["none", "strict", "tol"], nargs="+", default=["none"])
    args = parser.parse_args()
    if min(args.repeat, args.threads, args.bits) < 1 or len(set(args.mode)) != len(args.mode):
        parser.error("use positive counts and distinct modes")
    solver = args.bin.resolve() / "sdp0"
    verifier = args.bin.resolve() / "sdp0-verify"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    args.output.mkdir(parents=True)
    metadata = dict(platform=platform.platform(), cpu=cpu_model(),
                    solver=subprocess.check_output([solver, "--version"], text=True).strip(),
                    sha256=digest(args.input), executable_sha256=digest(solver),
                    backend=args.backend, threads=args.threads, bits=args.bits,
                    schur_group=os.environ.get("SDP0_SCHUR_GROUP", "4"))
    (args.output / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (args.output / "results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mode", "repeat", "solve_s", "verify_s", "dual_objective", "width_upper"])
        for i in range(1, args.repeat + 1):
            for mode in args.mode:
                d = args.output / f"{mode}-{i}"
                d.mkdir()
                solve = timed([solver, "-i", args.input, "-o", d, "--backend", args.backend,
                               "--threads", str(args.threads), "--precision", str(args.bits),
                               "--compressMode", mode, "--writeSolution", "y,X"], d / "solve.log")
                result = dict(line.strip().rstrip(";").split("=", 1)
                              for line in (d / "out.txt").read_text().splitlines() if "=" in line)
                fields = {k.strip(): v.strip().strip('"') for k, v in result.items()}
                if fields["terminateReason"] != "found primal-dual optimal solution":
                    raise RuntimeError(f"{d}: {fields['terminateReason']}")
                check = timed([verifier, "--pmp", args.input, "--y", d / "y.txt",
                               "--X", d / "X.txt", "--out", d / "out.txt", "--tol", "0",
                               "--prec", str(args.bits), "--require-bracket",
                               "--status-json", d / "check.json"], d / "verify.log")
                report = json.loads((d / "check.json").read_text())
                writer.writerow([mode, i, solve, check, fields["dualObjective"],
                                 report["bracket"]["width_upper_bound"]])
                stream.flush()
                print(mode, i, solve, check, flush=True)


if __name__ == "__main__":
    main()
