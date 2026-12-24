"""Write a synthetic degree-zero PMP with optimum n / sqrt(2)."""
import argparse
import itertools
import json
from pathlib import Path


def generate(n, path):
    # The last coordinate is fixed to 1. Reuse zeros and stream one block at a time.
    def entry(i, sign, constant):
        row = [["0"]] * n + [[str(constant)]]
        row[i] = [str(sign)]
        return row

    with path.open("x", encoding="utf-8") as out:
        out.write('{"objective":' + json.dumps(["1"] * n + ["0"]))
        out.write(',"normalization":' + json.dumps(["0"] * n + ["1"]))
        out.write(',"PositiveMatrixWithPrefactorArray":[\n')
        for k, (i, j) in enumerate(itertools.combinations(range(n), 2)):
            if k:
                out.write(",\n")
            off = entry(j, 1, 0)
            matrix = [[entry(i, 1, 1), off], [off, entry(i, -1, 1)]]
            json.dump({"polynomials": matrix}, out, separators=(",", ":"))
        out.write("]}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSON file")
    parser.add_argument("--size", type=int, default=64, help="number of variables (default 64)")
    args = parser.parse_args()
    if args.size < 2:
        parser.error("--size must be at least 2")
    try:
        generate(args.size, args.output)
    except FileExistsError:
        parser.error("output already exists, choose another path")
    print(f"{args.output}: {args.size} variables, {args.size * (args.size - 1) // 2} blocks")
