"""
Generate competition results with the Louvain implementation from louvain.py.

Usage:
    python run_competition.py --group GROUP_NAME --authors "Name Surname" --repo https://github.com/...

Output (in ./GROUP_NAME/):
    description.txt   line 1: authors, line 2: repo url, then one line "file_name, execution_time" per network
    <file_name>.csv   "vertex, community" per line, both numbered from 1
"""
import argparse
import glob
import os
import time

import numpy as np

from louvain import Louvain


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True)
    p.add_argument("--authors", required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--data", default="competition")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.group, exist_ok=True)
    lines = [args.authors, args.repo]

    for path in sorted(glob.glob(os.path.join(args.data, "*.csv"))):
        name = os.path.splitext(os.path.basename(path))[0]
        A = np.loadtxt(path, delimiter=",")

        start = time.perf_counter()
        model = Louvain(random_seed=args.seed).get_communities(A)
        elapsed = time.perf_counter() - start

        # renumber communities to 1..K in order of first appearance
        order = {}
        for c in model.assigned_communities:
            order.setdefault(c, len(order) + 1)
        out = [order[c] for c in model.assigned_communities]

        with open(os.path.join(args.group, f"{name}.csv"), "w") as f:
            for v, c in enumerate(out, start=1):
                f.write(f"{v}, {c}\n")
        lines.append(f"{name}.csv, {elapsed:.4f}")
        print(f"{name}: n={len(A)} communities={len(order)} Q={model.modularity:.4f} time={elapsed:.3f}s")

    with open(os.path.join(args.group, "description.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
