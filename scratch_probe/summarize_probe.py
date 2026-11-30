"""Summarize short-range probe cells: scoring support per standoff and per cell."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=str, required=True)
    args = parser.parse_args()

    rows = []
    for path in sorted(Path(args.results).glob("cell_*.jsonl")):
        rows.extend(json.loads(line) for line in path.read_text().splitlines())
    print(f"total rows: {len(rows)}")
    by_outcome = defaultdict(int)
    for row in rows:
        by_outcome[row["outcome"]] += 1
    print("outcomes:", dict(by_outcome))

    executed = [r for r in rows if r["outcome"] in ("scored", "in_bin_not_scored", "miss")]
    for standoff in sorted({r["standoff"] for r in executed}):
        sub = [r for r in executed if r["standoff"] == standoff]
        scores = [r for r in sub if r["scored"]]
        print(f"\n== standoff {standoff}: scored {len(scores)}/{len(sub)} executed")
        if scores:
            speeds = sorted({r["speed"] for r in scores})
            rels = sorted({r["release"] for r in scores})
            print(f"   scoring speeds: {speeds}")
            print(f"   scoring releases: {rels}")
        for cell in sorted({(r["bin_x"], r["bin_y"]) for r in sub}):
            csub = [r for r in sub if (r["bin_x"], r["bin_y"]) == cell]
            cscore = [r for r in csub if r["scored"]]
            combos = sorted((r["speed"], r["release"]) for r in cscore)
            print(f"   bin {cell}: {len(cscore)}/{len(csub)} scored  {combos}")


if __name__ == "__main__":
    main()
