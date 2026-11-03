"""Summarise probe_gather_reach.py output: x/y per family, failure reasons, stand-off."""

import collections
import json
import re
import sys


def full(row):
    return row["reached"] == int(row["reached_of"].split("/")[1])


def ok(row):
    return full(row) and not row.get("hover_failure") and not row.get("lift_failure")


def reason(row):
    if full(row):
        why = row.get("hover_failure") or row.get("lift_failure") or "OK"
    else:
        failures = [f for f in row["coarse_failures"] if f] or [row.get("chain_failure") or ""]
        why = failures[0]
    why = re.sub(r"\[.*", "", why)
    return re.sub(r"[-\d.]+", "#", why)[:80]


def main():
    rows = [json.loads(line) for line in open(sys.argv[1]) if '"family"' in line]
    print(f"rows {len(rows)}")
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["family"], row["stroke"], row["variant"])].append(row)
    for key, members in sorted(groups.items()):
        print(
            key,
            f"stroke {sum(map(full, members))}/{len(members)}",
            f"stroke+hover+lift {sum(map(ok, members))}/{len(members)}",
        )
    by_family = collections.defaultdict(list)
    for row in rows:
        by_family[(row["family"], row["stroke"])].append(row)
    print("--- failure reasons (first failing check per base x variant)")
    for key, members in sorted(by_family.items()):
        print(key, collections.Counter(map(reason, members)).most_common(4))
    print("--- side stand-off: bases with stroke+hover+lift ok (either variant) / bases")
    for family, stroke in (("side_+y", "g1_push_-y"), ("side_-y", "g2_push_+y")):
        good, total = collections.defaultdict(set), collections.defaultdict(set)
        for row in by_family[(family, stroke)]:
            key = (abs(row["base"][1]), row["base"][0])
            total[key].add(row["base"][2])
            if ok(row):
                good[key].add(row["base"][2])
        print(family, stroke, {f"|y|={k[0]} x={k[1]}": f"{len(good[k])}/{len(total[k])}" for k in sorted(total)})


if __name__ == "__main__":
    main()
