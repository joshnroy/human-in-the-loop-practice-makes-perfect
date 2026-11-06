"""Categorise PickFood refusal tallies: which candidate checks rejected the candidates."""

import json
import re
import sys
from collections import Counter

ITEM = re.compile(r"(.*?): (\d+)(?:, (?=[A-Za-z])|\)$)")


def categories(error: str) -> Counter:
    body = error[error.index("(") + 1 :]
    out: Counter = Counter()
    for reason, n in ITEM.findall(body):
        n = int(n)
        if reason.startswith("stance blocked"):
            key = "stance blocked (base at home arm)"
        elif reason == "hover":
            key = "hover (no IK/collision-free pre-grasp)"
        elif reason == "deadline":
            key = "deadline"
        elif "ungrasped food" in reason:
            key = "descent touches other food"
        elif "box_0_rim" in reason:
            key = "descent hits plate rim"
        elif "rack_0" in reason:
            key = "descent hits rack wire"
        elif "cupboard_1_counter" in reason:
            key = "descent hits counter"
        elif "wiper_0" in reason:
            key = "descent hits scraper"
        elif "joint limit" in reason:
            key = "IK near joint limit"
        elif "segment" in reason:
            key = "descent segment collides (interpolated joint step)"
        elif "arm path" in reason or "base path" in reason:
            key = "base/arm path"
        else:
            key = "other: " + reason[:40]
        out[key] += n
    return out


if __name__ == "__main__":
    total: Counter = Counter()
    for path in sys.argv[1:]:
        for rec in json.load(open(path)):
            if rec["error"] and "No collision-free" in rec["error"]:
                c = categories(rec["error"])
                total += c
                print(rec["run"], rec["seq"], sum(c.values()), dict(c.most_common()))
    print("TOTAL", sum(total.values()), dict(total.most_common()))
