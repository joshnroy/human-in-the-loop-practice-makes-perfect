"""Precision/recall of the state-log reset detector against logged resets.

Usage: python validate_inferred.py <attr.json> <truth_label> <inferred_label> [...pairs]
Matches by pre-reset cube+bin position (rounded to 1 mm), as a multiset.
"""

import collections
import json
import sys

res = json.load(open(sys.argv[1]))
pairs = sys.argv[2:]
for truth, inf in zip(pairs[::2], pairs[1::2]):
    key = lambda r: (tuple(r["geom"]["cube"]), tuple(r["geom"]["bin"][:2]))  # noqa: E731
    T = collections.Counter(key(r) for r in res[truth]["resets"])
    Inf = collections.Counter(key(r) for r in res[inf]["resets"])
    hit = sum((T & Inf).values())
    nt, ni = sum(T.values()), sum(Inf.values())
    print(f"{truth}: truth {nt}, inferred {ni}, matched {hit}: recall {hit}/{nt}, precision {hit}/{ni}")
    # do the D4 classes of the unmatched truth resets differ?
    tr = [r for r in res[truth]["resets"]]
    miss = T - Inf
    cls = collections.Counter((r["d4"], r.get("cycle_start")) for r in tr if miss[key(r)] > 0)
    print("   classes of missed truth resets:", dict(cls))
