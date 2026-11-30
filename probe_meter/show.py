import json
import sys

for f in sys.argv[1:]:
    d = json.load(open(f))
    print("==", f.split("/")[-1], d.get("pick"), d.get("pour"))
    print("   mus", d["spec"].get("mus"), d["realised"], "rot", round(d["max_jug_rotation_in_hand_deg"], 2), "wall", int(d["wall"]))
    prev = None
    for t, ph, n, r in d["trace"]:
        if ph.startswith(("planned", "level")):
            continue
        if (ph, n, r) != prev:
            print("  ", round(t, 1), ph, n, r)
            prev = (ph, n, r)
