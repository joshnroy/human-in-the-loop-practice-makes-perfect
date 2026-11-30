"""Over every logged decision (not only resets): is PickPlannable ever true for a cube
in a robot-side bin, and does the robot ever pick one out? Also PickCube outcomes."""

import collections
import glob
import json

for group in sorted({f.rsplit("_", 1)[0] for f in glob.glob("extract/*_[0-9].json")}):
    c = collections.Counter()
    picks = collections.Counter()
    for f in sorted(glob.glob(group + "_[0-9].json")):
        ev = json.load(open(f))
        for e in ev:
            if e["e"] == "decision" and e["atoms"]:
                a = {(p, tuple(o)) for p, o in e["atoms"]}
                inbin = ("InBin", ("cube_0", "bin_0")) in a
                same = ("CubeAtSide", ("cube_0", "cuboid_barrier", "robot_side")) in a
                hold = ("Holding", ("robot", "cube_0")) in a
                if inbin and same and not hold:
                    pp = ("PickPlannable", ("robot", "cube_0")) in a
                    c[("in robot-side bin", "PP" if pp else "noPP", e["skill"][:22])] += 1
            if e["e"] == "outcome" and e["skill"] == "PickCube":
                picks["success" if e["success"] else "fail"] += 1
    print(group.split("/")[-1], dict(picks))
    for k, v in sorted(c.items()):
        print("   ", v, k)
