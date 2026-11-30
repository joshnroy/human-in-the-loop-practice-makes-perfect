"""Probe: env build, timing of a scripted skill, object-centric state contents."""

import sys
import time
from pathlib import Path

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / "reference/kinder-baselines/kinder-models/src"))

import numpy as np  # noqa: E402

from hitl_pmp.environments.sweepoffshelf3d.environment import (  # noqa: E402
    SKILL_IDS,
    SweepOffShelf3DEnvironment,
)

env = SweepOffShelf3DEnvironment(scene_bg=True)
t = time.time()
env.reset_to_seed(seed=0)
print("reset", time.time() - t)
import kinder  # noqa: E402
import kinder_models  # noqa: E402

print(kinder.__file__, kinder_models.__file__)
core = env.backend().core()
oc = core._get_object_centric_state()
for o in sorted(oc, key=lambda o: o.name):
    if o.name.startswith("collider"):
        continue
    print(o.name, o.type, {f: round(float(oc.get(o, f)), 3) for f in oc.get_type_features(o.type)[:12]} if hasattr(oc, "get_type_features") else "")
print("n colliders", sum(o.name.startswith("collider") for o in oc))
print(sorted(env.current_state.abstract_atoms))
t = time.time()
env.take_action(action=np.array([SKILL_IDS["PickWiper"], 0, 0, 0.0]))
print("pick_wiper", time.time() - t, env.last_controller_steps(), env.last_skill_error())
print(sorted(env.current_state.abstract_atoms))
oc = core._get_object_centric_state()
r = [o for o in oc if o.name == "robot"]
print([o.name for o in oc if not o.name.startswith("collider")])
