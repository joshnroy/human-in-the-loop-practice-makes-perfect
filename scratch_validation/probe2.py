"""Smoke: each upstream skill once from the start state."""

import sys

from harness import Setup, UpstreamEnv, atoms, check_paths, run_skill

check_paths()
env = UpstreamEnv(scene_bg=True)
which = sys.argv[1]
env.reset_to_seed(seed=0)
if which == "wiper":
    print(run_skill(env, "PickWiper"))
elif which == "shelfcube":
    print(run_skill(env, "PickCubeFromShelf", cube=0))
elif which == "floorcube":
    Setup.teleport_object(env, name="cube_0", position=[0.95, 0.45, 0.011], yaw=0.3)
    Setup.observe(env)
    print(sorted(atoms(env)))
    print(run_skill(env, "PickCubeFromFloor", cube=0))
    print(sorted(atoms(env)))
    print(run_skill(env, "PlaceCubeInBox", cube=0))
print(sorted(atoms(env)))
