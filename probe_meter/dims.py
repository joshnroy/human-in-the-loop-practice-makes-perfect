import time

t = time.time()
from hitl_pmp.environments.pouring3d.kitchen.environment import KitchenEnvironment

env = KitchenEnvironment(requested_count=1)
c = env.controller()
m, d = c.model, c.data
p = c.scene.get_object("pitcher")
print("build", time.time() - t)
print("freq", c.frequency, "timestep", m.opt.timestep, "pitcher", p.length, p.width, p.height, p.wall_thickness, p.spout_flare, p.options)
print("tilt speed", c.TILT_SPEED_DEG_S, "return", c.return_speed_deg_s, "drop", c.pour_height_drop, "clear", c.pour_clearance, "yaw", c.pour_yaw_degrees, "wiggle", c.wiggle_direction())
for name in c.scene.cube_names:
    b = m.body(name).id
    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
    print(name, d.xpos[b], [(m.geom_friction[g].tolist(), int(m.geom_priority[g])) for g in gs[:2]], len(gs), m.body_mass[b])
pb = m.body("pitcher").id
pg = [g for g in range(m.ngeom) if m.geom_bodyid[g] == pb]
print("pitcher pos", d.xpos[pb], "ngeoms", len(pg), "prio", {int(m.geom_priority[g]) for g in pg}, "fric", {tuple(m.geom_friction[g].round(4)) for g in pg})
print("names", [m.geom(g).name for g in pg][-8:])
print(c.scene.cube_locations())
env.close()
