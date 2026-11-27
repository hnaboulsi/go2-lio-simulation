"""Test worlds and scripted routes for sim_go2.py --env, plus the real-L1 sensor model.

REAL_L1 is measured on the real Go2 bags (go2_still_01, go2_loop_01/02, live 2026-10-26; notes/sim_envs_2026-10-30.md):
IMU noise at rest ~0.2 m/s^2 and ~0.008 rad/s, gyro bias ~(0.0095, 0.001, 0.004) rad/s, |acc| at rest 9.67;
clouds at 14.6 Hz with a 64 ms sweep (~1400 points); returns seen out to 10 m at most. Range noise is the L1 spec.
Routes: ("stand", s) | ("goto", x, y, speed m/s) | ("turn", deg, rad/s); the dog starts and ends with a 5 s stand.
"""
import numpy as np

REAL_L1 = dict(scan_steps=34, acc_noise=0.2, gyr_noise=0.008, gyr_bias=[0.0095, 0.001, 0.004], acc_scale=9.67 / 9.81,
               range_noise=0.02, max_range=10.0,
               leg_scale=0.8, leg_noise=0.05)   # robot_odom: 10-50 cm short over 1-3 m on mats (notes/open_items_2026-10-30.md)


def box(name, pos, size, yaw=0.0, rgba="0.75 0.72 0.65 1"):
    g = dict(name=name, type="box", pos=" ".join(map(str, pos)), size=" ".join(map(str, size)), rgba=rgba)
    if yaw:
        g["euler"] = f"0 0 {yaw}"
    return g


def cyl(name, pos, r, half_h, rgba="0.6 0.6 0.65 1"):
    return dict(name=name, type="cylinder", pos=" ".join(map(str, pos)), size=f"{r} {half_h}", rgba=rgba)


def shell(x0, x1, y0, y1, h, open_sides=()):
    """floor, ceiling and the four walls of a room with interior [x0,x1] x [y0,y1], height h."""
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    g = [dict(name="floor", type="plane", size=f"{hx + 2} {hy + 2} 0.1", pos=f"{cx} {cy} 0", rgba="0.5 0.5 0.5 1"),
         box("ceiling", (cx, cy, h + 0.05), (hx + 0.2, hy + 0.2, 0.05))]
    for side, pos, size in [("e", (x1 + 0.05, cy, h / 2), (0.05, hy + 0.1, h / 2)), ("w", (x0 - 0.05, cy, h / 2), (0.05, hy + 0.1, h / 2)),
                            ("n", (cx, y1 + 0.05, h / 2), (hx + 0.1, 0.05, h / 2)), ("s", (cx, y0 - 0.05, h / 2), (hx + 0.1, 0.05, h / 2))]:
        if side not in open_sides:
            g.append(box(f"wall_{side}", pos, size))
    return g


def net(x0, x1, y0, y1, h=1.8, pitch=0.10, r=0.005):
    """see-through netting on the 4 sides of [x0,x1] x [y0,y1]: 1 cm strands every 10 cm (~19% of rays hit),
    with corner posts."""
    g = []
    for k, (a, b, fixed, along_x) in enumerate([(x0, x1, y0, True), (x0, x1, y1, True), (y0, y1, x0, False), (y0, y1, x1, False)]):
        for i, u in enumerate(np.arange(a, b + 1e-6, pitch)):                      # vertical strands
            p = (u, fixed, h / 2) if along_x else (fixed, u, h / 2)
            g.append(cyl(f"net{k}_v{i}", p, r, h / 2, "0.2 0.2 0.2 1"))
        for i, z in enumerate(np.arange(pitch, h + 1e-6, pitch)):                   # horizontal strands
            c, half = (a + b) / 2, (b - a) / 2
            g.append(box(f"net{k}_h{i}", (c, fixed, z) if along_x else (fixed, c, z), (half, r, r) if along_x else (r, half, r), rgba="0.2 0.2 0.2 1"))
    for i, (x, y) in enumerate([(x0, y0), (x0, y1), (x1, y0), (x1, y1)]):
        g.append(cyl(f"post{i}", (x, y, h / 2), 0.025, h / 2))
    return g


# 1. pen: the 2026-10-26 live space. Netted 5 x 4 m area on mats; behind the net one wall, an aluminium truss
#    and a cart, nothing else within ~2 m; the lab room is 14 x 10 m. Route like the live run: stand, walk around
#    inside, turn in place both ways (fast), pause, walk, turn, back to the start.
PEN = shell(-7, 7, -5, 5, 3.5) + net(-2.5, 2.5, -2.0, 2.0) + [
    box("wall_near", (0, 3.2, 1.25), (4, 0.05, 1.25)),
    cyl("truss_1", (3.3, -1.5, 1.0), 0.04, 1.0), cyl("truss_2", (3.3, 1.5, 1.0), 0.04, 1.0),
    box("truss_beam", (3.3, 0, 2.0), (0.04, 1.5, 0.04)),
    box("cart", (-3.3, 0.8, 0.45), (0.4, 0.25, 0.45)),
]
PEN_ROUTE = [("goto", 1.5, -1.0, 0.5), ("goto", 1.5, 1.0, 0.5), ("goto", -1.5, 1.0, 0.5), ("goto", -1.5, -1.0, 0.5),
             ("goto", 0.0, -1.0, 0.5), ("turn", 360, 1.5), ("turn", -360, 1.5), ("stand", 5),
             ("goto", 1.0, 0.5, 0.8), ("goto", -1.0, 0.5, 0.8), ("turn", 180, 1.0), ("goto", 0.0, 0.0, 0.5),
             ("turn", 720, 2.0), ("goto", 0.0, -1.0, 0.4)]

# 2. room: the original furnished 12 x 9 m room (slam_sim_test/world.xml). A faster lap, a fast spin, a straight dash.
ROOM_ROUTE = [("goto", 2.2, -2.2, 0.6), ("goto", 2.2, 2.2, 0.6), ("goto", -2.2, 2.2, 0.6), ("turn", 360, 1.5),
              ("goto", -2.2, -2.2, 0.6), ("goto", 3.0, -2.4, 0.9), ("stand", 3), ("goto", 0.0, -2.2, 0.5)]

# 3. corridor: 2 m wide, 30 m long, 2.7 m high, plain walls; the only other features are door frames every 6 m
#    (alternating sides, jambs 5 cm proud of the wall). Out 20 m and back; end walls are visible only near the ends.
CORRIDOR = shell(-3, 27, -1, 1, 2.7) + [box(f"jamb_{i}_{k}", (x + dx, 0.975 if i % 2 else -0.975, 1.05), (0.05, 0.025, 1.05), rgba="0.4 0.3 0.2 1")
                                        for i, x in enumerate(range(3, 27, 6)) for k, dx in enumerate((-0.5, 0.5))]
# 3b. corridor_doors: same corridor as a typical building hallway: 0.9 m doorways recessed 15 cm, every 8 m on each
#     side (staggered, so one every 4 m), instead of the plain walls. Same route.
def doorway_wall(name, x0, x1, y, out, doors, h=2.7, w=0.9, depth=0.15):
    """side wall at y (inner face) with recessed doorways centred at `doors`; out = +1/-1 = outward direction"""
    g, edges = [], [x0] + [e for x in doors for e in (x - w / 2, x + w / 2)] + [x1]
    for i in range(0, len(edges), 2):                                          # wall pieces between doorways
        g.append(box(f"{name}_wall{i}", ((edges[i] + edges[i + 1]) / 2, y + out * 0.05, h / 2), ((edges[i + 1] - edges[i]) / 2, 0.05, h / 2)))
    for k, x in enumerate(doors):
        g.append(box(f"{name}_door{k}", (x, y + out * (depth + 0.025), 1.05), (w / 2, 0.025, 1.05), rgba="0.4 0.3 0.2 1"))
        for j, dx in enumerate((-w / 2 - 0.05, w / 2 + 0.05)):              # recess sides
            g.append(box(f"{name}_ret{k}_{j}", (x + dx, y + out * depth / 2, h / 2), (0.05, depth / 2, h / 2)))
        g.append(box(f"{name}_lintel{k}", (x, y + out * depth / 2, 2.4), (w / 2, depth / 2, 0.3)))
    return g


CORRIDOR_DOORS = (shell(-3, 27, -1, 1, 2.7, open_sides=("n", "s")) + doorway_wall("left", -3, 27, 1.0, 1, [2, 10, 18, 26 - 1])
                  + doorway_wall("right", -3, 27, -1.0, -1, [6, 14, 22]))
CORRIDOR_ROUTE = [("goto", 20.0, 0.0, 0.7), ("turn", 180, 1.0), ("goto", 0.0, 0.0, 0.7), ("turn", 180, 1.0)]

# 4. hall: 24 x 18 m, 6 m ceiling, a 6 m grid of pillars and a few crates. A big 14 x 8 m loop at 0.8 m/s.
HALL = shell(-12, 12, -9, 9, 6.0) + [cyl(f"pillar_{i}_{j}", (x, y, 3.0), 0.2, 3.0) for i, x in enumerate((-9, -3, 3, 9))
                                     for j, y in enumerate((-3, 3))] + [
    box("crate_a", (-6, 6.5, 0.4), (0.5, 0.4, 0.4), 15), box("crate_b", (7, -7, 0.5), (0.6, 0.6, 0.5)), box("crate_c", (0, 1.5, 0.3), (0.3, 0.3, 0.3))]
HALL_ROUTE = [("goto", 7.0, -6.0, 0.8), ("goto", 7.0, 0.0, 0.8), ("goto", -7.0, 0.0, 0.8), ("goto", -7.0, -6.0, 0.8),
              ("goto", 0.0, -6.0, 0.8), ("turn", 360, 1.5)]

ENVS = {
    "pen": dict(geoms=PEN, start=(0.0, -1.0, 0.0), route=PEN_ROUTE, t_max=300),
    # pen with a person trailing the dog (holding the cable), as in the live sessions
    "pen_handler": dict(geoms=PEN, start=(0.0, -1.0, 0.0), route=PEN_ROUTE, t_max=300, handler=True),
    "room": dict(geoms=None, start=(0.0, -2.2, 0.0), route=ROOM_ROUTE, t_max=300),
    "corridor": dict(geoms=CORRIDOR, start=(0.0, 0.0, 0.0), route=CORRIDOR_ROUTE, t_max=300),
    "corridor_doors": dict(geoms=CORRIDOR_DOORS, start=(0.0, 0.0, 0.0), route=CORRIDOR_ROUTE, t_max=300),
    "hall": dict(geoms=HALL, start=(0.0, -6.0, 0.0), route=HALL_ROUTE, t_max=300),
}
