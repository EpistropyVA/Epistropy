"""Do the two-way detours around occupied centres have to agree?  (multi-walker self-avoidance on the K-coordinate cube)

Setting as in which_centres_does_the_handshake_occupy.py: 7 non-zero cube vertices, segment midpoints = centres;
collision centres = body centre + the 3 face centres of faces avoiding 000; 9 blocked segments, each with exactly
two 2-step detours x -> w -> y avoiding collision centres.
H  single loop: hexagon x+ x- y+ y- z+ z- (SC labels: x+=100 x-=011 y+=010 y-=101 z+=001 z-=110); a-steps
   x+->x-, y+->y-, z+->z- are the blocked body diagonals; m-steps x-->y+, y-->z+, z-->x+ are cube edges.
   8 detour choices -> 8 closed walks. Report: self-avoiding (no repeated vertex, no repeated centre), touches the
   111 axis (passes through vertex 111), winding number about the 111 axis (when defined).
M  all 9 blocked segments detour at once: 2^9 = 512 choices. Mutual avoidance: no centre is used by two different
   detour segments. Report the count, and whether solutions are closed under complement x -> x ^ 111 composed with
   swapping detour choices (pairing).
Pre-registered (V's guess): coordination forces few solutions, in pairs; ideally exactly 2 (one global S^0).
"""
import itertools
import math

V = [v for v in itertools.product((0, 1), repeat=3) if any(v)]


def mid(x, y):
    return tuple((a + b) / 2 for a, b in zip(x, y))


segs = list(itertools.combinations(V, 2))
use = {}
for x, y in segs:
    use.setdefault(mid(x, y), []).append((x, y))
collision = {c for c, s in use.items() if len(s) >= 2}
blocked = [(x, y) for x, y in segs if mid(x, y) in collision]


def detours(x, y):
    return [w for w in V if w not in (x, y) and mid(x, w) not in collision and mid(w, y) not in collision]


assert all(len(detours(x, y)) == 2 for x, y in blocked)

# --- H: hexagon
xp, xm, yp, ym, zp, zm = (1, 0, 0), (0, 1, 1), (0, 1, 0), (1, 0, 1), (0, 0, 1), (1, 1, 0)
a_steps = [(xp, xm), (yp, ym), (zp, zm)]
m_steps = [(xm, yp), (ym, zp), (zm, xp)]
axis_pt = (1, 1, 1)
u = (1 / math.sqrt(2), -1 / math.sqrt(2), 0)
v = (1 / math.sqrt(6), 1 / math.sqrt(6), -2 / math.sqrt(6))
cen = (0.5, 0.5, 0.5)


def ang(p):
    q = tuple(a - b for a, b in zip(p, cen))
    return math.atan2(sum(a * b for a, b in zip(q, v)), sum(a * b for a, b in zip(q, u)))


def on_axis(p):
    return abs(p[0] - p[1]) < 1e-12 and abs(p[1] - p[2]) < 1e-12


print("H  hexagon loops (detour vertex for x+x-, y+y-, z+z-) | self-avoiding | touches 111 | winding about 111 axis")
for choice in itertools.product((0, 1), repeat=3):
    walk = []
    for (a, b), c, (m1, m2) in zip(a_steps, choice, m_steps):
        w = detours(a, b)[c]
        walk += [a, w, b]
    verts = walk  # closed: last b of z-step = zm, then m-step zm -> xp closes
    segs_used = [(walk[i], walk[(i + 1) % len(walk)]) for i in range(len(walk))]
    cents = [mid(p, q) for p, q in segs_used]
    sa = len(set(verts)) == len(verts) and len(set(cents)) == len(cents)
    touch = any(on_axis(p) for p in verts)
    if touch:
        wind = "undefined"
    else:
        tot = 0.0
        for p, q in segs_used:
            d = ang(q) - ang(p)
            d = (d + math.pi) % (2 * math.pi) - math.pi
            tot += d
        wind = round(tot / (2 * math.pi), 6)
    print(f"   {[detours(a, b)[c] for (a, b), c in zip(a_steps, choice)]} | {sa} | {touch} | {wind}")

# --- M: all 9 blocked at once
sols = []
for choice in itertools.product((0, 1), repeat=len(blocked)):
    cs = []
    for (x, y), c in zip(blocked, choice):
        w = detours(x, y)[c]
        cs += [mid(x, w), mid(w, y)]
    if len(set(cs)) == len(cs):
        sols.append(choice)
print(f"M  mutually avoiding detour systems: {len(sols)} / {2 ** len(blocked)}")


def as_set(s):
    return frozenset((frozenset((x, y)), w) for (x, y), c in zip(blocked, s) for w in [detours(x, y)[c]])


solset = {as_set(s) for s in sols}
perms = list(itertools.permutations(range(3)))


def act(g, S):
    gp = lambda p: tuple(p[g[i]] for i in range(3))
    return frozenset((frozenset(gp(p) for p in e), gp(w)) for e, w in S)


closed = all(act(g, S) in solset for g in perms for S in solset)
orbits = []
seen = set()
for S in solset:
    if S in seen:
        continue
    orb = {act(g, S) for g in perms}
    seen |= orb
    orbits.append(orb)
cyc = [g for g in perms if g in ((1, 2, 0), (2, 0, 1))]
fixed_by_frob = sum(1 for S in solset if all(act(g, S) == S for g in cyc))
fixed_by_mirror = sum(1 for S in solset if act((1, 0, 2), S) == S)
print(f"M  solution set closed under coordinate permutations S3 (fix 000, 111): {closed} · orbits {[len(o) for o in orbits]} · "
      f"fixed by Frobenius (3-cycles) {fixed_by_frob} · fixed by a mirror (swap x,y) {fixed_by_mirror}")
for S in list(solset)[:4]:
    print("   ", sorted((tuple(sorted(e)), w) for e, w in S))
