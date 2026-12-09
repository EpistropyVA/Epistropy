"""Which centres (edge midpoints, face centres, body centre) of the cube does the 7-vertex handshake occupy in K coordinates,
and can every blocked straight step be replaced by a two-step detour?

K coordinates: the 7 vertices are the non-zero points of {0,1}^3 (`互洽（二） ⟦锚:洞即NULL的链接⟧` label table); 000 is absent.
T's 1-skeleton is K_7 (every pair is an edge), so the segment x--y has midpoint (x+y)/2, whose type is the weight of x XOR y:
weight 1 -> cube-edge midpoint, 2 -> face centre, 3 -> body centre.
Pre-registered:
    F0  sum of the 7 vertices = (4,4,4), on the 111 axis (the Frobenius fixed axis)
    C1  21 segments: 9 through edge midpoints, 9 through face centres, 3 through the body centre
    C2  occupancy (#segments through each centre): body centre 3 (collision); the 3 face centres of faces avoiding 000: 2 each
        (collision); the 3 face centres of faces through 000: 1; the 9 edge midpoints away from 000: 1; the 3 at 000: 0
    C3  every segment through a collision centre has a two-step detour x -> w -> y whose two segments avoid every collision
        centre; report how many detours each such segment has, and whether the detour count depends on the centre type
"""
import itertools
from collections import Counter

V = [v for v in itertools.product((0, 1), repeat=3) if any(v)]
assert len(V) == 7


def mid(x, y):
    return tuple((a + b) / 2 for a, b in zip(x, y))


def wt(x, y):
    return sum(a != b for a, b in zip(x, y))


segs = list(itertools.combinations(V, 2))
s = tuple(sum(v[i] for v in V) for i in range(3))
print(f"F0 sum of vertices = {s} (on 111 axis: {len(set(s)) == 1})")
c1 = Counter(wt(x, y) for x, y in segs)
print(f"C1 segments by weight of x^y: {dict(sorted(c1.items()))}")

centres = {}
for x, y in segs:
    centres.setdefault(mid(x, y), []).append((x, y))
# all 19 centres of the cube (12 edge midpoints, 6 face centres, 1 body centre)
allc = {}
for c in itertools.product((0, 0.5, 1), repeat=3):
    k = sum(1 for t in c if t == 0.5)
    if k:
        allc[c] = k
rows = Counter()
for c, k in allc.items():
    n = len(centres.get(c, []))
    touches000 = all(t in (0, 0.5) for t in c)  # the centre lies on a cell incident to vertex 000
    rows[(["", "edge midpoint", "face centre", "body centre"][k], touches000, n)] += 1
print("C2 occupancy  (centre type, cell touches 000, #segments through it) : count")
for key, v in sorted(rows.items()):
    print(f"    {key} : {v}")

collision = {c for c, ss in centres.items() if len(ss) >= 2}
blocked = [(x, y) for x, y in segs if mid(x, y) in collision]
det = {}
for x, y in blocked:
    n = sum(1 for w in V if w not in (x, y) and mid(x, w) not in collision and mid(w, y) not in collision)
    det.setdefault(allc[mid(x, y)], []).append(n)
print(f"C3 collision centres {len(collision)} · blocked segments {len(blocked)} · two-step detours per blocked segment by centre type "
      f"{ {['', 'edge', 'face', 'body'][k]: sorted(v) for k, v in det.items()} } · all have a detour: {all(n > 0 for v in det.values() for n in v)}")
