# Fano: a+b=c (2 points fix the 3rd; linear, needs origin). Square: a+b+c=d (3 fix the 4th; affine, origin-free).
# Claim: each affine plane (4 points, zero sum) of AG(3,2) has as its direction set a Fano line; plane ∪ line-at-infinity
# = a projective plane PG(2,2) inside PG(3,2) (4 + 3 = 7). Which Fano lines do the cube's 6 faces use?
import itertools
from collections import Counter

pts = list(range(8))  # bitmask xyz
lab = {1: 'e1', 2: 'e2', 4: 'e4', 3: 'e3', 5: 'e5', 6: 'e6', 7: 'e7'}  # e1=(100)->bit 1 etc. (labels by bitmask)
planes = [q for q in itertools.combinations(pts, 4) if q[0] ^ q[1] ^ q[2] ^ q[3] == 0]
print("affine planes (4-sets, zero sum):", len(planes))

# 3 points determine the 4th
ok = all(len([q for q in planes if set(t) <= set(q)]) == 1 for t in itertools.combinations(pts, 3))
print("every 3 points lie in exactly one affine plane (4th = a^b^c):", ok)

def directions(q):
    return frozenset(a ^ b for a, b in itertools.combinations(q, 2))
lines = Counter(directions(q) for q in planes)
fano_lines = {frozenset((a, b, a ^ b)) for a in range(1, 8) for b in range(1, 8) if a != b}
print("direction sets are Fano lines:", set(lines) <= fano_lines, "| lines hit:", len(lines),
      "| each line used by", sorted(set(lines.values())), "planes (a plane and its translate)")

# projective closure: plane (4 affine points) ∪ its line at infinity (3 directions) = 7 points; check PG(2,2) axioms
def is_fano(points_aff, dirs):
    # model PG(3,2) as nonzero vectors of F2^4: affine x -> (x,1), direction d -> (d,0)
    P = [(x << 1) | 1 for x in points_aff] + [d << 1 for d in dirs]
    if len(set(P)) != 7: return False
    L = {frozenset((a, b, a ^ b)) for a, b in itertools.combinations(P, 2) if (a ^ b) in P}
    return len(L) == 7 and all(sum(1 for l in L if {a, b} <= l) == 1 for a, b in itertools.combinations(P, 2))
print("every plane ∪ its line at infinity is a Fano plane:", all(is_fano(q, directions(q)) for q in planes))

# classify by Euclidean shape on the unit cube
def shape(q):
    vs = [((p >> 2) & 1, (p >> 1) & 1, p & 1) for p in q]
    d2 = sorted(sum((a - b) ** 2 for a, b in zip(u, v)) for u, v in itertools.combinations(vs, 2))
    return {(1, 1, 1, 1, 2, 2): 'face(square)', (1, 1, 2, 2, 3, 3): 'diagonal rectangle', (2, 2, 2, 2, 2, 2): 'regular tetrahedron'}[tuple(d2)]
def line_kind(L):
    if 7 in L: return 'star (through e7)'
    if L == frozenset((3, 5, 6)): return 'circle {e3,e5,e6}'
    return 'edge line'
tab = Counter((shape(q), line_kind(directions(q))) for q in planes)
for (s, k), n in sorted(tab.items()):
    print(f"  {s:20s} <- {k:18s}: {n}")
