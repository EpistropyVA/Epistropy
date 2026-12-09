"""Are the minimal exposer masks of the sieve problem exactly the short circuits of F_2^m?

Object: for nonempty S in F_2^m, exposer set E(S) = nonzero functionals a with denominator of (#{v in S: a.v=1}/|S|) > 2
(see how_coarse_can_the_sieve_be.py). A sieve F works iff F meets every minimal E(S) over non-affine S;
equivalently the omitted set O = nz \\ F contains no minimal mask.
Circuit := a set of nonzero vectors summing to 0 with no nonempty proper subset summing to 0 (binary matroid circuit).
Claim tested (exhaustive m=2,3,4): {minimal masks} == {circuits of size 3} U {circuits of size 4}.
If true: omittable sets = sets containing no circuit of size <= 4 = columns of a binary [n, n-m, >=5] parity check,
and the 3->4 switch reads: frame = (m+1)-circuit, forbidden iff m+1 <= 4.
Pre-registered FAIL cells:
  C1  the claim itself (set equality) at m=2,3,4.
  C2  m=3: the 7 size-4 masks are exactly the 7 frames of PG(2,2) (4 points, no 3 collinear).
  C3  calibration: a 5-circuit at m=4 (a frame) is NOT a mask.
"""
from fractions import Fraction as Fr
from itertools import product, combinations

def vecs(m): return list(product([0, 1], repeat=m))
def dot(a, v): return sum(x * y for x, y in zip(a, v)) % 2
def add(u, v): return tuple((x + y) % 2 for x, y in zip(u, v))
def vsum(vs, m):
    s = tuple([0] * m)
    for v in vs: s = add(s, v)
    return s
def is_affine(S):
    Ss = set(S)
    return len(S) & (len(S) - 1) == 0 and all(add(add(x, y), z) in Ss for x in S for y in S for z in S)
def is_circuit(C, m):
    z = tuple([0] * m)
    if vsum(C, m) != z: return False
    return all(vsum(D, m) != z for r in range(1, len(C)) for D in combinations(C, r))

ok = True
for m in (2, 3, 4):
    pts = vecs(m); n = len(pts); nz = [a for a in pts if any(a)]
    masks = set()
    for mask in range(1, 1 << n):
        S = [pts[i] for i in range(n) if mask >> i & 1]
        if is_affine(S): continue
        k = len(S)
        masks.add(frozenset(a for a in nz if Fr(sum(dot(a, v) for v in S), k).denominator > 2))
    minimal = [x for x in masks if not any(y < x for y in masks)]
    circ = {frozenset(C) for r in (3, 4) for C in combinations(nz, r) if is_circuit(C, m)}
    eq = set(minimal) == circ
    ok &= eq
    sizes = sorted(len(x) for x in minimal)
    print(f"m={m}: minimal masks {len(minimal)} (sizes {dict((s, sizes.count(s)) for s in set(sizes))}); "
          f"3/4-circuits {len(circ)}; C1 equal: {'PASS' if eq else 'FAIL'}")
    if not eq:
        print("   masks not circuits:", [sorted(x) for x in set(minimal) - circ][:5])
        print("   circuits not masks:", [sorted(x) for x in circ - set(minimal)][:5])
    # also: every (not necessarily minimal) mask contains a 3/4-circuit
    print(f"   every mask contains a 3/4-circuit: {all(any(c <= x for c in circ) for x in masks)}")
    if m == 3:
        frames = {frozenset(C) for C in combinations(nz, 4) if all(vsum(T, m) != (0, 0, 0) for T in combinations(C, 3))}
        c2 = {x for x in minimal if len(x) == 4} == frames
        ok &= c2
        print(f"   C2 size-4 masks == 7 frames of PG(2,2): {'PASS' if c2 else 'FAIL'} ({len(frames)} frames)")
    if m == 4:
        frame = frozenset([(1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1),(1,1,1,1)])
        c3 = is_circuit(tuple(frame), m) and frame not in masks
        ok &= c3
        print(f"   C3 frame is a 5-circuit and not a mask: {'PASS' if c3 else 'FAIL'}")
print("all held:", ok)
