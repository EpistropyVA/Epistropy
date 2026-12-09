"""Do the 3-cells of AG(3,2) close the "><" complex U = T ∪ a(T)?

U (two_handshakes_inserted_into_each_others_hole.py): 8 points, 26 triangles, b1 = 0,
b2 = 6.  `W³ §1` CAUTION: "2-胞层已穷举判死 ... 剩下的只有 3-胞".
Natural 3-cells on the cube F2^3: the 14 affine 2-flats (4 points each, a tetrahedron;
`S⁰串联 §1b.35`: 7 through the origin, 7 not).  Every 3 points of F2^3 lie in exactly
one 2-flat.

Predictions registered before the run (no strong prior; the counts are the reading).
  Y1  every triangle of U lies in exactly one 2-flat (liveness of the "unique flat" fact).
  Y2  measured: how many 2-flats have all 4 faces in U ("fully present" tetrahedra).
  Y3  measured: rank of d3 from the fully present tetrahedra into the 2-cycles of U;
      closure at the 3-cell layer  <=>  that rank = b2(U) = 6  <=>  H2(U ∪ tets) = 0.
  Y4  measured: the resulting complex's Betti numbers; and which flats are used
      (through the origin or not; containing e7 or not).
Control.  The d3 rank counter must be able to return less than 6: using only the 7 flats
  through the origin (a different set) must be reported separately.
"""
import sys
import io
import itertools

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS, MEASURED = [], []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def measured(name, detail):
    MEASURED.append(name)
    print(f"  [MEASURED] {name} -- {detail}")


def mul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1101 << (d - 3)
    return r


inv = lambda x: next(y for y in range(1, 8) if mul(x, y) == 1)
pts = list(range(1, 8))
lines = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}
twin = {frozenset(inv(x) for x in L) for L in lines}
T = lines | twin
U = T | {frozenset(v ^ 1 for v in f) for f in T}
gate("liveness: |U| = 26 triangles", len(U) == 26)

flats = {frozenset(s) for s in itertools.combinations(range(8), 4) if s[0] ^ s[1] ^ s[2] ^ s[3] == 0}
gate("liveness: 14 affine 2-flats", len(flats) == 14)
gate("Y1 every triangle of U lies in exactly one flat",
     all(sum(1 for P in flats if f <= P) == 1 for f in U))

faces_of = lambda P: {frozenset(c) for c in itertools.combinations(sorted(P), 3)}
full = [P for P in flats if faces_of(P) <= U]
desc = lambda P: ("origin" if 0 in P else "no-origin") + ("+e7" if 1 in P else "")
measured("Y2 flats with all 4 faces in U", f"{len(full)}: {[ (sorted(P), desc(P)) for P in full]}")


def rank_f2(rows):
    rows, r = [x for x in rows if x], 0
    while rows:
        piv = max(rows)
        top = piv.bit_length() - 1
        rows = [x ^ piv if (x >> top) & 1 else x for x in rows if x != piv]
        rows = [x for x in rows if x]
        r += 1
    return r


Fl = sorted(U, key=sorted)
fi = {f: i for i, f in enumerate(Fl)}
E = sorted({frozenset(p) for f in U for p in itertools.combinations(sorted(f), 2)}, key=sorted)
ei = {e: i for i, e in enumerate(E)}
d2 = [sum(1 << ei[frozenset(p)] for p in itertools.combinations(sorted(f), 2)) for f in Fl]
d1 = [sum(1 << v for v in e) for e in E]
b2U = len(Fl) - rank_f2(d2)
gate("liveness: b2(U) = 6", b2U == 6)


def d3_rank(tets):
    return rank_f2([sum(1 << fi[f] for f in faces_of(P)) for P in tets])


r_full = d3_rank(full)
measured("Y3 rank d3 of the fully present tetrahedra", f"{r_full} (closure needs {b2U})")
origin_full = [P for P in full if 0 in P]
measured("control: rank d3 using only fully present flats through the origin", str(d3_rank(origin_full)))
b3 = len(full) - r_full
b2_new = b2U - r_full
r1 = rank_f2(d1)
b1 = len(E) - r1 - rank_f2(d2)
measured("Y4 Betti numbers of U ∪ (fully present tetrahedra)", f"b0=1 b1={b1} b2={b2_new} b3={b3}; chi = {8 - len(E) + len(Fl) - len(full)}")
gate("Y3 closure at the 3-cell layer: H2 dies (rank d3 = 6)", r_full == 6, "PASS = the tetrahedra close U" if r_full == 6 else "not closed")

# ---- second arm, registered after the first reading (flats: 0 fully present, not closed):
# the flats are coplanar 4-sets, i.e. degenerate as 3-cells.  The genuine 3-simplices of
# the cube are the affinely independent 4-sets: C(8,4) - 14 = 56 of them.
# Z1  measured: how many independent 4-sets have all 4 faces in U; rank of their d3.
# Z2  closure at the 3-cell layer  <=>  rank = 6.
print("\n  second arm (registered after the flats reading): affinely independent 4-sets")
indep = [frozenset(s) for s in itertools.combinations(range(8), 4) if frozenset(s) not in flats]
gate("liveness: 56 affinely independent 4-sets", len(indep) == 56)
full_i = [P for P in indep if faces_of(P) <= U]
measured("Z1 independent 4-sets with all 4 faces in U",
         f"{len(full_i)}: {[(sorted(P), desc(P)) for P in full_i]}")
r_i = d3_rank(full_i)
measured("Z1 rank d3 of those", f"{r_i} (closure needs {b2U})")
gate("Z2 closure at the 3-cell layer by genuine 3-simplices (rank d3 = 6)", r_i == 6,
     f"H2 left = {b2U - r_i}, b3 = {len(full_i) - r_i}")

# ---- third arm: what ARE the six 2-cycles?  Enumerate all 2^6 cycles of U, report each
# nonzero cycle's support: faces, vertices, chi of the support, and whether it is a closed
# pseudo-surface (every edge in exactly 2 faces).  No prediction: MEASURED.
print("\n  third arm: the 2-cycles of U, enumerated")
ker, tags, piv = [], [], {}
for i, row in enumerate(d2):
    v, tag = row, 1 << i
    while v:
        p = v.bit_length() - 1
        if p in piv:
            v ^= piv[p][0]
            tag ^= piv[p][1]
        else:
            piv[p] = (v, tag)
            break
    if v == 0:
        ker.append(tag)
gate("liveness: kernel of d2 has dim 6", len(ker) == 6)
from collections import Counter as _C
shapes = _C()
minimal = []
for mask in range(1, 64):
    c = 0
    for j in range(6):
        if (mask >> j) & 1:
            c ^= ker[j]
    F = [Fl[i] for i in range(len(Fl)) if (c >> i) & 1]
    V = set().union(*F)
    Es = {frozenset(p) for f in F for p in itertools.combinations(sorted(f), 2)}
    per = _C(sum(1 for f in F if e <= f) for e in Es)
    chi = len(V) - len(Es) + len(F)
    closed = set(per) == {2}
    shapes[(len(F), len(V), chi, closed)] += 1
    minimal.append((len(F), sorted(sorted(f) for f in F), chi, closed, sorted(V)))
measured("third arm: (faces, vertices, chi, every-edge-in-2-faces) -> count", str(dict(sorted(shapes.items()))))
mn = min(m[0] for m in minimal)
for m in minimal:
    if m[0] == mn:
        print(f"    smallest cycle: {m[0]} faces, chi {m[2]}, closed {m[3]}, vertices {m[4]}, faces {m[1]}")

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
