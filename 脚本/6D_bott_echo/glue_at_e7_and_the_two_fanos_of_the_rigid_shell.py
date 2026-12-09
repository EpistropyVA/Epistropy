"""Glue the eight cubes at e7; the two Fanos of the rigid shell; the cube as the 4D cross.

Three readings of the gluing table in `where_do_the_eight_absences_sit.py`.
  E  8 SC cubes, one per octant, glued at their 111 corner (e7 = observation origin; the
     body diagonals of the 8 cubes are the 4 lines through the origin, i.e. +-4 axes):
     copy with sign vector s places label x at s ⊙ (x - 111).  (= gluing C with every
     label complemented, x -> x xor 111, the occupant translation.)
  B  the `W² §4.5a` rigid shell as placed by `W³ §1.6`: 14 locations = 8 body diagonals +
     6 face axes = the vertices of the rhombic dodecahedron (`W³ §0` 壳影).
  A  the complete cube: its 8 vertices against the `W³ §0` Z^4 projection theorem (kernel
     (1,1,1,1)).

Predictions registered before the run.
  E1  in E the 8 e7 are one visible vertex (the shared origin is a vertex, not an absence);
      the 8 absences (label 000) sit on the 8 outer corners, one each, with no visible
      vertex there.  Visible locations = 27 - 8 = 19 = 1 + 6 + 12.
  E2  measured: closure of the 8 T in E (face multiplicities, odd faces); prior: not closed,
      since a face with no e7 through a weight-... location need not be shared.
  B1  in B, for every antipodal pair of copies {s, -s}, the 7 visible labels of copy s and
      the 7 of copy -s occupy disjoint location sets whose union is all 14 locations:
      14 = 7 + 7, four ways (one per double handshake).
  B2  in B, for such a pair, each copy's absence sits on the other copy's e7.
  B3  measured: in A (8 locations) the same pairs overlap -- the size of the overlap of the
      two visible sets.
  Z1  projecting e1..e4 of Z^4 along (1,1,1,1) gives a regular tetrahedron (pairwise cosine
      -1/3, the `W³ §0` "90° -> 109.47°"); +-e_i give the 8 cube vertices, the two signs
      being the two parity classes T_odd / T_even of the labels; 0 goes to the centre.
Control.  B1's partition test must be able to fail: it is also run on non-antipodal pairs
  (predicted: never a partition).
"""
import sys
import io
import itertools
from collections import Counter
import sympy as sp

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
beta = 0b010
nb = [beta, mul(beta, beta), mul(mul(beta, beta), mul(beta, beta))]
lab = {}
for c in itertools.product((0, 1), repeat=3):
    v = 0
    for ci, bb in zip(c, nb):
        if ci:
            v ^= bb
    lab[v] = c
wt = lambda x: sum(lab[x])
pts = list(range(1, 8))
fano = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}
twin = {frozenset(inv(x) for x in L) for L in fano}
T = fano | twin
sgn = lambda c: tuple(1 - 2 * ci for ci in c)


def loc_A(b, x):
    return tuple(s * t for s, t in zip(sgn(lab[x]), sgn(lab[b])))


def loc_B(b, x):
    if wt(x) != 2:
        return ('d',) + loc_A(b, x)
    k = lab[x].index(0)
    sigma = tuple(-s for s in sgn(lab[b]))
    v = [0, 0, 0]
    v[k] = -sigma[k]
    return ('a',) + tuple(v)


def loc_E(b, x):
    return tuple(s * (xi - 1) for s, xi in zip(sgn(lab[b]), lab[x]))


def rank_f2(rows):
    rows, r = [x for x in rows if x], 0
    while rows:
        piv = max(rows)
        top = piv.bit_length() - 1
        rows = [x ^ piv if (x >> top) & 1 else x for x in rows if x != piv]
        rows = [x for x in rows if x]
        r += 1
    return r


# ---- E
print("  --- E: glued at e7 ---")
vis = {loc_E(b, x) for b in range(8) for x in range(1, 8)}
ab = Counter(loc_E(b, 0) for b in range(8))
e7 = {loc_E(b, 1) for b in range(8)}
gate("E1 all 8 e7 at one location, and it is the origin", e7 == {(0, 0, 0)})
gate("E1 8 absences on 8 distinct outer corners, no visible vertex there",
     sorted(ab.values()) == [1] * 8 and all(all(abs(c) == 1 for c in L) for L in ab) and not (set(ab) & vis))
shells = Counter(sum(abs(c) for c in L) for L in vis)
gate("E1 visible locations = 19 = 1 + 6 + 12", len(vis) == 19 and dict(shells) == {0: 1, 1: 6, 2: 12},
     str(dict(sorted(shells.items()))))
faces = Counter(frozenset(loc_E(b, x) for x in f) for b in range(8) for f in T)
odd = sum(1 for m in faces.values() if m % 2)
measured("E2 distinct faces / multiplicities / odd faces",
         f"{len(faces)} / {dict(sorted(Counter(faces.values()).items()))} / {odd}")
Fl = list(faces)
El = sorted({frozenset(p) for F in Fl for p in itertools.combinations(sorted(F), 2)}, key=lambda e: sorted(e))
Vl = sorted(vis)
ei = {e: i for i, e in enumerate(El)}
vi = {v: i for i, v in enumerate(Vl)}
r1 = rank_f2([sum(1 << vi[v] for v in e) for e in El])
r2 = rank_f2([sum(1 << ei[frozenset(p)] for p in itertools.combinations(sorted(F), 2)) for F in Fl])
measured("E2 union 2-complex: V E F chi, Betti (F2)",
         f"V={len(Vl)} E={len(El)} F={len(Fl)} chi={len(Vl) - len(El) + len(Fl)}; b0={len(Vl) - r1} b1={len(El) - r1 - r2} b2={len(Fl) - r2}")
link0 = Counter(frozenset(F - {(0, 0, 0)}) for F in faces if (0, 0, 0) in F)
measured("E2 link of the shared e7: edges / vertices", f"{len(link0)} / {len(set().union(*link0))}")

# ---- B
print("\n  --- B: the rigid shell ---")
anti = lambda b: b ^ 1
locs_B = {loc_B(b, x) for b in range(8) for x in range(8)}
gate("liveness: B has 14 locations", len(locs_B) == 14)
visB = {b: {loc_B(b, x) for x in range(1, 8)} for b in range(8)}
part_anti = [visB[b].isdisjoint(visB[anti(b)]) and (visB[b] | visB[anti(b)]) == locs_B for b in range(8)]
gate("B1 every antipodal pair partitions the 14 locations into 7 + 7", all(part_anti))
part_other = [visB[b].isdisjoint(visB[c]) and (visB[b] | visB[c]) == locs_B
              for b in range(8) for c in range(8) if c not in (b, anti(b))]
gate("control: no non-antipodal pair is a 7 + 7 partition", not any(part_other),
     f"{sum(part_other)}/{len(part_other)}")
gate("B2 each copy's absence sits on the antipode's e7", all(loc_B(b, 0) == loc_B(anti(b), 1) for b in range(8)))
kinds = Counter(L[0] for L in visB[0])
measured("B1 one copy's 7 visible locations by kind (d = body diagonal, a = face axis)", str(dict(kinds)))
visA = {b: {loc_A(b, x) for x in range(1, 8)} for b in range(8)}
measured("B3 A: overlap of the visible sets of an antipodal pair",
         str(Counter(len(visA[b] & visA[anti(b)]) for b in range(8))))

# ---- Z^4 projection
print("\n  --- Z^4 along (1,1,1,1) ---")
U = sp.Matrix([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 2
gate("liveness: U is orthonormal and kills (1,1,1,1)",
     U * U.T == sp.eye(3) and U * sp.Matrix([1, 1, 1, 1]) == sp.zeros(3, 1))
P = [U * sp.eye(4)[:, i] for i in range(4)]
cos = {sp.nsimplify((P[i].T * P[j])[0] / (P[i].norm() * P[j].norm())) for i, j in itertools.combinations(range(4), 2)}
gate("Z1 projected e1..e4 pairwise cosine -1/3", cos == {sp.Rational(-1, 3)})
img = {tuple(2 * c for c in (s * p)) for p in P for s in (1, -1)}
cube = {loc_A(0, x) for x in range(8)}
gate("Z1 +-e_i project onto the 8 cube vertices (scaled)", img == cube)
plus = {tuple(2 * c for c in p) for p in P}
par = {frozenset(wt(x) % 2 for x in range(8) if loc_A(0, x) in S) for S in (plus, cube - plus)}
gate("Z1 the two signs are the two parity classes of the labels", par == {frozenset({0}), frozenset({1})})
gate("Z1 the Z^4 origin and the kernel project to the centre", U * sp.Matrix([3, 3, 3, 3]) == sp.zeros(3, 1))

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
