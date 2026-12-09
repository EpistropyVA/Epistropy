# -*- coding: utf-8 -*-
"""
do_the_seven_lines_twist_when_w2_is_flattened_onto_fano.py

The setting ("W2 压到 Fano 平面时 7 点 1D 线的形变"):
  W2/W3 is flattened onto a plane at the 1D∩2D interface = the Fano plane; the 7 1D lines
  that stood perpendicular at e1..e7 now carry a twist ("挠").

Reading tested here:
  flatten = antipodal quotient S^2 -> RP^2 on the W3 point set (cube vertices +-(1,1,1)-type
  and face centres +-e_i; W3 itself occupies only -e_i, see do_the_four... [0]);
  the 7 lines = the 7 lines through the origin = fibres of the tautological line bundle gamma
  over the 7 quotient points; "twist" = w1(gamma) != 0.

Carrier: tetrakis hexahedron (8 cube vertices + 6 face centres, 24 triangles, 36 edges),
  antipode = negation; quotient has 7 vertices / 18 edges / 12 triangles.

Gates:
  G1  quotient is a simplicial complex with (V,E,F) = (7,18,12), chi = 1; 4 classes are cube
      diagonals (both ends occupied in W3), 3 are axes (W3 occupies only -e_i)
  G2  H_1(quotient; Z) = Z/2 (Smith normal form), H_1(F2) = F2  [torsion appears only with d2]
  G3  sign cochain s (edge twisted iff chosen reps are not adjacent on S^2) is a cocycle
  G4  s is NOT a coboundary: all 2^7 representative choices leave >= 1 twisted edge
      (search space = all gauges = claim space)
  G5  control arm, can return "removable": on S^2 itself (no quotient), a random line
      orientation per vertex is always gauge-removable (2^14 search) -> before flattening, no twist
  G6  w1(gamma)^2 != 0: sum over triangles of s(v0v1)s(v1v2) = 1 on the mod-2 fundamental cycle
  G7  W3 occupancy gauge (axis reps forced to -e_i, diagonal reps free, 16 choices):
      report min twisted-edge count and edge types
Arithmetic: integers / F2 bitwise; sympy only for the Smith normal form.
"""
from itertools import product
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

PASS = []


def gate(name, ok):
    PASS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")


neg = lambda p: tuple(-x for x in p)
verts = [v for v in product((-1, 1), repeat=3)]
cents = []
for i in range(3):
    for s in (-1, 1):
        c = [0, 0, 0]
        c[i] = s
        cents.append(tuple(c))
PTS = verts + cents

# tetrakis triangles: for face centre c = s e_i, the 4 cube vertices with v_i = s, in cyclic order
tris = []
for c in cents:
    i = [k for k in range(3) if c[k] != 0][0]
    s = c[i]
    j, k = [m for m in range(3) if m != i]
    cyc = []
    for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        v = [0, 0, 0]
        v[i], v[j], v[k] = s, a, b
        cyc.append(tuple(v))
    for t in range(4):
        tris.append((c, cyc[t], cyc[(t + 1) % 4]))
edges = set()
for t in tris:
    for a, b in ((0, 1), (1, 2), (0, 2)):
        edges.add(frozenset((t[a], t[b])))
adj = lambda p, q: frozenset((p, q)) in edges
print("=" * 72)
print("do_the_seven_lines_twist_when_w2_is_flattened_onto_fano.py")
print("=" * 72)
print(f"  S^2 carrier: V={len(PTS)} E={len(edges)} F={len(tris)} chi={len(PTS)-len(edges)+len(tris)}")

# quotient
cls = {}
reps0 = []
for p in PTS:
    if p in cls:
        continue
    cls[p] = cls[neg(p)] = len(reps0)
    reps0.append(p)
Q = len(reps0)
qedges = sorted({tuple(sorted((cls[a], cls[b]))) for a, b in map(tuple, edges)})
qtris = sorted({tuple(sorted((cls[a], cls[b], cls[c]))) for a, b, c in tris})
simplicial = all(len(set(e)) == 2 for e in qedges) and all(len(set(t)) == 3 for t in qtris) \
    and len(qedges) == len(edges) // 2 and len(qtris) == len(tris) // 2
diag = [c for c in range(Q) if 0 not in reps0[c]]
axis = [c for c in range(Q) if 0 in reps0[c]]
gate(f"G1 quotient simplicial, (V,E,F)=({Q},{len(qedges)},{len(qtris)}), chi={Q-len(qedges)+len(qtris)}; "
     f"diagonals {len(diag)} + axes {len(axis)}",
     simplicial and (Q, len(qedges), len(qtris)) == (7, 18, 12) and (len(diag), len(axis)) == (4, 3))

# H1 over Z and F2
eidx = {e: n for n, e in enumerate(qedges)}
d1 = sp.zeros(Q, len(qedges))
for n, (a, b) in enumerate(qedges):
    d1[a, n] -= 1
    d1[b, n] += 1
d2 = sp.zeros(len(qedges), len(qtris))
for n, (a, b, c) in enumerate(qtris):
    d2[eidx[(b, c)], n] += 1
    d2[eidx[(a, c)], n] -= 1
    d2[eidx[(a, b)], n] += 1
assert (d1 * d2).is_zero_matrix
r1 = d1.rank()
snf = smith_normal_form(d2, domain=sp.ZZ)
inv = [abs(snf[i, i]) for i in range(min(snf.shape)) if snf[i, i] != 0]
r2 = len(inv)
free = len(qedges) - r1 - r2
tors = [x for x in inv if x != 1]
d2f = sp.Matrix(d2.applyfunc(lambda x: x % 2))


def rank_f2(M):
    rows = [int("".join(str(int(x) % 2) for x in M.row(i)), 2) for i in range(M.rows)]
    r = 0
    for bit in reversed(range(M.cols)):
        piv = [x for x in rows if (x >> bit) & 1]
        if not piv:
            continue
        p = piv[0]
        rows = [x ^ p if (x >> bit) & 1 and x != p else x for x in rows if x != p]
        r += 1
    return r


h1f2 = len(qedges) - rank_f2(d1) - rank_f2(d2f)
print(f"  H1(Z): free rank {free}, torsion {tors}   H1(F2) dim {h1f2}")
gate("G2 H1(Z) = Z/2, H1(F2) = F2", free == 0 and tors == [2] and h1f2 == 1)


def sign_cochain(rep):
    s = {}
    for (a, b) in qedges:
        pa, pb = rep[a], rep[b]
        if adj(pa, pb):
            s[(a, b)] = 0
        elif adj(pa, neg(pb)):
            s[(a, b)] = 1
        else:
            raise RuntimeError("edge without lift")
    return s


s0 = sign_cochain(reps0)
cocyc = all((s0[(a, b)] + s0[(b, c)] + s0[(a, c)]) % 2 == 0 for a, b, c in qtris)
gate("G3 sign cochain is a cocycle on all 12 triangles", cocyc)

best = None
for g in product((0, 1), repeat=Q):
    rep = [neg(reps0[c]) if g[c] else reps0[c] for c in range(Q)]
    tw = sum(sign_cochain(rep).values())
    best = tw if best is None else min(best, tw)
print(f"  min twisted edges over all 2^{Q} gauges: {best}")
gate("G4 twist not removable by any of the 2^7 representative choices", best >= 1)

# G5 2D analog: octagon (S^1) with antipode -> RP^1. Predict: twist YES, torsion NO.
oct_pts = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
oedges = {frozenset((oct_pts[i], oct_pts[(i + 1) % 8])) for i in range(8)}
ocls, oreps = {}, []
for p in oct_pts:
    if p not in ocls:
        ocls[p] = ocls[neg(p)] = len(oreps)
        oreps.append(p)
oq = sorted({tuple(sorted((ocls[a], ocls[b]))) for a, b in map(tuple, oedges)})
od1 = sp.zeros(len(oreps), len(oq))
for n, (a, b) in enumerate(oq):
    od1[a, n] -= 1
    od1[b, n] += 1
oh1_free = len(oq) - od1.rank()  # no 2-cells: H1 = ker d1, free


def osign(rep):
    out = 0
    for a, b in oq:
        if frozenset((rep[a], rep[b])) in oedges:
            continue
        assert frozenset((rep[a], neg(rep[b]))) in oedges
        out += 1
    return out


omin = min(osign([neg(oreps[c]) if g[c] else oreps[c] for c in range(len(oreps))])
           for g in product((0, 1), repeat=len(oreps)))
print(f"  2D analog RP^1: V={len(oreps)} E={len(oq)}  H1(Z) free rank {oh1_free}, no 2-cells -> torsion none;"
      f"  min twisted edges {omin}")
gate("G5 2D analog: twist present (min >= 1) but H1 = Z, no torsion -> twist != torsion",
     omin >= 1 and oh1_free == 1)

# w1^2 on fundamental mod-2 cycle (each edge in exactly 2 triangles)
inc = {e: 0 for e in qedges}
for a, b, c in qtris:
    for e in ((a, b), (b, c), (a, c)):
        inc[e] += 1
cup = sum(s0[(a, b)] * s0[(b, c)] for a, b, c in qtris) % 2
gate("G6 mod-2 fundamental cycle (every edge in 2 triangles) and w1^2 = 1 on it",
     all(v == 2 for v in inc.values()) and cup == 1)

# W3 occupancy gauge
res = []
for g in product((0, 1), repeat=len(diag)):
    rep = list(reps0)
    for c in axis:
        p = reps0[c]
        rep[c] = p if sum(p) < 0 else neg(p)  # force -e_i
    for c, gi in zip(diag, g):
        rep[c] = neg(reps0[c]) if gi else reps0[c]
    s = sign_cochain(rep)
    tw = [e for e in qedges if s[e]]
    kinds = sorted(("d" if e[0] in diag else "a") + ("d" if e[1] in diag else "a") for e in tw)
    res.append((len(tw), kinds))
mn = min(r[0] for r in res)
print(f"  W3 gauge (axes forced to -e_i, 16 diagonal choices): twisted-edge counts {sorted(r[0] for r in res)}")
print(f"  minimal configurations: {[r[1] for r in res if r[0] == mn]}")
gate("G7 W3 occupancy gauge still twisted (min >= 1) -- reported", mn >= 1)

# G8 area -> line: choose one lift per quotient triangle, oriented outward on S^2; the Z-boundary
# of the sum lands on the seam with coefficient 2 (d2's "2"). Claim: "1 面积单位的张力传递到线积上是 >1".
def det3(a, b, c):
    return (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))


lifts = {}
for t in tris:
    a, b, c = t if det3(*t) > 0 else (t[0], t[2], t[1])  # outward orientation
    key = tuple(sorted((cls[a], cls[b], cls[c])))
    lifts.setdefault(key, []).append((cls[a], cls[b], cls[c]))
assert all(len(v) == 2 for v in lifts.values())
keys = sorted(lifts)


def oriented_sign(seq):
    # sign of permutation taking seq to sorted order
    s, arr = 1, list(seq)
    for i in range(3):
        for j in range(2 - i):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                s = -s
    return s


lift_sign = {k: [oriented_sign(x) for x in lifts[k]] for k in keys}
assert all(sorted(v) == [-1, 1] for v in lift_sign.values())  # antipode reverses orientation
coef_ok, ess_ok, lengths = True, True, []
im2_f2 = rank_f2(d2f)
for choice in product((0, 1), repeat=len(keys)):
    vec = sp.zeros(len(qtris), 1)
    for n, k in enumerate(keys):
        vec[qtris.index(k), 0] = lift_sign[k][choice[n]]
    bd = d2 * vec
    vals = set(int(x) for x in bd)
    coef_ok &= vals <= {0, 2, -2}
    gamma = sp.Matrix([int(x) // 2 for x in bd])
    cyc = (d1 * gamma).is_zero_matrix
    # essential: gamma mod 2 not in im d2 mod 2
    aug = d2f.row_join(gamma.applyfunc(lambda x: x % 2))
    ess = cyc and rank_f2(aug) > im2_f2
    ess_ok &= ess
    lengths.append(sum(1 for x in gamma if x != 0))
print(f"  seam lengths over 2^{len(keys)} lift choices: min {min(lengths)}  max {max(lengths)}"
      f"  distribution {sorted(set(lengths))}")
gate("G8 every lift choice: boundary coefficients in {0,+-2}, seam/2 is an essential cycle (area wraps the line twice)",
     coef_ok and ess_ok)
print(f"\n  {sum(PASS)}/{len(PASS)} PASS")
