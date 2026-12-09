# -*- coding: utf-8 -*-
"""
are_realizations_a_and_b_two_sides_of_the_3d_4d_interface.py

Two questions from V (v557):
  Part 1  "对径黏合必须扭一下，因为体心/4D 入口不可通过" -- does the twist survive past the 4D entrance?
          Competing models: (M1) the twist is the same in every dimension
                            (M2) the SPACE twist alternates with parity, the LINE twist persists
          Discriminating cell: H_top(RP^3; Z) -- M1 says 0 (non-orientable like RP^2), M2 says Z.
  Part 2  "实现 A 和实现 B 是在同一个界面 3D∩4D 的两侧么？"
          Competing models: (V) section and projection of Z^4 at (1,1,1,1)^perp are A (SC) and B (BCC)
                            (mine) section = FCC (A3), projection = BCC (A3*) = B, and SC is the unique
                                   lattice strictly between them (index 2 each), self-dual
          Discriminating cell: the section lattice's invariants (det, kissing number): SC (1, 6) vs FCC (4, 12).

Part 1 carrier: cross-polytope boundaries S^{n-1} (vertices +-e_i, simplices = subsets with no antipodal
pair), n = 2..5, antipodal quotient computed as the orbit chain complex C(X) (x)_{Z[Z/2]} Z (free action).
Part 2: exact integer / rational Gram arithmetic in the hyperplane, coordinates in Z^4.

Gates:
  P1a  quotient homology over Z, n = 2..5: RP^1 = (Z, Z) · RP^2 = (Z, Z/2, 0) · RP^3 = (Z, Z/2, 0, Z) ·
       RP^4 = (Z, Z/2, 0, Z/2, 0)   [literature values; recomputed]
  P1b  orientation: antipode preserves the orientation of a top simplex iff n even  (det(-I_n) = (-1)^n)
  P1c  line twist (w1 of the tautological line bundle) non-removable for every n >= 2 (all 2^n gauges)
  P1d  DISCRIMINATING: H_3(RP^3; Z) = Z  -> M2 (space twist gone in 4D), M1 rejected
  P2a  projection P of Z^4 along v: rank 3, Gram det 1/4, kissing 8 (BCC);  section S: det 4, kissing 12 (FCC)
  P2b  P = S^* (dual lattice of the section), P/S = Z/4 cyclic
  P2c  unique intermediate lattice S < M < P (index 2 each); det M = 1 ; kissing 6 -> M is SC = Z^3
  P2d  DISCRIMINATING: section is NOT SC (det 4 != 1) -> "A and B are the two sides" rejected;
       A sits strictly between the two sides
"""
from itertools import combinations, product
from fractions import Fraction as Fr
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

PASS = []


def gate(name, ok):
    PASS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")


print("=" * 76)
print("are_realizations_a_and_b_two_sides_of_the_3d_4d_interface.py")
print("=" * 76)

# ---------------------------------------------------------------- Part 1
def cross_polytope(n):
    verts = [(i, s) for i in range(n) for s in (1, -1)]
    simp = {k: [] for k in range(n)}
    for k in range(1, n + 1):
        for idx in combinations(range(n), k):
            for signs in product((1, -1), repeat=k):
                simp[k - 1].append(tuple(sorted(zip(idx, signs))))
    return verts, simp


def anti(s):
    return tuple(sorted((i, -e) for i, e in s))


def perm_sign(seq, target):
    pos = {x: k for k, x in enumerate(target)}
    arr = [pos[x] for x in seq]
    sgn = 1
    for a in range(len(arr)):
        for b in range(a + 1, len(arr)):
            if arr[a] > arr[b]:
                sgn = -sgn
    return sgn


def quotient_homology(n):
    _, simp = cross_polytope(n)
    reps, cls = {}, {}
    for k in simp:
        reps[k] = []
        for s in simp[k]:
            if s in cls:
                continue
            a = anti(s)
            cls[s] = (len(reps[k]), 1)
            # anti(s) as ordered tuple: images of s's vertices in s's order, then sorted
            img = [(i, -e) for i, e in s]
            cls[a] = (len(reps[k]), perm_sign(img, a))
            reps[k].append(s)
    mats = {}
    for k in range(1, n):
        D = sp.zeros(len(reps[k - 1]), len(reps[k]))
        for c, s in enumerate(reps[k]):
            for j in range(len(s)):
                f = s[:j] + s[j + 1:]
                r, sg = cls[f]
                D[r, c] += (-1) ** j * sg
        mats[k] = D
    H = []
    for k in range(n):
        dimC = len(reps[k])
        rk_out = mats[k].rank() if k >= 1 else 0
        if k + 1 in mats:
            snf = smith_normal_form(mats[k + 1], domain=sp.ZZ)
            inv = [abs(snf[i, i]) for i in range(min(snf.shape)) if snf[i, i] != 0]
        else:
            inv = []
        free = dimC - rk_out - len(inv)
        tors = [x for x in inv if x != 1]
        H.append((free, tors))
    return H, simp, reps, cls


def fmt(H):
    out = []
    for free, tors in H:
        parts = (["Z"] * free if free <= 1 else [f"Z^{free}"]) + [f"Z/{t}" for t in tors]
        out.append("+".join(parts) if parts else "0")
    return "(" + ", ".join(out) + ")"


expect = {2: [(1, []), (1, [])], 3: [(1, []), (0, [2]), (0, [])],
          4: [(1, []), (0, [2]), (0, []), (1, [])], 5: [(1, []), (0, [2]), (0, []), (0, [2]), (0, [])]}
ok_a, ok_b, ok_c = True, True, True
H3 = None
for n in range(2, 6):
    H, simp, reps, cls = quotient_homology(n)
    if n == 4:
        H3 = H[3]
    ok_a &= H == expect[n]
    # orientation: top simplex vs its antipode, as ordered by index
    # geometric orientation: ordered top simplex (v1..vn) -> sign det(v1..vn) (consistent outward
    # orientation of a star-shaped sphere about 0). First version compared label-permutation signs,
    # which are identically +1 under the antipode (equivariant self-compare) -- replaced.
    top = simp[n - 1][0]

    def vec(vv):
        x = [0] * n
        x[vv[0]] = vv[1]
        return x

    d_top = sp.Matrix([vec(vv) for vv in top]).det()
    d_img = sp.Matrix([[-c for c in vec(vv)] for vv in top]).det()
    preserves = (d_top > 0) == (d_img > 0)
    ok_b &= preserves == (n % 2 == 0)
    # line twist on quotient edges: classes of vertices = axes i; edge (i,s)-(j,t) twisted iff s != t
    # under reps +e_i; gauge = flip any subset of axes
    edges = reps[1]
    best = min(sum(1 for (a, b) in edges if (a[1] * (-1) ** g[a[0]]) != (b[1] * (-1) ** g[b[0]]))
               for g in product((0, 1), repeat=n))
    ok_c &= best >= 1
    print(f"  n={n}: S^{n-1}/+- = RP^{n-1}  H_*(Z) = {fmt(H)}  antipode preserves orientation: {preserves}"
          f"  min twisted quotient edges: {best}/{len(edges)}")
gate("P1a quotient homology RP^1..RP^4 = literature values (recomputed, orbit chain complex)", ok_a)
gate("P1b antipode preserves orientation iff n even", ok_b)
gate("P1c line twist non-removable for n = 2..5 (all 2^n gauges)", ok_c)
gate("P1d DISCRIMINATING: H_3(RP^3; Z) = Z  -> space twist gone past the 4D entrance, line twist stays",
     H3 == (1, []))

# ---------------------------------------------------------------- Part 2
v = (1, 1, 1, 1)


def proj(x):  # orthogonal projection onto v^perp, rational
    t = Fr(sum(x), 4)
    return tuple(Fr(xi) - t for xi in x)


def dot(a, b):
    return sum(Fr(x) * Fr(y) for x, y in zip(a, b))


def gram(B):
    return sp.Matrix([[dot(a, b) for b in B] for a in B])


# section: basis of Z^4 ∩ v^perp = A3
S = [(1, -1, 0, 0), (0, 1, -1, 0), (0, 0, 1, -1)]
# projection: images of e1, e2, e3 generate (e4 image = -(sum))
P = [proj(e) for e in ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0))]
gS, gP = gram(S), gram(P)


def kissing(B, rng=3):
    vecs = {}
    for c in product(range(-rng, rng + 1), repeat=3):
        if c == (0, 0, 0):
            continue
        w = tuple(sum(Fr(ci) * Fr(b[k]) for ci, b in zip(c, B)) for k in range(4))
        vecs[w] = dot(w, w)
    m = min(vecs.values())
    return m, sum(1 for x in vecs.values() if x == m)


mS, kS = kissing(S)
mP, kP = kissing(P)
print(f"  section S: det Gram = {gS.det()}  min norm {mS}  kissing {kS}")
print(f"  projection P: det Gram = {gP.det()}  min norm {mP}  kissing {kP}")
gate("P2a section = A3 (det 4, kissing 12: FCC) · projection = A3* (det 1/4, kissing 8: BCC)",
     gS.det() == 4 and kS == 12 and gP.det() == sp.Rational(1, 4) and kP == 8)

# dual: P basis expressed via S's dual basis
Sm = sp.Matrix([[Fr(x) for x in s] for s in S])  # 3x4
dual = (gS.inv() * Sm)  # rows = dual basis of S (in v^perp)
Pm = sp.Matrix([[x for x in p] for p in P])
coef = Pm * Sm.T * gS.inv()  # coordinates of P vectors in dual basis? (P = coef * dual)
# check P spans the same lattice as dual basis: coef integer and unimodular
coef2 = sp.Matrix(3, 3, lambda i, j: dot(P[i], S[j]))  # = coordinates of P_i in dual basis of S
same = all(x.is_integer for x in coef2) and abs(coef2.det()) == 1
# P/S: S basis in P coordinates
Pinv = gP.inv()
S_in_P = sp.Matrix(3, 3, lambda i, j: sum(dot(S[i], P[k]) * Pinv[k, j] for k in range(3)))
snf = smith_normal_form(sp.Matrix(S_in_P.applyfunc(lambda x: sp.nsimplify(x))), domain=sp.ZZ)
invs = sorted(abs(snf[i, i]) for i in range(3))
print(f"  P == S* : {same};  P/S invariants {invs}")
gate("P2b projection is the dual of the section, P/S = Z/4 (cyclic)", same and invs == [1, 1, 4])

# intermediate lattices: S < M < P with index 2 each. M = S + <x> for x in P/S of order 2.
coset_reps = []
for c in product(range(4), repeat=3):
    w = tuple(sum(Fr(ci) * P[k][t] for k, ci in enumerate(c)) for t in range(4))
    coset_reps.append(w)


def in_S(w):
    # w in S iff w integer in Z^4 and sum 0
    return all(Fr(x).denominator == 1 for x in w) and sum(w) == 0


order2 = []
for w in coset_reps:
    if in_S(w):
        continue
    w2 = tuple(2 * x for x in w)
    if in_S(w2):
        key = None
        # dedup cosets mod S
        if not any(in_S(tuple(a - b for a, b in zip(w, u))) for u in order2):
            order2.append(w)
print(f"  elements of order 2 in P/S (cosets): {len(order2)}")
M = S + [order2[0]]
# reduce M basis: lattice generated by 4 vectors in rank 3 -> use HNF via sympy on coordinates in P basis
Mc = sp.Matrix([[sum(dot(m, P[k]) * Pinv[k, j] for k in range(3)) for j in range(3)] for m in M])
Mc = Mc.applyfunc(lambda x: sp.nsimplify(x))
from sympy.matrices.normalforms import hermite_normal_form
H = hermite_normal_form(Mc.T).T  # rows basis
Mbasis = [tuple(sum(H[r, k] * P[k][t] for k in range(3)) for t in range(4)) for r in range(H.rows) if any(H.row(r))]
gM = gram(Mbasis)
mM, kM = kissing(Mbasis)
print(f"  intermediate M: rank {len(Mbasis)}  det Gram = {gM.det()}  min norm {mM}  kissing {kM}")
gate("P2c unique intermediate lattice (one order-2 coset), det 1, kissing 6 -> SC = Z^3 (realization A)",
     len(order2) == 1 and len(Mbasis) == 3 and gM.det() == 1 and kM == 6)
gate("P2d DISCRIMINATING: section is FCC not SC -> A is the self-dual middle, B is the projection side",
     gS.det() == 4 and kS == 12)
print(f"\n  {sum(PASS)}/{len(PASS)} PASS")
