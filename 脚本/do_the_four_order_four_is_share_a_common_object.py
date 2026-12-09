# -*- coding: utf-8 -*-
"""
do_the_four_order_four_is_share_a_common_object.py

Question. Four objects in the corpus are "Z/4 whose square is an involution eps"
(same abstract extension, carry cocycle x AND y). No map between them had been
written. For each pair: is there a common object X on which both act, with the
two actions equal element by element? If not, where does it break?

  O1  W^3 loop holonomy <i>        (W^3 sec 1.5, s8 census; 11 points on S^2)
  O2  staircase: order-4 g in GL(3,2) on the 7 Fano labels (edge_closure_area_and_helix Q-c)
  O3  signed-extension order-4 element:
        O3a  cube isometry of order 4 = F_2-affine (t, sigma), sigma involution (S0 sec 1b.30)
        O3b  element of G (signed monomial automorphisms of O, |G| = 1344, S0 sec 1b.33)
        O3s  q = (1+u)/sqrt2 in Spin(3), q^4 = -1 (同名登记 sec 2, eps_spin row)
  O4  nim tower: phi_n on K_{n+1}, phi_n^2 = Frob(K_{n+1}/K_n), x -> x+1 on the AS generator

Arithmetic: exact. Q(sqrt3) by hand (Fractions), F_2 by bitmasks, nimbers by
nim_mul (copied from is_the_nim_tower_glued_by_the_carry.py), quaternions over Q.
sympy only for the one frame change of the s8 point coordinates.

Scope: the 48 antipode-free circuits of s8 (the 24 with an antipodal edge are
convention-dependent there and are not used). Nim tower n = 1 for the set-level
comparisons, n = 1,2,3 for Jordan type. q = 2 throughout.
"""
import os
import sys
import re
from fractions import Fraction as Fr
from itertools import permutations, product
from functools import lru_cache

import sympy as sp

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = []


def say(s=""):
    OUT.append(str(s))
    print(s)


GATES = []


def gate(name, ok):
    GATES.append((name, bool(ok)))
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}")


# ---------------------------------------------------------------- Q(sqrt3)
class Q3:
    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a, self.b = Fr(a), Fr(b)

    def __add__(s, o):
        o = o if isinstance(o, Q3) else Q3(o)
        return Q3(s.a + o.a, s.b + o.b)

    __radd__ = __add__

    def __neg__(s):
        return Q3(-s.a, -s.b)

    def __sub__(s, o):
        return s + (-(o if isinstance(o, Q3) else Q3(o)))

    def __mul__(s, o):
        o = o if isinstance(o, Q3) else Q3(o)
        return Q3(s.a * o.a + 3 * s.b * o.b, s.a * o.b + s.b * o.a)

    __rmul__ = __mul__

    def inv(s):
        n = s.a * s.a - 3 * s.b * s.b
        return Q3(s.a / n, -s.b / n)

    def __truediv__(s, o):
        o = o if isinstance(o, Q3) else Q3(o)
        return s * o.inv()

    def __eq__(s, o):
        o = o if isinstance(o, Q3) else Q3(o)
        return s.a == o.a and s.b == o.b

    def __hash__(s):
        return hash((s.a, s.b))

    def __repr__(s):
        return f"{s.a}+{s.b}r3"


R3 = Q3(0, 1)
INV_R3 = Q3(0, Fr(1, 3))


def dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def cross(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def mat_vec(M, v):
    return tuple(M[i][0] * v[0] + M[i][1] * v[1] + M[i][2] * v[2] for i in range(3))


def mat_mul(A, B):
    return tuple(tuple(A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j] for j in range(3)) for i in range(3))


I3 = tuple(tuple(Q3(1 if i == j else 0) for j in range(3)) for i in range(3))


def transport(a, b):
    """rotation about a x b taking unit a to unit b: cI + [w]x + w w^T/(1+c)"""
    w, c = cross(a, b), dot(a, b)
    k = Q3(1) / (Q3(1) + c)
    W = ((Q3(0), -w[2], w[1]), (w[2], Q3(0), -w[0]), (-w[1], w[0], Q3(0)))
    return tuple(tuple((c if i == j else Q3(0)) + W[i][j] + w[i] * w[j] * k for j in range(3)) for i in range(3))


# ---------------------------------------------------------------- s8 points -> cube frame
say("=" * 76)
say("do_the_four_order_four_is_share_a_common_object.py")
say("=" * 76)
say()
say("[0] the s8 point set in the frame u = (-E3, -E5, -E6)")
sq = sp.sqrt
P8 = {
    'e7': (0, 0, 1),
    'E1': (0, 2 * sq(2) / 3, -sp.Rational(1, 3)),
    'E2': (sq(6) / 3, -sq(2) / 3, -sp.Rational(1, 3)),
    'E4': (-sq(6) / 3, -sq(2) / 3, -sp.Rational(1, 3)),
    'E3': (sq(2) / 2, sq(6) / 6, -1 / sq(3)),
    'E5': (-sq(2) / 2, sq(6) / 6, -1 / sq(3)),
    'E6': (0, -sq(6) / 3, -1 / sq(3)),
}
for k in ('1', '2', '4', '7'):
    src = P8['E' + k] if k != '7' else P8['e7']
    P8['f' + k] = tuple(-x for x in src)
U = [tuple(-x for x in P8[n]) for n in ('E3', 'E5', 'E6')]
orth = all(sp.simplify(sum(a * b for a, b in zip(U[i], U[j])) - (1 if i == j else 0)) == 0
           for i in range(3) for j in range(3))
gate("(-E3,-E5,-E6) orthonormal", orth)


def to_q3(x):
    x = sp.nsimplify(sp.radsimp(sp.simplify(x)))
    for cand, val in ((0, Q3(0)), (1, Q3(1)), (-1, Q3(-1)),
                      (1 / sq(3), INV_R3), (-1 / sq(3), -INV_R3)):
        if sp.simplify(x - cand) == 0:
            return val
    raise ValueError(x)


PTS = {}
for n, v in P8.items():
    PTS[n] = tuple(to_q3(sum(a * b for a, b in zip(v, U[i]))) for i in range(3))
NAMES = ['e7', 'E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'f1', 'f2', 'f4', 'f7']
MIDS = ('E3', 'E5', 'E6')
VERTS = [n for n in NAMES if n not in MIDS]
for n in NAMES:
    say(f"    {n:3s} -> ({', '.join(str(c) for c in PTS[n])})")
gate("8 non-mid points = cube vertices (+-1,+-1,+-1)/sqrt3",
     all(all(c == INV_R3 or c == -INV_R3 for c in PTS[n]) for n in VERTS)
     and len({PTS[n] for n in VERTS}) == 8)
gate("E3,E5,E6 = -e_x,-e_y,-e_z (face centres)",
     all(PTS[m] == tuple(Q3(-1 if j == i else 0) for j in range(3)) for i, m in enumerate(MIDS)))
say()

# ---------------------------------------------------------------- circuit census
# angle classes in units (pi, beta), beta = arccos(1/sqrt3), a = arccos(-1/3) = 2 beta
say("[1] circuit census (re-derived, exact): length pi + 2a,  a = 2*beta")
cb = sp.acos(1 / sq(3))
gate("cos(2 beta) = -1/3 exactly, so a = 2 beta", sp.simplify(sp.cos(2 * cb) + sp.Rational(1, 3)) == 0)
CLS = {Q3(Fr(-1, 3)): (0, 2), Q3(Fr(1, 3)): (1, -2), INV_R3: (0, 1), -INV_R3: (1, -1),
       Q3(0): (Fr(1, 2), 0), Q3(-1): (1, 0)}
TARGET = (1, 4)
seen, circuits = set(), []
for tup in permutations(NAMES, 4):
    tot = [0, 0]
    ok = True
    for i in range(4):
        d = dot(PTS[tup[i]], PTS[tup[(i + 1) % 4]])
        if d not in CLS:
            ok = False
            break
        c = CLS[d]
        tot[0] += c[0]
        tot[1] += c[1]
    if not ok or tuple(tot) != TARGET:
        continue
    forms = []
    for r in range(4):
        rot = tup[r:] + tup[:r]
        forms.append(rot)
        forms.append((rot[0],) + tuple(reversed(rot[1:])))
    key = min(forms)
    if key not in seen:
        seen.add(key)
        circuits.append(key)
anti = [c for c in circuits if any(dot(PTS[c[i]], PTS[c[(i + 1) % 4]]) == Q3(-1) for i in range(4))]
simple = [c for c in circuits if c not in anti]
say(f"    circuits {len(circuits)}  with antipodal edge {len(anti)}  antipode-free {len(simple)}")
gate("72 / 24 / 48 as in s8", (len(circuits), len(anti), len(simple)) == (72, 24, 48))
one_mid = all(sum(1 for n in c if n in MIDS) == 1 for c in simple)
gate("every antipode-free circuit passes exactly 1 mid (s8 'each passes exactly 1 mid')", one_mid)
say()


def holonomy(loop):
    H = I3
    for i in range(4):
        H = mat_mul(transport(PTS[loop[i]], PTS[loop[(i + 1) % 4]]), H)
    return H


def based_at(c, name):
    r = c.index(name)
    return c[r:] + c[:r]


def mat_eq(A, B):
    return all(A[i][j] == B[i][j] for i in range(3) for j in range(3))


def mpow(A, k):
    R = I3
    for _ in range(k):
        R = mat_mul(A, R)
    return R


# ---------------------------------------------------------------- C1
say("[2] C1  holonomy based at the mid of each antipode-free circuit")
HOL = []
signs = {+1: 0, -1: 0}
c1_ok = True
for c in simple:
    m = [n for n in c if n in MIDS][0]
    loop = based_at(c, m)
    H = holonomy(loop)
    p = PTS[m]
    t = next(PTS[n] for n in VERTS if True)  # any vector, project to T_p below
    tp = tuple(t[i] - p[i] * dot(t, p) for i in range(3))
    Ht, pxt = mat_vec(H, tp), cross(p, tp)
    s = +1 if all(Ht[i] == pxt[i] for i in range(3)) else (-1 if all(Ht[i] == -pxt[i] for i in range(3)) else 0)
    H2 = mat_mul(H, H)
    Rpi = tuple(tuple(2 * p[i] * p[j] - (1 if i == j else 0) for j in range(3)) for i in range(3))
    ok = (mat_vec(H, p) == p or all(a == b for a, b in zip(mat_vec(H, p), p))) and s != 0 \
        and mat_eq(H2, Rpi) and mat_eq(mpow(H, 4), I3) and not mat_eq(H2, I3)
    c1_ok &= ok
    signs[s] = signs.get(s, 0) + 1
    HOL.append((c, m, loop, H, s))
say(f"    H p = p, H t = +-(p x t) on T_p, H^2 = R_p(pi) = 2pp^T - I (= -1 on T_p), H^4 = I : all 48 -> {c1_ok}")
say(f"    sign split  +pi/2 : {signs[1]}   -pi/2 (=3pi/2) : {signs[-1]}")
# compare with the s8 table
s8txt = open(os.path.join(HERE, "W3升维阶梯", "s8_double_gate_holonomy_census_results.txt"), encoding="utf-8").read()
rows = re.findall(r"^\s*\d+\s+\(.*?\)\s+\[.*?\]\s+(\S+)\s+\(d=.*?\)\s+\S+\s+(True|AMBIG)", s8txt, re.M)
s8_simple = [ph for ph, st in rows if st == "True"]
say(f"    s8 table, simple rows: {len(s8_simple)}  pi/2: {s8_simple.count('pi/2')}  3pi/2: {s8_simple.count('3pi/2')}"
    f"  other: {len([x for x in s8_simple if x not in ('pi/2', '3pi/2')])}")
gate("C1  value set {+-pi/2} on all 48, i^2 = R_p(pi) acting as -1 on T_p", c1_ok and signs[1] + signs[-1] == 48)
gate("C1  split matches s8 (24/24, no other value)", sorted([signs[1], signs[-1]]) ==
     sorted([s8_simple.count('pi/2'), s8_simple.count('3pi/2')]) and len(s8_simple) == 48)
distinct_H = []
for _, _, _, H, _ in HOL:
    if not any(mat_eq(H, K) for K in distinct_H):
        distinct_H.append(H)
say(f"    distinct holonomy matrices (base = mid): {len(distinct_H)}")
all_int = all(all(H[i][j].b == 0 and H[i][j].a.denominator == 1 for i in range(3) for j in range(3)) for H in distinct_H)
gate("each is a signed permutation matrix (integer entries) = a C4 rotation of the cube", all_int)
# base-point dependence
bad = 0
tot = 0
for c, m, _, _, _ in HOL:
    for n in c:
        if n == m:
            continue
        Hn = holonomy(based_at(c, n))
        tot += 1
        imgs = {mat_vec(Hn, PTS[v]) for v in VERTS}
        if imgs != {PTS[v] for v in VERTS}:
            bad += 1
say(f"    same loops based at a cube vertex instead: {bad}/{tot} do NOT preserve the 8 octant points")
gate("octant-preservation holds only with the base at the mid (base choice is forced, not free)", bad == tot)
say()

# ---------------------------------------------------------------- O1 <-> O3a : octants
say("[3] O1 <-> O3a   common object X = the 8 octant points (cube vertices of W^3)")


def bits_of(v):
    return sum((1 << k) for k in range(3) if v[k] == -INV_R3)


VB = {bits_of(PTS[n]): n for n in VERTS}


def f2mat_apply(M, x):  # M = tuple of 3 column ints
    r = 0
    for k in range(3):
        if x >> k & 1:
            r ^= M[k]
    return r


def perm_on_octants(H):
    return tuple(bits_of(mat_vec(H, PTS[VB[b]])) for b in range(8))


def affine_of(f):
    t = f[0]
    M = tuple(f[1 << k] ^ t for k in range(3))
    ok = all(f[x] == f2mat_apply(M, x) ^ t for x in range(8))
    return ok, M, t


def f2_order(M):
    ident = (1, 2, 4)
    X, o = M, 1
    while X != ident:
        X = tuple(f2mat_apply(M, X[k]) for k in range(3))
        o += 1
    return o


def cyc_type(f, dom):
    seen_, out = set(), []
    for x in dom:
        if x in seen_:
            continue
        L, y = 0, x
        while y not in seen_:
            seen_.add(y)
            y = f[y]
            L += 1
        out.append(L)
    return sorted(out)


o3a_ok = True
hamming_ok = True
for H in distinct_H:
    f = perm_on_octants(H)
    ok, M, t = affine_of(f)
    fixM = [x for x in range(8) if f2mat_apply(M, x) == x]
    f2 = tuple(f[f[x]] for x in range(8))
    ok2, M2, t2 = affine_of(f2)
    o3a_ok &= ok and f2_order(M) == 2 and t not in fixM and ok2 and M2 == (1, 2, 4) and bin(t2).count("1") == 2
    hamming_ok &= all(bin(f[x] ^ f[y]).count("1") == bin(x ^ y).count("1") for x in range(8) for y in range(8))
say(f"    each of the {len(distinct_H)} holonomies, acting on octants: F2-affine, linear part of order 2,"
    f" t not in Fix, square = pure translation of Hamming weight 2 (face diagonal) -> {o3a_ok}")
gate("O1 -> O3a: every holonomy IS an order-4 cube isometry (i -> i, eps -> eps_box), element-wise", o3a_ok and hamming_ok)
# which of the 12 order-4 cube isometries are hit
cube_iso = []
for f in permutations(range(8)):
    if all((bin(f[x] ^ f[y]).count("1") == 1) == (bin(x ^ y).count("1") == 1) for x in range(8) for y in range(x + 1, 8)):
        cube_iso.append(f)


def order_perm(f):
    g, o = f, 1
    while g != tuple(range(8)):
        g = tuple(f[g[x]] for x in range(8))
        o += 1
    return o


ord4 = [f for f in cube_iso if order_perm(f) == 4]
hit = {perm_on_octants(H) for H in distinct_H}
say(f"    |O_h| = {len(cube_iso)}, order-4 elements = {len(ord4)}, hit by holonomy = {len(hit & set(ord4))}")
gate("image = the 6 rotations C4; the 6 rotoreflections S4 are not reached (det -1, not a holonomy)",
     len(hit & set(ord4)) == 6)
# eps_deck check: -I3 on octants
deck = tuple(x ^ 7 for x in range(8))
gate("hol^2 != deck: -I3 acts on octants as weight-3 translation, hol^2 as weight-2", all(
    tuple(perm_on_octants(H)[perm_on_octants(H)[x]] for x in range(8)) != deck for H in distinct_H))
say()

# ---------------------------------------------------------------- O1 <-> O2 : lattice mod 2
say("[4] O1 <-> O2   common object X = PG(2,2) = (11 W^3 points mod +-) = P(L/2L),")
say("    L = Z-span of the 8 cube-vertex vectors (scaled by sqrt3) = {x in Z^3 : x1=x2=x3 mod 2} (BCC)")


def intvec(n):
    v = PTS[n]
    if n in MIDS:
        return tuple(int(2 * c.a) for c in v)
    return tuple(int((c * R3).a) for c in v)


def cls(x):  # coords in basis (2,0,0),(0,2,0),(1,1,1), mod 2
    c3 = x[2]
    c1, c2 = (x[0] - c3) // 2, (x[1] - c3) // 2
    assert (x[0] - c3) % 2 == 0 and (x[1] - c3) % 2 == 0
    return (c1 % 2) | ((c2 % 2) << 1) | ((c3 % 2) << 2)


LABEL = {'e7': 7, 'E1': 1, 'E2': 2, 'E3': 3, 'E4': 4, 'E5': 5, 'E6': 6, 'f1': 1, 'f2': 2, 'f4': 4, 'f7': 7}
Lam = {u: cls(intvec(n)) for n, u in LABEL.items()}
lin = all(Lam[u ^ v] == Lam[u] ^ Lam[v] for u in range(1, 8) for v in range(1, 8) if u != v)
say(f"    class of each named point in L/2L: {dict(sorted(Lam.items()))}")
gate("the corpus labels u (index a+2b+4c) ARE L/2L: u -> class is F2-linear, +P and -P same class", lin and
     all(cls(intvec(n)) == Lam[LABEL[n]] for n in NAMES))

PT_BY_INT = {}
for n in NAMES:
    PT_BY_INT[intvec(n)] = n
    PT_BY_INT[tuple(-x for x in intvec(n))] = n


def label_perm(H):
    Hi = tuple(tuple(int(H[i][j].a) for j in range(3)) for i in range(3))
    out = {}
    for n in ('E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'e7'):
        x = intvec(n)
        y = tuple(sum(Hi[i][j] * x[j] for j in range(3)) for i in range(3))
        out[LABEL[n]] = LABEL[PT_BY_INT[y]]
    return out


def as_matrix(pm):
    return (pm[1], pm[2], pm[4])


def f2_rank(cols, n=3):
    rows = list(cols)
    r = 0
    for bit in range(n):
        piv = next((i for i in range(r, len(rows)) if rows[i] >> bit & 1), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i] >> bit & 1:
                rows[i] ^= rows[r]
        r += 1
    return r


def minus_id(M):
    return tuple(M[k] ^ (1 << k) for k in range(3))


def mcomp(A, B):
    return tuple(f2mat_apply(A, B[k]) for k in range(3))


o2_ok = True
G_OF = []
for (c, m, loop, H, s) in HOL:
    pm = label_perm(H)
    M = as_matrix(pm)
    linear = all(pm[u] == f2mat_apply(M, u) for u in range(1, 8))
    N = minus_id(M)
    ranks = (f2_rank(N), f2_rank(mcomp(N, N)), f2_rank(mcomp(N, mcomp(N, N))))
    M2 = mcomp(M, M)
    N2 = minus_id(M2)
    centre = [f2mat_apply(N2, x) for x in range(8) if f2mat_apply(N2, x)]
    ok = linear and ranks == (2, 1, 0) and f2_order(M) == 4 and cyc_type(pm, range(1, 8)) == [1, 2, 4] \
        and f2_rank(N2) == 1 and cyc_type({u: f2mat_apply(M2, u) for u in range(1, 8)}, range(1, 8)) == [1, 1, 1, 2, 2] \
        and set(centre) == {LABEL[m]}
    o2_ok &= ok
    G_OF.append(M)
say("    each holonomy acts on the 7 labels as a LINEAR map; flag ranks (rk N, rk N^2, rk N^3) = (2,1,0);")
say("    order 4, orbits [1,2,4]; square = transvection, orbits [1,1,1,2,2]; centre of the square = label of the base mid")
gate("O1 -> O2: holonomy i -> staircase g (J3), eps_hol -> g^2 (transvection), all 48", o2_ok)
say(f"    distinct staircase elements reached: {len(set(G_OF))} (of the 42 order-4 elements of GL(3,2))")
# control: the simple-cubic lattice Z^3 (span of the mids) instead
sc_orders = set()
for H in distinct_H:
    Hi = tuple(tuple(int(H[i][j].a) for j in range(3)) for i in range(3))
    M = tuple(sum(((Hi[i][k] % 2) << i) for i in range(3)) for k in range(3))
    sc_orders.add(f2_order(M))
say(f"    control: same rotations on Z^3 (span of the 3 mids) mod 2 -> orders {sorted(sc_orders)}")
gate("lattice choice matters: SC (mids) gives Z/2 only, BCC (vertices) gives the full Z/4", sc_orders == {2})
say()

# ---------------------------------------------------------------- GL(3,2), AGL(3,2)
GL = []
for cols in product(range(1, 8), repeat=3):
    if f2_rank(cols) == 3:
        GL.append(tuple(cols))
ID = (1, 2, 4)
ord4_GL = [M for M in GL if f2_order(M) == 4]
transv = [M for M in GL if f2_order(M) == 2]
sq_map = {}
for M in ord4_GL:
    sq_map.setdefault(mcomp(M, M), []).append(M)


def inv(M):
    return next(X for X in GL if mcomp(M, X) == ID)


say("[5] O2 <-> O3a   (both inside AGL(3,2) <= GL(4,2))")
say(f"    |GL(3,2)| = {len(GL)}, order 4: {len(ord4_GL)}, involutions: {len(transv)}")
roots_ok = all(len(v) == 2 and v[1] in (v[0], inv(v[0])) and inv(v[0]) in v for v in sq_map.values()) and len(sq_map) == 21
gate("each transvection sigma has exactly 2 square roots {g, g^-1}: one cyclic <g> per sigma", roots_ok)
agl4 = []
for M in GL:
    for t in range(8):
        f = tuple(f2mat_apply(M, x) ^ t for x in range(8))
        if order_perm(f) == 4:
            agl4.append((M, t))
typeA = [(M, t) for M, t in agl4 if f2_order(M) == 2]
typeB = [(M, t) for M, t in agl4 if f2_order(M) == 4]
say(f"    AGL(3,2) order-4 elements: {len(agl4)} = {len(typeA)} (linear part order 2: cube-i type, O3a)"
    f" + {len(typeB)} (linear part order 4: O2 type)")
gate("420 = 84 + 336, the split recorded in S0 sec 1b.33", (len(agl4), len(typeA), len(typeB)) == (420, 84, 336))
say("    map O3a -> O2: h = (t, sigma) -> the unique <g> with g^2 = sigma;  h -> g^2,  h^2 = eps_box -> 1")
say("    = a homomorphism Z/4 -> Z/4 with image <eps_2>, kernel <eps_3a>: a ONE-LEVEL SHIFT, not an isomorphism")
say("    (quotient of O3a = kernel of O2, the same shape as nim level n vs n-1: phi_n|K_n = phi_{n-1}^2)")
# set-level: O3a on octants vs O2 on F2^3 (8 points)
h0 = perm_on_octants(distinct_H[0])
g0 = tuple(f2mat_apply(G_OF[0], x) for x in range(8))
cnt = sum(1 for psi in permutations(range(8)) if all(psi[h0[x]] == g0[psi[x]] for x in range(8)))
say(f"    cycle types on 8 points: O3a h {cyc_type(h0, range(8))}, O2 g (incl. 0) {cyc_type(g0, range(8))}")
say(f"    bijections psi with psi h = g psi (8! searched): {cnt}")
gate("C2 witness #1: abstract Z/4 ~ Z/4 exists, but no bijection of the 8-point sets intertwines", cnt == 0)
# GL(4,2) conjugacy
say("    in GL(4,2): h -> [[sigma,t],[0,1]], g -> g (+) 1; nilpotent ranks of N = X - 1:")


def g4_from(M, t):  # 4x4 over F2, columns as 4-bit ints; x0 = bit 3
    return tuple(M[k] for k in range(3)) + (t | 8,)


def ap4(A, x):
    r = 0
    for k in range(4):
        if x >> k & 1:
            r ^= A[k]
    return r


def c4(A, B):
    return tuple(ap4(A, B[k]) for k in range(4))


def mi4(A):
    return tuple(A[k] ^ (1 << k) for k in range(4))


def rks4(A):
    N = mi4(A)
    return (f2_rank(N, 4), f2_rank(c4(N, N), 4), f2_rank(c4(N, c4(N, N)), 4))


hA = g4_from(*typeA[0])
gB = g4_from(ord4_GL[0], 0)
say(f"      O3a {rks4(hA)}   O2 {rks4(gB)}   -> both J3 (+) J1, conjugate in GL(4,2)")
GL4 = [A for A in product(range(1, 16), repeat=4) if f2_rank(A, 4) == 4]
conj = [X for X in GL4 if c4(X, hA) == c4(gB, X)]
keep_hyp = [X for X in conj if all(ap4(X, v) < 8 for v in range(8))]
say(f"      |GL(4,2)| = {len(GL4)}; conjugators X h X^-1 = g: {len(conj)}; of these preserving the hyperplane x0 = 0: {len(keep_hyp)}")
gate("GL(4,2) link exists but only by moving the translation hyperplane (0 conjugators keep it)", len(conj) > 0 and len(keep_hyp) == 0)
say()


# ---------------------------------------------------------------- O4 nim tower
@lru_cache(maxsize=None)
def nim_mul(a, b):
    if a < 2 or b < 2:
        return a * b
    m = max(a, b)
    F = 2
    while F * F <= m:
        F = F * F
    a1, a0 = divmod(a, F)
    b1, b0 = divmod(b, F)
    hi = nim_mul(a1, b1)
    mid = nim_mul(a1, b0) ^ nim_mul(a0, b1)
    lo = nim_mul(a0, b0)
    return ((hi ^ mid) * F) ^ lo ^ nim_mul(hi, F >> 1)


def nim_pow2k(x, k):
    for _ in range(k):
        x = nim_mul(x, x)
    return x


say("[6] O4  nim tower, F2-Jordan type of phi_n on K_{n+1}")


def rank_cols(cols, n):
    return f2_rank(list(cols), n)


def jordan_ranks(n):
    dim = 2 ** (n + 1)
    k = 2 ** (n - 1)
    cols = [nim_pow2k(1 << j, k) for j in range(dim)]
    add_ok = all(nim_pow2k(a ^ b, k) == nim_pow2k(a, k) ^ nim_pow2k(b, k) for a, b in ((3, 5), (6, 9), (7, 12)))

    def app(C, x):
        r = 0
        for j in range(dim):
            if x >> j & 1:
                r ^= C[j]
        return r
    N = [cols[j] ^ (1 << j) for j in range(dim)]
    P = [1 << j for j in range(dim)]
    out = []
    for _ in range(4):
        P = [app(N, P[j]) for j in range(dim)]
        out.append(rank_cols(P, dim))
    return dim, out, add_ok


jr_ok = True
for n in (1, 2, 3):
    dim, rk, add_ok = jordan_ranks(n)
    m = dim // 4
    say(f"    n={n}: dim_F2 K_(n+1) = {dim}; rk N, N^2, N^3, N^4 = {rk}  -> J4 x {m}" if rk == [3 * m, 2 * m, m, 0] else
        f"    n={n}: dim {dim}; ranks {rk}")
    jr_ok &= rk == [3 * m, 2 * m, m, 0] and add_ok
gate("phi_n is F2-linear of type J4^(2^(n-1)) (regular rep of Z/4), never J3 (+) J1", jr_ok)

say()
say("[7] O4 (n=1) <-> O2 and O1   K_2 = F_16 (nimbers < 16), phi = x^2, eps = x^4")
phi = [nim_mul(x, x) for x in range(16)]
eps4 = [phi[phi[x]] for x in range(16)]
tr = [x ^ phi[x] ^ eps4[x] ^ phi[eps4[x]] for x in range(16)]
T0 = [x for x in range(16) if tr[x] == 0]
T1 = [x for x in range(16) if tr[x] == 1]
say(f"    trace-0 hyperplane T0 = {T0}; trace-1 coset T1 = {T1}")
gate("Tr takes values in F2, |T0| = |T1| = 8, phi preserves both", set(tr) == {0, 1} and len(T0) == 8
     and all(phi[x] in T0 for x in T0) and all(phi[x] in T1 for x in T1))
F1 = 4
gate("AS generator F_1 = 4 lies in T0 and eps(F_1) = F_1 + 1", F1 in T0 and eps4[F1] == F1 ^ 1)
# phi on T0 in a basis
basisT0 = [1, 4, next(x for x in T0 if x not in (0, 1, 4, 5))]


def coords_T0(y):
    for c in range(8):
        v = 0
        for k in range(3):
            if c >> k & 1:
                v ^= basisT0[k]
        if v == y:
            return c
    raise ValueError


Mphi = tuple(coords_T0(phi[b]) for b in basisT0)
Nphi = minus_id(Mphi)
rk_phi = (f2_rank(Nphi), f2_rank(mcomp(Nphi, Nphi)), f2_rank(mcomp(Nphi, mcomp(Nphi, Nphi))))
Me = mcomp(Mphi, Mphi)
centre_e = {f2mat_apply(minus_id(Me), x) for x in range(8)} - {0}
say(f"    phi|T0 ranks {rk_phi}, order {f2_order(Mphi)}; eps|T0 centre (coords) {centre_e} = element 1 of F_16: "
    f"{basisT0[0] if centre_e == {1} else '?'}")
gate("phi|T0 is J3 = an O2 element; eps|T0 = transvection with centre 1 (x -> x+1 is that transvection)",
     rk_phi == (2, 1, 0) and f2_order(Mphi) == 4 and centre_e == {1})
# intertwiners L/2L -> T0
gh = G_OF[0]
Mphi3 = mcomp(Mphi, mcomp(Mphi, Mphi))
n_plus = sum(1 for P in GL if mcomp(P, gh) == mcomp(Mphi, P))
n_minus = sum(1 for P in GL if mcomp(P, gh) == mcomp(Mphi3, P))
say(f"    linear isos psi: L/2L -> T0 with psi g = phi psi : {n_plus};  with psi g = phi^-1 psi : {n_minus}")
gate("O1 -> O4|T0 exists; set-level map is a <g>-torsor (4); generator map i -> phi^(+-1) NOT fixed (4 + 4)",
     n_plus == 4 and n_minus == 4)
# eps-level: canonical
say("    eps level: any such psi sends eps_hol mod 2 (centre = base-mid label) to eps_4|T0 (centre = 1). canonical.")
# T1 vs octants
h_oct = perm_on_octants(distinct_H[0])
T1i = {x: i for i, x in enumerate(T1)}
phiT1 = tuple(T1i[phi[x]] for x in T1)
say(f"    cycle types: O1 on octants {cyc_type(h_oct, range(8))}, phi on T1 {cyc_type(phiT1, range(8))}")
set_int = [psi for psi in permutations(range(8)) if all(psi[h_oct[x]] == phiT1[psi[x]] for x in range(8))]
aff_int = [psi for psi in set_int if all(T1[psi[x ^ y ^ z]] == T1[psi[x]] ^ T1[psi[y]] ^ T1[psi[z]]
                                         for x in range(8) for y in range(8) for z in range(8))]
say(f"    bijections octants -> T1 intertwining: {len(set_int)}; of these affine: {len(aff_int)}")
lin_T1 = f2_order(Mphi)
say(f"    reason: O1 on octants has linear part of order 2 (type A); phi on T1 has linear part phi|T0 of order {lin_T1} (type B)")
gate("C2 witness #2: free Z/4-sets, 32 set-intertwiners, 0 respect the affine structure", len(set_int) == 32 and len(aff_int) == 0)
say()

# ---------------------------------------------------------------- O1 <-> O3b (G) and O3s (Spin)
say("[8] O1 <-> O3b   G = signed monomial automorphisms of O")
import does_the_origin_split_agl as dosa
Tm = dosa.cd_mul_table()
Gset = set(dosa.automorphisms(Tm))
ident = tuple((1, i) for i in range(8))
say(f"    |G| = {len(Gset)}")
by_img = {}
for x in Gset:
    img = {i: x[i][1] for i in range(1, 8)}
    Mi = (img[1], img[2], img[4])
    key = (f2_order(Mi), dosa.order(x, ident))
    by_img[key] = by_img.get(key, 0) + 1
say(f"    (order of image in GL(3,2), order in G) -> count: {dict(sorted(by_img.items()))}")
gate("every element of G over an order-4 image has order 8 (no Z/4 over J3 in G)",
     all(o == 8 for (io, o) in by_img if io == 4))


def signed_of(H):
    out = [(1, 0)] * 8
    for n in ('E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'e7'):
        v = PTS[n]
        w = mat_vec(H, v)
        for m in NAMES:
            if PTS[m] == w:
                s = 1 if m in MIDS or m.startswith('E') or m == 'e7' else -1
                out[LABEL[n]] = (s, LABEL[m])
                break
            if tuple(-c for c in PTS[m]) == w:
                s = -1 if (m in MIDS or m.startswith('E') or m == 'e7') else 1
                out[LABEL[n]] = (s, LABEL[m])
                break
    return tuple(out)


member = 0
for H in distinct_H:
    x = signed_of(H)
    for d in product((1, -1), repeat=7):
        dd = (1,) + d
        y = tuple((dd[i] * x[i][0] * dd[x[i][1]], x[i][1]) for i in range(8))
        if y in Gset:
            member += 1
say(f"    holonomy as signed permutation of {{+-e_u}}: order {dosa.order(signed_of(distinct_H[0]), ident)};"
    f" members of G over all 6 x 128 sign gauges: {member}")
gate("O1 -/-> O3b: holonomy is order 4 over J3, G has only order 8 there; 0 of 768 gauged copies in G", member == 0)
say("    and eps: G's order-4 elements square into T (pure signs, label perm = id);"
    " hol^2 moves labels (transvection). Different operator type.")
say()

say("[9] O1 <-> O3s   q = (1 + p)/sqrt2 in Spin(3), p = base-mid axis")


def qmul(x, y):
    a1, b1, c1, d1 = x
    a2, b2, c2, d2 = y
    return (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2, a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
            a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2, a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2)


spin_ok = True
for (c, m, loop, H, s) in HOL[:48]:
    p = tuple(int(x.a) for x in PTS[m])
    Pq = (0,) + p
    found = None
    for sg in (1, -1):
        a = (Fr(1),) + tuple(Fr(sg * x) for x in p)  # (1 + sg p), Ad uses (1+sg p) v (1 - sg p)/2
        ac = (Fr(1),) + tuple(Fr(-sg * x) for x in p)
        Ad = []
        for j in range(3):
            e = [0, 0, 0, 0]
            e[j + 1] = 1
            r = qmul(qmul(a, tuple(Fr(x) for x in e)), ac)
            Ad.append(tuple(r[i + 1] / 2 for i in range(3)))
        AdM = tuple(tuple(Ad[j][i] for j in range(3)) for i in range(3))
        if all(Q3(AdM[i][j]) == H[i][j] for i in range(3) for j in range(3)):
            found = sg
    q2 = qmul((Fr(1),) + tuple(Fr(found * x) for x in p), (Fr(1),) + tuple(Fr(found * x) for x in p))
    q2 = tuple(x / 2 for x in q2)  # q^2 = (1+sp)^2 / 2
    q4 = qmul(q2, q2)
    spin_ok &= found is not None and q2 == (0,) + tuple(Fr(found * x) for x in p) and q4 == (-1, 0, 0, 0)
say("    for every circuit exactly one of q_+- = (1 +- p)/sqrt2 has Ad(q) = H; q^2 = +-p (Ad = H^2 = eps_hol), q^4 = -1 = eps_spin")
gate("O3s -> O1: q -> i, q^2 -> eps_hol, q^4 = eps_spin -> 1 (O1 = <q>/<eps_spin>, <q> = Z/8)", spin_ok)
say("    the Z/4 whose square is eps_spin is <q^2> = <p>; its image in SO(3) is <eps_hol> = Z/2 -> one-level shift")
say()

say("=" * 76)
say("GATE SUMMARY")
for n, ok in GATES:
    say(f"  {'PASS' if ok else 'FAIL'}  {n}")
say(f"  {sum(ok for _, ok in GATES)}/{len(GATES)} PASS")

with open(os.path.join(HERE, "do_the_four_order_four_is_share_a_common_object_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
