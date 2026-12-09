"""V's "><": two copies, each inserting its e7 into the other's hole.

copy1 = the handshake torus T (Fano + inversion twin) on the 7 nonzero points of F8.
copy2 = a(T), a(x) = x + 1 (translation by the occupant; in the normal basis +111 =
        the antipode of `边界层析` v419 "copy2=对径像 ... e₇2# 精确落于 1# 虚拟点").
Points are F8 elements 0..7 (normal basis of t^3+t^2+1), e7 = 1, NULL = 0.

Predictions registered before the run.
  X1  copy2's hub is a(1) = 0 and its link in a(T) is exactly the hole loop of copy1
      (a∪m); copy1's link of 1 is a∪t; a maps one onto the other.
  X2  T ∩ a(T) contains all 9 edges of K_{3,3} between {+} and {-} (the six loop vertices).
      Shared faces: measured.
  X3  U = T ∪ a(T) on 8 points: chi, H1, H2 over F2, max faces per edge, measured.
  X4  closing the hole: T ∪ cone_0(loop) has H2 of rank 2 (the torus class plus a new
      sphere = circle side ∪ cone).  "Replace" version (T minus circle side) ∪ cone_0(loop)
      is a closed surface on 8 vertices: chi and orientability measured.
  X5  the stabiliser of U in AGL(3,2) (order 1344): measured.
Control.  The H1/H2 counter is checked on the torus alone (2, 1).
"""
import sys
import io
import itertools
from collections import Counter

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
A = lambda x: x ^ 1
pts = list(range(1, 8))
lines = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}
twin = {frozenset(inv(x) for x in L) for L in lines}
T = lines | twin
aT = {frozenset(A(v) for v in f) for f in T}

edges_of = lambda F: {frozenset(p) for f in F for p in itertools.combinations(sorted(f), 2)}
link = lambda F, v: {f - {v} for f in F if v in f}

loop = [0b010]
for step in range(6):
    cur = loop[-1]
    loop.append(cur ^ 1 if step % 2 == 0 else inv(cur))
hole = {frozenset((loop[i], loop[i + 1])) for i in range(6)}
six = set(loop[:6])
plus = {v for v in six if v in {0b010, mul(0b010, 0b010), mul(mul(0b010, 0b010), mul(0b010, 0b010))}}
k33 = {frozenset((u, v)) for u in plus for v in six - plus}

gate("X1 copy2's hub a(1) = 0 and link of 0 in a(T) = the hole loop of copy1", link(aT, 0) == hole)
link1 = link(T, 1)
gate("X1 a maps copy1's e7-link onto the hole", {frozenset(A(v) for v in e) for e in link1} == hole)
shared_e = edges_of(T) & edges_of(aT)
shared_f = T & aT
gate("X2 T ∩ a(T) contains all 9 K_{3,3} edges", k33 <= shared_e, f"shared edges {len(shared_e)}, shared faces {len(shared_f)}")
measured("X2 shared faces of T and a(T)", str(sorted(sorted(f) for f in shared_f)))


def rank_f2(rows):
    rows, r = [x for x in rows if x], 0
    while rows:
        piv = max(rows)
        top = piv.bit_length() - 1
        rows = [x ^ piv if (x >> top) & 1 else x for x in rows if x != piv]
        rows = [x for x in rows if x]
        r += 1
    return r


def homology(F):
    V = sorted(set().union(*F))
    E = sorted(edges_of(F), key=sorted)
    vi = {v: i for i, v in enumerate(V)}
    ei = {e: i for i, e in enumerate(E)}
    d1 = [sum(1 << vi[v] for v in e) for e in E]
    d2 = [sum(1 << ei[frozenset(p)] for p in itertools.combinations(sorted(f), 2)) for f in F]
    r1, r2 = rank_f2(d1), rank_f2(d2)
    per_edge = Counter(sum(1 for f in F if e <= f) for e in E)
    return dict(V=len(V), E=len(E), F=len(F), chi=len(V) - len(E) + len(F),
                b0=len(V) - r1, b1=len(E) - r1 - r2, b2=len(F) - r2, faces_per_edge=dict(per_edge))


hT = homology(T)
gate("control: the torus alone gives b1 = 2, b2 = 1", hT['b1'] == 2 and hT['b2'] == 1, str(hT))
U = T | aT
measured("X3 U = T ∪ a(T)", str(homology(U)))

cone = {frozenset((0,) + tuple(e)) for e in hole}
K_fill = T | cone
hF = homology(K_fill)
gate("X4 T ∪ cone_0(loop) has b2 = 2 (torus class + new sphere)", hF['b2'] == 2, str(hF))

# circle side = faces of T on the side of the hole not containing 1
fedges = lambda f: {frozenset(p) for p in itertools.combinations(sorted(f), 2)}
def component(F, seed, cut):
    st, s = [seed], set()
    while st:
        g = st.pop()
        if g in s:
            continue
        s.add(g)
        st += [h for h in F if h not in s and (fedges(g) & fedges(h)) - cut]
    return s
e7side = component(T, next(f for f in T if 1 in f), hole)
circ = T - e7side
K_rep = e7side | cone
hR = homology(K_rep)
measured("X4 (T minus circle side) ∪ cone_0(loop)", str(hR))
deg = Counter(v for e in edges_of(K_rep) for v in e)
measured("X4 vertex degrees in the replaced surface", str(dict(sorted(deg.items()))))


# X5: stabiliser of U in AGL(3,2) (affine maps on F8 as F2^3)
def lin_apply(cols, v):
    r = 0
    for i in range(3):
        if (v >> i) & 1:
            r ^= cols[i]
    return r
GL = [c for c in itertools.product(pts, repeat=3) if len({lin_apply(c, v) for v in pts}) == 7]
AGL = [(c, b) for c in GL for b in range(8)]
gate("liveness: |AGL(3,2)| = 1344", len(AGL) == 1344)
aff = lambda g, v: lin_apply(g[0], v) ^ g[1]
stabU = [g for g in AGL if {frozenset(aff(g, v) for v in f) for f in U} == U]
stabT = [g for g in AGL if {frozenset(aff(g, v) for v in f) for f in T} == T]
measured("X5 stabiliser of U in AGL(3,2) / of T", f"{len(stabU)} / {len(stabT)}")
gate("X5 the translation a is in Stab(U) (U is a-symmetric by construction)",
     any(g[0] == (1, 2, 4) and g[1] == 1 for g in stabU))
orders = Counter()
for g in stabU:
    x, k = g, 1
    ident = ((1, 2, 4), 0)
    while x != ident:
        x = (tuple(lin_apply(g[0], c) for c in x[0]), lin_apply(g[0], x[1]) ^ g[1])
        k += 1
    orders[k] += 1
measured("X5 element orders in Stab(U)", str(dict(sorted(orders.items()))))

n = sum(k for _, k in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
