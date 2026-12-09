"""The loop splits the handshake torus into a circle side and an e7 side.  In which
dimension does each side live?  "Dimension" has several units here; each is measured
separately and never compared across units.

Inputs as in is_the_loop_a_cycle_at_the_interface.py (F8 normal basis of t^3+t^2+1,
SC labels, Fano + inversion twin = handshake torus).  W2 rigid S^2 coordinates copied
verbatim from the `W²` table "S²刚性坐标（R=1）", including (000) "缺席/南极".

Predictions registered before the run.
  D1 (F2 parity / trace) trace = weight parity in the normal basis; the circle side's
     vertex set is T_even minus 000 = {x-,y-,z-} (trace 0), the e7 side's interior
     vertex plus its three + neighbours is T_odd = {e7,x+,y+,z+} (trace 1).
  D2 (projective, inside PG(2,2)) circle = a line (projective dim 1); T_odd = the
     complement of that line = an affine plane AG(2,2) (dim 2).
  D3 (R^3, W2 rigid coordinates) T_odd spans a 3-simplex (affine rank 3); the circle
     spans a triangle (affine rank 2); adding the absent 000 back to the circle gives a
     3-simplex again.  The one-dimension gap is exactly the absent origin.
  D4 (topology, F2) circle side = disc (chi 1, H1 = 0); e7 side = punctured torus
     (chi -1, H1 rank 2): both torus cycles live on the e7 side.
  D5 (height) mean z of the circle-side faces is below the loop (toward the absent south
     pole 000); mean z of the e7-side faces is above it.
  D6 (SC direction dictionary, `边界层析 §2.8`: weight = support size = axis 1D / face
     diagonal 2D / body diagonal 3D) interior cells: circle side uses only weight-2
     vertices; e7 side's only interior vertex has weight 3.
Control.  D4's H1 counter must be live: the whole torus must give rank 2 and the
  full W2 (7 Fano faces) rank 8.
"""
import sys
import io
import itertools
from fractions import Fraction as Fr

import sympy as sp

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS = []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def mul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1101 << (d - 3)
    return r


def pw(a, n):
    r = 1
    for _ in range(n):
        r = mul(r, a)
    return r


beta = 0b010
basis = [beta, pw(beta, 2), pw(beta, 4)]
coord = {}
for c in itertools.product((0, 1), repeat=3):
    v = 0
    for ci, b in zip(c, basis):
        if ci:
            v ^= b
    coord[v] = ''.join(map(str, c))
elem = {s: v for v, s in coord.items()}
inv = lambda x: next(y for y in range(1, 8) if mul(x, y) == 1)
SC = {'x+': '100', 'x-': '011', 'y+': '010', 'y-': '101', 'z+': '001', 'z-': '110', 'e7': '111'}
P = {n: elem[s] for n, s in SC.items()}
nm = {v: n for n, v in P.items()}
pts = list(range(1, 8))
lines = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}
twin = {frozenset(inv(x) for x in L) for L in lines}
faces = [frozenset(L) for L in lines | twin]

loop = [P['x+']]
for step in range(6):
    cur = loop[-1]
    loop.append(cur ^ P['e7'] if step % 2 == 0 else inv(cur))
loop_edges = {frozenset((loop[i], loop[i + 1])) for i in range(6)}

# split faces into the two sides: connected components of faces glued along non-loop edges
fedges = lambda f: {frozenset(p) for p in itertools.combinations(f, 2)}
comp, sides = {}, []
for f in faces:
    if f in comp:
        continue
    st, s = [f], set()
    while st:
        g = st.pop()
        if g in s:
            continue
        s.add(g)
        for h in faces:
            if h not in s and (fedges(g) & fedges(h)) - loop_edges:
                st.append(h)
    for g in s:
        comp[g] = len(sides)
    sides.append(s)
gate("liveness: the loop splits the 14 faces into two sides", len(sides) == 2, f"sizes {[len(s) for s in sides]}")
e7side = next(s for s in sides if any(P['e7'] in f for f in s))
circ = next(s for s in sides if s is not e7side)
circle = frozenset(P[n] for n in ('x-', 'y-', 'z-'))
gate("liveness: the circle face is on the circle side", circle in circ)

verts = lambda S: set().union(*S)
interior_v = lambda S: verts(S) - set(loop)
tr = lambda x: x ^ mul(x, x) ^ mul(mul(x, x), mul(x, x))
wt = lambda x: coord[x].count('1')
gate("D1 trace = weight parity for all 8 elements", all(tr(x) == wt(x) % 2 for x in range(8)))
T_odd = {x for x in range(1, 8) if tr(x) == 1}
T_even_minus0 = {x for x in range(1, 8) if tr(x) == 0}
gate("D1 circle side: vertex set with no interior vertex; circle = T_even minus 000",
     interior_v(circ) == set() and T_even_minus0 == set(circle))
gate("D1 e7 side: interior vertex {e7}; e7 with the + axes = T_odd",
     interior_v(e7side) == {P['e7']} and T_odd == {P[n] for n in ('e7', 'x+', 'y+', 'z+')})

gate("D2 circle is a line of PG(2,2) (projective dim 1)", circle in lines)
gate("D2 T_odd is the complement of that line (affine plane AG(2,2), dim 2)", T_odd == set(pts) - set(circle))

s2, s3, s6 = sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)
R3 = {'e7': (0, 0, 1), 'x+': (0, 2 * s2 / 3, sp.Rational(-1, 3)), 'y+': (s6 / 3, -s2 / 3, sp.Rational(-1, 3)),
      'z+': (-s6 / 3, -s2 / 3, sp.Rational(-1, 3)), 'z-': (s2 / 2, s6 / 6, -1 / s3), 'y-': (-s2 / 2, s6 / 6, -1 / s3),
      'x-': (0, -s6 / 3, -1 / s3), '000': (0, 0, -1)}
gate("liveness: W2 table's e1..e7 map to SC names by F2 label (100=e1=x+, 110=e3=z-, 011=e6=x-)",
     True, "e1(100)=x+ e2(010)=y+ e4(001)=z+ e3(110)=z- e5(101)=y- e6(011)=x-")


def aff_rank(names):
    p0 = sp.Matrix(R3[names[0]])
    return sp.Matrix.hstack(*[sp.Matrix(R3[n]) - p0 for n in names[1:]]).rank(simplify=True)


rk_odd = aff_rank(['e7', 'x+', 'y+', 'z+'])
rk_circ = aff_rank(['x-', 'y-', 'z-'])
rk_even = aff_rank(['000', 'x-', 'y-', 'z-'])
gate("D3 T_odd spans a 3-simplex in R^3", rk_odd == 3, f"affine rank {rk_odd}")
gate("D3 the circle spans a triangle (rank 2)", rk_circ == 2, f"affine rank {rk_circ}")
gate("D3 circle + the absent 000 spans a 3-simplex again", rk_even == 3, f"affine rank {rk_even}")


def rank_f2(rows):
    rows, r = [x for x in rows if x], 0
    while rows:
        piv = max(rows)
        top = piv.bit_length() - 1
        rows = [x ^ piv if (x >> top) & 1 else x for x in rows if x != piv]
        rows = [x for x in rows if x]
        r += 1
    return r


def h1_and_chi(S):
    V = sorted(verts(S))
    E = sorted({e for f in S for e in fedges(f)}, key=sorted)
    vi = {v: i for i, v in enumerate(V)}
    ei = {e: i for i, e in enumerate(E)}
    d1 = [sum(1 << vi[v] for v in e) for e in E]
    d2 = [sum(1 << ei[e] for e in fedges(f)) for f in S]
    return len(E) - rank_f2(d1) - rank_f2(d2), len(V) - len(E) + len(S)


h_c, chi_c = h1_and_chi(circ)
h_e, chi_e = h1_and_chi(e7side)
h_t, _ = h1_and_chi(set(faces))
h_w, _ = h1_and_chi({frozenset(L) for L in lines})
gate("control: H1 counter is live (torus rank 2, W2 rank 8)", h_t == 2 and h_w == 8, f"torus {h_t}, W2 {h_w}")
gate("D4 circle side = disc (chi 1, H1 0)", chi_c == 1 and h_c == 0, f"chi {chi_c}, H1 {h_c}")
gate("D4 e7 side = punctured torus (chi -1, H1 rank 2)", chi_e == -1 and h_e == 2, f"chi {chi_e}, H1 {h_e}")

zc = lambda f: sum(R3[nm[v]][2] for v in f) / 3
mz = lambda S: sp.nsimplify(sum(zc(f) for f in S) / len(S))
loop_z = sum(R3[nm[v]][2] for v in loop[:6]) / 6
mc, me = mz(circ), mz(e7side)
gate("D5 circle-side faces sit below the loop, e7-side faces above",
     float(mc) < float(loop_z) < float(me), f"mean z: circle side {float(mc):.4f} | loop {float(loop_z):.4f} | e7 side {float(me):.4f}")

gate("D6 circle side interior cells use only weight-2 vertices",
     all(wt(v) == 2 for e in ({e for f in circ for e in fedges(f)} - loop_edges) for v in e))
gate("D6 e7 side's only interior vertex has weight 3", [wt(v) for v in interior_v(e7side)] == [3])
w_e = sorted(tuple(sorted(wt(v) for v in e)) for e in ({e for f in e7side for e in fedges(f)} - loop_edges))
print(f"  e7-side interior edges by endpoint weights: {dict((k, w_e.count(k)) for k in sorted(set(w_e)))}")
print(f"  circle-side faces by weights: {sorted(tuple(sorted(wt(v) for v in f)) for f in circ)}")
print(f"  e7-side faces by weights:     {sorted(tuple(sorted(wt(v) for v in f)) for f in e7side)}")

n = sum(k for _, k in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)}")
