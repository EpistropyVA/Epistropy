"""Does a directed axis 000->111 plus the Frobenius rotation sense induce, through a 3D boundary,
the orientation of the handshake torus T?  And does reversing the axis flip it?

Scope (third person): this script covers the 7-vertex handshake torus T = F u m(F) on F8^*,
F8 = F2[t]/(t^3+t^2+1), beta = t, F = additive lines, m(x) = 1/x (same object as
which_s0_flips_the_handshake_orientation.py).  Geometry is evaluated only on coordinates that are
already written in the framework:
    K  cube / normal-basis coordinates: x = c1 beta + c2 beta^2 + c3 beta^4 -> (c1,c2,c3) in {0,1}^3
       (互洽（二） ⟦锚:旧1b.38⟧ label table; ⟦锚:乘法四级即占用⟧ "Frobenius = rotation about the
       body diagonal, normal basis")
    W  W^2 rigid S^2 coordinates (Fano—SC协边鞍形流形 W² §4.5a table, incl. (000) at the south pole)
    D1, D2  the Csaszar coordinates used by which_side_does_the_csaszar_polyhedron_choose.py
       (no axis exists there: 000 is not a vertex; Frobenius is not an isometry there)
All decisions use exact arithmetic (sympy Rational / algebraic); floats only as a solid-angle cross-check.

Definitions
    o_phi        the orientation of T in which phi (x -> x^2) rotates the phi-fixed face {b,b^2,b^4}
                 by +1 step, i.e. the face oriented (b, b^2, b^4) has coefficient +1.
    frame sign   sign det(v, r, phi r) in the given coordinates, v = X(1) - X(0) (axis 000 -> 111),
                 r = X(beta) - (its projection on the axis).  Right-hand rule: thumb v, fingers phi.
    V(o)         algebraic enclosed volume of the map T -> R^3 with orientation o
                 = sum_f c_f det(a-p, b-p, c-p)/6 (independent of p since [T] is a cycle);
                 winding numbers w(p) = signed ray crossings (outward-normal convention: inside = +1).
    eps          frame sign * sign V(o_phi).  eps = +1 <=> the 3D orientation fixed by (axis, phi), with
                 the outward-normal boundary convention, induces o_phi on T.  eps = 0 <=> no induced
                 orientation (the chain is undefined at the boundary step).

Pre-registered (which cell FAILs => the chain does not hold):
    PA  phi rotates all three phi-fixed elements of T (face {b,b^2,b^4}, face {b^3,b^6,b^5}, vertex 1)
        by the same sense w.r.t. o_phi.  FAIL = mixed senses => "Frobenius rotation" does not give one
        orientation of T.
    PB  in K, V(o_phi) != 0.  FAIL = V = 0 => the boundary step has nothing to induce.
    PC  eps(K) = +1 (right-hand + outward).  FAIL = eps = -1 (the two routes land on opposite
        orientations of T).  Recorded together with eps(W): if eps(K) != eps(W) the chain depends on
        which framework coordinates are used (FAIL of coordinate independence).
    PD  axis reversal, T fixed: eps must flip (gate; FAIL = code bug, this is linear in v).
    PE  axis reversal with T' = a(T) = T + 1 (absent point 111, axis 111 -> 000), o'_phi defined the
        same way: in K naturality forces eps' = eps (a is a point reflection commuting with phi);
        in W a is not an isometry, so eps'(W) is a real reading.
    PF  phi-equivariance of a side: tr(phi | H1(T)) by Lefschetz; tr = -1 with det +1 => char poly
        x^2+x+1, no eigenvalue +-1 => no phi-invariant meridian => no phi-invariant solid-torus side.
        FAIL (of the obstruction) = tr in {2,-2}.
    PG  Csaszar D1, D2: orientation induced by outward normal in the standard R^3, transferred to the F8
        T through all 42 label isomorphisms (must agree: T is chiral), compared to o_phi.  This is a
        handedness of the dataset, not an invariant (mirror image also embeds) -- reported, not judged.
"""
import itertools
import math
import os
import sys

import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MOD = 0b1101


def mul(x, y):
    r = 0
    while y:
        if y & 1:
            r ^= x
        y >>= 1
        x <<= 1
        if x & 0b1000:
            x ^= MOD
    return r


beta = 0b010
pw = [1]
for _ in range(6):
    pw.append(mul(pw[-1], beta))
log = {pw[k]: k for k in range(7)}
inv = {x: next(y for y in range(1, 8) if mul(x, y) == 1) for x in range(1, 8)}
phi = lambda x: mul(x, x)
pts = list(range(1, 8))
B = lambda k: pw[k % 7]

F = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x != y}
G = {frozenset(inv[v] for v in L) for L in F}
faces = sorted(tuple(sorted(L)) for L in F | G)
assert len(faces) == 14
edges = sorted({e for f in faces for e in itertools.combinations(f, 2)})
eidx = {e: i for i, e in enumerate(edges)}

d2 = sp.zeros(len(edges), 14)
for j, (a, b, c) in enumerate(faces):
    d2[eidx[(b, c)], j] += 1
    d2[eidx[(a, c)], j] -= 1
    d2[eidx[(a, b)], j] += 1
ns = d2.nullspace()
assert len(ns) == 1
z = ns[0] / ns[0][0]
cyc = {f: int(c) for f, c in zip(faces, z)}


def perm_parity(seq):
    return sum(1 for i in range(3) for j in range(i + 1, 3) if seq[i] > seq[j]) % 2


def coef(cycle, oriented):
    """coefficient of the oriented triangle (a,b,c) in cycle (keys sorted)."""
    s = tuple(sorted(oriented))
    return cycle[s] * (-1 if perm_parity(list(oriented)) else 1)


def scale(cycle, k):
    return {f: k * c for f, c in cycle.items()}


out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))

# ---------------- o_phi
fix_plus = (B(1), B(2), B(4))  # phi order
fix_circ = (B(3), B(6), B(5))  # phi order: b^3 -> b^6 -> b^12=b^5
assert tuple(phi(x) for x in fix_plus) == fix_plus[1:] + fix_plus[:1]
assert tuple(phi(x) for x in fix_circ) == fix_circ[1:] + fix_circ[:1]
assert tuple(sorted(fix_plus)) in cyc and tuple(sorted(fix_circ)) in cyc
o_phi = scale(cyc, coef(cyc, fix_plus))
P("=== PA  phi-fixed elements of T and their rotation sense w.r.t. o_phi")
P(f"   face {{b,b^2,b^4}} in F? {frozenset(fix_plus) in F} · in G? {frozenset(fix_plus) in G}")
P(f"   face {{b^3,b^6,b^5}} in F? {frozenset(fix_circ) in F} · in G? {frozenset(fix_circ) in G}")
sense_plus = coef(o_phi, fix_plus)
sense_circ = coef(o_phi, fix_circ)
# vertex 1 link
link = {}
for f, c in o_phi.items():
    if 1 in f:
        # oriented (1, b, c) with coefficient +1
        i = f.index(1)
        rot = f[i:] + f[:i]
        if coef(o_phi, rot) == 1:
            link[rot[1]] = rot[2]
        else:
            link[rot[2]] = rot[1]
start = next(iter(link))
ring = [start]
while len(ring) < 6:
    ring.append(link[ring[-1]])
assert link[ring[-1]] == start
k = (ring.index(phi(ring[0]))) % 6
assert all(ring[(i + k) % 6] == phi(ring[i]) for i in range(6))
vert_sense = {2: +1, 4: -1}[k]
fixed_vertices = [x for x in pts if phi(x) == x]
fixed_faces = [f for f in faces if tuple(sorted(phi(x) for x in f)) == f]
P(f"   phi-fixed vertices {[log[x] for x in fixed_vertices]} (as beta-exponents) · phi-fixed faces "
  f"{[[log[x] for x in f] for f in fixed_faces]}")
P(f"   sense on face (b,b^2,b^4): {sense_plus:+d} · on face (b^3,b^6,b^5): {sense_circ:+d} · "
  f"link of 1 shifted by {k} of 6 -> {vert_sense:+d}")
PA = sense_plus == sense_circ == vert_sense == 1
P(f"PA {'PASS' if PA else 'FAIL'}  (all three +1 w.r.t. o_phi)")

# ---------------- PF Lefschetz
trC0 = len(fixed_vertices)
trC1 = sum((1 if (phi(a), phi(b)) == (a, b) else -1 if (phi(a), phi(b)) == (b, a) else 0) for a, b in edges)
trC2 = 0
for f in faces:
    img = tuple(phi(x) for x in f)
    if tuple(sorted(img)) == f:
        trC2 += -1 if perm_parity(list(img)) else 1
L = trC0 - trC1 + trC2
trH1 = 1 + 1 - L  # trH0 = 1, trH2 = +1 (phi preserves [T], calibration)
P("=== PF  phi on H1(T)")
P(f"   tr C0, C1, C2 = {trC0}, {trC1}, {trC2} · Lefschetz L = {L} · tr H1 = {trH1} · det H1 = +1 "
  f"-> char poly x^2 - ({trH1})x + 1")
PF = trH1 not in (2, -2)
P(f"PF {'PASS' if PF else 'FAIL'}  (no eigenvalue +-1 => no phi-invariant primitive class / meridian)")
P(f"   phi in beta-exponents is k -> 2k: {all(log[phi(B(j))] == (2 * j) % 7 for j in range(7))} "
  f"(= the x2 multiplier that rotates the three Heegaard splittings in 谱序列 ⟦锚:握手环面是Heegaard面⟧)")

# ---------------- coordinates
basis_nb = [B(1), B(2), B(4)]


def nb_coords(x):
    for c in itertools.product((0, 1), repeat=3):
        s = 0
        for ci, bi in zip(c, basis_nb):
            if ci:
                s ^= bi
        if s == x:
            return c
    raise ValueError


K = {x: tuple(sp.Integer(c) for c in nb_coords(x)) for x in range(8)}
table = {B(1): "100", B(2): "010", B(4): "001", B(5): "011", B(3): "101", B(6): "110", 1: "111"}
assert all("".join(str(int(c)) for c in K[x]) == s for x, s in table.items()), "label table mismatch"
assert all(K[phi(x)] == (K[x][2], K[x][0], K[x][1]) for x in range(8))

s2, s3, s6 = sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)
Wlab = {  # W^2 §4.5a rigid S^2 coordinates, keyed by F2^3 label
    "111": (0, 0, 1), "100": (0, 2 * s2 / 3, -sp.Rational(1, 3)), "010": (s6 / 3, -s2 / 3, -sp.Rational(1, 3)),
    "001": (-s6 / 3, -s2 / 3, -sp.Rational(1, 3)), "110": (s2 / 2, s6 / 6, -1 / s3),
    "101": (-s2 / 2, s6 / 6, -1 / s3), "011": (0, -s6 / 3, -1 / s3), "000": (0, 0, -1)}
W = {x: tuple(sp.nsimplify(c) if not isinstance(c, sp.Basic) else c for c in Wlab["".join(str(int(c)) for c in K[x])])
     for x in range(8)}
W = {x: tuple(sp.sympify(c) for c in v) for x, v in W.items()}


def sub(u, v):
    return tuple(a - b for a, b in zip(u, v))


def det3(u, v, w):
    return sp.Matrix([u, v, w]).det()


def canon(x):
    """canonical form in Q(sqrt2, sqrt3): rationalise denominators, expand."""
    return sp.expand(sp.radsimp(sp.expand(x)))


def sgn(x):
    x = canon(x)
    if x == 0:
        return 0
    return 1 if x > 0 else -1


def volume(X, cycle, p):
    return sp.simplify(sum(c * det3(sub(X[a], p), sub(X[b], p), sub(X[cc], p)) for (a, b, cc), c in cycle.items()) / 6)


def frame_sign(X, start, end, rot, ref):
    v = sub(X[end], X[start])
    r = sub(X[ref], X[start])
    vv = sum(a * a for a in v)
    proj = tuple(sp.simplify(a - (sum(p * q for p, q in zip(r, v)) / vv) * b) for a, b in zip(r, v))
    r2 = sub(X[rot(ref)], X[start])
    proj2 = tuple(sp.simplify(a - (sum(p * q for p, q in zip(r2, v)) / vv) * b) for a, b in zip(r2, v))
    return sgn(det3(v, proj, proj2))


def winding(X, cycle, p, d):
    """exact signed ray crossings from p along d; returns int or None if degenerate."""
    w = 0
    for (a, b, c), cf in cycle.items():
        A, Bv, C = X[a], X[b], X[c]
        e1, e2, rhs = sub(Bv, A), sub(C, A), sub(p, A)
        # p + s d = A + u e1 + t e2
        M = sp.Matrix([[-d[i], e1[i], e2[i]] for i in range(3)])
        D = canon(M.det())
        if D == 0:
            continue  # ray parallel to plane
        sol = []
        for col in range(3):  # Cramer's rule (LUsolve can hit an unsimplified zero pivot -> NaN)
            Mc = M.copy()
            Mc[:, col] = sp.Matrix(rhs)
            sol.append(canon(Mc.det() / D))
        s, u, t = sol
        if any(q.has(sp.nan, sp.zoo, sp.oo) for q in sol):
            raise RuntimeError(f"nan: tri {(a, b, c)} p {p} d {d} D {D} M {M} sol {sol}")
        vals = [sgn(s), sgn(u), sgn(t), sgn(1 - u - t)]
        if 0 in vals:
            if vals[0] == -1 or -1 in vals[1:]:
                continue
            return None
        if all(v == 1 for v in vals):
            n = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
            w += cf * sgn(sum(ni * di for ni, di in zip(n, d)))
    return w


def winding_float(X, cycle, p):
    tot = 0.0
    for (a, b, c), cf in cycle.items():
        R = [[float(X[q][i] - p[i]) for i in range(3)] for q in (a, b, c)]
        la = [math.sqrt(sum(t * t for t in r)) for r in R]
        num = (R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
               + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]))
        dd = lambda u, v: sum(x * y for x, y in zip(u, v))
        den = la[0] * la[1] * la[2] + dd(R[0], R[1]) * la[2] + dd(R[0], R[2]) * la[1] + dd(R[1], R[2]) * la[0]
        tot += cf * 2 * math.atan2(num, den)
    return tot / (4 * math.pi)


DIRS = [(sp.Integer(1), sp.Rational(2, 7), sp.Rational(3, 11)), (sp.Rational(-5, 13), sp.Integer(1), sp.Rational(7, 17)),
        (sp.Rational(2, 19), sp.Rational(-3, 23), sp.Integer(1))]


def wind_exact(X, cycle, p):
    """exact winding number; None if p lies on the image of T (every ray degenerate at s = 0)."""
    vals = []
    for d in DIRS:
        w = winding(X, cycle, p, d)
        if w is not None:
            vals.append(w)
    if not vals:
        return None
    assert len(set(vals)) == 1, f"ray disagreement {vals}"
    return vals[0]


def axis_profile(X, cycle, start, end, crossing_sets, grid=48):
    """t-marks of the phi-fixed planes/vertex on the axis, and winding numbers at p(t) = X0 + t (X1 - X0),
    t = k/grid, k = -4..grid+4 (exact; None = p on the image of T).  Profile is run-length compressed."""
    v = sub(X[end], X[start])
    ts = []
    for f in crossing_sets:
        if len(f) == 1:
            ts.append(sp.Integer(1) if f[0] == end else sp.Integer(0))
            continue
        A, Bv, C = (X[q] for q in f)
        n = (sp.Matrix(sub(Bv, A)).cross(sp.Matrix(sub(C, A))))
        ts.append(sp.simplify(n.dot(sp.Matrix(sub(A, X[start]))) / n.dot(sp.Matrix(v))))
    prof = []
    for k in range(-4, grid + 5):
        t = sp.Rational(k, grid)
        p = tuple(sp.simplify(X[start][i] + t * v[i]) for i in range(3))
        we = wind_exact(X, cycle, p)
        if we is not None:
            wf = winding_float(X, cycle, p)
            assert abs(wf - we) < 1e-9, (we, wf)
        prof.append((t, we))
    runs = []
    for t, w in prof:
        if runs and runs[-1][2] == w:
            runs[-1][1] = t
        else:
            runs.append([t, t, w])
    rl = [(f"[{r[0]},{r[1]}]" if r[0] != r[1] else f"{r[0]}", "ON-T" if r[2] is None else r[2]) for r in runs]
    return [(str(q), round(float(q), 4)) for q in ts], rl


def embedding_issues(X, face_list):
    import which_side_does_the_csaszar_polyhedron_choose as cz
    return cz.check_embedding({f: X[f] for f in set(itertools.chain(*face_list))} if False else X, face_list)


def report_coords(name, X, Tcycle, start, end, fixed_tris, fixed_vertex):
    P(f"--- {name}: axis {''.join(str(int(c)) for c in K[start])} -> {''.join(str(int(c)) for c in K[end])}")
    V0 = volume(X, Tcycle, X[start])
    V1 = volume(X, Tcycle, X[end])
    Vr = volume(X, Tcycle, (sp.Rational(1, 3), sp.Rational(-2, 5), sp.Rational(7, 9)))
    assert sp.simplify(V0 - V1) == 0 and sp.simplify(V0 - Vr) == 0
    fs = frame_sign(X, start, end, phi, B(1))
    eps = fs * sgn(V0)
    P(f"   V(o_phi) = {V0} (= {float(V0):.6f}; base point independent: 3/3) · frame sign det(v,r,phi r) = {fs:+d}"
      f" · eps = {eps:+d}")
    tvals, prof = axis_profile(X, Tcycle, start, end, fixed_tris + [(fixed_vertex,)])
    P(f"   axis parameter t of the phi-fixed face planes / vertex (t=0 start, t=1 end): {tvals}")
    P(f"   winding numbers along the axis (t, w), exact rays x3 agree, float solid angle agrees: {prof}")
    return eps, V0, fs


# G0 gate on a known object: the outward-oriented boundary of the tetrahedron 0,e1,e2,e3 must give V = +1/6,
# w(interior) = +1, w(exterior) = 0; the reversed orientation must give -1/6, -1.
_X = {0: (0, 0, 0), 1: (1, 0, 0), 2: (0, 1, 0), 3: (0, 0, 1)}
_X = {k: tuple(sp.Integer(c) for c in v) for k, v in _X.items()}
_c = {(0, 2, 1): 1, (0, 1, 3): 1, (0, 3, 2): 1, (1, 2, 3): 1}
_c = {tuple(sorted(f)): (-1 if perm_parity(list(f)) else 1) * c for f, c in _c.items()}
_in, _out = (sp.Rational(1, 10),) * 3, (sp.Integer(2),) * 3
G0 = (volume(_X, _c, _X[0]) == sp.Rational(1, 6) and wind_exact(_X, _c, _in) == 1 and wind_exact(_X, _c, _out) == 0
      and wind_exact(_X, scale(_c, -1), _in) == -1)
P(f"G0 gate (outward tetrahedron: V=+1/6, w_in=+1, w_out=0, reversed w_in=-1): {'PASS' if G0 else 'FAIL'}")
assert G0

P("=== Geometry (PB, PC, PD, PE)")
eps = {}
for name, X in (("K cube/normal-basis", K), ("W W^2 rigid S^2", W)):
    e, V0, fs = report_coords(name, X, o_phi, 0, 1, [fix_plus, fix_circ], 1)
    eps[name[0]] = (e, V0, fs)
    # PD: reversed axis, same T
    fs_rev = frame_sign(X, 1, 0, phi, B(1))
    P(f"   PD reversed axis (111 -> 000), T fixed: frame sign {fs_rev:+d} · eps_rev = {fs_rev * sgn(V0):+d} "
      f"-> {'flips' if fs_rev * sgn(V0) == -e else 'DOES NOT FLIP'}")
    # embedding
    import which_side_does_the_csaszar_polyhedron_choose as cz
    ok, issues = cz.check_embedding(X, list(o_phi.keys()))
    kinds = {}
    for f1, f2, note in issues:
        key = 'INTERSECT' if note == 'INTERSECT' else ('coplanar' if note == 'coplanar' else 'degenerate')
        kinds[key] = kinds.get(key, 0) + 1
    P(f"   embedded (vertex-disjoint triangle pairs, Csaszar-script test)? {ok} · issues by kind {kinds}")

P("=== Convention C3: Frobenius direction x -> x^4 (= phi^-1) instead of x -> x^2")
phinv = lambda x: phi(phi(x))
for name, X in (("K", K), ("W", W)):
    o_inv = scale(cyc, coef(cyc, (B(1), B(4), B(2))))  # phi^-1 order on the fixed face
    fsi = frame_sign(X, 0, 1, phinv, B(1))
    ei = fsi * sgn(volume(X, o_inv, X[0]))
    P(f"   {name}: o_(phi^-1) = {'-' if o_inv == scale(o_phi, -1) else '+'}o_phi · frame sign {fsi:+d} · eps = {ei:+d}")
P(f"   reference: o_phi = {coef(cyc, fix_plus):+d} x (nullspace cycle of which_s0_flips_the_handshake_orientation.py, "
  f"normalised to +1 on its first sorted face)")
P("=== Where the axis meets T in K (faces whose plane contains the axis)")
for f in faces:
    A_, B_, C_ = (K[q] for q in f)
    n = sp.Matrix(sub(B_, A_)).cross(sp.Matrix(sub(C_, A_)))
    if n.dot(sp.Matrix((1, 1, 1))) == 0 and n.dot(sp.Matrix(A_)) == 0:
        P(f"   face {[''.join(str(int(c)) for c in K[q]) for q in f]} (beta-exp {[log[q] for q in f]}) contains the body diagonal line;"
          f" F-line? {frozenset(f) in F}")
P("   K degenerate pairs: " + "; ".join(f"{[''.join(str(int(c)) for c in K[q]) for q in f1]} vs "
                                   f"{[''.join(str(int(c)) for c in K[q]) for q in f2]}"
                                   for f1, f2, _ in __import__('which_side_does_the_csaszar_polyhedron_choose').check_embedding(K, list(o_phi.keys()))[1]))

PB = eps["K"][1] != 0
P(f"PB {'PASS' if PB else 'FAIL'}  V_K(o_phi) = {eps['K'][1]}")
P(f"PC eps(K) = {eps['K'][0]:+d} · eps(W) = {eps['W'][0]:+d} -> {'PASS' if eps['K'][0] == 1 else 'FAIL'} (eps(K)=+1)"
  f" · coordinate independence {'PASS' if eps['K'][0] == eps['W'][0] else 'FAIL'}")

# ---------------- PE: T' = a(T)
a = lambda x: x ^ 1
Tp = {}
for f, c in o_phi.items():
    img = tuple(a(x) for x in f)
    Tp[tuple(sorted(img))] = c * (-1 if perm_parity(list(img)) else 1)
# o'_phi : phi-positive on face (b,b^2,b^4) which is a face of T' too?
fp_in = tuple(sorted(fix_plus)) in Tp
fc_in = tuple(sorted(fix_circ)) in Tp
P("=== PE  T' = a(T) = T+1 (vertex set F8 minus {1}); axis 111 -> 000")
P(f"   T' contains face {{b,b^2,b^4}}: {fp_in} · face {{b^3,b^6,b^5}}: {fc_in} · phi preserves T': "
  f"{all(tuple(sorted(phi(x) for x in f)) in Tp for f in Tp)}")
o2 = scale(Tp, coef(Tp, fix_plus))
P(f"   a_* o_phi = o'_phi ? {o2 == Tp} · sense on (b^3,b^6,b^5) w.r.t. o'_phi: {coef(o2, fix_circ):+d}")
for name, X in (("K", K), ("W", W)):
    Vp = volume(X, o2, X[1])
    assert sp.simplify(Vp - volume(X, o2, (sp.Rational(1, 3), sp.Rational(-2, 5), sp.Rational(7, 9)))) == 0
    fsp = frame_sign(X, 1, 0, phi, B(1))
    ep = fsp * sgn(Vp)
    tvals, prof = axis_profile(X, o2, 1, 0, [fix_plus, fix_circ, (0,)])
    P(f"   {name}: V(o'_phi) = {Vp} (= {float(Vp):.6f}) · frame sign (111->000) {fsp:+d} · eps' = {ep:+d} "
      f"(eps = {eps[name][0]:+d}) · axis t-marks {tvals} · profile {prof}")
    eps[name + "'"] = ep

# ---------------- PG Csaszar
import which_side_does_the_csaszar_polyhedron_choose as cz

T0 = sorted(tuple(sorted(((i) % 7, (i + 1) % 7, (i + 3) % 7))) for i in range(7)) + \
    sorted(tuple(sorted(((i) % 7, (i + 2) % 7, (i + 3) % 7))) for i in range(7))
Tset = set(cyc)


def isos(face_list_src):
    src = [tuple(sorted(f)) for f in face_list_src]
    srcv = sorted(set(itertools.chain(*src)))
    res = []
    for perm in itertools.permutations(pts):
        mp = dict(zip(srcv, perm))
        if {tuple(sorted(mp[x] for x in f)) for f in src} == Tset:
            res.append(mp)
    return res


def outward_orientation(Xsrc, face_list_src):
    """orientation cycle on the source labels with V > 0 (outward normals, standard R^3)."""
    src = sorted(tuple(sorted(f)) for f in face_list_src)
    sv = sorted(set(itertools.chain(*src)))
    ed = sorted({e for f in src for e in itertools.combinations(f, 2)})
    ei = {e: i for i, e in enumerate(ed)}
    M = sp.zeros(len(ed), len(src))
    for j, (x, y, w) in enumerate(src):
        M[ei[(y, w)], j] += 1
        M[ei[(x, w)], j] -= 1
        M[ei[(x, y)], j] += 1
    n0 = M.nullspace()
    assert len(n0) == 1
    zz = n0[0] / n0[0][0]
    cy = {f: int(c) for f, c in zip(src, zz)}
    V = volume(Xsrc, cy, Xsrc[sv[0]])
    return scale(cy, sgn(V)), V


P("=== PG  Csaszar datasets (no axis: 000 absent; phi not an isometry there per ⟦锚:几何选一族⟧)")
D1src = {v: cz.D1_pts[v] for v in cz.D1_pts}
D2src = {v: cz.D2_pts[v] for v in cz.D2_pts}
for name, Xs, fl in (("D1 (dmccooey face list)", D1src, cz.D1_faces_idx),
                     ("D2 (identity labelling onto A u B)", D2src, T0)):
    ok, _ = cz.check_embedding(Xs, sorted(tuple(sorted(f)) for f in fl))
    oc, V = outward_orientation(Xs, fl)
    signs = set()
    I = isos(fl)
    for mp in I:
        img = {}
        for f, c in oc.items():
            im = tuple(mp[x] for x in f)
            img[tuple(sorted(im))] = c * (-1 if perm_parity(list(im)) else 1)
        r = {img[f] * o_phi[f] for f in o_phi}
        assert len(r) == 1
        signs.add(r.pop())
    P(f"   {name}: embedded {ok} · |V| = {abs(V)} · isomorphisms onto F8-T: {len(I)} · outward orientation vs o_phi "
      f"over all isomorphisms: {sorted(signs)} · mirror (z -> -z) gives the opposite by construction")

P("=== Summary line")
P(f"PA {'PASS' if PA else 'FAIL'} · PF {'PASS' if PF else 'FAIL'} · PB {'PASS' if PB else 'FAIL'} · "
  f"eps(K) {eps['K'][0]:+d} · eps(W) {eps['W'][0]:+d} · eps'(K) {eps[chr(75) + chr(39)]:+d} · eps'(W) {eps['W' + chr(39)]:+d}")

text = "\n".join(out)
print(text)
with open(os.path.splitext(os.path.abspath(__file__))[0] + "_results.txt", "w", encoding="utf-8") as fh:
    fh.write(text + "\n")
