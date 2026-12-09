"""Is the bit that fixes tau (edge order, algebraic route) the same bit that fixes eps_T (3D-induced, geometric route)?

Object: handshake torus T = F u m(F) on F8^*, F8 = F2[t]/(t^3+t^2+1), beta = t (same object as
does_the_axis_and_frobenius_induce_the_handshake_orientation.py, reimplemented here with integer arithmetic, K coords only;
K vs W coordinate independence is already read there: eps(K) = eps(W) = -1).
Every orientation is reported as s * o_ref, o_ref = integral 2-cycle of T (BFS, cross-checked by sympy nullspace).

Algebraic route   O_alg = tau_S x kappa
    A1  S in {S1, S0}: tau_S: x -> y iff y/x in S. S1 = {b, b^2, b^4} (trace 1), S0 = {b^3, b^5, b^6} = S1^-1 (trace 0).
    A2  kappa: (F +, G -) or (G +, F -).
Geometric route   O_geo = frame(v, r, psi r) * sign V(o_ref) * normal  (eps = O_geo / o_psi)
    G1  psi in {phi, phi^-1} (Frobenius rotation sense)        G2  axis 0 -> 1 or 1 -> 0  (start point)
    G3  ambient mirror (swap K coords x <-> y)                  G4  boundary convention outward / inward
    G6  reference element gamma for r in S1 (3 choices)

Pre-registered predictions:
    Q0  calibration: canonical (phi, 0->1, K, outward, gamma = b) gives eps = -1, matching the earlier script.
    Q1  every face of T is a directed 3-cycle under tau_S1 and under tau_S0.
    Q2  s_alg = c_a * A1 * A2 (depends on exactly A1, A2).
    Q3  s_geo = c_g * G1 * G2 * G4 over all 48 combos; G3 (ambient mirror) and G6 (gamma) never flip it.
    Q4  at canonical choices O_alg = O_geo = -o_phi.
    Q5  A1 and G1 are one object: on both psi-fixed faces ({b,b^2,b^4} in G, {b^3,b^6,b^5} in F), the psi-order
        coincides with tau_S1 iff psi = phi, with tau_S0 iff psi = phi^-1.
    => reading if Q2-Q5 pass: one direction bit (Frobenius / Singer sense, = A1 = G1); kappa (A2) on the algebraic side
       and start point x boundary convention (G2, G4) on the geometric side are each route's own dictionary.
Falsification arms:
    F1  V taken as |V| (sign dropped)        -> Q3 "G3 never flips" FAILs (frame flips under mirror, nothing compensates).
    F2  S := {b, b^2, b^3} (not an orbit)      -> Q1 FAILs.
    F3  kappa := +1 on all faces               -> Q2 FAILs (not a cycle: assertion caught and reported).

READING (after the first run; predictions above left as registered):
    Q0-Q4 PASS. Q5 FAILS as registered: psi-order matches tau_S1 on the G face {b,b^2,b^4} but tau_S0 on the F face
    {b^3,b^6,b^5}. kappa flips exactly the F face => the Frobenius sense is the 2D orientation o (consistent with
    PA of the earlier script: phi rotates both fixed faces the same way w.r.t. o_phi), tau is its 1D factor.
    So A1 and G1 are not one object; the two routes share no input, each output is the product of its own inputs,
    and they coincide at the natural choices (S1, F +, phi, 0 -> 1, outward): O_alg = O_geo = -o_phi.
"""
import itertools
import os
import sys

import sympy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from does_orientation_break_isotropy import orient_bfs, same_cyclic  # noqa: E402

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


b = 0b010
pw = [1]
for _ in range(6):
    pw.append(mul(pw[-1], b))
B = lambda k: pw[k % 7]
inv = {x: next(y for y in range(1, 8) if mul(x, y) == 1) for x in range(1, 8)}
phi = lambda x: mul(x, x)
phinv = lambda x: phi(phi(x))
tr = lambda x: x ^ phi(x) ^ phinv(x)
pts = list(range(1, 8))

S1 = {B(1), B(2), B(4)}
S0 = {B(3), B(5), B(6)}
assert all(tr(x) == 1 for x in S1) and all(tr(x) == 0 for x in S0) and S0 == {inv[x] for x in S1}

Fset = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x != y}
Gset = {frozenset(inv[v] for v in L) for L in Fset}
faces = sorted(tuple(sorted(L)) for L in Fset | Gset)
assert len(faces) == 14
colour = {f: ('F' if frozenset(f) in Fset else 'G') for f in faces}


def o_ref_vec():
    s = orient_bfs(faces)
    edges = sorted({tuple(sorted(e)) for f in faces for e in itertools.combinations(f, 2)})
    ei = {e: i for i, e in enumerate(edges)}
    M = sympy.zeros(len(edges), 14)
    for j, f in enumerate(faces):
        for k in range(3):
            u, w = f[k], f[(k + 1) % 3]
            M[ei[tuple(sorted((u, w)))], j] += 1 if u < w else -1
    ns = M.nullspace()
    assert len(ns) == 1
    z = [int(c) for c in ns[0] / ns[0][0]]
    assert z == s, "BFS and nullspace disagree"
    return s


oref = o_ref_vec()


def coef(vec, oriented):
    j = faces.index(tuple(sorted(oriented)))
    return vec[j] * same_cyclic(faces[j], oriented)


def ratio(vec):
    """vec = s * oref -> s (asserts proportionality)."""
    r = {v * o for v, o in zip(vec, oref)}
    assert len(r) == 1, "not proportional to the fundamental cycle"
    return r.pop()


o_phi_sign = coef(oref, (B(1), B(2), B(4)))  # o_phi = o_phi_sign * oref


# ---------- algebraic route
def tau(S):
    return {(x, y) for x in pts for y in pts if x != y and mul(y, inv[x]) in S}


def face_cycle_sign(f, t):
    fwd = {(f[0], f[1]), (f[1], f[2]), (f[2], f[0])}
    rev = {(y, x) for (x, y) in fwd}
    if fwd <= t:
        return 1
    if rev <= t:
        return -1
    return 0


def s_alg(S, kappa_F_plus=True, kappa_override=None):
    t = tau(S)
    vec = []
    for f in faces:
        c = face_cycle_sign(f, t)
        if kappa_override is not None:
            k = kappa_override
        else:
            k = 1 if (colour[f] == 'F') == kappa_F_plus else -1
        vec.append(c * k)
    return ratio(vec)


# ---------- geometric route (K = normal-basis cube coordinates)
def nb_coords(x):
    for c in itertools.product((0, 1), repeat=3):
        s = 0
        for ci, bi in zip(c, (B(1), B(2), B(4))):
            if ci:
                s ^= bi
        if s == x:
            return c
    raise ValueError


K = {x: nb_coords(x) for x in range(8)}
assert all(K[phi(x)] == (K[x][2], K[x][0], K[x][1]) for x in range(8))
Kmir = {x: (c[1], c[0], c[2]) for x, c in K.items()}


def sub(u, w):
    return tuple(a - c for a, c in zip(u, w))


def det3(u, w, x):
    return (u[0] * (w[1] * x[2] - w[2] * x[1]) - u[1] * (w[0] * x[2] - w[2] * x[0]) + u[2] * (w[0] * x[1] - w[1] * x[0]))


def sgn(x):
    return (x > 0) - (x < 0)


def volume6(X, vec, p):
    return sum(c * det3(sub(X[f[0]], p), sub(X[f[1]], p), sub(X[f[2]], p)) for f, c in zip(faces, vec))


def frame(X, start, end, psi, gamma):
    v = sub(X[end], X[start])
    vv = sum(a * a for a in v)

    def perp(x):
        R = sub(X[x], X[start])
        Rv = sum(a * c for a, c in zip(R, v))
        return tuple(vv * a - Rv * c for a, c in zip(R, v))
    return sgn(det3(v, perp(gamma), perp(psi(gamma))))


def s_geo(psi, axis, mirror, outward, gamma, abs_volume=False):
    X = Kmir if mirror else K
    start, end = (0, 1) if axis else (1, 0)
    V = volume6(X, oref, X[start])
    assert V == volume6(X, oref, (0, 0, 0)) == volume6(X, oref, (3, -2, 5)), "base point dependence"
    sv = 1 if abs_volume else sgn(V)
    assert sv != 0
    return frame(X, start, end, psi, gamma) * sv * (1 if outward else -1)


results = []


def gate(name, ok, detail=""):
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def run(abs_volume=False, S1_used=S1, kappa_override=None):
    results.clear()
    # Q0
    eps = s_geo(phi, True, False, True, B(1), abs_volume) * o_phi_sign
    gate("Q0 calibration eps(K, canonical) = -1", eps == -1, f"eps = {eps:+d}")
    # Q1
    S0_used = {inv[x] for x in S1_used}
    c1 = [face_cycle_sign(f, tau(S1_used)) for f in faces]
    c0 = [face_cycle_sign(f, tau(S0_used)) for f in faces]
    q1 = 0 not in c1 and 0 not in c0
    gate("Q1 every face a directed 3-cycle under tau_S1 and tau_S0", q1)
    # Q2
    try:
        table = {(a1, a2): s_alg(S1_used if a1 else S0_used, a2, kappa_override) for a1 in (True, False) for a2 in (True, False)}
        ca = table[(True, True)]
        q2 = all(table[(a1, a2)] == ca * (1 if a1 else -1) * (1 if a2 else -1) for a1, a2 in table)
        gate("Q2 s_alg = c * A1 * A2", q2, f"table {table}")
    except AssertionError as e:
        gate("Q2 s_alg = c * A1 * A2", False, f"assertion: {e}")
        table = None
    # Q3
    rows = {}
    for psi_is_phi, axis, mirror, outward, g in itertools.product((True, False), (True, False), (True, False),
                                                                  (True, False), sorted(S1)):
        rows[(psi_is_phi, axis, mirror, outward, g)] = s_geo(phi if psi_is_phi else phinv, axis, mirror, outward, g,
                                                             abs_volume)
    cg = rows[(True, True, False, True, B(1))]
    pred = all(val == cg * (1 if k[0] else -1) * (1 if k[1] else -1) * (1 if k[3] else -1) for k, val in rows.items())
    mirror_inert = all(rows[k] == rows[(k[0], k[1], not k[2], k[3], k[4])] for k in rows)
    gamma_inert = all(len({rows[(k[0], k[1], k[2], k[3], g)] for g in S1}) == 1 for k in rows)
    gate("Q3 s_geo = c * G1 * G2 * G4 over 48 combos", pred)
    gate("Q3 G3 ambient mirror never flips", mirror_inert)
    gate("Q3 G6 gamma never flips", gamma_inert)
    # Q4
    if table is not None:
        sa, sg = table[(True, True)], cg
        gate("Q4 canonical O_alg = O_geo = -o_phi", sa == sg == -o_phi_sign,
             f"O_alg = {sa * o_phi_sign:+d} o_phi · O_geo = {sg * o_phi_sign:+d} o_phi")
    # Q5
    fa = (B(1), B(2), B(4))
    fb = (B(3), B(6), B(5))
    ok5 = True
    for face in (fa, fb):
        for psi, name in ((phi, 'phi'), (phinv, 'phi^-1')):
            x0 = face[0]
            order = (x0, psi(x0), psi(psi(x0)))
            assert set(order) == set(face)
            fwd = {(order[0], order[1]), (order[1], order[2]), (order[2], order[0])}
            m1 = fwd <= tau(S1_used)
            m0 = fwd <= tau(S0_used)
            want = (name == 'phi', name == 'phi^-1')
            ok5 &= (m1, m0) == want
            print(f"     face {sorted(face)} ({colour[tuple(sorted(face))]}), {name}-order: tau_S1 {m1} · tau_S0 {m0}")
    gate("Q5 psi-order = tau_S1 iff psi = phi, = tau_S0 iff psi = phi^-1, on both fixed faces", ok5)
    return list(results)


if __name__ == "__main__":
    print(f"o_phi = {o_phi_sign:+d} * o_ref · fixed face (b,b^2,b^4) colour {colour[tuple(sorted((B(1), B(2), B(4))))]}"
          f" · (b^3,b^6,b^5) colour {colour[tuple(sorted((B(3), B(6), B(5))))]}")
    print("=== main ===")
    main = run()
    print("\n=== F1 |V| ===")
    f1 = run(abs_volume=True)
    print("\n=== F2 S = {b, b^2, b^3} ===")
    try:
        f2 = run(S1_used={B(1), B(2), B(3)})
    except AssertionError as e:
        f2 = [("Q1", False)]
        print("assertion", e)
    print("\n=== F3 kappa := +1 ===")
    f3 = run(kappa_override=1)
    print("\n=== summary ===")
    print(f"main {sum(ok for _, ok in main)}/{len(main)}")
    for tag, rs, must in (("F1", f1, "Q3 G3"), ("F2", f2, "Q1"), ("F3", f3, "Q2")):
        failed = [n for n, ok in rs if not ok]
        print(f"{tag}: failed {failed} · predicted cell FAIL: {any(n.startswith(must) for n in failed)}")
