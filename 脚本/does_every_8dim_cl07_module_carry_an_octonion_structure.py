"""Does every 8-dim Cl(0,7)-module carry an octonion structure, and what does it cost?

Construction: M = R^8 with gamma_1..gamma_7 skew, gamma_i^2 = -I, pairwise anticommuting (a Cl(0,7)-module).
Pick a unit vector u in M. Basis b_0 = u, b_i = gamma_i u. For x = t u + sum x_i gamma_i u define
  Gx := t I + sum x_i gamma_i,     x o y := Gx y.
Claims:
  M1 {b_a} is orthonormal for random u (so x -> Gx is defined on all of M)
  M2 |x o y| = |x| |y| (composition) on random x, y
  M3 u is a two-sided unit
  M4 (M, o) is alternative but not associative -> 8-dim composition algebra with unit = O (Hurwitz, literature)
  M5 with gamma_i = L_{e_i} and u = e_0, o reproduces the octonion product exactly
  M6 the other irrep (gamma_i = -L_{e_i}, omega of opposite sign) also gives an algebra satisfying M1-M4
  M7 two different units u, u' give algebras related by an isometry sending u -> u' (both are O; the unit is a choice
     on S^7 -- Spin(7)/G2 = S^7 is the literature reading)
Falsification arm F: replace gamma_7 by gamma_1 (squares -I, but commutes with gamma_1) -> M1/M2 FAIL.
Octonions: Cayley-Dickson, same convention as are_the_octonion_basis_and_the_cl08_generators_one_set.py.
"""
import numpy as np

rng = np.random.default_rng(0)


def qmul(a, b):
    a0, a1, a2, a3 = a
    b0, b1, b2, b3 = b
    return np.array([a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
                     a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                     a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
                     a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0])


def qconj(a):
    return np.array([a[0], -a[1], -a[2], -a[3]])


def omul(x, y):
    a, b, c, d = x[:4], x[4:], y[:4], y[4:]
    return np.concatenate([qmul(a, c) - qmul(qconj(d), b), qmul(d, a) + qmul(b, qconj(c))])


E = np.eye(8)
L = [np.array([omul(E[i], E[j]) for j in range(8)]).T for i in range(8)]


def algebra(gammas, u):
    B = np.column_stack([u] + [g @ u for g in gammas])

    def G(x):
        c = np.linalg.solve(B, x)
        return c[0] * np.eye(8) + sum(c[i + 1] * gammas[i] for i in range(7))

    return B, (lambda x, y: G(x) @ y)


def checks(gammas, label, trials=200):
    u = rng.normal(size=8)
    u /= np.linalg.norm(u)
    B, mul = algebra(gammas, u)
    ortho = np.allclose(B.T @ B, np.eye(8), atol=1e-9)
    comp = unit = alt = True
    assoc_fail = 0
    for _ in range(trials):
        x, y, z = rng.normal(size=(3, 8))
        comp &= abs(np.linalg.norm(mul(x, y)) - np.linalg.norm(x) * np.linalg.norm(y)) < 1e-8
        unit &= np.allclose(mul(u, x), x) and np.allclose(mul(x, u), x)
        alt &= np.allclose(mul(mul(x, x), y), mul(x, mul(x, y)), atol=1e-8) and \
            np.allclose(mul(mul(y, x), x), mul(y, mul(x, x)), atol=1e-8)
        assoc_fail += not np.allclose(mul(mul(x, y), z), mul(x, mul(y, z)), atol=1e-8)
    print(f"{label}: ortho {ortho} · composition {comp} · unit {unit} · alternative {alt} · "
          f"non-associative triples {assoc_fail}/{trials}")
    return ortho, comp, unit, alt and assoc_fail > 0, u, mul


res = []
g_plus = [L[i] for i in range(1, 8)]
o, c, un, al, u1, mul1 = checks(g_plus, "gamma = +L")
res.append(("M1 basis {u, gamma_i u} orthonormal (random u)", o))
res.append(("M2 composition |x o y| = |x||y|", c))
res.append(("M3 u is a two-sided unit", un))
res.append(("M4 alternative and not associative", al))

_, mul0 = algebra(g_plus, E[0])
ok5 = all(np.allclose(mul0(E[i], E[j]), omul(E[i], E[j])) for i in range(8) for j in range(8))
res.append(("M5 gamma = L_{e_i}, u = e_0 reproduces the octonion table 64/64", ok5))

g_minus = [-L[i] for i in range(1, 8)]
om_plus = np.linalg.multi_dot(g_plus)
om_minus = np.linalg.multi_dot(g_minus)
print("omega on the two irreps:", round(om_plus[0, 0], 6), round(om_minus[0, 0], 6))
o2, c2, un2, al2, _, _ = checks(g_minus, "gamma = -L")
res.append(("M6 the other irrep (opposite omega) also satisfies M1-M4",
            o2 and c2 and un2 and al2 and np.allclose(om_plus, -om_minus)))

# M7: isometry between the algebras at u1 and u2: phi = B2 B1^{-1} (sends basis to basis) should be an isomorphism
u2 = rng.normal(size=8)
u2 /= np.linalg.norm(u2)
B1, m1 = algebra(g_plus, u1)
B2, m2 = algebra(g_plus, u2)
phi = B2 @ np.linalg.inv(B1)
ok7 = np.allclose(phi.T @ phi, np.eye(8)) and np.allclose(phi @ u1, u2) and all(
    np.allclose(phi @ m1(x, y), m2(phi @ x, phi @ y), atol=1e-8) for x, y in rng.normal(size=(100, 2, 8)))
res.append(("M7 algebras at two units are isometric-isomorphic via the basis map (u -> u')", ok7))

# M7 FAILed as first written: the naive frame map is NOT an isomorphism (the table read in frame {u, gamma_i u}
# depends on u). M7b: the isomorphism is a Spin(7) element g = exp(sum theta_ij gamma_i gamma_j / 2):
# g gamma_v g^-1 = gamma_{rho(g) v}  =>  m_{gu}(g x, g y) = g m_u(x, y).
from scipy.linalg import expm

A = sum(rng.normal() * g_plus[i] @ g_plus[j] for i in range(7) for j in range(i + 1, 7)) / 2
g = expm(A)
u3 = g @ u1
_, m3 = algebra(g_plus, u3)
ok7b = np.allclose(g.T @ g, np.eye(8)) and all(
    np.allclose(m3(g @ x, g @ y), g @ m1(x, y), atol=1e-8) for x, y in rng.normal(size=(100, 2, 8)))
res.append(("M7b a Spin(7) element g (exp of gamma_i gamma_j) is an isomorphism m_u -> m_{gu}", ok7b))
# M7c: frame tables at u1 and u3 differ (the multiplication on M itself moves with the unit)
diff = max(np.linalg.norm(m3(x, y) - m1(x, y)) for x, y in rng.normal(size=(20, 2, 8)))
res.append(("M7c the product on M changes with the unit (m_u != m_{gu} as maps on M)", diff > 1e-3))

g_bad = g_plus[:6] + [g_plus[0]]
try:
    ob, cb, *_ = checks(g_bad, "F: gamma_7 := gamma_1")
except np.linalg.LinAlgError:
    ob, cb = False, False
res.append(("F  non-Clifford set (gamma_7 = gamma_1) breaks orthonormality or composition (falsification arm)",
            not (ob and cb)))

for name, ok in res:
    print(("PASS " if ok else "FAIL ") + name)
print(f"TOTAL {sum(bool(ok) for _, ok in res)}/{len(res)}")
