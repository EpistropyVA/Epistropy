"""On which sphere does Spin(7) make every direction equal-weight, and who fixes a point?

spin(7) = span{gamma_i gamma_j / 2, i<j}, 21-dim, gamma_i = L_{e_i} on M = O = R^8 (a Cl(0,7)-module).
Orbit of a unit vector u under Spin(7): tangent space = {X u : X in spin(7)}; stabilizer algebra = {X : X u = 0}.
Claims:
  S1 dim spin(7) = 21 (the 21 bivectors are linearly independent as 8x8 matrices)
  S2 spinor side: at random u in S^7, rank{X u} = 7 = dim S^7  -> orbit open in S^7; compact + S^7 connected
     -> transitive (every unit direction of M equal-weight)
  S3 stabilizer at u = e_0 has dim 14 and every element is a derivation of the octonion product (= g2 = Lie Aut O)
  S4 vector side: Spin(7) acts on V = span{gamma_i} by X -> [X, .]; at a unit vector of V the orbit has dim 6 = dim S^6,
     stabilizer dim 15 (= spin(6)) -> on V the equal-weight range is S^6, not S^7
  S5 range check: the action does NOT reach outside the sphere: |g u| = |u| (orbits stay on spheres; norm is the
     one thing Spin(7) cannot equalize)
Falsification arm F: replace spin(7) by the 7 single generators gamma_i (not closed under bracket, no group);
  their span at u has rank 7 too, so S2 alone would not distinguish -> F instead checks that S3 fails for a
  non-stabilizer: a random element of spin(7) is NOT a derivation.
"""
import itertools
import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(1)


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
gam = [L[i] for i in range(1, 8)]
biv = [gam[i] @ gam[j] / 2 for i, j in itertools.combinations(range(7), 2)]


def rank(vecs, tol=1e-9):
    return np.linalg.matrix_rank(np.array(vecs), tol=tol)


def null_space(cols, tol=1e-9):
    A = np.array(cols).T
    u, s, vt = np.linalg.svd(A)
    r = (s > tol).sum()
    return vt[r:]


res = []
res.append(("S1 dim spin(7) = 21", rank([b.ravel() for b in biv]) == 21))

ok2 = True
for _ in range(5):
    u = rng.normal(size=8)
    u /= np.linalg.norm(u)
    ok2 &= rank([b @ u for b in biv]) == 7
res.append(("S2 spinor side: orbit tangent rank 7 = dim S^7 at 5 random u (open orbit -> transitive on S^7)", ok2))

ns = null_space([b @ E[0] for b in biv])
stab = [sum(c * b for c, b in zip(v, biv)) for v in ns]


def is_derivation(D):
    return all(np.allclose(D @ omul(E[i], E[j]), omul(D @ E[i], E[j]) + omul(E[i], D @ E[j]), atol=1e-9)
               for i in range(8) for j in range(8))


res.append(("S3 stabilizer of e_0 has dim 14 and all its elements are derivations of O (g2)",
            len(stab) == 14 and all(is_derivation(D) for D in stab)))

v = rng.normal(size=7)
v /= np.linalg.norm(v)
Gv = sum(c * g for c, g in zip(v, gam))
basisV = np.array([g.ravel() for g in gam]).T
tangent = [np.linalg.lstsq(basisV, (b @ Gv - Gv @ b).ravel(), rcond=None)[0] for b in biv]
rV = rank(tangent)
res.append(("S4 vector side: orbit dim 6 = dim S^6, stabilizer dim 15", rV == 6 and 21 - rV == 15))

g = expm(sum(rng.normal() * b for b in biv))
u = rng.normal(size=8)
res.append(("S5 Spin(7) preserves the norm (equal weight lives on spheres, not across radii)",
            np.isclose(np.linalg.norm(g @ u), np.linalg.norm(u))))

Xr = sum(rng.normal() * b for b in biv)
res.append(("F  a random element of spin(7) is not a derivation (S3 is not vacuous)", not is_derivation(Xr)))

for name, ok in res:
    print(("PASS " if ok else "FAIL ") + name)
print(f"TOTAL {sum(bool(ok) for _, ok in res)}/{len(res)}")
