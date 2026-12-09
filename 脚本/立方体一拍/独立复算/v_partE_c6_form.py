"""Probe: full k^4 and k^6 forms of omega^2 for the H24 shadow (symbolic direction), and extremes of c6 over the sphere.
Purpose: the audited script reads anisotropy from three directions only."""
import itertools
import numpy as np
import sympy as sp
from sympy import Rational as R, Matrix, cos, symbols

t, a, b, c = symbols("t a b c", real=True)
B = Matrix([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 2
S = []
for i in range(4):
    for sg in (1, -1):
        v = [0] * 4; v[i] = sg; S.append(tuple(v))
S += [tuple(R(x, 2) for x in s) for s in itertools.product((1, -1), repeat=4)]
P = [tuple(B * Matrix(s)) for s in S]
lam = sum(cos(t * (a * p[0] + b * p[1] + c * p[2])) for p in P) / 24
def tser(e, order):
    return sp.expand(sp.series(sp.expand(e), t, 0, order + 1).removeO())
delta = tser(1 - lam, 6)
res = 0; dn = 1
for n in range(1, 4):
    dn = tser(dn * delta, 6)
    res += 2 * (2 ** n) * dn / (n ** 2 * sp.binomial(2 * n, n))
w2 = tser(res, 6)
out = []
out.append("t^2: " + str(sp.factor(w2.coeff(t, 2))))
out.append("t^4: " + str(sp.factor(w2.coeff(t, 4))))
f6 = sp.expand(w2.coeff(t, 6))
out.append("t^6: " + str(sp.factor(f6)))
fn = sp.lambdify((a, b, c), f6)
rng = np.random.default_rng(0)
X = rng.normal(size=(400000, 3)); X /= np.linalg.norm(X, axis=1)[:, None]
vals = fn(X[:, 0], X[:, 1], X[:, 2])
i0, i1 = int(np.argmin(vals)), int(np.argmax(vals))
out.append(f"c6 over sphere (400k random dirs): min {vals.min():.6e} at {np.round(np.abs(X[i0]),3)}, max {vals.max():.6e} at {np.round(np.abs(X[i1]),3)}")
out.append(f"three-direction values: 0, {-1/11520:.6e}, {-1/25920:.6e}; (max-min)/(1/4) = {(vals.max()-vals.min())*4:.6e} vs script's 1/2880 = {1/2880:.6e}")
print("\n".join(out))
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
