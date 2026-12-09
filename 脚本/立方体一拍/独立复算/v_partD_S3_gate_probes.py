"""S2/S3 probes written AFTER reading the audited scripts: test where their search space is narrower than the claim.
(a) C7: is c4 of the palindromic two-beat a cubic invariant? other face/body diagonals + full quartic form
(b) C8: classes of the 24 orders by the FULL cubic form of omega^2 (not only two directions)
(c) C6: full k^3 form
(d) 20-dim: Gamma20 := diag(+1 on tet-0 faces, -1 on tet-1 faces): exact relations with T_i, T0, Z
(e) does_motion N2: why nothing printed (level multiplicity at tol 1e-6)
(f) C9 on all six unitary patterns (numeric)"""
import itertools
import numpy as np
import sympy as sp
from sympy import Rational as R, Matrix, eye, zeros, I, cos, sin, sqrt, symbols

OUT = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s); OUT.append(s)

t, a, b, c = symbols("t a b c", real=True)
sx_, sy_, sz_ = Matrix([[0, 1], [1, 0]]), Matrix([[0, -I], [I, 0]]), Matrix([[1, 0], [0, -1]])
sig = [sx_, sy_, sz_]
def tser(e, order):
    return sp.expand(sp.series(sp.expand(e), t, 0, order + 1).removeO())
def Wser(axis_vec, theta, order):
    n = Matrix(axis_vec); n = n / sqrt(n.dot(n))
    M = cos(theta) * eye(2) - I * (n[0] * sx_ + n[1] * sy_ + n[2] * sz_) * sin(theta)
    return M.applyfunc(lambda e: tser(e, order))
def mul(Ms, order):
    out = eye(2)
    for M in Ms:
        out = (out * M).applyfunc(lambda e: tser(e, order))
    return out
def w2_from_trace(M, order, beats=1):
    delta = tser(1 - M.trace() / 2, order)
    res = 0; dn = 1
    for n in range(1, order + 1):
        dn = tser(dn * delta, order)
        res += 2 * (2 ** n) * dn / (n ** 2 * sp.binomial(2 * n, n))
    return sp.expand(tser(res, order) / beats ** 2)

kv = [t * a, t * b, t * c]
E3 = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
# (c) C6 full cubic form
log("== (c) C6: full omega^2 to k^4 for symbolic direction k=t(a,b,c) ==")
for perm in ((0, 1, 2), (0, 2, 1)):
    M = mul([Wser(E3[i], kv[i] / 2, 4) for i in perm], 4)
    w2 = w2_from_trace(M, 4)
    log(f"  order {''.join('xyz'[i] for i in perm)}: t^2:", sp.factor(w2.coeff(t, 2)), "| t^3:", sp.factor(w2.coeff(t, 3)), "| t^4:", sp.factor(w2.coeff(t, 4)))
# (a) C7
log("== (a) C7: palindrome xyz.zyx, per-beat omega^2 ==")
M = mul([Wser(E3[i], kv[i] / 2, 4) for i in (0, 1, 2, 2, 1, 0)], 4)
w2 = w2_from_trace(M, 4, beats=2)
q4 = sp.factor(w2.coeff(t, 4))
log("  t^2:", sp.factor(w2.coeff(t, 2)), "| t^3:", sp.factor(w2.coeff(t, 3)), "| t^4 form:", q4)
for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1), (1, -1, 1), (3, 1, 2), (1, 3, 2), (2, 1, 3)):
    n2 = sum(x * x for x in d)
    val = sp.nsimplify(w2.coeff(t, 4).subs({a: d[0], b: d[1], c: d[2]}) / n2 ** 2)
    log(f"    c4 along {d}: {val}")
# (b) C8
log("== (b) C8: 24 orders, full cubic form of omega^2 ==")
dvec = [Matrix([1, 1, 1]) / 2, Matrix([1, -1, -1]) / 2, Matrix([-1, 1, -1]) / 2, Matrix([-1, -1, 1]) / 2]
kvec = Matrix(kv)
Wd = [Wser(dvec[i], kvec.dot(dvec[i]) / 2, 3) for i in range(4)]
forms = {}
for perm in itertools.permutations(range(4)):
    M = mul([Wd[i] for i in perm], 3)
    w2 = w2_from_trace(M, 3)
    assert sp.expand(w2.coeff(t, 2) - (a * a + b * b + c * c) / 3) == 0
    f3 = sp.factor(sp.nsimplify(sp.expand(w2.coeff(t, 3))))
    forms.setdefault(f3, []).append("".join(str(i + 1) for i in perm))
log("  leading term == (a^2+b^2+c^2)/3 for all 24 orders and symbolic direction: True")
log("  #distinct cubic forms:", len(forms), " sizes:", sorted((len(v) for v in forms.values()), reverse=True))
for f3, v in forms.items():
    log("    ", f3, "<-", len(v), v)

# (d) 20-dim Gamma
log("== (d) 20-dim tetra-parity sign Gamma20 ==")
BC = ('bc', 0, 0, 0)
even, odd = [], []
for d in itertools.product((0, 1), repeat=3):
    (even if sum(d) % 2 == 0 else odd).append(('c',) + d)
F0 = []
for tet in (even, odd):
    for combo in itertools.combinations([BC] + tet, 3):
        F0.append(frozenset(combo))
def shift(face, sh):
    return frozenset((v[0], v[1] + sh[0], v[2] + sh[1], v[3] + sh[2]) for v in face)
def adj(fa, fb):
    return np.array([[1 if len(x & y) == 2 else 0 for y in fb] for x in fa], dtype=np.int64)
Tn = [adj(F0, [shift(f, sh) for f in F0]) for sh in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
T0n = adj(F0, F0)
G20 = np.diag([1] * 10 + [-1] * 10)
log("  Gamma20 T_i Gamma20 == -T_i (exact, integer):", all(np.array_equal(G20 @ T_ @ G20, -T_) for T_ in Tn), "; Gamma20 T0 Gamma20 == T0:", np.array_equal(G20 @ T0n @ G20, T0n))
gens = Tn + [T_.T for T_ in Tn] + [T0n]
I20 = np.eye(20)
Abig = np.vstack([np.kron(G, I20) - np.kron(I20, G.T) for G in gens])
_, _, Vt = np.linalg.svd(Abig)
Xs = [v.reshape(20, 20) for v in Vt[-2:]]
Zt = np.trace(Xs[1]) * Xs[0] - np.trace(Xs[0]) * Xs[1]
Zt = Zt / np.sqrt(np.trace(Zt @ Zt) / 20)
log("  Gamma20 Z Gamma20 == -Z:", np.allclose(G20 @ Zt @ G20, -Zt), " (=> H(k+pi) = Gamma20 H(k) Gamma20 exactly, and the two Z-blocks are exchanged)")
log("  NOTE: letters in 20-dim are NOT Clifford: T_i^2 = 0, (T_i+T_i^T)^2 != scalar:", [bool(np.array_equal((T_ + T_.T) @ (T_ + T_.T), 9 * np.eye(20, dtype=np.int64))) for T_ in Tn])

# (e) does_motion N2 emptiness
log("== (e) why does_motion N2 prints nothing ==")
from scipy.linalg import expm
def D(a_, k):
    return (Tn[a_] * np.exp(1j * k[a_]) + Tn[a_].T * np.exp(-1j * k[a_])) / 3
def W(a_, k, th):
    d = D(a_, k); return np.eye(20) + (np.cos(th) - 1) * (d @ d) - 1j * np.sin(th) * d
tau = 1e-3
U0 = expm(-1j * tau * T0n) @ W(0, np.zeros(3), 3 * tau) @ W(1, np.zeros(3), 3 * tau) @ W(2, np.zeros(3), 3 * tau)
ph = np.sort(np.angle(np.linalg.eigvals(U0)))
near = ph[np.abs(ph / tau - 1) < 0.05]
log("  phases/tau near +1 (the would-be fivefold):", np.round(near / tau, 6).tolist(), " spread:", f"{near.max()-near.min():.3e}", " (script groups with tol 1e-6, requires m==5)")
# Does the Trotter step keep a fivefold degeneracy at all? (O_h says E_g + T_1u need not stick)
for tau_ in (1e-3, 1e-4, 1e-5):
    U0 = expm(-1j * tau_ * T0n) @ W(0, np.zeros(3), 3 * tau_) @ W(1, np.zeros(3), 3 * tau_) @ W(2, np.zeros(3), 3 * tau_)
    ph = np.sort(np.angle(np.linalg.eigvals(U0)))
    near = ph[np.abs(ph / tau_ - 1) < 0.05]
    log(f"  tau={tau_:g}: count={len(near)}, splitting/tau^2 = {(near.max()-near.min())/tau_**2:.4f}")

# (f) C9 all six patterns
log("== (f) C9 on all six unitary sign patterns (numeric, 100 random (k,m) each) ==")
sgn = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex), np.array([[1, 0], [0, -1]], complex)]
rng = np.random.default_rng(11)
pats = [(1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1), (-1, 1, 1, -1), (-1, 1, -1, 1), (-1, -1, 1, 1)]
for e in pats:
    ok = True
    for _ in range(100):
        k = rng.uniform(-3, 3, 3); m = rng.uniform(-1, 1); n = np.sqrt(1 - m * m)
        cc, ss = np.cos(k / 2), np.sin(k / 2)
        u = cc.prod() + e[0] * ss.prod()
        nv = (ss[0] * cc[1] * cc[2] + e[1] * cc[0] * ss[1] * ss[2], cc[0] * ss[1] * cc[2] + e[2] * ss[0] * cc[1] * ss[2], cc[0] * cc[1] * ss[2] + e[3] * ss[0] * ss[1] * cc[2])
        A = u * np.eye(2) - 1j * sum(x * s_ for x, s_ in zip(nv, sgn))
        Dm = np.block([[n * A, 1j * m * np.eye(2)], [1j * m * np.eye(2), n * A.conj().T]])
        ok &= np.allclose(Dm @ Dm.conj().T, np.eye(4)) and np.allclose(np.sort(np.linalg.eigvals(Dm).real), [n * u] * 4, atol=1e-9)
    log(f"  pattern {e}: unitary & cos(phi)=n*u : {ok}")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
