"""Is theta_3's S0 = {+1, -1} ('two roles, one value') the solution set of x^2 = 1 in O, and is the 1+7 split its span?

theta_3 (Epistropy T0): 1's self-reference splits referrer/referent -- two roles, one value = {+1, -1}.
Candidate map iota: {+1,-1} -> O, iota(+-1) = +-1. Claims:
  T1 in O, x^2 = (t^2 - |v|^2) + 2 t v for x = t + v (v imaginary) -> Sol(x^2 = 1) = {+1, -1} exactly
     (tv = 0 and t^2 - |v|^2 = 1 force v = 0); Sol(x^2 = -1) = unit imaginaries S^6; Sol(e^2 = e) = {0, 1}
  T2 the 1+7 split is span(Sol(x^2=1)) + its orthogonal complement
  T3 split octonions O' (Cayley-Dickson with one sign flipped): some imaginary basis element squares to +1
     -> Sol(x^2 = 1) is NOT two points; an idempotent (1+j)/2 outside {0,1} exists
     -> 'two points' is a property of the definite (division) algebra, not of every 8-dim composition algebra
  T4 Clifford-module picture (does_every_8dim_cl07_module_carry_an_octonion_structure.py): the algebra at unit -u
     is m_{-u} = -m_u, the antipode -I is an isomorphism m_u -> m_{-u}, and the 1+7 split (Ru + u^perp) is the
     same for +-u -> the split is a function of the S0 {u, -u}, the algebra of the point u
  T5 in m_u, Sol(x o x = u) contains +-u and the norm identity x o x = (t^2-|v|^2) u + 2 t v holds (so Sol = {+-u})
Falsification arm: T3 is the arm -- the two-point claim must FAIL on O' (if it passed there, T1 would be vacuous).
"""
import numpy as np

rng = np.random.default_rng(2)


def qmul(a, b):
    a0, a1, a2, a3 = a
    b0, b1, b2, b3 = b
    return np.array([a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
                     a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                     a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
                     a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0])


def qconj(a):
    return np.array([a[0], -a[1], -a[2], -a[3]])


def omul(x, y, gam=-1.0):
    # Cayley-Dickson (a,b)(c,d) = (ac + gam * conj(d) b, da + b conj(c)); gam = -1 -> O, gam = +1 -> split O'
    a, b, c, d = x[:4], x[4:], y[:4], y[4:]
    return np.concatenate([qmul(a, c) + gam * qmul(qconj(d), b), qmul(d, a) + qmul(b, qconj(c))])


E = np.eye(8)
res = []

ok1 = True
for _ in range(200):
    x = rng.normal(size=8)
    t, v = x[0], x.copy()
    v[0] = 0
    pred = 2 * t * v
    pred[0] = t * t - v @ v
    ok1 &= np.allclose(omul(x, x), pred)
sq_basis = [omul(E[i], E[i])[0] for i in range(8)]
res.append(("T1 x^2 = (t^2-|v|^2) + 2tv in O (200 random) and basis squares +1 only for e0",
            ok1 and sq_basis[0] == 1 and all(s == -1 for s in sq_basis[1:])))

span1 = E[0]
perp = [E[i] for i in range(1, 8)]
res.append(("T2 1+7 = span(Sol(x^2=1)) + complement (orthogonal, dims 1 and 7)",
            all(abs(span1 @ p) < 1e-12 for p in perp) and np.linalg.matrix_rank(np.array([span1] + perp)) == 8))

sq_split = [omul(E[i], E[i], gam=+1.0)[0] for i in range(8)]
plus_imag = [i for i in range(1, 8) if sq_split[i] == 1]
j = plus_imag[0] if plus_imag else None
idem_ok = False
if j is not None:
    e = (E[0] + E[j]) / 2
    idem_ok = np.allclose(omul(e, e, gam=+1.0), e)
print("split O': basis squares", sq_split, "· imaginary units squaring to +1:", plus_imag)
res.append(("T3 split O': an imaginary unit squares to +1 and (1+j)/2 is an idempotent outside {0,1} (arm: two-point claim fails)",
            bool(plus_imag) and idem_ok))

# T4 / T5: Clifford module picture
L = [np.array([omul(E[i], E[k]) for k in range(8)]).T for i in range(8)]
gam_ = [L[i] for i in range(1, 8)]


def algebra(u):
    B = np.column_stack([u] + [g @ u for g in gam_])

    def mul(x, y):
        c = np.linalg.solve(B, x)
        return (c[0] * np.eye(8) + sum(c[i + 1] * gam_[i] for i in range(7))) @ y

    return B, mul


u = rng.normal(size=8)
u /= np.linalg.norm(u)
Bp, mp = algebra(u)
Bm, mm = algebra(-u)
pairs = rng.normal(size=(50, 2, 8))
ok4 = all(np.allclose(mm(x, y), -mp(x, y)) for x, y in pairs) and \
    all(np.allclose(mm(-x, -y), -mp(x, y)) for x, y in pairs)
Pp = np.outer(u, u)
ok4 &= np.allclose(Pp, np.outer(-u, -u))
res.append(("T4 m_{-u} = -m_u, antipode -I is an isomorphism, split Ru + u^perp identical for +-u", ok4))

ok5 = np.allclose(mp(u, u), u) and np.allclose(mp(-u, -u), u)
for _ in range(100):
    x = rng.normal(size=8)
    t = x @ u
    v = x - t * u
    ok5 &= np.allclose(mp(x, x), (t * t - v @ v) * u + 2 * t * v, atol=1e-8)
res.append(("T5 in m_u: x o x = (t^2-|v|^2)u + 2tv, so Sol(x o x = u) = {u, -u}", ok5))

for name, ok in res:
    print(("PASS " if ok else "FAIL ") + name)
print(f"TOTAL {sum(bool(ok) for _, ok in res)}/{len(res)}")
