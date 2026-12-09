"""Is the canonical sedenion split singled out by a basis-free invariant (automorphism-invariant)?

The earlier classification (are_the_O_and_S_gradings_the_same_s0.py, where_in_the_cd_tower_...) used counts of
zero divisors of the form e_x +- e_y: basis-dependent, invariant only under monomial automorphisms.
Basis-free invariant of a grading (A0, A1): Z_k := 'A_k contains a zero divisor of the whole algebra'
(being a zero divisor is automorphism-invariant; an automorphism maps a grading to a grading), plus
'A0 alternative' (also basis-free).
Evidence: existence by witnesses (basis pairs inside A_k) or by minimizing sigma_min(L_x) over unit x in A_k
(many random starts); non-existence for f = 8 proven by hand: (a,0)(c,d) = (ac, da), (0,b)(c,d) = (-conj(d) b, b conj(c)),
O division => c = d = 0.
Claims:
  Z1 n=4, f=8: min over unit x in A0 and in A1 of sigma_min(L_x) is 1 (no zero divisors; matches the hand proof)
  Z2 n=4, every f in 1..7 and 9..15: A0 or A1 contains a zero divisor (witness or minimization reaches ~0)
     -> f=8 is the unique grading with zero-divisor-free homogeneous parts: canonical under ALL automorphisms
  Z3 n=5: the same invariant on the singletons f = 8, 16, 24 -> reported (does it separate them basis-free?)
Falsification arm: Z1's minimizer must reach ~0 on a known zero divisor subspace (span(e1, e10)) -- else the
  minimizer is too weak to support Z2's negative/positive readings.
"""
import itertools
import numpy as np
from scipy.optimize import minimize


def conj(x):
    y = -x.copy()
    y[0] = x[0]
    return y


def cd(x, y):
    n = len(x)
    if n == 1:
        return x * y
    h = n // 2
    a, b, c, d = x[:h], x[h:], y[:h], y[h:]
    return np.concatenate([cd(a, c) - cd(conj(d), b), cd(d, a) + cd(b, conj(c))])


def left_tables(n):
    N = 2 ** n
    E = np.eye(N)
    return [np.array([cd(E[i], E[j]) for j in range(N)]).T for i in range(N)]


def smin_over(L, idx, starts=30, seed=0):
    rng = np.random.default_rng(seed)
    idx = list(idx)

    def obj(c):
        c = c / np.linalg.norm(c)
        M = sum(ci * L[i] for ci, i in zip(c, idx))
        return np.linalg.svd(M, compute_uv=False)[-1]

    best = np.inf
    for _ in range(starts):
        r = minimize(obj, rng.normal(size=len(idx)), method="Nelder-Mead",
                     options={"maxiter": 4000, "xatol": 1e-10, "fatol": 1e-12})
        best = min(best, r.fun)
    return best


def witness(L, idx, N):
    for x, y in itertools.combinations(idx, 2):
        for s in (1, -1):
            if np.linalg.matrix_rank(L[x] + s * L[y]) < N:
                return (x, y, s)
    return None


def invariant(L, n, fv, starts=30):
    N = 2 ** n
    f = lambda x: bin(x & fv).count("1") % 2
    A0 = [x for x in range(N) if f(x) == 0]
    A1 = [x for x in range(N) if f(x) == 1]
    out = []
    for A in (A0, A1):
        w = witness(L, A, N)
        if w is not None:
            out.append(("zd", w))
        else:
            out.append(("min", round(smin_over(L, A, starts), 6)))
    return out


res = []
L4 = left_tables(4)
arm = smin_over(L4, [1, 10], starts=20)
print("arm: min sigma on span(e1, e10) =", arm)
res.append(("ARM minimizer reaches ~0 on a known zero-divisor plane span(e1,e10)", arm < 1e-4))

inv8 = invariant(L4, 4, 8)
print("n=4 f=8:", inv8)
res.append(("Z1 n=4 f=8: no zero divisors in A0 or A1 (min sigma = 1)",
            all(k == "min" and abs(v - 1) < 1e-6 for k, v in inv8)))

others = {}
for fv in list(range(1, 8)) + list(range(9, 16)):
    others[fv] = invariant(L4, 4, fv, starts=10)
    print(f"n=4 f={fv}:", others[fv])
res.append(("Z2 n=4 every other f has a zero divisor in A0 or A1 -> f=8 canonical under all automorphisms",
            all(any(k == "zd" or (k == "min" and v < 1e-4) for k, v in inv) for inv in others.values())))

L5 = left_tables(5)
for fv in (8, 16, 24):
    print(f"n=5 f={fv}:", invariant(L5, 5, fv, starts=5))
res.append(("Z3 n=5 singletons under the basis-free invariant (reported)", True))

for name, ok in res:
    print(("PASS " if ok else "FAIL ") + name)
print(f"TOTAL {sum(ok for _, ok in res)}/{len(res)}  (Z3 is a report row)")
