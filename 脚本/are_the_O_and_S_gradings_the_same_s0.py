"""Are the O-level grading (H + H^perp) and the S-level grading (O + O l) the same kind of S0?

Both algebras are Cayley-Dickson algebras indexed by F2^n (O: n=3, S: n=4), e_x e_y = +- e_{x xor y}.
A Z/2-grading compatible with the index structure = a nonzero linear functional f on F2^n, deg e_x = f(x).
For every f (7 for O, 15 for S) read:
  dim deg0 · deg0 alternative? · deg0 has zero divisors? · zero divisors among e_x +- e_y with
  f(x) = f(y) (same degree) and f(x) != f(y) (mixed degree) · is f the canonical CD split (top bit)?
Claims (pre-registered from S0串联 §1b.29: 'zero divisors only straddle O / O l, never inside one half'):
  G1 O: all 7 f give deg0 = H (alternative, no zero divisors), zero mixed zero divisors (O is a division algebra)
  G2 S: the canonical f (top bit) gives deg0 = O, zero divisors only mixed (reproduces §1b.29's 42 pairs / 84 signed)
  G3 S: classify the other 14 f by the same columns -> reported
  G4 S: how many of the 15 deg0 parts are alternative (= copies of O on index hyperplanes) -> reported, and
     whether the canonical split is singled out by that column
Calibration: G1 + G2 reproduce known facts; G3/G4 are the new readings.
Falsification arm F: drop the conjugations in Cayley-Dickson ((a,b)(c,d) = (ac - db, da + bc)); O then has zero
  divisors, so G1 must FAIL under it.
"""
import itertools
import numpy as np


def conj(x):
    y = -x.copy()
    y[0] = x[0]
    return y


def cd(x, y, use_conj=True):
    n = len(x)
    if n == 1:
        return x * y
    h = n // 2
    a, b, c, d = x[:h], x[h:], y[:h], y[h:]
    if use_conj:
        return np.concatenate([cd(a, c) - cd(conj(d), b), cd(d, a) + cd(b, conj(c))])
    return np.concatenate([cd(a, c, False) - cd(d, b, False), cd(d, a, False) + cd(b, c, False)])


def tables(n, use_conj=True):
    N = 2 ** n
    E = np.eye(N)
    return [np.array([cd(E[i], E[j], use_conj) for j in range(N)]).T for i in range(N)]  # L[i] = left mult by e_i


def bits(x, n):
    return [(x >> k) & 1 for k in range(n)]


def read(n, use_conj=True):
    N = 2 ** n
    L = tables(n, use_conj)
    E = np.eye(N)
    rows = []
    for fv in range(1, N):
        f = lambda x: bin(x & fv).count("1") % 2
        deg0 = [x for x in range(N) if f(x) == 0]
        # alternativity on deg0 basis triples (x,x,y) and (y,x,x)
        def mul(u, v):
            return sum(u[i] * L[i] for i in range(N)) @ v
        # first version tested basis triples only -> vacuous (all 15 True); now random elements of deg0
        rng = np.random.default_rng(fv)
        alt = True
        for _ in range(30):
            u = np.zeros(N)
            v = np.zeros(N)
            u[deg0] = rng.normal(size=len(deg0))
            v[deg0] = rng.normal(size=len(deg0))
            alt &= np.allclose(mul(mul(u, u), v), mul(u, mul(u, v)), atol=1e-8)
        same_zd = mixed_zd = 0
        for x, y in itertools.combinations(range(N), 2):
            for s in (1, -1):
                A = L[x] + s * L[y]
                if np.linalg.matrix_rank(A) < N:
                    if f(x) == f(y):
                        same_zd += 1
                    else:
                        mixed_zd += 1
        deg0_zd = 0
        for x, y in itertools.combinations(deg0, 2):
            for s in (1, -1):
                A = (L[x] + s * L[y])[np.ix_(deg0, deg0)]
                if np.linalg.matrix_rank(A) < len(deg0):
                    deg0_zd += 1
        canonical = fv == 2 ** (n - 1)
        rows.append((fv, len(deg0), alt, deg0_zd, same_zd, mixed_zd, canonical))
    return rows


res = []
O = read(3)
print("O  f | dim0 | alt | zd inside deg0 | zd same-deg | zd mixed | canonical")
for r in O:
    print("  ", r)
res.append(("G1 O: all 7 f give an alternative 4-dim deg0 with no zero divisors anywhere",
            all(r[1] == 4 and r[2] and r[3] == 0 and r[4] == 0 and r[5] == 0 for r in O)))

S = read(4)
print("S  f | dim0 | alt | zd inside deg0 | zd same-deg | zd mixed | canonical")
for r in S:
    print("  ", r)
can = [r for r in S if r[6]][0]
res.append(("G2 S canonical split: deg0 = O (alternative, no zd inside), zero divisors only mixed, 84 signed",
            can[2] and can[3] == 0 and can[4] == 0 and can[5] == 84))
alt_count = sum(r[2] for r in S)
print("S: alternative deg0 among 15:", alt_count)
res.append(("G4 S: the canonical split is the only f whose deg0 is alternative AND whose zero divisors are all mixed",
            sum(1 for r in S if r[2] and r[4] == 0) == 1 and can[2] and can[4] == 0))

Of = read(3, use_conj=False)
res.append(("F  without conjugations O acquires zero divisors (G1 must fail under this arm)",
            not all(r[3] == 0 and r[4] == 0 and r[5] == 0 for r in Of)))

for name, ok in res:
    print(("PASS " if ok else "FAIL ") + name)
print(f"TOTAL {sum(bool(ok) for _, ok in res)}/{len(res)}")
