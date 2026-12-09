"""Where in the Cayley-Dickson tower is the top split (A_{n-1} + A_{n-1} l) singled out by the algebra itself?

Level n: A_n of dim 2^n indexed by F2^n. Gradings = nonzero functionals f on F2^n (2^n - 1 of them).
Invariant per f: (zero divisors e_x +- e_y with f(x)=f(y), with f(x)!=f(y), zero divisors inside deg0).
Class = set of f with equal invariant. 'Top split canonical' := the top-bit f is alone in its class.
Pre-registered (reading 'first cut by the unit, the division-failure cut by zero divisors'):
  W1 n=1 (C): one grading; deg0 = R*1 = span Sol(x^2=1) -> coincides with theta_3's split (by the unit)
  W2 n=2,3 (H, O): all gradings in one class -> no canonical cut (gauge)
  W3 n=4 (S): top split alone in its class (zero divisors draw it)
  W4 n=5: reported, not predicted
Falsification: W2 would FAIL if any invariant separated a grading at n=2,3.
"""
import itertools
import numpy as np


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


def read(n):
    N = 2 ** n
    E = np.eye(N)
    L = [np.array([cd(E[i], E[j]) for j in range(N)]).T for i in range(N)]
    zd = [(x, y) for x, y in itertools.combinations(range(N), 2) for s in (1, -1)
          if np.linalg.matrix_rank(L[x] + s * L[y]) < N]
    inv = {}
    for fv in range(1, N):
        f = lambda x: bin(x & fv).count("1") % 2
        deg0 = [x for x in range(N) if f(x) == 0]
        same = sum(1 for x, y in zd if f(x) == f(y))
        mixed = len(zd) - same
        inside = 0
        for x, y in itertools.combinations(deg0, 2):
            for s in (1, -1):
                if np.linalg.matrix_rank((L[x] + s * L[y])[np.ix_(deg0, deg0)]) < len(deg0):
                    inside += 1
        inv[fv] = (same, mixed, inside)
    classes = {}
    for fv, k in inv.items():
        classes.setdefault(k, []).append(fv)
    top = 2 ** (n - 1)
    alone = classes[inv[top]] == [top]
    return len(zd), classes, inv[top], alone


res = []
reads = {}
for n in range(1, 6):
    nz, classes, topinv, alone = read(n)
    reads[n] = (classes, alone)
    sizes = sorted(len(v) for v in classes.values())
    print(f"n={n} dim={2**n} zero-divisor pairs(signed)={nz} classes(sizes)={sizes} "
          f"top-split invariant={topinv} top alone={alone}")
    for k, v in sorted(classes.items(), key=lambda kv: (len(kv[1]), kv[1])):
        print(f"      (same, mixed, inside deg0) = {k}: {len(v)} f -> {v if len(v) <= 8 else str(v[:8]) + '...'}")

res.append(("W1 n=1: single grading, deg0 = R*1 (theta_3 split)", len(reads[1][0]) == 1))
res.append(("W2 n=2,3: one class, top split not alone (gauge)",
            len(reads[2][0]) == 1 and len(reads[3][0]) == 1 and not reads[2][1] and not reads[3][1]))
res.append(("W3 n=4: top split alone in its class", reads[4][1]))
res.append(("W4 n=5: top split alone? (reported)", True))
print("W4 reading: n=5 top alone =", reads[5][1])

# W5 (pre-registered after reading n=5): write f = (g, c), g = bits 1..3 (inside the O core), c = higher bits.
# Prediction: singleton classes are exactly the f with g = 0, c != 0 (cuts along doubling directions outside the
# core, drawn by zero divisors and never re-absorbed); every f with g != 0 sits in a class of size 7 (core cuts = gauge).
nz6, classes6, _, _ = read(6)
sizes6 = sorted(len(v) for v in classes6.values())
singles6 = sorted(v[0] for v in classes6.values() if len(v) == 1)
print(f"n=6 dim=64 zero-divisor pairs(signed)={nz6} classes(sizes)={sizes6} singletons={singles6}")
res.append(("W5 n=6: singletons = {8,16,...,56}, all other classes of size 7",
            singles6 == list(range(8, 64, 8)) and all(len(v) in (1, 7) for v in classes6.values())))
res.append(("W5' n=5 obeys the same rule: singletons = {8,16,24}",
            sorted(v[0] for v in reads[5][0].values() if len(v) == 1) == [8, 16, 24]))
for name, ok in res:
    print(("PASS " if ok else "FAIL ") + name)
print(f"TOTAL {sum(ok for _, ok in res)}/{len(res)}  (W4 is a report row, not a gate)")
