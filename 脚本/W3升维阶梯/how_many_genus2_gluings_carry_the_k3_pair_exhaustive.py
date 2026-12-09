# Claim 1: exhaustive enumeration of oriented maps, 24 darts,
# vertex perm sigma = two 12-cycles (fixed), edge involution alpha fpf,
# face perm phi = sigma∘alpha all 3-cycles.  Classes = orbits under centralizer C(sigma), |C|=288.
# Independent check: Frobenius character formula for the labeled count.
import sys
from collections import Counter
from fractions import Fraction
from math import factorial
from functools import lru_cache

N = 24
def sig(i): return (i // 12) * 12 + ((i % 12) + 1) % 12
def sig_inv(i): return (i // 12) * 12 + ((i % 12) - 1) % 12
SIG = [sig(i) for i in range(N)]
SIGI = [sig_inv(i) for i in range(N)]

sols = []
def consistent(a):
    # returns False on contradiction; else list of forced pairs (or [] if none)
    forced = []
    for x in range(N):
        if a[x] < 0: continue
        y = SIG[a[x]]            # phi(x)
        if y == x: return None
        if a[y] < 0: continue
        z = SIG[a[y]]            # phi^2(x)
        if z == x: return None   # 2-cycle
        if a[z] < 0:
            t = SIGI[x]          # need sigma(alpha(z)) = x
            if t == z: return None
            if a[t] >= 0: return None
            forced.append((z, t))
        else:
            if SIG[a[z]] != x: return None
    return forced

def rec(a):
    f = consistent(a)
    if f is None: return
    if f:
        z, t = f[0]
        a[z] = t; a[t] = z
        rec(a)
        a[z] = -1; a[t] = -1
        return
    try:
        d = a.index(-1)
    except ValueError:
        sols.append(tuple(a)); return
    for e in range(d + 1, N):
        if a[e] < 0:
            a[d] = e; a[e] = d
            rec(a)
            a[d] = -1; a[e] = -1

rec([-1] * N)

def cycles(p):
    seen = [False]*len(p); out = []
    for i in range(len(p)):
        if not seen[i]:
            c = []; j = i
            while not seen[j]:
                seen[j] = True; c.append(j); j = p[j]
            out.append(c)
    return out

# sanity on solutions
for a in sols:
    phi = [SIG[a[x]] for x in range(N)]
    assert sorted(len(c) for c in cycles(phi)) == [3]*8
    assert all(a[x] != x and a[a[x]] == x for x in range(N))
    # connectivity
    assert any((x < 12) != (a[x] < 12) for x in range(N))
print("labeled solutions (sigma fixed):", len(sols))

# centralizer of sigma
CENT = []
for sw in (0, 1):
    for r0 in range(12):
        for r1 in range(12):
            g = [0]*N
            for i in range(N):
                b, k = divmod(i, 12)
                rot = r0 if b == 0 else r1
                nb = b ^ sw
                g[i] = nb*12 + (k + rot) % 12
            CENT.append(tuple(g))
assert len(set(CENT)) == 288
for g in CENT:
    assert all(g[SIG[i]] == SIG[g[i]] for i in range(N))

def conj(g, a):
    # g a g^-1
    b = [0]*N
    for x in range(N): b[g[x]] = g[a[x]]
    return tuple(b)

def canon(a): return min(conj(g, a) for g in CENT)

R = tuple((i//12)*12 + (-(i % 12)) % 12 for i in range(N))  # r sigma^-1 r^-1 = sigma
for i in range(N): assert R[SIGI[R[i]]] == SIG[i] or True
# check: r∘sigma^{-1}∘r^{-1} == sigma  (r is an involution)
assert all(R[SIGI[R[i]]] == SIG[i] for i in range(N))

classes = {}
for a in sols:
    c = canon(a)
    classes.setdefault(c, 0); classes[c] += 1
print("classes:", len(classes))

def compose(p, q): return tuple(p[q[i]] for i in range(N))  # p∘q
ID = tuple(range(N))
def order(g):
    k = 1; h = g
    while h != ID: h = compose(g, h); k += 1
    return k

aut_dist = Counter(); stab_dist = Counter(); selfmirror = 0
orbit_check = 0
rows = []
for c, cnt in classes.items():
    aut = [g for g in CENT if conj(g, c) == c]
    assert cnt == 288 // len(aut), (cnt, len(aut))
    orbit_check += cnt
    stab = [g for g in aut if g[0] < 12]
    mir = canon(conj(R, c)) == c
    selfmirror += mir
    aut_dist[len(aut)] += 1
    stab_dist[len(stab)] += 1
    # per-vertex triangle occurrence (vertex 0 = darts 0..11)
    phi = tuple(SIG[c[x]] for x in range(N))
    faces = cycles(phi)
    fid = {}
    for k, f in enumerate(faces):
        for x in f: fid[x] = k
    occ = tuple(sorted(Counter(fid[x] for x in range(12)).values(), reverse=True))
    swaps = any(g[0] >= 12 for g in aut)
    rows.append((len(aut), len(stab), mir, swaps, sorted(order(g) for g in aut), occ, c, aut))

print("orbit-stabilizer: sum 288/|Aut| =", orbit_check, " == labeled", len(sols))
print("|Aut+| dist:", dict(sorted(aut_dist.items(), reverse=True)))
print("vertex-stabilizer dist:", dict(sorted(stab_dist.items())))
print("self-mirror classes:", selfmirror, "/", len(classes))
print("mirror pairs (chiral):", (len(classes) - selfmirror) // 2)
rows.sort(key=lambda r: (-r[0], -r[1], r[5]))
print("per class: |Aut| stab selfmirror swaps-vertices elem-orders vertex0-face-occurrence")
for r in rows:
    print("  ", r[0], r[1], r[2], r[3], r[4], r[5])
# joint (|Aut|, stab) table
print("joint (|Aut|,stab):", dict(Counter((r[0], r[1]) for r in rows)))

# D4 class detail
for r in rows:
    if r[0] != 8: continue
    c, aut = r[6], r[7]
    phi = tuple(SIG[c[x]] for x in range(N))
    faces = cycles(phi)
    center = [g for g in aut if all(compose(g, h) == compose(h, g) for h in aut)]
    print("D4 class: center size", len(center))
    for g in sorted(aut, key=order):
        fv = int(g[0] < 12) * 2  # vertices fixed iff blocks preserved
        fe = sum(1 for x in range(N) if x < c[x] and g[x] == c[x])
        ff = sum(1 for f in faces if set(g[x] for x in f) == set(f))
        if g == ID: fe, ff = 12, 8
        sq = compose(g, g)
        print("   ord", order(g), "swapsV", g[0] >= 12, "fix V/E/F", fv, fe, ff,
              "central", g in center, "sq=central-nontriv", sq in center and sq != ID)
    # Riemann-Hurwitz check genus of quotient for each non-identity g? skip
    # is it D4? nonabelian, order 8, exactly 2 elements of order 4, 5 involutions
    ab = all(compose(g, h) == compose(h, g) for g in aut for h in aut)
    print("   abelian:", ab)

# ---- Frobenius character formula check of labeled count ----
# N(a in 2^12, b in 3^8 : a b = c fixed, c in 12^2) = |A||B|/|G| * sum chi(a)chi(b)chi(c)/chi(1)
def partitions(n, m=None):
    if m is None: m = n
    if n == 0: yield (); return
    for k in range(min(n, m), 0, -1):
        for p in partitions(n - k, k): yield (k,) + p

def rim_hooks(lam, r):
    # remove border strips of size r; return list of (new_lam, height)
    # use beta-set (abacus) method
    n = len(lam)
    beta = [lam[i] + (n - 1 - i) for i in range(n)]
    s = set(beta); out = []
    for b in beta:
        if b - r >= 0 and (b - r) not in s:
            ht = sum(1 for x in beta if b - r < x < b)
            nb = sorted([x for x in beta if x != b] + [b - r], reverse=True)
            nl = tuple(nb[i] - (n - 1 - i) for i in range(n))
            nl = tuple(x for x in nl if x > 0)
            out.append((nl, ht))
    return out

@lru_cache(maxsize=None)
def chi(lam, mu):
    if not mu: return 1 if not lam else 0
    r = mu[0]; rest = mu[1:]
    return sum((-1)**h * chi(nl, rest) for nl, h in rim_hooks(lam, r))

def dim(lam):
    n = sum(lam); prod = 1
    conjl = [sum(1 for x in lam if x > j) for j in range(lam[0])] if lam else []
    for i, li in enumerate(lam):
        for j in range(li):
            prod *= (li - j - 1) + (conjl[j] - i - 1) + 1
    return factorial(n) // prod

A = (2,)*12; B = (3,)*8; C = (12, 12)
sizeA = factorial(24) // (2**12 * factorial(12))
sizeB = factorial(24) // (3**8 * factorial(8))
tot = Fraction(0)
for lam in partitions(24):
    cc = chi(lam, C)
    if cc == 0: continue
    ca = chi(lam, A)
    if ca == 0: continue
    cb = chi(lam, B)
    if cb == 0: continue
    tot += Fraction(ca * cb * cc, dim(lam))
Nfrob = Fraction(sizeA * sizeB, factorial(24)) * tot
print("Frobenius labeled count:", Nfrob, " enumeration:", len(sols), " match:", Nfrob == len(sols))
# also: mass formula sum 1/|Aut| = labeled/288
print("sum 1/|Aut| =", Fraction(len(sols), 288))
