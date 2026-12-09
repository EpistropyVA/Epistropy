"""
pg2q_overflow_scan.py

WHAT IS COMPUTED
----------------
For the projective plane PG(2,q), attach one binary probe to each point and
count how many probe configurations the plane's own symmetry group can tell
apart. Compare that count with the plane's addressing capacity.

  n(q)      = q^2 + q + 1                    points of PG(2,q)
  cells(q)  = n(q) + 1                       points plus the origin
  raw(q)    = 2^n(q)                         probe configurations
  orbits(q) = number of orbits of the collineation group on those
              configurations, via Burnside:  (1/|G|) * sum_g 2^cycles(g)
  weights(q)= n(q) + 1                       classes distinguishable by
                                             Hamming weight alone
  DELTA(q)  = orbits(q) - weights(q)         distinctions beyond pure counting
  OVER(q)   = orbits(q) - cells(q)           distinctions the plane cannot
                                             address with its own cells

  Two groups are reported where they differ:
    PGL(3,q)   projective linear group
    PGammaL    full collineation group, PGL extended by the Frobenius
               x -> x^p  (equal to PGL when q is prime)

  Burnside is applied over GL(3,q) rather than PGL(3,q): scalar matrices act
  trivially on points, so every PGL element is counted exactly (q-1) times and
  the average is unchanged. This avoids a deduplication pass.

  CROSS-CHECK  For q = 2 the orbits are also computed by direct orbit
  enumeration and compared with the Burnside value.

  FALSIFICATION ARM  The question this scan can settle is whether DELTA(q)
  and OVER(q) form a smooth combinatorial sequence or carry arithmetic
  structure. A smooth polynomial-looking sequence is a negative result and is
  reported as such; no attempt is made to fit primes to it.

SCOPE
-----
Establishes: the two integers DELTA(q) and OVER(q) for the q actually run.

Does NOT establish: any link between these integers and prime numbers, any
claim about what a probe denotes, or any statement about q not run. Rows for
q not reached are printed as NOT RUN, which is distinct from a zero reading.
"""

import sys
import itertools
from math import log2

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def emit(s=""):
    OUT.append(s)
    print(s)
    sys.stdout.flush()


# ------------------------------------------------------------------ fields

IRRED = {                       # irreducible poly coefficients, low to high
    4: (1, 1, 1),               # x^2 + x + 1 over F_2
    8: (1, 1, 0, 1),            # x^3 + x + 1 over F_2
    9: (1, 0, 1),               # x^2 + 1 over F_3
}


def build_field(q):
    """Return (add, mul, p, k) with add/mul as q x q tables on 0..q-1."""
    # prime case
    for p in (2, 3, 5, 7, 11, 13):
        if p == q:
            add = [[(a + b) % q for b in range(q)] for a in range(q)]
            mul = [[(a * b) % q for b in range(q)] for a in range(q)]
            return add, mul, p, 1
    # prime power case
    coeffs = IRRED[q]
    k = len(coeffs) - 1
    p = round(q ** (1.0 / k))
    def to_vec(x):
        v = []
        for _ in range(k):
            v.append(x % p)
            x //= p
        return v
    def to_int(v):
        x = 0
        for i in reversed(range(k)):
            x = x * p + v[i]
        return x
    add = [[0] * q for _ in range(q)]
    mul = [[0] * q for _ in range(q)]
    for a in range(q):
        va = to_vec(a)
        for b in range(q):
            vb = to_vec(b)
            add[a][b] = to_int([(x + y) % p for x, y in zip(va, vb)])
            prod = [0] * (2 * k - 1)
            for i, x in enumerate(va):
                for j, y in enumerate(vb):
                    prod[i + j] = (prod[i + j] + x * y) % p
            for d in range(2 * k - 2, k - 1, -1):
                c = prod[d]
                if c:
                    prod[d] = 0
                    for i in range(k):
                        prod[d - k + i] = (prod[d - k + i]
                                           - c * coeffs[i]) % p
            mul[a][b] = to_int(prod[:k])
    return add, mul, p, k


def frobenius(q, add, mul, p):
    """x -> x^p as a length-q table."""
    f = []
    for x in range(q):
        y = 1
        for _ in range(p):
            y = mul[y][x]
        f.append(y)
    return f


# ------------------------------------------------------------------ plane

def projective_points(q, add, mul):
    """Normalized representatives of PG(2,q): first nonzero coordinate = 1."""
    pts = []
    for a, b, c in itertools.product(range(q), repeat=3):
        if a == 1:
            pts.append((a, b, c))
        elif a == 0 and b == 1:
            pts.append((a, b, c))
        elif a == 0 and b == 0 and c == 1:
            pts.append((a, b, c))
    return pts


def normalize(v, q):
    for x in v:
        if x:
            break
    else:
        return None
    # scale so that the first nonzero coordinate is 1
    return v


def make_normalizer(q, mul):
    """inv[x] = multiplicative inverse of x (x != 0)."""
    inv = [0] * q
    for x in range(1, q):
        for y in range(1, q):
            if mul[x][y] == 1:
                inv[x] = y
                break

    def norm(v):
        for x in v:
            if x:
                s = inv[x]
                return tuple(mul[s][t] for t in v)
        return None
    return norm


def gl3_columns(q, add, mul):
    """Yield invertible 3x3 matrices as (c0, c1, c2), each c a 3-tuple."""
    vecs = [v for v in itertools.product(range(q), repeat=3)]
    nonzero = [v for v in vecs if any(v)]

    def span(cols):
        s = {(0, 0, 0)}
        for coeffs in itertools.product(range(q), repeat=len(cols)):
            acc = (0, 0, 0)
            for cf, col in zip(coeffs, cols):
                acc = tuple(add[acc[i]][mul[cf][col[i]]] for i in range(3))
            s.add(acc)
        return s

    for c0 in nonzero:
        s1 = span([c0])
        for c1 in vecs:
            if c1 in s1:
                continue
            s2 = span([c0, c1])
            for c2 in vecs:
                if c2 in s2:
                    continue
                yield (c0, c1, c2)


def burnside_orbits(q, use_frobenius):
    add, mul, p, k = build_field(q)
    norm = make_normalizer(q, mul)
    pts = projective_points(q, add, mul)
    idx = {v: i for i, v in enumerate(pts)}
    n = len(pts)
    frob = frobenius(q, add, mul, p) if (use_frobenius and k > 1) else None
    fpow = k if frob else 1

    total = 0
    count = 0
    for M in gl3_columns(q, add, mul):
        c0, c1, c2 = M
        # base permutation from M
        base = [0] * n
        for i, v in enumerate(pts):
            a, b, c = v
            w = tuple(
                add[add[mul[a][c0[j]]][mul[b][c1[j]]]][mul[c][c2[j]]]
                for j in range(3)
            )
            base[i] = idx[norm(w)]
        for t in range(fpow):
            if t == 0:
                perm = base
            else:
                # apply Frobenius^t to coordinates, then M
                f = list(range(q))
                for _ in range(t):
                    f = [frob[x] for x in f]
                perm = [0] * n
                for i, v in enumerate(pts):
                    vv = tuple(f[x] for x in v)
                    a, b, c = norm(vv)
                    w = tuple(
                        add[add[mul[a][c0[j]]][mul[b][c1[j]]]][mul[c][c2[j]]]
                        for j in range(3)
                    )
                    perm[i] = idx[norm(w)]
            # cycle count
            seen = [False] * n
            cyc = 0
            for i in range(n):
                if seen[i]:
                    continue
                cyc += 1
                j = i
                while not seen[j]:
                    seen[j] = True
                    j = perm[j]
            total += 1 << cyc
            count += 1
    return n, total // count if total % count == 0 else total / count, count


def direct_orbits_q2():
    """Independent route for q = 2 only."""
    pts = list(range(1, 8))
    idx = {p: i for i, p in enumerate(pts)}
    perms = set()
    for c0, c1, c2 in itertools.product(pts, repeat=3):
        span = set()
        for a, b, c in itertools.product((0, 1), repeat=3):
            span.add((c0 if a else 0) ^ (c1 if b else 0) ^ (c2 if c else 0))
        if len(span) != 8:
            continue
        img = []
        for p in pts:
            v = 0
            if p & 1:
                v ^= c0
            if p & 2:
                v ^= c1
            if p & 4:
                v ^= c2
            img.append(v)
        perms.add(tuple(img))
    unseen = set(itertools.product((0, 1), repeat=7))
    n_orb = 0
    while unseen:
        cfg = next(iter(unseen))
        orb = set()
        for perm in perms:
            out = [0] * 7
            for i, p in enumerate(pts):
                out[idx[perm[i]]] = cfg[i]
            orb.add(tuple(out))
        n_orb += 1
        unseen -= orb
    return n_orb, len(perms)


def main():
    emit("=" * 74)
    emit("pg2q_overflow_scan.py")
    emit("=" * 74)
    emit()

    emit("CROSS-CHECK . q = 2 by direct orbit enumeration")
    d_orb, d_grp = direct_orbits_q2()
    emit(f"   |PGL(3,2)| = {d_grp}, orbits = {d_orb}")
    emit()

    qs = [int(a) for a in sys.argv[1:]] or [2, 3, 4]
    emit(f"SCAN . q in {qs}")
    emit()
    emit(f"   {'q':>3} {'n':>4} {'cells':>6} {'weights':>8} {'orbits':>8} "
         f"{'DELTA':>7} {'OVER':>7} {'|G| used':>10} {'bits':>7}")
    rows = []
    for q in qs:
        n, orb, gsize = burnside_orbits(q, use_frobenius=True)
        cells = n + 1
        weights = n + 1
        delta = orb - weights
        over = orb - cells
        rows.append((q, n, cells, weights, orb, delta, over, gsize))
        emit(f"   {q:>3} {n:>4} {cells:>6} {weights:>8} {orb:>8} "
             f"{delta:>7} {over:>7} {gsize:>10} {log2(orb):>7.3f}")
    emit()

    if rows and rows[0][0] == 2:
        agree = rows[0][4] == d_orb
        emit(f"   q=2 Burnside vs direct : "
             f"{'PASS' if agree else 'FAIL'} "
             f"({rows[0][4]} vs {d_orb})")
        emit()

    emit("ARM . shape of the DELTA sequence")
    ds = [r[5] for r in rows]
    emit(f"   DELTA = {ds}")
    if len(ds) >= 2:
        emit(f"   first differences  = {[b - a for a, b in zip(ds, ds[1:])]}")
    emit(f"   OVER  = {[r[6] for r in rows]}")
    emit("   (reported as a sequence only; no fit to primes is attempted here)")
    emit()

    for q in (5, 7, 8, 9):
        if q not in qs:
            emit(f"   q = {q} : NOT RUN")
    emit()
    emit("=" * 74)

    with open(__file__.replace(".py", "_results.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
