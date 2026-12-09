"""Which regular n-simplices admit rational coordinates in their own dimension (Q^n)?

Object: edge vectors from one vertex have Gram t*M_n, M_n = A_n root Gram (2 on diag, 1 off), t = edge^2/2.
Embeddable in Q^n  <=>  exists rational t>0 with t*M_n  ~_Q  I_n  (Hasse-Minkowski: same disc mod squares,
same Hasse invariant at every prime; both positive definite).
Diagonalisation: leading minors of M_n are k+1 ⟹ M_n ~ <(k+1)/k> ~ <k(k+1)> (mod squares), k=1..n.

Arms
  A1  Hasse-Minkowski, Hilbert symbols at every relevant prime, t over squarefree candidates
  A2  Schoenberg's criterion as recalled (n even: n+1 square; n≡3 mod 4: always; n≡1 mod 4: n+1 sum of two squares)
  A3  explicit integer witnesses for n=1,3,7 from Sylvester-Hadamard rows (drop first column)
Pre-registered FAIL cells for A1: n=2 (equilateral triangle) and n=4 must come out NOT embeddable.
Side read-out: disc(A_n) = det M_n = n+1 and |A_n*/A_n| = n+1 — the affine centroid denominator.
"""
from fractions import Fraction
from itertools import combinations, product
from math import isqrt


def primes_upto(m):
    return [p for p in range(2, m + 1) if all(p % q for q in range(2, isqrt(p) + 1))]


def vp(x, p):
    x = abs(x)
    k = 0
    while x % p == 0:
        x //= p
        k += 1
    return k, x


def hilbert(a, b, p):
    """Hilbert symbol (a,b)_p for nonzero integers a,b."""
    al, u = vp(a, p)
    be, v = vp(b, p)
    u *= 1 if a > 0 else -1
    v *= 1 if b > 0 else -1
    if p == 2:
        eps = lambda x: ((x - 1) // 2) % 2
        om = lambda x: ((x * x - 1) // 8) % 2
        e = (eps(u) * eps(v) + al * om(v) + be * om(u)) % 2
        return -1 if e else 1
    leg = lambda x: 1 if pow(x % p, (p - 1) // 2, p) == 1 else -1
    s = (-1) ** ((al * be * ((p - 1) // 2)) % 2)
    return s * (leg(u) ** be) * (leg(v) ** al)


def sqfree(x):
    s = 1 if x > 0 else -1
    x = abs(x)
    r = 1
    p = 2
    while p * p <= x:
        if x % p == 0:
            k, x = vp(x, p)
            if k % 2:
                r *= p
        p += 1
    return s * r * x


def hasse(diag, p):
    h = 1
    for i, j in combinations(range(len(diag)), 2):
        h *= hilbert(diag[i], diag[j], p)
    return h


def equivalent_to_identity(diag, primes):
    # disc square, Hasse = 1 at every prime (identity form has all Hasse 1); real place: positive definite
    d = 1
    for a in diag:
        d *= a
    if sqfree(d) != 1:
        return False
    return all(hasse(diag, p) == 1 for p in primes)


def a1_embeddable(n):
    base = [k * (k + 1) for k in range(1, n + 1)]
    ps = primes_upto(max(2 * (n + 1), 3))
    cands = [1]
    for r in range(1, len(ps) + 1):
        for c in combinations(ps, r):
            v = 1
            for q in c:
                v *= q
            cands.append(v)
    for t in cands:
        diag = [sqfree(t * a) for a in base]
        if equivalent_to_identity(diag, ps):
            return True, t
    return False, None


def is_square(x):
    return isqrt(x) ** 2 == x


def sum_two_squares(x):
    return any(is_square(x - a * a) for a in range(isqrt(x) + 1))


def a2_schoenberg(n):
    if n % 2 == 0:
        return is_square(n + 1)
    if n % 4 == 3:
        return True
    return sum_two_squares(n + 1)


def hadamard(k):
    H = [[1]]
    for _ in range(k):
        H = [r + r for r in H] + [r + [-x for x in r] for r in H]
    return H


def a3_witness(n):
    k = (n + 1).bit_length() - 1
    assert 2 ** k == n + 1
    pts = [row[1:] for row in hadamard(k)]
    d = {sum((a - b) ** 2 for a, b in zip(P, Q)) for P, Q in combinations(pts, 2)}
    return len(pts) == n + 1 and len(pts[0]) == n and len(d) == 1, d


N = 12
rows = []
agree = 0
for n in range(1, N + 1):
    e1, t = a1_embeddable(n)
    e2 = a2_schoenberg(n)
    agree += (e1 == e2)
    rows.append((n, e1, t, e2))
    print(f"n={n:<3} A1(Hasse)={'yes' if e1 else 'no ':<3} t={t}  A2(Schoenberg)={'yes' if e2 else 'no'}  "
          f"disc(A_n)=n+1={n+1}{'  square' if is_square(n+1) else ''}")

gates = []
gates.append(("FAIL-cell n=2 not embeddable", rows[1][1] is False))
gates.append(("FAIL-cell n=4 not embeddable", rows[3][1] is False))
gates.append((f"A1 == A2 on n=1..{N}", agree == N))
for n in (1, 3, 7):
    ok, d = a3_witness(n)
    gates.append((f"A3 Hadamard witness n={n} (edge^2 {d})", ok and rows[n - 1][1]))
# side: det M_n = n+1 (exact)
def det(M):
    M = [[Fraction(x) for x in r] for r in M]
    n = len(M); D = Fraction(1)
    for i in range(n):
        piv = next(r for r in range(i, n) if M[r][i] != 0)
        if piv != i:
            M[i], M[piv] = M[piv], M[i]; D = -D
        D *= M[i][i]
        for r in range(i + 1, n):
            f = M[r][i] / M[i][i]
            M[r] = [a - f * b for a, b in zip(M[r], M[i])]
    return D
gates.append(("det M_n = n+1, n=1..12", all(det([[2 if i == j else 1 for j in range(n)] for i in range(n)]) == n + 1
                                            for n in range(1, 13))))
for g, ok in gates:
    print(("PASS " if ok else "FAIL ") + g)
print(f"TOTAL {sum(ok for _, ok in gates)}/{len(gates)}")
