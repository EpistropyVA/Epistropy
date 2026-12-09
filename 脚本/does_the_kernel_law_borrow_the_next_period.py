"""Non-squarefree n: does the equals-kernel law come back once valuation is split off,
with the remainder sitting in an overflow term that the next period p^(k+1) would resolve?

Setting: P = {(x, y) in (Z/p^k)^2 : x^a = y^b}. Write x = p^v u, u a unit mod p^(k-v).
x^a = p^(a v) u^a, which is 0 in Z/p^k once a v >= k (overflow).
Pre-registered:
    D1  |P| = sum_{v,w: a v = b w = s < k} |ker f_v| |ker g_w| |im f_v ∩ im g_w|  +  N_a N_b
        f_v : (Z/p^(k-v))^x -> (Z/p^(k-s))^x, u -> u^a   (group hom, law computed by formula)
        N_a = #{x : a v(x) >= k}  (overflow, all collapsed to 0)
        |P| itself by brute force over all pairs.
    X1  drop the overflow term -> FAILs somewhere
    B1  borrowing precision: the overflow mass N_a N_b / |P| at (p, k) is not monotone-free:
        report it for k and for K = k * max(a, b) restricted to the same residues mod p^k
        (lift x in Z/p^k to its least representative, test x^a = y^b mod p^K).
        Prediction: overflow share at K < share at k whenever share at k > 0.
    C1  composite n: |P(n)| = prod over prime powers |P(p^k)| (CRT), all n <= 60
"""
from math import gcd


def val(x, p, k):
    if x % (p ** k) == 0:
        return k
    v = 0
    while x % p == 0:
        x //= p
        v += 1
    return v


def units(m):
    return [u for u in range(m) if gcd(u, m) == 1] if m > 1 else [0]


def group_term(p, k, v, w, a, b, s):
    ms = p ** (k - s)
    fu = [pow(u, a, ms) for u in units(p ** (k - v))]
    gu = [pow(u, b, ms) for u in units(p ** (k - w))]
    e = 1 % ms
    return fu.count(e) * gu.count(e) * len(set(fu) & set(gu))


def brute_P(n, a, b, mod=None):
    mod = mod or n
    fx = [pow(x, a, mod) for x in range(n)]
    gy = [pow(y, b, mod) for y in range(n)]
    return sum(fx.count(t) * gy.count(t) for t in set(fx))


def predicted(p, k, a, b):
    tot = 0
    for v in range(k):
        for w in range(k):
            s = a * v
            if s == b * w and s < k:
                tot += group_term(p, k, v, w, a, b, s)
    n = p ** k
    Na = sum(1 for x in range(n) if a * val(x, p, k) >= k)
    Nb = sum(1 for y in range(n) if b * val(y, p, k) >= k)
    return tot, Na * Nb


def factor(n):
    out, p = {}, 2
    while p * p <= n:
        while n % p == 0:
            out[p] = out.get(p, 0) + 1
            n //= p
        p += 1
    if n > 1:
        out[n] = out.get(n, 0) + 1
    return out


if __name__ == "__main__":
    A = 6
    cases = [(p, k) for p in (2, 3, 5, 7) for k in range(2, 7) if p ** k <= 800]
    d1 = x1 = tot = 0
    b1_tot = b1_ok = 0
    shares = []
    for p, k in cases:
        for a in range(1, A + 1):
            for b in range(1, A + 1):
                P = brute_P(p ** k, a, b)
                g, cap = predicted(p, k, a, b)
                tot += 1
                d1 += P == g + cap
                x1 += P != g
                if cap:
                    K = k * max(a, b)
                    PK = brute_P(p ** k, a, b, mod=p ** K)
                    capK = sum(1 for x in range(p ** k) if pow(x, a, p ** K) == 0) * \
                           sum(1 for y in range(p ** k) if pow(y, b, p ** K) == 0)
                    b1_tot += 1
                    b1_ok += capK / PK < cap / P
                    if (a, b) == (2, 1):
                        shares.append((p, k, cap, P, capK, PK))
    print(f"D1 |P| = group strata + overflow   {d1}/{tot}  (p^k in {cases})")
    print(f"X1 drop overflow term   FAIL {x1}/{tot}")
    print(f"B1 borrowing p^K shrinks overflow share   {b1_ok}/{b1_tot}")
    print("   (a,b)=(2,1): p k | overflow/|P| at p^k | at p^K")
    for p, k, c, P, cK, PK in shares:
        print(f"   {p} {k} | {c}/{P} = {c/P:.3f} | {cK}/{PK} = {cK/PK:.3f}")
    c1 = c1t = 0
    for n in range(2, 61):
        fs = factor(n)
        for a in range(1, A + 1):
            for b in range(1, A + 1):
                prod = 1
                for p, e in fs.items():
                    prod *= brute_P(p ** e, a, b)
                c1t += 1
                c1 += prod == brute_P(n, a, b)
    print(f"C1 CRT product   {c1}/{c1t}")
    assert d1 == tot and x1 > 0 and c1 == c1t
