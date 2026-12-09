"""The equals-kernel law fails on (Z/n, x). Is it lost, or moved onto the 0D points (idempotents)?

Unstratified law (fails, see does_the_equals_kernel_need_division_results.txt):
    |P| = |f^-1(1)| |g^-1(1)| |im f ∩ im g|,    P = {(x, y) : x^a = y^b mod n}
Stratified law: cut Z/n by gcd(x, n) into classes C_d; if each C_d is a group with
idempotent e_d and the power maps keep C_d, then
    |P| = sum_d |f^-1(e_d) ∩ C_d| |g^-1(e_d) ∩ C_d| |f(C_d) ∩ g(C_d)|
Pre-registered:
    S1  squarefree n: stratified law holds for all a, b
    S2  non-squarefree n: stratified law FAILs somewhere (nilpotents cross classes)
    S3  squarefree n: number of idempotents = 2^omega(n) (one S^0 {0,1} per prime)
    X1  falsification: squarefree composite n, unstratified law FAILs somewhere
"""
from math import gcd


def squarefree(n):
    return all(n % (p * p) for p in range(2, int(n ** 0.5) + 1))


def omega(n):
    k, p = 0, 2
    while p * p <= n:
        if n % p == 0:
            k += 1
            while n % p == 0:
                n //= p
        p += 1
    return k + (n > 1)


def stratified_holds(n, a, b):
    xs = range(n)
    P = sum(1 for x in xs for y in xs if pow(x, a, n) == pow(y, b, n))
    classes = {}
    for x in xs:
        classes.setdefault(gcd(x, n), []).append(x)
    total = 0
    for d, C in classes.items():
        Cs = set(C)
        idem = [x for x in C if x * x % n == x]
        if len(idem) != 1:
            return False
        e = idem[0]
        fC = [pow(x, a, n) for x in C]
        gC = [pow(y, b, n) for y in C]
        if not (set(fC) <= Cs and set(gC) <= Cs):
            return False
        total += fC.count(e) * gC.count(e) * len(set(fC) & set(gC))
    return total == P


def unstratified_holds(n, a, b):
    xs = range(n)
    fx = [pow(x, a, n) for x in xs]
    gy = [pow(y, b, n) for y in xs]
    P = sum(fx.count(v) * gy.count(v) for v in set(fx))
    return P == fx.count(1) * gy.count(1) * len(set(fx) & set(gy))


if __name__ == "__main__":
    N, A = 60, 6
    s1 = [0, 0]; s2_fail_n = []; s3 = [0, 0]; x1_fail = 0
    for n in range(2, N + 1):
        sf = squarefree(n)
        hs = [stratified_holds(n, a, b) for a in range(1, A + 1) for b in range(1, A + 1)]
        if sf:
            s1[0] += sum(hs); s1[1] += len(hs)
            s3[1] += 1
            s3[0] += sum(1 for x in range(n) if x * x % n == x) == 2 ** omega(n)
            if omega(n) >= 2:
                x1_fail += sum(not unstratified_holds(n, a, b)
                               for a in range(1, A + 1) for b in range(1, A + 1))
        elif not all(hs):
            s2_fail_n.append(n)
    nsf = [n for n in range(2, N + 1) if not squarefree(n)]
    print(f"S1 squarefree n<={N}: stratified law {s1[0]}/{s1[1]}")
    print(f"S2 non-squarefree n: stratified law FAILs at {len(s2_fail_n)}/{len(nsf)} n  first {s2_fail_n[:8]}")
    print(f"S3 squarefree n: #idempotents = 2^omega  {s3[0]}/{s3[1]}")
    print(f"X1 squarefree composite n: unstratified law FAIL count {x1_fail}")
    assert s1[0] == s1[1] and s2_fail_n and s3[0] == s3[1] and x1_fail > 0
