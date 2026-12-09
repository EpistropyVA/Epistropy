"""What does division borrow, and what does it drop?  Localization S^-1 R on R = Z/n.

Division by s = inverting S = {1, s, s^2, ...}. S^-1 R built by brute force:
pairs (r, t), t in S, with (r, t) ~ (r', t') iff exists u in S: u (r t' - r' t) = 0.
Pre-registered:
    L1  |S^-1 R| = |R| / |K|,  K = {r : u r = 0 for some u in S}   (S-torsion is what division drops)
    L2  S^-1 R has the size of e R for an idempotent e (division in a finite ring = landing on a 0D point),
        e = the idempotent of the class of s^m for large m (s^m stabilises in its H-class)
    L3  K = (1 - e) R  as sets
    X1  falsification: replace K by ann(s) (one step, no iteration) -> FAILs somewhere; it can only
        FAIL where n has a square factor (depth > 1)
    P0  (Z/8)[1/2] = 0
All n <= 60, all s in Z/n.
"""
import numpy as np


def localize_size(n, s):
    S = []
    t = 1 % n
    while t not in S:
        S.append(t)
        t = t * s % n
    # "exists u in S" == "u* = s^M works" for M >= every exponent in S (higher powers keep zeroing)
    ustar = pow(s, 2 * n, n) if s % n else 0
    if n == 1 or (s % n == 0 and n > 1):
        ustar = 0
    R = np.repeat(np.arange(n), len(S))
    T = np.tile(np.array(S), n)
    rel = (ustar * (np.outer(R, T) - np.outer(T, R))) % n == 0   # [i, j]: r_i t_j - r_j t_i
    # rel is an equivalence relation; classes = distinct rows
    return len({row.tobytes() for row in rel}), S


def idempotent_of(n, s):
    x = s % n
    for _ in range(2 * n):
        x = x * s % n
    # x = s^m, m large: its powers cycle in a group; its idempotent is x^ord
    y = x
    for _ in range(n + 1):
        if y * y % n == y:
            return y
        y = y * x % n
    raise RuntimeError


if __name__ == "__main__":
    tot = l1 = l2 = l3 = 0
    x1_fail_sqfree = x1_fail_nonsqfree = 0
    for n in range(2, 61):
        sqf = all(n % (p * p) for p in range(2, int(n ** 0.5) + 1))
        for s in range(n):
            size, S = localize_size(n, s)
            K = {r for r in range(n) if any(u * r % n == 0 for u in S)}
            e = idempotent_of(n, s)
            eR = {e * r % n for r in range(n)}
            oneMinusER = {(1 - e) * r % n for r in range(n)}
            ann1 = {r for r in range(n) if s * r % n == 0}
            tot += 1
            l1 += size == n // len(K)
            l2 += size == len(eR)
            l3 += K == oneMinusER
            if size != n // len(ann1):
                if sqf:
                    x1_fail_sqfree += 1
                else:
                    x1_fail_nonsqfree += 1
    print(f"L1 |S^-1 R| = |R|/|S-torsion|        {l1}/{tot}")
    print(f"L2 |S^-1 R| = |e R|, e idempotent     {l2}/{tot}")
    print(f"L3 S-torsion = (1-e) R                {l3}/{tot}")
    print(f"X1 one-step ann(s) instead: FAIL squarefree {x1_fail_sqfree} · non-squarefree {x1_fail_nonsqfree}")
    print(f"P0 |(Z/8)[1/2]| = {localize_size(8, 2)[0]}")
    assert l1 == l2 == l3 == tot and x1_fail_sqfree == 0 and x1_fail_nonsqfree > 0
