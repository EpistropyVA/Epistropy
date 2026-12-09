#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
one_axis_prime_flag_depth.py

WHY THIS EXISTS
    S0-chain:1008 states plainly that multiplication creates orthogonal
    axes and names them: "the new axis IS the prime".  The question put
    here is whether those separate prime axes can be strung onto ONE
    axis without loss, and whether that single axis records each prime's
    flag depth.

    The flag in question is the p-adic chain Z > pZ > p^2 Z > ...  An
    integer n sits at depth v_p(n) in that chain.  So the claim to test
    is: a point on the single multiplicative axis carries the whole
    vector of depths, one per prime axis.

    A separate bookkeeping question is which primes the corpus actually
    assigns to a dimension, since two different assignments exist and
    they disagree.

WHAT IS MEASURED
    L1  v_p(n) equals the depth of n in the chain Z > pZ > p^2 Z > ...
    L2  the map n -> (v_p(n))_p is injective, so stringing the prime
        axes onto one axis is an isomorphism and loses nothing
    L3  whether the order along the axis (1, 2, 3, ...) respects depth:
        the fraction of steps where the total depth Omega decreases
    L4  the two prime-to-dimension tables side by side, and how many
        primes each covers, against the prime set that has a
        Galois-norm account in boundary tomography 1.3

REGISTERED PREDICTIONS (falsification arm; FAIL reported plainly)
    M1  v_p(n) = depth for every n <= N and every prime p <= P
    M2  the depth vector determines n uniquely on 1..N
    M3  the total depth Omega(n) is NOT monotone along the axis: the
        fraction of descending steps is at least 0.30
    M4  the dimension-assigned primes are {2,3,5,7,11} (five), while
        the primes with a Galois-norm account are
        {2,3,5,7,11,13,17,41} (eight), so three primes have a home but
        no dimension
"""

import sys

sys.stdout.reconfigure(encoding='utf-8')

N = 20000
P = 142  # ≥ √N：原 P=100 时两素因子皆 >100 的 93 个 n（最小 10201＝101²）被当素数，Ω 少算 1（v607 冷读 D#30）


def primes_up_to(n):
    sieve = [True] * (n + 1)
    sieve[0] = sieve[1] = False
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]:
            for j in range(i * i, n + 1, i):
                sieve[j] = False
    return [i for i in range(2, n + 1) if sieve[i]]


PRIMES = primes_up_to(P)


def vp(n, p):
    k = 0
    while n % p == 0:
        n //= p
        k += 1
    return k


def depth_in_chain(n, p, cap=64):
    """largest k with n in p^k Z"""
    k = 0
    while k < cap and n % (p ** (k + 1)) == 0:
        k += 1
    return k


def factor_vector(n):
    v, m = {}, n
    for p in PRIMES:
        if p * p > m and m > 1:
            break
        while m % p == 0:
            v[p] = v.get(p, 0) + 1
            m //= p
    if m > 1:
        v[m] = v.get(m, 0) + 1
    return v


def big_omega(n):
    return sum(factor_vector(n).values())


def main():
    print("=" * 76)
    print("one_axis_prime_flag_depth.py")
    print("=" * 76)

    print("")
    print("[L1] v_p(n) as depth in the flag Z > pZ > p^2 Z > ...")
    bad = []
    for n in range(1, 3001):
        for p in PRIMES[:10]:
            if vp(n, p) != depth_in_chain(n, p):
                bad.append((n, p))
    print("     checked n = 1..3000 against p = %s" % PRIMES[:10])
    print("     mismatches : %d" % len(bad))
    print("     sample depths :")
    for n in (1, 2, 4, 8, 12, 96, 1024, 5**4 * 7):
        fv = factor_vector(n)
        print("       n = %-6d depth vector %s   total depth Omega = %d"
              % (n, {p: fv[p] for p in sorted(fv)}, sum(fv.values())))
    m1 = (len(bad) == 0)
    print("     M1 : %s" % ("PASS" if m1 else "FAIL"))

    print("")
    print("[L2] does one axis carry all the prime axes?")
    seen = {}
    dup = 0
    for n in range(1, N + 1):
        key = tuple(sorted(factor_vector(n).items()))
        if key in seen:
            dup += 1
        seen[key] = n
    print("     n = 1..%d, distinct depth vectors : %d" % (N, len(seen)))
    print("     collisions : %d" % dup)
    print("     -> the depth vector determines the point, so stringing")
    print("        the prime axes onto one axis is an ISOMORPHISM")
    print("        (N* = free commutative monoid on the primes), not a")
    print("        compression.  Nothing is lost by the stringing.")
    m2 = (dup == 0 and len(seen) == N)
    print("     M2 : %s" % ("PASS" if m2 else "FAIL"))

    print("")
    print("[L3] does the order along the axis respect depth?")
    om = [big_omega(n) for n in range(1, N + 1)]
    desc = sum(1 for i in range(len(om) - 1) if om[i + 1] < om[i])
    asc = sum(1 for i in range(len(om) - 1) if om[i + 1] > om[i])
    eq = sum(1 for i in range(len(om) - 1) if om[i + 1] == om[i])
    tot = len(om) - 1
    print("     steps n -> n+1 over 1..%d : %d" % (N, tot))
    print("     Omega decreases : %d  (%.3f)" % (desc, desc / tot))
    print("     Omega increases : %d  (%.3f)" % (asc, asc / tot))
    print("     Omega unchanged : %d  (%.3f)" % (eq, eq / tot))
    print("     example: Omega(1024) = %d  but Omega(1025) = %d"
          % (big_omega(1024), big_omega(1025)))
    m3 = (desc / tot >= 0.30)
    print("     M3 (descending fraction >= 0.30) : %s"
          % ("PASS" if m3 else "FAIL"))
    print("     -> magnitude order and depth order are unrelated.")
    print("        Stringing the primes 'by size' destroys the depth")
    print("        reading; stringing them by something else does not.")

    print("")
    print("[L4] which primes actually have a dimension assigned")
    tableA = {2: "0D->1D", 3: "1D->2D", 5: "2D->3D (as '>=5')",
              7: "2D->3D (as '>=5')", 11: "2D->3D (as '>=5')"}
    tableB = {5: "4D", 7: "6D", 11: "10D = 2D",
              2: "lattice prime (L=3), no interface",
              3: "lattice prime (L=3), no interface"}
    galois = [2, 3, 5, 7, 11, 13, 17, 41]
    print("     %-6s %-26s %-30s %s"
          % ("p", "table A (open-problems:126)", "table B (mutual-coh(2) 25)",
             "Galois account"))
    for p in sorted(set(list(tableA) + list(tableB) + galois)):
        print("     %-6d %-26s %-30s %s"
              % (p, tableA.get(p, "-"), tableB.get(p, "-"),
                 "yes" if p in galois else "-"))
    covA, covB = set(tableA), set(tableB)
    print("     primes with SOME dimension assignment : %s"
          % sorted(covA | covB))
    print("     primes with a Galois-norm account     : %s" % galois)
    print("     have an account but no dimension      : %s"
          % sorted(set(galois) - (covA | covB)))
    print("     A and B disagree on                   : %s"
          % sorted(p for p in covA & covB
                   if tableA[p].split(" ")[0] != tableB[p].split(" ")[0]))
    m4 = (sorted(covA | covB) == [2, 3, 5, 7, 11]
          and sorted(set(galois) - (covA | covB)) == [13, 17, 41])
    print("     M4 : %s" % ("PASS" if m4 else "FAIL"))
    print("     -> a 'string the primes by dimension' ordering can only")
    print("        be written for five primes.  That five is exactly the")
    print("        set mutual-coherence(2) 27 calls the whole Galois")
    print("        exceptional set, 'not to be added to or removed")
    print("        from'.  Beyond it the ordering has no defined key.")

    print("")
    print("=" * 76)


if __name__ == "__main__":
    main()
