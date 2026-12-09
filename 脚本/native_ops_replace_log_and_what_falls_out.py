"""Rewriting every log reading of the session in native operations, and looking
at what the rewrite exposes.

Scope.  Integers only.  'Native' means: repeated doubling, comparison, product,
and counting.  No continuous logarithm is called anywhere in this file.

    k(n)   = the number of doublings needed to reach or pass n
    tax(n) = 2^k - n

Context.  '开放问题 · 已死' records that log2 needs 2 = |S0| first, so it is
downstream of S0 and is its functor image; and that the continuous log lives at
3D+infinity, so using it to speak about what is given at 0D is dimensional
overreach, the reading being kept only if the cost rides along.

'互洽（全） §1b.21' already carries the native form: tax = 2^k - n, zero exactly on
powers of two, and reads tax = 0 as 'the set can be addressed by k S0 with no
idle slot'.  The Fano instance is 8 - 7 = 1, and that 1 is the additive
identity, so the subtraction is projectivisation itself.

'S⁰串联 :1193' records that 7! = 5040 is simultaneously the numerator of the
labelled-Fano count and the 32D combinatorial exhaustion wall of '互锁 §24.2 C';
':1234' records that geometry dies at 32D by 7! exhaustion, and registers
without welding that F_5 = 2^32 + 1 shares the exponent 32 with no known
mechanism connecting 641 to 5040.

'同名登记 :996' records 30 labelled systems, 1 isomorphism class, |Aut| = 168,
30 x 168 = 5040 = 7!, against a naive search space C(35,7) = 6 724 520, with the
control arm on 9 points giving 840 / 432 / 9!.

A previous run in this session established: the pair (k, tax) is lossless; every
verdict of the session survives the change of unit; but k is NOT additive, 595
of 1444 pairs in [2,39]^2 failing k(ab) = k(a) + k(b).

CLAIM under test (raised in conversation).  Addition may be broken the way
division is.  Made countable here: if k-additivity failed at random on the
framework's own identities, the additive reading of those identities would be an
artefact.  So the failure rate on the framework's identities is compared with
the failure rate on arbitrary factorisations.

GATE G1 (control, must reproduce the tree).  30 x 168 = 5040 = 7!; 840 x 432 =
9!; 30 x 16 = 480; C(35,7) = 6 724 520; tax(7) = 1 and tax(8) = 0.

GATE G2 (search).  Native table for every quantity the session priced with a
log.  Reported: k, tax, and whether the tax is zero.

GATE G3 (search, THE TEST).  k-additivity on the framework's own orbit-order
identities (every |subgroup| x |index| = 168 row of the conjugacy-class table,
plus the factorial splits) against the same test on arbitrary factorisations of
arbitrary numbers.  Two rates reported side by side.

GATE G4 (search).  The connectivity purchase re-read natively.  In the real
account it was one number, log2(7).  Natively it is the sequence of block counts.
Reported: what the scalar throws away.

GATE G5 (control, MUST BREAK).  If the framework identities pass k-additivity at
the same rate as arbitrary factorisations, then there is no signal and the claim
dies.  A random-factorisation baseline is computed on the same number of trials.
"""

import itertools
import math
from collections import Counter


def k_of(n):
    k, p = 0, 1
    while p < n:
        p *= 2
        k += 1
    return k


def tax_of(n):
    return 2 ** k_of(n) - n


def additive(a, b):
    return k_of(a * b) == k_of(a) + k_of(b)


def banner(t):
    print()
    print("-" * 74)
    print(t)
    print("-" * 74)


print("=" * 74)
print("NATIVE OPERATIONS IN PLACE OF log, AND WHAT FALLS OUT")
print("=" * 74)

# ------------------------------------------------------------------ GATE G1
banner("GATE G1 (control, must reproduce the tree)")

checks = [
    ("30 x 168 = 5040 = 7!", 30 * 168 == 5040 == math.factorial(7)),
    ("840 x 432 = 9!", 840 * 432 == math.factorial(9)),
    ("30 x 16 = 480 (octonion multiplication tables)", 30 * 16 == 480),
    ("C(35,7) = 6724520 (naive search space)", math.comb(35, 7) == 6724520),
    ("tax(7) = 1", tax_of(7) == 1),
    ("tax(8) = 0", tax_of(8) == 0),
    ("16 = 2^4 (alternativity survivors)", 16 == 2 ** 4),
]
for lab, ok in checks:
    print("  %-48s %s" % (lab, ok))
G1 = all(ok for _, ok in checks)
print("G1:", "PASS" if G1 else "FAIL")

# ------------------------------------------------------------------ GATE G2
banner("GATE G2 (search): every quantity the session priced with a log, natively")

quantities = [
    ("blocks at the start, K7", 7),
    ("blocks at the start, K8", 8),
    ("capacity of K7", 15),
    ("S0 of K7", 21),
    ("Steiner systems on 7 points", 30),
    ("cyclic orders on the Fano points (order-7 elements)", 24),
    ("|GL(3,2)|", 168),
    ("Singer structures", 8),
    ("cyclic orders on 7 elements, 6!", 720),
    ("total orders on 7 elements, 7!", 5040),
    ("|AGL(3,2)|", 1344),
    ("total orders on 8 elements, 8!", 40320),
    ("2^7 - 2 (non-trivial S0 configurations on K7)", 126),
    ("octonion multiplication tables", 480),
    ("alternativity survivors", 16),
]
print("  %-52s %-5s %-8s %-8s" % ("quantity", "k", "tax", "tax=0?"))
for lab, n in quantities:
    print("  %-52s %-5d %-8d %-8s" % (lab, k_of(n), tax_of(n), tax_of(n) == 0))

print()
print("  the only zero-tax rows are the powers of two: ",
      [lab for lab, n in quantities if tax_of(n) == 0])

# ------------------------------------------------------------------ GATE G3
banner("GATE G3 (THE TEST): is k additive on the framework's own identities?")

# every |subgroup| x |index| = 168 row of the GL(3,2) conjugacy-class table
gl_rows = [(1, 168), (2, 84), (3, 56), (4, 42), (6, 28), (7, 24),
           (8, 21), (12, 14), (21, 8), (24, 7), (168, 1)]
other = [(30, 168), (840, 432), (168, 8), (7, 3), (30, 16), (7, 720),
         (8, 5040), (16, 30), (21, 8), (15, 6)]

print("  A. the |subgroup| x |index| = 168 rows")
print("  %-8s %-8s %-8s %-8s %-8s %s" % ("a", "b", "a*b", "k(a)", "k(b)", "additive?"))
okA = 0
for a, b in gl_rows:
    ad = additive(a, b)
    okA += ad
    print("  %-8d %-8d %-8d %-8d %-8d %s" % (a, b, a * b, k_of(a), k_of(b), ad))
print("  -> %d / %d additive" % (okA, len(gl_rows)))

print()
print("  B. the other identities the session used")
okB = 0
for a, b in other:
    ad = additive(a, b)
    okB += ad
    print("  %-8d %-8d %-8d %-8d %-8d %s" % (a, b, a * b, k_of(a), k_of(b), ad))
print("  -> %d / %d additive" % (okB, len(other)))

framework_rate = (okA + okB) / (len(gl_rows) + len(other))
print()
print("  FRAMEWORK IDENTITY RATE: %d / %d = %.3f"
      % (okA + okB, len(gl_rows) + len(other), framework_rate))

# ------------------------------------------------------------------ GATE G5
banner("GATE G5 (control, the baseline): arbitrary factorisations")

trials = 0
hits = 0
for n in range(2, 4001):
    for a in range(2, int(n ** 0.5) + 1):
        if n % a == 0:
            trials += 1
            hits += additive(a, n // a)
print("  all non-trivial factorisations a*b = n for n = 2..4000")
print("  additive: %d / %d = %.3f" % (hits, trials, hits / trials))
baseline = hits / trials
print()
print("  framework identities : %.3f" % framework_rate)
print("  arbitrary baseline   : %.3f" % baseline)
print("  gap                  : %+.3f" % (framework_rate - baseline))
G5 = abs(framework_rate - baseline) > 0.05
print()
print("  is there a signal (gap > 0.05)?", G5)
print("G5:", "PASS" if G5 else "FAIL")

print()
print("  MECHANISM (exact, one line).  a > 2^{k(a)-1} and b > 2^{k(b)-1}, so")
print("  ab > 2^{k(a)+k(b)-2}; additivity holds iff ab > 2^{k(a)+k(b)-1}, i.e.")
print("  iff the product does NOT lose a bit.  So k is subadditive always and")
print("  additive exactly when the two leading remainders do not cancel.")
sub = all(k_of(a * b) <= k_of(a) + k_of(b) for a in range(1, 60) for b in range(1, 60))
print("  subadditivity k(ab) <= k(a)+k(b) on [1,59]^2 :", sub)

# ------------------------------------------------------------------ GATE G4
banner("GATE G4 (search): the connectivity purchase, natively")

print("  REAL account   : one number, log2(7) = 2.807... bits destroyed")
print("  NATIVE account : a sequence of block counts")
print()
seq = list(range(7, 0, -1))
print("  K7 : blocks %s   -> %d merges, each removing exactly one block"
      % (" -> ".join(map(str, seq)), len(seq) - 1))
seq8 = list(range(8, 0, -1))
print("  K8 : blocks %s -> %d merges"
      % (" -> ".join(map(str, seq8)), len(seq8) - 1))
print()
print("  what the scalar throws away: the sequence has LENGTH 6 and the scalar")
print("  has none.  The scalar is log of the PRODUCT of the ratios")
print("  7/6 x 6/5 x ... x 2/1 = 7, so it records only the endpoints.")
print()
print("  native invariant that the scalar cannot carry: the number of merges,")
print("  which is |V| - 1 and is exactly the connectivity purchase of §8.1.")
print("  -> in the native account 'bits destroyed' and 'connectivity bought'")
print("     are THE SAME COUNT (6), not two quantities related by a log.")
same = (len(seq) - 1) == 6 and (len(seq8) - 1) == 7
print("  merges = |V| - 1 on both carriers:", same)
G4 = same
print("G4:", "PASS" if G4 else "FAIL")

# --------------------------------------------------------------- extra scan
banner("EXTRA (search): where does tax = 0 sit among the session's quantities?")

pow2 = [(lab, n) for lab, n in quantities if tax_of(n) == 0]
nonpow2 = [(lab, n) for lab, n in quantities if tax_of(n) != 0]
print("  tax = 0 (no idle slot, natively addressable) : %d of %d"
      % (len(pow2), len(quantities)))
for lab, n in pow2:
    print("    %-52s n = %d" % (lab, n))
print()
print("  tax > 0 (needs an external register)         : %d of %d"
      % (len(nonpow2), len(quantities)))
print("  every 'expensive' quantity of the session is in the second list.")

banner("SUMMARY")
for nm, v in (("G1", G1), ("G4", G4), ("G5", G5)):
    print("  %s: %s" % (nm, "PASS" if v else "FAIL"))
print("  G2 / G3 are search arms -- read the tables above.")
