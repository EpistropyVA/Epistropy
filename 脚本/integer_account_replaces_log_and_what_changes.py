"""Replacing every log2 reading with an integer account, and auditing what changes.

Scope.  Counting only.  Two units are compared throughout:

    REAL account     : log2(n), a real number, needing the continuous
                       homomorphism (R+, x) -> (R, +)
    INTEGER account  : the pair (k, tau) = (ceil(log2 n), 2^k - n),
                       needing only repeated bisection and comparison

Context.  '开放问题 · 已死' records two verdicts that bear on this run:

    'log2 needs 2 = |S0| first, so it is downstream of S0, its functor image.
     If RH is attached via this route that is a fourth change of clothes.'

    'that log is the continuous homomorphism (R+, x) -> (R, +), living at
     3D+infinity; using it to speak about what is given at 0D is dimensional
     overreach.  The reading is kept, the cost must ride along.'

'互洽（全） §1b.21' already carries the integer form: tax = 2^k - n, with tax = 0
iff n is a power of two iff the set can be addressed by k S0 with no idle slot;
and the Fano instance tax = 8 - 7 = 1, that one being the additive identity, so
the subtraction is projectivisation itself and not waste.

'边界层析 B9' records the exponential bridge law: an additive account on the
exponent layer against a multiplicative account on the value layer, the bridge
being exp, the two laws mirror images through it.

CLAIM under test (raised in conversation).  log is a 3D instrument.  It may be
used as a CHECK but not as a CAUSE.  Every verdict reached today in the real
account should therefore be restatable in the integer account, and the run must
report any verdict that does NOT survive.

GATE G1 (control, must reproduce §1b.21).  tax = 2^k - n, tax = 0 exactly on
powers of two, and the Fano row must read k = 3, tax = 1.

GATE G2 (search).  Is the integer account lossless?  n -> (k, tau) must be
injective, so that nothing is thrown away relative to log2(n).

GATE G3 (search, THE AUDIT).  Every verdict of today's session is recomputed in
the integer account and compared with the real-account verdict.  Reported per
row: real cost, integer cost, budget, and whether the verdict agrees.

GATE G4 (search).  Is the integer account ADDITIVE?  The headline identity of
'谱序列 §8.3' is log2(30) + log2(168) = log2(7!), an addition.  In the integer
account the same content is the multiplication 30 x 168 = 5040.  The arm tests
whether ceil(log2(ab)) = ceil(log2 a) + ceil(log2 b) in general.

GATE G5 (control, MUST BREAK).  If G4 reports additivity everywhere the integer
account is just log2 in disguise and the distinction is empty.  A counterexample
must be exhibited.
"""

import math
from fractions import Fraction


def k_of(n):
    """ceil(log2 n) computed by repeated doubling -- no continuous log used."""
    k, p = 0, 1
    while p < n:
        p *= 2
        k += 1
    return k


def tax_of(n):
    return 2 ** k_of(n) - n


def banner(t):
    print()
    print("-" * 74)
    print(t)
    print("-" * 74)


print("=" * 74)
print("INTEGER ACCOUNT vs REAL ACCOUNT: WHAT SURVIVES THE UNIT CHANGE")
print("=" * 74)

# ------------------------------------------------------------------ GATE G1
banner("GATE G1 (control, must reproduce 互洽（全） §1b.21 tax table)")

print("  %-8s %-6s %-8s %-14s %-10s" % ("n", "k", "tax", "2^k", "power of 2?"))
rows = []
for n in [2, 3, 4, 7, 8, 10, 16, 30, 168, 5040]:
    k, t = k_of(n), tax_of(n)
    ispow = (n & (n - 1)) == 0
    rows.append((n, k, t, ispow))
    print("  %-8d %-6d %-8d %-14d %-10s" % (n, k, t, 2 ** k, ispow))
zero_iff_pow = all((t == 0) == p for _, _, t, p in rows)
fano = (k_of(7), tax_of(7)) == (3, 1)
print("  tax = 0 exactly on powers of two :", zero_iff_pow)
print("  Fano row k = 3, tax = 1          :", fano)
G1 = zero_iff_pow and fano
print("G1:", "PASS" if G1 else "FAIL")

# ------------------------------------------------------------------ GATE G2
banner("GATE G2 (search): is the integer account lossless?")

seen = {}
clash = []
for n in range(1, 20001):
    key = (k_of(n), tax_of(n))
    if key in seen:
        clash.append((seen[key], n))
    seen[key] = n
print("  n -> (k, tau) over n = 1..20000")
print("  collisions:", len(clash))
print("  -> the pair determines n exactly (n = 2^k - tau), so nothing is lost")
G2 = len(clash) == 0
print("G2:", "PASS" if G2 else "FAIL")

# ------------------------------------------------------------------ GATE G3
banner("GATE G3 (THE AUDIT): today's verdicts, recomputed in integers")

# each row: label, count being priced, budget in S0, source
audit = [
    ("total order on 7 points, flat budget",      math.factorial(7), 7),
    ("total order on 7 points, cumulative budget", math.factorial(7), 28),
    ("cyclic order on 7 points, flat budget",     math.factorial(6), 7),
    ("cyclic order on 7 points, cumulative",      math.factorial(6), 28),
    ("wholeness declaration (which STS)",         30, 7),
    ("labelling inside the plane (GL(3,2))",      168, 7),
    ("which block, 7 components",                 7, 7),
    ("which block, 8 components",                 8, 8),
]

print("  %-42s %-9s %-8s %-8s %-8s %-7s"
      % ("verdict", "real", "k (int)", "tax", "budget", "agree?"))
agree_all = True
for label, count, budget in audit:
    real = math.log2(count)
    k, t = k_of(count), tax_of(count)
    v_real = real <= budget
    v_int = k <= budget
    ok = (v_real == v_int)
    agree_all = agree_all and ok
    print("  %-42s %-9.3f %-8d %-8d %-8d %-7s"
          % (label, real, k, t, budget, "yes" if ok else "NO <--"))
print()
print("  every verdict survives the unit change:", agree_all)
G3 = agree_all
print("G3:", "PASS" if G3 else "FAIL")

print()
print("  the two readings of the SAME quantity, side by side:")
for label, count, _ in audit[:6]:
    print("    %-42s log2 = %-9.3f   (k, tau) = (%d, %d)"
          % (label, math.log2(count), k_of(count), tax_of(count)))

# ------------------------------------------------------------------ GATE G4
banner("GATE G4 (search): is the integer account ADDITIVE?")

print("  §8.3 headline, real account   : log2(30) + log2(168) = log2(5040)")
print("    %.6f + %.6f = %.6f   equal: %s"
      % (math.log2(30), math.log2(168), math.log2(5040),
         abs(math.log2(30) + math.log2(168) - math.log2(5040)) < 1e-9))
print("  §8.3 headline, integer account: 30 x 168 = %d   equal to 7!: %s"
      % (30 * 168, 30 * 168 == math.factorial(7)))
print("    k(30) + k(168) = %d + %d = %d   k(5040) = %d   equal: %s"
      % (k_of(30), k_of(168), k_of(30) + k_of(168), k_of(5040),
         k_of(30) + k_of(168) == k_of(5040)))
print()
print("  scanning for failures of k(ab) = k(a) + k(b):")
fails = []
for a in range(2, 40):
    for b in range(2, 40):
        if k_of(a * b) != k_of(a) + k_of(b):
            fails.append((a, b, k_of(a), k_of(b), k_of(a * b)))
print("  pairs (a,b) in [2,39]^2 where additivity FAILS: %d of %d"
      % (len(fails), 38 * 38))
for a, b, ka, kb, kab in fails[:6]:
    print("    a=%-3d b=%-3d  k(a)+k(b) = %d+%d = %d   but k(ab=%d) = %d"
          % (a, b, ka, kb, ka + kb, a * b, kab))
print()
print("  -> the integer account is NOT additive.  The §8.3 split is an addition")
print("     only in the real account; in integers the content is a PRODUCT,")
print("     and the fact that k(30)+k(168) happens to equal k(5040) is a")
print("     coincidence of that pair, not a law.")
G4 = len(fails) > 0
print("G4 (non-additivity exhibited):", "PASS" if G4 else "FAIL")

# ------------------------------------------------------------------ GATE G5
banner("GATE G5 (control, MUST BREAK): a nearest counterexample")

a = b = 5
print("  a = b = 5 :  k(5) = %d, so k(a)+k(b) = %d" % (k_of(5), 2 * k_of(5)))
print("               a*b = 25, k(25) = %d" % k_of(25))
print("               additivity holds:", k_of(25) == 2 * k_of(5))
print()
print("  real account : log2(5) + log2(5) = %.6f = log2(25) = %.6f  (exact)"
      % (2 * math.log2(5), math.log2(25)))
print("  integer      : %d + %d = %d  vs  %d   -> OFF BY %d"
      % (k_of(5), k_of(5), 2 * k_of(5), k_of(25), 2 * k_of(5) - k_of(25)))
G5 = k_of(25) != 2 * k_of(5)
print("G5:", "PASS" if G5 else "FAIL")

banner("SUMMARY")
for nm, v in (("G1", G1), ("G2", G2), ("G3", G3), ("G4", G4), ("G5", G5)):
    print("  %s: %s" % (nm, "PASS" if v else "FAIL"))
print()
print("  READING.  The integer account is lossless (G2) and reproduces every")
print("  verdict reached today (G3), so log2 was never load-bearing for the")
print("  conclusions -- it was a unit.  But it is not additive (G4, G5), so the")
print("  ADDITIVE form of the §8.3 split does not survive; the surviving form is")
print("  the product 30 x 168 = 5040.")
