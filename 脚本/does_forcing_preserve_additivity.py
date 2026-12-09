"""Does the forcing that truncates the net also preserve additivity of the
native account?

Scope.  Integers only.  k(n) = number of doublings needed to reach or pass n,
computed by repeated doubling; tax(n) = 2^k - n.  No continuous logarithm.

Context.  A previous run in this session established, on PG(2,2):

  - two distinct points force the third (21 of 21 pairs, closure always 3), and
    'is (i,k,i XOR k) a line' is identically true, so the forced point carries
    zero bits -- '§1b.32 / :2185' records exactly this as a zero-discrimination
    warning;
  - the pointwise stabiliser chain in GL(3,2) is 168 -> 24 -> 4 -> 1, ratios
    7 x 6 x 4, and the third ratio is 4 rather than 5 precisely because the
    third point forced by the first two is no longer free;
  - so the forcing shows up as the difference 7 x 6 x 5 = 210 against
    7 x 6 x 4 = 168.

An earlier run established that k is subadditive but not additive: 595 of 1444
pairs in [2,39]^2 fail k(ab) = k(a) + k(b), and being 'fully additive' is not
rare (62.1% of n in [2,3000]), so a single additive factorisation is not by
itself evidence of anything.

'互洽（全） §1b.21' reads tax = 0 as 'addressable by k S0 with no idle slot', and
records the Fano instance 8 - 7 = 1, that 1 being the additive identity.

'S⁰串联 :1067' records that F2 is the unique legal channel for 2D
projectivisation because F2^x is trivial, and warns that any q with nontrivial
F_q^x must pay the division cost at 2D.

CLAIM under test (raised in conversation).  Internal relations between elements
constrain the range; the unfolded net truncates paths.  Made countable: the
forced factorisation of |GL(n,2)| should be k-additive, while the same product
without forcing -- the falling factorial (2^n-1)(2^n-2)...(2^n-n) -- should not.

GATE G1 (control).  |GL(3,2)| = 168 must come out of the product formula, and
the n = 3 forced ratios must be 7, 6, 4 while the unforced ones are 7, 6, 5.

GATE G2 (search).  k-additivity of the FORCED factorisation of |GL(n,2)| for
n = 2..9, factor by factor.

GATE G3 (search).  k-additivity of the UNFORCED falling factorial over the same
n.  The two rates are reported side by side.

GATE G4 (search).  The mechanism: every forced factor is 2^n - 2^i = 2^i (2^m - 1)
with m = n - i, so the Mersenne part has tax exactly 1.  Reported: the tax of
every factor.

GATE G5 (control, MUST BREAK).  If the forced factorisation were additive for
every q, the reading would not be about F2 at all.  |GL(n,q)| is run for
q = 3, 4, 5 to see whether the property survives leaving F2.

GATE G6 (control, MUST BREAK).  A random truncation that is NOT the forced one
must be tested: replacing the last ratio 4 by each of 1..7 and checking which
values keep additivity.  If every value works, the forcing is not what is doing
the work.
"""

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


def prod(xs):
    r = 1
    for x in xs:
        r *= x
    return r


def additive(factors):
    return sum(k_of(f) for f in factors) == k_of(prod(factors))


def gl_factors(n, q=2):
    """|GL(n,q)| = prod_{i=0}^{n-1} (q^n - q^i)  -- the FORCED chain."""
    return [q ** n - q ** i for i in range(n)]


def falling_factors(n, q=2):
    """The same length of chain with no forcing: (q^n-1)(q^n-2)...(q^n-n)."""
    return [q ** n - j for j in range(1, n + 1)]


def banner(t):
    print()
    print("-" * 74)
    print(t)
    print("-" * 74)


print("=" * 74)
print("DOES THE FORCING THAT TRUNCATES THE NET PRESERVE ADDITIVITY?")
print("=" * 74)

# ------------------------------------------------------------------ GATE G1
banner("GATE G1 (control): the n = 3 row against the tree")

f3 = gl_factors(3)
u3 = falling_factors(3)
print("  forced   factors %s  product %d" % (sorted(f3, reverse=True), prod(f3)))
print("  unforced factors %s  product %d" % (u3, prod(u3)))
print("  |GL(3,2)| = 168 :", prod(f3) == 168)
print("  forced ratios 7, 6, 4 :", sorted(f3, reverse=True) == [7, 6, 4])
print("  unforced ratios 7, 6, 5 :", u3 == [7, 6, 5])
G1 = prod(f3) == 168 and sorted(f3, reverse=True) == [7, 6, 4] and u3 == [7, 6, 5]
print("G1:", "PASS" if G1 else "FAIL")

# ------------------------------------------------------------- GATE G2 / G3
banner("GATE G2 + G3 (search): forced vs unforced, n = 2..9, over F2")

print("  %-4s %-30s %-9s %-7s %-7s %-9s"
      % ("n", "forced factors", "product", "sum k", "k(prod)", "additive?"))
fa = []
for n in range(2, 10):
    fs = sorted(gl_factors(n), reverse=True)
    p = prod(fs)
    sk = sum(k_of(f) for f in fs)
    kp = k_of(p)
    ad = sk == kp
    fa.append(ad)
    shown = str(fs) if len(str(fs)) <= 28 else str(fs)[:25] + "..."
    print("  %-4d %-30s %-9d %-7d %-7d %-9s" % (n, shown, p, sk, kp, ad))
print("  -> forced: %d / %d additive" % (sum(fa), len(fa)))

print()
print("  %-4s %-30s %-9s %-7s %-7s %-9s"
      % ("n", "unforced factors", "product", "sum k", "k(prod)", "additive?"))
ua = []
for n in range(2, 10):
    fs = falling_factors(n)
    p = prod(fs)
    sk = sum(k_of(f) for f in fs)
    kp = k_of(p)
    ad = sk == kp
    ua.append(ad)
    shown = str(fs) if len(str(fs)) <= 28 else str(fs)[:25] + "..."
    print("  %-4d %-30s %-9d %-7d %-7d %-9s" % (n, shown, p, sk, kp, ad))
print("  -> unforced: %d / %d additive" % (sum(ua), len(ua)))

print()
print("  FORCED   %d/%d      UNFORCED %d/%d" % (sum(fa), len(fa), sum(ua), len(ua)))
G2 = all(fa)
G3 = sum(ua) < len(ua)
print("G2 (forcing always additive):", "PASS" if G2 else "FAIL")
print("G3 (unforced sometimes fails):", "PASS" if G3 else "FAIL")

# ------------------------------------------------------------------ GATE G4
banner("GATE G4 (search): the mechanism -- every forced factor is 2^i (2^m - 1)")

print("  %-4s %-10s %-14s %-6s %-6s %-8s %-10s"
      % ("n", "factor", "= 2^i (2^m-1)", "k", "tax", "Mersenne", "tax(M)"))
allone = True
for n in range(2, 7):
    for i in range(n):
        f = 2 ** n - 2 ** i
        m = n - i
        mers = 2 ** m - 1
        tm = tax_of(mers)
        if mers > 1 and tm != 1:
            allone = False
        print("  %-4d %-10d 2^%d (2^%d-1)   %-6d %-6d %-8d %-10d"
              % (n, f, i, m, k_of(f), tax_of(f), mers, tm))
print()
print("  every Mersenne part (2^m - 1, m >= 1) has tax exactly 1 :", allone)
print()
print("  and that 1 is the same 1 as the Fano tax 8 - 7 = 1, which §1b.21")
print("  records as the additive identity, i.e. projectivisation itself.")
print("  k(2^i (2^m - 1)) = i + m = n for m >= 2, and = n - 1 when m = 1")
print("  (the last factor 2^{n-1} is an exact power, tax 0).")
print("  So sum k = (n-1) n + (n-1) = n^2 - 1 = k(|GL(n,2)|), exactly.")
chk = all(sum(k_of(f) for f in gl_factors(n)) == n * n - 1 for n in range(2, 10))
print("  sum k = n^2 - 1 verified for n = 2..9 :", chk)
G4 = allone and chk
print("G4:", "PASS" if G4 else "FAIL")

# ------------------------------------------------------------------ GATE G5
banner("GATE G5 (control, MUST BREAK): does it survive leaving F2?")

print("  %-4s %-4s %-34s %-7s %-7s %-9s"
      % ("q", "n", "forced factors", "sum k", "k(prod)", "additive?"))
qres = {}
for q in (2, 3, 4, 5):
    hits = 0
    tot = 0
    for n in range(2, 7):
        fs = sorted(gl_factors(n, q), reverse=True)
        p = prod(fs)
        sk = sum(k_of(f) for f in fs)
        kp = k_of(p)
        ad = sk == kp
        hits += ad
        tot += 1
        if n <= 4:
            shown = str(fs) if len(str(fs)) <= 32 else str(fs)[:29] + "..."
            print("  %-4d %-4d %-34s %-7d %-7d %-9s" % (q, n, shown, sk, kp, ad))
    qres[q] = (hits, tot)
    print("  q = %d : %d / %d additive" % (q, hits, tot))
    print()
G5 = qres[2][0] == qres[2][1] and any(qres[q][0] < qres[q][1] for q in (3, 4, 5))
print("  q = 2 perfect, some q > 2 imperfect :", G5)
print("  -> the property is about base 2, i.e. about S0, not about GL in general.")
print("G5:", "PASS" if G5 else "FAIL")

# ------------------------------------------------------------------ GATE G6
banner("GATE G6 (control, MUST BREAK): is 4 special, or would anything work?")

print("  replacing the last ratio of 7 x 6 x r for r = 1..7:")
print("  %-4s %-9s %-7s %-7s %-9s %s" % ("r", "product", "sum k", "k(prod)", "additive?", "note"))
ok_rs = []
for r in range(1, 8):
    p = 7 * 6 * r
    sk = k_of(7) + k_of(6) + k_of(r)
    kp = k_of(p)
    ad = sk == kp
    if ad:
        ok_rs.append(r)
    note = ""
    if r == 4:
        note = "<- the forced value, |GL(3,2)|"
    if r == 5:
        note = "<- the unforced value"
    print("  %-4d %-9d %-7d %-7d %-9s %s" % (r, p, sk, kp, ad, note))
print()
print("  values of r keeping additivity :", ok_rs)
print("  -> additivity does NOT single out 4 by itself; %d of 7 values work."
      % len(ok_rs))
print("     What singles out 4 is that it is the FORCED value, and the forced")
print("     value happens to lie in the additive set while the unforced one (5)")
print("     does not.  The gate below records that this is a conjunction, not")
print("     an equivalence.")
G6 = 4 in ok_rs and 5 not in ok_rs and len(ok_rs) > 1
print("G6 (4 in, 5 out, but not unique):", "PASS" if G6 else "FAIL")

banner("SUMMARY")
for nm, v in (("G1", G1), ("G2", G2), ("G3", G3), ("G4", G4), ("G5", G5), ("G6", G6)):
    print("  %s: %s" % (nm, "PASS" if v else "FAIL"))
print()
print("  READING (with its own limit stated).  The forced chain is k-additive at")
print("  every n over F2, with an exact mechanism, while the unforced chain is")
print("  not.  But G6 shows additivity alone does not pick out the forced value:")
print("  several ratios are additive.  So the finding is 'forcing implies")
print("  additive', NOT 'additive implies forced'.")
