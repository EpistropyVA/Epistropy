"""Where the other half of the conjunction comes from: the second interception
net is set by the tax already paid.

Scope.  Integers only.  k(n) = doublings needed to reach or pass n; tax(n) =
2^k - n.  No continuous logarithm.

Context.  A previous run in this session established:

  - k is subadditive, additive exactly when the product does not lose a bit;
  - the forced chain |GL(n,2)| = prod (2^n - 2^i) is k-additive at every n over
    F2 and over F4, with mechanism 2^n - 2^i = 2^i (2^m - 1), every Mersenne
    part carrying tax exactly 1, so sum k = n^2 - 1 = k(|GL(n,2)|);
  - but additivity does NOT single out the forced value: for 7 x 6 x r the
    additive r are {1, 2, 4, 7} and the non-additive are {3, 5, 6}, so the
    finding is a CONJUNCTION (forced AND additive), not an equivalence.

'互洽（全） §1b.21' reads tax = 0 as 'addressable by k S0 with no idle slot' and
records the Fano instance 8 - 7 = 1, that 1 being the additive identity.

CLAIM under test (raised in conversation).  The second restriction of the
conjunction also comes from constraint: a constraint produces more than one
interception net.  Derived form, to be verified rather than assumed:

    a further factor r keeps additivity against an accumulated product P
    iff  r / 2^{k(r)}  >  theta(P) := 2^{k(P)-1} / P

and since 2^{k(P)} = P + tax(P),

    theta(P) = (1 + tax(P)/P) / 2

so the width of the second net is decided by the tax already paid:
tax = 0 gives the widest possible net (theta = 1/2, any r in the upper half of
its binary range passes), and tax approaching P gives theta approaching 1, a net
that is almost closed.

GATE G1 (control, must reproduce the previous run).  For P = 42 the additive r
in 1..7 must be exactly {1, 2, 4, 7}.

GATE G2 (search).  The threshold formula is checked against brute force: for
many P and many r, does 'r / 2^{k(r)} > theta(P)' agree with
'k(P r) = k(P) + k(r)'?

GATE G3 (search).  theta as a function of tax: the widest and narrowest nets,
and where the framework's own accumulated products sit.

GATE G4 (search).  The GL chain step by step: at each step the accumulated
product P, its tax, the threshold, and whether the next forced factor clears it.

GATE G5 (control, MUST BREAK).  If the threshold formula agreed with brute force
only on the cases it was derived from, it would be a restatement.  It is tested
on P and r never used in the derivation, including P with tax 0 and P with tax
close to P.
"""


def k_of(n):
    k, p = 0, 1
    while p < n:
        p *= 2
        k += 1
    return k


def tax_of(n):
    return 2 ** k_of(n) - n


def theta(P):
    """Threshold on r / 2^{k(r)} for k(P r) = k(P) + k(r).  Exact rational."""
    from fractions import Fraction
    return Fraction(2 ** (k_of(P) - 1), P)


def banner(t):
    print()
    print("-" * 74)
    print(t)
    print("-" * 74)


from fractions import Fraction

print("=" * 74)
print("THE SECOND NET IS SET BY THE TAX ALREADY PAID")
print("=" * 74)

# ------------------------------------------------------------------ GATE G1
banner("GATE G1 (control, must reproduce the 7 x 6 x r run)")

P = 42
add = [r for r in range(1, 8) if k_of(P * r) == k_of(P) + k_of(r)]
print("  P = 7 x 6 = %d,  k(P) = %d,  tax(P) = %d" % (P, k_of(P), tax_of(P)))
print("  additive r in 1..7 :", add, "  (recorded {1, 2, 4, 7})")
G1 = add == [1, 2, 4, 7]
print("G1:", "PASS" if G1 else "FAIL")

# ------------------------------------------------------------------ GATE G2
banner("GATE G2 (search): does the threshold formula match brute force?")

mismatch = []
tested = 0
for Pv in range(2, 400):
    th = theta(Pv)
    for r in range(1, 200):
        tested += 1
        brute = k_of(Pv * r) == k_of(Pv) + k_of(r)
        pred = Fraction(r, 2 ** k_of(r)) > th
        if brute != pred:
            mismatch.append((Pv, r, brute, pred))
print("  P = 2..399, r = 1..199 : %d cases" % tested)
print("  mismatches between formula and brute force : %d" % len(mismatch))
if mismatch[:3]:
    for m in mismatch[:3]:
        print("    ", m)
G2 = len(mismatch) == 0
print("  theta(P) = 2^{k(P)-1} / P  reproduces additivity exactly :", G2)
print("G2:", "PASS" if G2 else "FAIL")

print()
print("  and the same threshold written through the tax:")
ok = all(theta(Pv) == Fraction(1, 2) * (1 + Fraction(tax_of(Pv), Pv))
         for Pv in range(2, 400))
print("  theta(P) = (1 + tax(P)/P) / 2  for P = 2..399 :", ok)

# ------------------------------------------------------------------ GATE G3
banner("GATE G3 (search): the net's width as a function of the tax paid")

print("  %-10s %-6s %-8s %-12s %-28s" % ("P", "k", "tax", "tax/P", "theta = width of the net"))
for Pv in [8, 16, 32, 7, 42, 168, 30, 21, 5040, 33, 65, 129]:
    th = theta(Pv)
    print("  %-10d %-6d %-8d %-12s %-28s"
          % (Pv, k_of(Pv), tax_of(Pv), str(Fraction(tax_of(Pv), Pv)),
             "%s = %.4f" % (th, float(th))))
print()
print("  tax = 0  -> theta = 1/2 : the WIDEST net, any r in the upper half passes")
print("  tax -> P -> theta -> 1  : the net closes")
wid = theta(8) == Fraction(1, 2) and theta(16) == Fraction(1, 2)
nar = theta(33) > theta(42) > theta(8)
print("  powers of two give exactly 1/2 :", wid)
print("  a P just above a power of two gives a narrower net than 42, than 8 :", nar)
G3 = wid and nar
print("G3:", "PASS" if G3 else "FAIL")

# ------------------------------------------------------------------ GATE G4
banner("GATE G4 (search): the GL(n,2) chain, step by step against its own net")

for n in (3, 4, 5):
    print("  n = %d :" % n)
    facs = sorted([2 ** n - 2 ** i for i in range(n)], reverse=True)
    P = 1
    print("    %-10s %-8s %-8s %-10s %-12s %-10s"
          % ("next f", "k(f)", "f/2^k", "P before", "theta(P)", "clears?"))
    for f in facs:
        if P == 1:
            th = Fraction(1, 2)
        else:
            th = theta(P)
        ratio = Fraction(f, 2 ** k_of(f))
        clears = ratio > th
        print("    %-10d %-8d %-8s %-10d %-12s %-10s"
              % (f, k_of(f), str(ratio), P, "%.4f" % float(th), clears))
        P *= f
    print("    final product %d, k = %d, sum of k = %d, additive: %s"
          % (P, k_of(P), sum(k_of(x) for x in facs),
             k_of(P) == sum(k_of(x) for x in facs)))
    print()
print("  reading: every forced factor 2^i(2^m - 1) has ratio")
print("  f / 2^{k(f)} = (2^m - 1) / 2^m = 1 - 2^{-m}, which is >= 1/2 for m >= 1,")
print("  and the accumulated product keeps its own tax small enough that the")
print("  next factor always clears.  The Mersenne shape is what does it.")
ratios_ok = all(Fraction(2 ** n - 2 ** i, 2 ** k_of(2 ** n - 2 ** i)) >= Fraction(1, 2)
                for n in range(2, 10) for i in range(n))
print("  every forced factor has ratio >= 1/2, n = 2..9 :", ratios_ok)
G4 = ratios_ok
print("G4:", "PASS" if G4 else "FAIL")

# ------------------------------------------------------------------ GATE G5
banner("GATE G5 (control, MUST BREAK): tested where it was not derived")

cases = [(8, 3), (16, 5), (33, 2), (65, 63), (129, 128), (1024, 513), (1024, 512)]
print("  %-8s %-8s %-10s %-12s %-10s %-10s"
      % ("P", "r", "brute", "theta(P)", "r/2^k(r)", "agree?"))
allok = True
for Pv, r in cases:
    brute = k_of(Pv * r) == k_of(Pv) + k_of(r)
    th = theta(Pv)
    ra = Fraction(r, 2 ** k_of(r))
    pred = ra > th
    allok = allok and (brute == pred)
    print("  %-8d %-8d %-10s %-12s %-10s %-10s"
          % (Pv, r, brute, "%.4f" % float(th), "%.4f" % float(ra), brute == pred))
print()
print("  includes tax = 0 (P = 8, 16, 1024) and tax near P (P = 33, 65, 129)")
G5 = allok
print("G5:", "PASS" if G5 else "FAIL")

banner("SUMMARY")
for nm, v in (("G1", G1), ("G2", G2), ("G3", G3), ("G4", G4), ("G5", G5)):
    print("  %s: %s" % (nm, "PASS" if v else "FAIL"))
print()
print("  ANSWER.  The second net is not independent of the first.  Its width is")
print("           theta(P) = (1 + tax(P)/P) / 2,")
print("  so the tax already paid sets how hard the next step is.  Zero tax gives")
print("  the widest net; a large tax nearly closes it.  'No idle slot' is not")
print("  only thrift -- it is what keeps the next interception net open.")
