#!/usr/bin/env python3
"""
adelic_product_formula_ledger.py

QUESTION
  Corpus line (interlock-2 L491): "heterogeneous variants (F2/F3/Qp) are already in
  infinity: completion places of one global field, the product formula prod_v |x|_v = 1
  binds the activated heterogeneity back to 1 (sec.16)."
  This script measures the ledger structure of that formula: which places carry weight,
  how many of each kind, and whether the archimedean place is one-among-many or the
  exact complement of all the others.

SETUP
  Places of Q = one archimedean place (|.|_inf, the R side) plus one non-archimedean
  place per prime p (|.|_p = p^{-v_p(x)}, the Qp side).
  Product formula: |x|_inf * prod_p |x|_p = 1 for every nonzero rational x.

THREE ARMS, mutually independent
  ARM 1  exact rational arithmetic: multiply the actual Fraction values, compare to 1.
         No floating point anywhere.
  ARM 2  additive readout: sum over places of log|x|_v, compare to 0 (floating point).
         Independent of ARM 1 in both arithmetic and in which identity is being checked
         (multiplicative identity 1 vs additive identity 0).
  ARM 3  active-place census: count how many places have |x|_v != 1, split by kind.
         Purely combinatorial, does not evaluate the product at all.

FALSIFICATION ARM
  A deliberately mutilated ledger (archimedean place dropped) is run through ARM 1.
  It is EXPECTED to FAIL. If the mutilated ledger also reports 1, the test has no
  discriminating power and the PASS above means nothing -- report that outcome as-is.

SCOPE
  Q only. No claim about number fields, about which corpus notion ("topology" /
  "geometry") maps onto which kind of place, or about any physical reading.
"""

from fractions import Fraction
from math import log
import random

def factorise(n):
    n = abs(n)
    out = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            out[d] = out.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        out[n] = out.get(n, 0) + 1
    return out

def valuations(x):
    """v_p(x) for all p with nonzero valuation, x a nonzero Fraction"""
    v = {}
    for p, e in factorise(x.numerator).items():
        v[p] = v.get(p, 0) + e
    for p, e in factorise(x.denominator).items():
        v[p] = v.get(p, 0) - e
    return {p: e for p, e in v.items() if e != 0}

def ledger(x, include_archimedean=True):
    v = valuations(x)
    prod = Fraction(1)
    rows = []
    if include_archimedean:
        a = abs(x)
        prod *= a
        rows.append(("inf", None, a))
    for p in sorted(v):
        val = Fraction(p) ** (-v[p])
        prod *= val
        rows.append(("p", p, val))
    return prod, rows, v

SAMPLES = [Fraction(6, 35), Fraction(128, 81), Fraction(1000000, 7),
           Fraction(-49, 60), Fraction(2), Fraction(1, 1)]
random.seed(20260820)
for _ in range(6):
    SAMPLES.append(Fraction(random.randint(2, 10**6), random.randint(2, 10**6)))

print("=" * 84)
print("ARM 1 / ARM 2 / ARM 3 -- per sample")
print("=" * 84)
print("%-22s %-12s %-14s %-10s %s" % ("x", "ARM1 prod", "ARM2 sum log", "ARM3 #p", "ARM3 #inf"))
arm1_ok = arm2_ok = 0
for x in SAMPLES:
    prod, rows, v = ledger(x)
    s = sum(log(float(val)) for _, _, val in rows)
    ok1 = (prod == 1)
    ok2 = abs(s) < 1e-9
    arm1_ok += ok1
    arm2_ok += ok2
    print("%-22s %-12s %-14s %-10d %d"
          % (str(x), "1 EXACT" if ok1 else "FAIL " + str(prod),
             "%.3e" % s if ok2 else "FAIL %.3e" % s, len(v), 1))
print()
print("ARM 1 exact-product PASS : %d/%d" % (arm1_ok, len(SAMPLES)))
print("ARM 2 log-sum      PASS : %d/%d" % (arm2_ok, len(SAMPLES)))

print()
print("=" * 84)
print("COMPLEMENT STRUCTURE -- is the archimedean place one-among-many?")
print("=" * 84)
for x in SAMPLES[:5]:
    _, rows, v = ledger(x)
    nonarch = Fraction(1)
    for kind, p, val in rows:
        if kind == "p":
            nonarch *= val
    print("x=%-16s |x|_inf = %-14s   prod_p |x|_p = %-14s   product = %s"
          % (str(x), str(abs(x)), str(nonarch), str(abs(x) * nonarch)))
print()
print("=> |x|_inf is not an extra summand: it equals ( prod_p |x|_p )^{-1} exactly.")
print("   The single continuous place is the exact complement of the whole discrete family.")

print()
print("=" * 84)
print("FALSIFICATION ARM -- archimedean place dropped (expected: FAIL)")
print("=" * 84)
bad = 0
for x in SAMPLES:
    prod, _, _ = ledger(x, include_archimedean=False)
    if prod != 1:
        bad += 1
print("mutilated ledger != 1 on %d/%d samples" % (bad, len(SAMPLES)))
print("(x=1 and x=+-1 are the only rationals with an empty non-archimedean ledger,")
print(" so a small number of trivial PASSes here is expected, not a defect.)")

print()
print("=" * 84)
print("READOUT -- active-place census")
print("=" * 84)
print("%-22s %-10s %-10s" % ("x", "#Qp active", "#R active"))
for x in SAMPLES:
    _, _, v = ledger(x)
    print("%-22s %-10d %-10d" % (str(x), len(v), 0 if abs(x) == 1 else 1))
print()
print("Finitely many non-archimedean places carry weight (exactly the primes dividing")
print("numerator or denominator); the archimedean place is always exactly one.")
print("Ledger shape: finitely-many-discrete + exactly-one-continuous, summing to identity.")
print()
print("SCOPE: Q only. No mapping of 'topology'/'geometry' onto place-kind is asserted here;")
print("that identification, if made, is an interpretive step outside this computation.")
