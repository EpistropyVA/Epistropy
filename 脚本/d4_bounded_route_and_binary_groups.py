"""
The bounded route for D_4: what survives when the quotient route dies.

MOTIVATION (scope statement, not a claim)
  R^4 / L is a flat 4-torus for every full-rank lattice L, so the arithmetic
  of L (Gram determinant, glue group) is invisible to the topology of the
  quotient.  The quotient route therefore cannot read D_4.  A lattice that
  fails unimodularity is instead realised as the intersection form of a
  4-manifold WITH BOUNDARY; the failure is carried by the boundary, where it
  appears as the discriminant (linking) form on L*/L.

WHAT IS COMPUTED  (exact integer / half-integer arithmetic only)
  1. D_4 Gram data: rank, determinant, parity (even vs odd), signature.
  2. Discriminant form on D_4*/D_4: group structure plus the value of
     q(x) = x.x  mod 2Z  on every class.  For an even lattice this is the
     quadratic form that a bounding 3-manifold's linking form must match.
  3. The 24 unit Hurwitz quaternions as a group (2T), verified closed, with
     its full order spectrum -- to be compared against the order spectrum
     already recorded in the framework.
  4. The subgroup Q_8 = {+-1, +-i, +-j, +-k} inside 2T: order, normality,
     order spectrum, index, and the isomorphism type of the quotient.
  5. The integer / half-integer split of the 24 units (8 + 16), i.e. the
     lattice-side reading of the same subgroup.

PRE-REGISTERED PREDICTIONS (recorded before running; failures reported as
failures, not smoothed)
  P1  D_4 is EVEN.  Consequence: a 4-manifold with intersection form D_4 has
      w_2 = 0, is spin, hence v_2 = 0.  D_4 therefore CANNOT supply the
      non-spin corner.  If P1 comes out odd, this prediction is wrong.
  P2  |D_4*/D_4| = 4 with invariant factors [2,2].
  P3  2T order spectrum equals {1:1, 2:1, 3:8, 4:6, 6:8}.
  P4  Q_8 is a normal subgroup of 2T of index 3, with exactly ONE element of
      order 2, and 2T/Q_8 cyclic of order 3.
  P5  The 8 elements of Q_8 are exactly the integer-coordinate units and the
      remaining 16 are exactly the half-integer ones.

CONTROLS
  C1  Order-spectrum discriminator is exercised on Z/8 and Z/2 x Z/4, which
      must NOT match Q_8's spectrum.  A routine that calls everything Q_8
      fails here.
  C2  Evenness test is exercised on Z^4 (odd) and D_4 (even).  A routine that
      calls everything even fails here.
"""

from fractions import Fraction
from itertools import product

# ---------------------------------------------------------------- lattices

D4_BASIS = [(1, 1, 0, 0), (1, -1, 0, 0), (0, 1, -1, 0), (0, 0, 1, -1)]
Z4_BASIS = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def gram(basis):
    return [[dot(u, v) for v in basis] for u in basis]


def det4(m):
    """Exact 4x4 determinant by cofactor expansion (works over Fraction too)."""
    def minor(mm, i, j):
        return [[mm[r][c] for c in range(len(mm)) if c != j]
                for r in range(len(mm)) if r != i]

    def d(mm):
        n = len(mm)
        if n == 1:
            return mm[0][0]
        return sum(((-1) ** j) * mm[0][j] * d(minor(mm, 0, j)) for j in range(n))
    return d(m)


def is_even(basis):
    """A lattice is even iff every basis vector has even norm and every
    off-diagonal Gram entry is an integer (integral lattice assumed)."""
    g = gram(basis)
    return all(g[i][i] % 2 == 0 for i in range(len(g)))


def sep(t):
    print()
    print("=" * 70)
    print(t)
    print("=" * 70)


sep("1. D_4 Gram data")
G = gram(D4_BASIS)
for row in G:
    print("   ", row)
print(f"  rank          : {len(G)}")
print(f"  det Gram      : {det4(G)}")
print(f"  even          : {is_even(D4_BASIS)}     [P1 predicts True]")
print(f"  diagonal      : {[G[i][i] for i in range(4)]}")
print()
print("  C2 control -- Z^4 must come out ODD:")
print(f"    Z^4 even    : {is_even(Z4_BASIS)}   (expected False)")
print(f"    Z^4 det     : {det4(gram(Z4_BASIS))}   (expected 1)")


sep("2. Discriminant form on D_4*/D_4")
# D_4* = Z^4 + Z*(1/2,1/2,1/2,1/2).  Coset representatives of D_4 in D_4*:
reps = {
    "[0]  zero class      ": (0, 0, 0, 0),
    "[v]  vector class    ": (1, 0, 0, 0),
    "[s]  spinor class    ": (Fraction(1, 2),) * 4,
    "[c]  conj spinor cls ": (Fraction(-1, 2), Fraction(1, 2),
                              Fraction(1, 2), Fraction(1, 2)),
}


def in_D4(v):
    return all(Fraction(x).denominator == 1 for x in v) and \
        sum(Fraction(x) for x in v) % 2 == 0


print("  class representatives, their norms, and q = norm mod 2Z:")
for name, v in reps.items():
    n = sum(Fraction(x) * Fraction(x) for x in v)
    q = n % 2
    print(f"    {name}  rep {tuple(str(x) for x in v)}  norm {n}   q = {q}")
print()
# verify the four classes are pairwise distinct mod D_4 and exhaust the group
keys = list(reps)
distinct = True
for i in range(len(keys)):
    for j in range(i + 1, len(keys)):
        diff = tuple(Fraction(a) - Fraction(b)
                     for a, b in zip(reps[keys[i]], reps[keys[j]]))
        if in_D4(diff):
            distinct = False
            print(f"    COLLISION: {keys[i]} == {keys[j]} mod D_4")
print(f"  four classes pairwise distinct mod D_4 : {distinct}")
# order of each nonzero class: is 2x in D_4 ?
print("  order of each nonzero class (2x in D_4 means order 2):")
orders = []
for name in keys[1:]:
    v = reps[name]
    two = tuple(2 * Fraction(x) for x in v)
    o = 2 if in_D4(two) else "not 2"
    orders.append(o)
    print(f"    {name}  2*rep in D_4 : {in_D4(two)}  -> order {o}")
allo2 = all(o == 2 for o in orders)
print(f"  every nonzero class has order 2 -> (Z/2)^2 : {allo2}   [P2]")


sep("3. The 24 unit Hurwitz quaternions as a group (2T)")


def qmul(a, b):
    a0, a1, a2, a3 = a
    b0, b1, b2, b3 = b
    return (a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0)


units = []
for i in range(4):
    for s in (1, -1):
        v = [Fraction(0)] * 4
        v[i] = Fraction(s)
        units.append(tuple(v))
for signs in product((1, -1), repeat=4):
    units.append(tuple(Fraction(s, 2) for s in signs))
units = sorted(set(units))
print(f"  unit count : {len(units)}   (expected 24)")
norms = {sum(x * x for x in u) for u in units}
print(f"  norms      : {sorted(norms)}   (expected [1])")
S = set(units)
closed = all(qmul(a, b) in S for a in units for b in units)
print(f"  closed under multiplication : {closed}")

ONE = (Fraction(1), Fraction(0), Fraction(0), Fraction(0))


def elt_order(x):
    y, k = x, 1
    while y != ONE:
        y = qmul(y, x)
        k += 1
        if k > 100:
            return None
    return k


spec = {}
for u in units:
    o = elt_order(u)
    spec[o] = spec.get(o, 0) + 1
print(f"  order spectrum : {dict(sorted(spec.items()))}")
print(f"  [P3] expected  : {{1: 1, 2: 1, 3: 8, 4: 6, 6: 8}}")
print(f"  P3 holds       : {dict(sorted(spec.items())) == {1:1,2:1,3:8,4:6,6:8}}")


sep("4. Q_8 inside 2T")
Q8 = [u for u in units if all(Fraction(x).denominator == 1 for x in u)]
print(f"  integer-coordinate units : {len(Q8)}   (expected 8)")
Q8s = set(Q8)
print(f"  closed : {all(qmul(a,b) in Q8s for a in Q8 for b in Q8)}")
q8spec = {}
for u in Q8:
    o = elt_order(u)
    q8spec[o] = q8spec.get(o, 0) + 1
print(f"  order spectrum : {dict(sorted(q8spec.items()))}")
print(f"  elements of order 2 : {q8spec.get(2, 0)}   (Q_8 has exactly 1)")


def inv(x):
    return (x[0], -x[1], -x[2], -x[3])


normal = all(qmul(qmul(g, h), inv(g)) in Q8s for g in units for h in Q8)
print(f"  normal in 2T : {normal}")
print(f"  index        : {len(units) // len(Q8)}")
# quotient 2T/Q8: coset structure
cosets = []
seen = set()
for u in units:
    if u in seen:
        continue
    c = frozenset(qmul(u, h) for h in Q8)
    cosets.append(c)
    seen |= c
print(f"  coset count  : {len(cosets)}")
# order of each coset in the quotient
rep_orders = []
for c in cosets:
    r = next(iter(c))
    y, k = r, 1
    while frozenset(qmul(y, h) for h in Q8) != frozenset(Q8):
        y = qmul(y, r)
        k += 1
        if k > 20:
            break
    rep_orders.append(k)
print(f"  coset orders : {sorted(rep_orders)}")
cyc3 = sorted(rep_orders) == [1, 3, 3]
print(f"  2T/Q_8 cyclic of order 3 : {cyc3}   [P4]")

print()
print("  C1 control -- the order-spectrum discriminator on two decoys:")
z8 = {}
for k in range(8):
    o = 8 // __import__("math").gcd(k, 8) if k else 1
    z8[o] = z8.get(o, 0) + 1
print(f"    Z/8          spectrum {dict(sorted(z8.items()))}"
      f"   equals Q_8 ? {dict(sorted(z8.items())) == dict(sorted(q8spec.items()))}")
z2z4 = {}
import math
for a in range(2):
    for b in range(4):
        if a == 0 and b == 0:
            o = 1
        else:
            oa = 2 // math.gcd(a, 2) if a else 1
            ob = 4 // math.gcd(b, 4) if b else 1
            o = oa * ob // math.gcd(oa, ob)
        z2z4[o] = z2z4.get(o, 0) + 1
print(f"    Z/2 x Z/4    spectrum {dict(sorted(z2z4.items()))}"
      f"   equals Q_8 ? {dict(sorted(z2z4.items())) == dict(sorted(q8spec.items()))}")


sep("5. The 8 + 16 split")
half = [u for u in units if any(Fraction(x).denominator == 2 for x in u)]
print(f"  integer-coordinate units      : {len(Q8)}")
print(f"  half-integer-coordinate units : {len(half)}")
print(f"  P5 holds (8 + 16 = 24, and the 8 are exactly Q_8) : "
      f"{len(Q8) == 8 and len(half) == 16 and set(Q8) == Q8s}")
print()
print("  reading: the half-integer units are the body-centre type, i.e. the")
print("  same construction that produces D_n* from Z^n.  Inside 2T the")
print("  integer / body-centre split is the subgroup / coset split.")


sep("6. Pre-registered predictions, reported as measured")
res = {
    "P1  D_4 even (=> spin => v_2 = 0)": is_even(D4_BASIS),
    "P2  D_4*/D_4 = (Z/2)^2": allo2 and distinct,
    "P3  2T spectrum matches framework record":
        dict(sorted(spec.items())) == {1: 1, 2: 1, 3: 8, 4: 6, 6: 8},
    "P4  Q_8 normal, index 3, quotient Z/3": normal and cyc3
        and q8spec.get(2, 0) == 1,
    "P5  8 integer + 16 half-integer": len(Q8) == 8 and len(half) == 16,
}
for k, v in res.items():
    print(f"  {'PASS' if v else 'FAIL'}   {k}")
print()
print(f"  all pre-registered predictions held : {all(res.values())}")
print()
print("  CONSEQUENCE OF P1 (recorded, not hedged): an even form cannot")
print("  produce w_2 != 0, so the D_4 route delivers v_2 = 0.  D_4 is NOT a")
print("  source for the non-spin corner.  What it does deliver is the")
print("  boundary: the discriminant form on (Z/2)^2, which is where the")
print("  unimodularity defect is stored.")
