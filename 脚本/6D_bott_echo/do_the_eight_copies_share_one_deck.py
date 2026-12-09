"""Do the eight copies share one deck involution?  The centre that survives mod 2.

Reading under test: "8 W² share 1 observation origin" is realised not as a shared POINT but
as a shared S⁰-ACTION: the antipodal involution of each copy (label x -> x xor 111, the
occupant translation a = the deck of x -> x^2 + x, `互洽（二） ⟦锚:占用者是甲板⟧`).

Two statements.
  (1) Centres in Z^3 (`W² §4.5` tiling, Z^3 -> F2^3).  The 2x2x2 block of 8 unit cubes
      -b + {0,1}^3 has centre 0 (a lattice point); each unit cube has centre
      c_b = -b + (1/2)(1,1,1) (a half-lattice point, not in Z^3).
      K1  inversion about the block centre, x -> -x, is the identity mod 2.
      K2  inversion about each unit-cube centre, x -> 2 c_b - x, is x -> x + 111 mod 2,
          the same map for all 8 cubes.
      K3  the 4 S⁰ of one cube (pairs {x, x+111}) are segments through its centre in R^3
          and pairwise disjoint as subsets of F2^3 (the crossing point is not in F2^3).
  (2) Across the six gluings of `where_do_the_eight_absences_sit.py` +
      `glue_at_e7_and_the_two_fanos_of_the_rigid_shell.py` (A, A', B, C, D, E): for each
      copy b let phi_b be loc(b, x) -> loc(b, x xor 111) on its 8 locations.
      K4  the phi_b agree wherever they overlap and assemble into ONE involution of the
          location set  <=>  gluing A.  (prediction: A yes; A', B, C, D, E no)
      K5  measured: closure of the 8 T in each gluing next to K4 (from the earlier runs,
          recomputed here).  Co-occurrence across 6 gluings is a correlation, not a
          mechanism.
      Ablation (registered): in A with Fano faces only, the deck is still one involution but
      the 8 copies are NOT closed ==> a shared deck is not sufficient for closure; the
      multiplicative twin is the other half.
Control.  K4's consistency test must be able to fail (it is predicted to fail on 5 of 6).
"""
import sys
import io
import itertools
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS, MEASURED = [], []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def measured(name, detail):
    MEASURED.append(name)
    print(f"  [MEASURED] {name} -- {detail}")


def mul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1101 << (d - 3)
    return r


inv = lambda x: next(y for y in range(1, 8) if mul(x, y) == 1)
beta = 0b010
nb = [beta, mul(beta, beta), mul(mul(beta, beta), mul(beta, beta))]
lab = {}
for c in itertools.product((0, 1), repeat=3):
    v = 0
    for ci, bb in zip(c, nb):
        if ci:
            v ^= bb
    lab[v] = c
wt = lambda x: sum(lab[x])
pts = list(range(1, 8))
fano = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}
twin = {frozenset(inv(x) for x in L) for L in fano}
T = fano | twin
sgn = lambda c: tuple(1 - 2 * ci for ci in c)
E7 = 1                                                   # label 111

# ---- (1) centres in Z^3
from fractions import Fraction as Fr
cube_pts = list(itertools.product((0, 1), repeat=3))
mod2 = lambda v: tuple(int(c) % 2 for c in v)
gate("K1 inversion about the block centre 0 is the identity mod 2",
     all(mod2(tuple(-c for c in p)) == mod2(p) for p in itertools.product((-1, 0, 1), repeat=3)))
ok2 = True
for b in cube_pts:
    c = tuple(Fr(-bi) + Fr(1, 2) for bi in b)
    for p in itertools.product((-1, 0, 1), repeat=3):
        img = tuple(2 * ci - pi for ci, pi in zip(c, p))
        ok2 &= all(q.denominator == 1 for q in img) and mod2(img) == tuple((pi + 1) % 2 for pi in p)
gate("K2 inversion about each of the 8 unit-cube centres is x -> x + 111 mod 2 (same map, 8/8)", ok2)
pairs = {frozenset((p, tuple(1 - c for c in p))) for p in cube_pts}
mids = {tuple(Fr(a + b, 2) for a, b in zip(*sorted(P))) for P in pairs}
gate("K3 the 4 S⁰ of the cube share one R^3 midpoint (1/2,1/2,1/2), not a point of {0,1}^3; pairwise disjoint in F2^3",
     len(pairs) == 4 and mids == {(Fr(1, 2),) * 3} and len(set().union(*pairs)) == 8)


# ---- (2) six gluings
def loc_A(b, x):
    return ('A',) + tuple(s * t for s, t in zip(sgn(lab[x]), sgn(lab[b])))


def loc_Ap(b, x):
    return ('Z',) + tuple(xi - bi for xi, bi in zip(lab[x], lab[b]))


def loc_B(b, x):
    if wt(x) != 2:
        return ('d',) + loc_A(b, x)[1:]
    k = lab[x].index(0)
    sigma = tuple(-s for s in sgn(lab[b]))
    v = [0, 0, 0]
    v[k] = -sigma[k]
    return ('a',) + tuple(v)


def loc_C(b, x):
    return ('Z',) + tuple(s * xi for s, xi in zip(sgn(lab[b]), lab[x]))


def loc_D(b, x):
    return ('o',) if x == 0 else ('w', b, x)


def loc_E(b, x):
    return ('Z',) + tuple(s * (xi - 1) for s, xi in zip(sgn(lab[b]), lab[x]))


GL = {"A": loc_A, "A'": loc_Ap, "B": loc_B, "C": loc_C, "D": loc_D, "E": loc_E}


def one_deck(loc):
    phi, clash = {}, 0
    for b in range(8):
        for x in range(8):
            s, t = loc(b, x), loc(b, x ^ E7)
            if s in phi and phi[s] != t:
                clash += 1
            phi.setdefault(s, t)
    invol = all(phi.get(t) == s for s, t in phi.items())
    return clash == 0 and invol, clash


def closed(loc, faces):
    m = Counter(frozenset(loc(b, x) for x in f) for b in range(8) for f in faces)
    return all(v % 2 == 0 for v in m.values())


rows = {}
for tag, loc in GL.items():
    deck, clash = one_deck(loc)
    cl = closed(loc, T)
    rows[tag] = (deck, cl)
    measured(f"K4/K5 {tag}: one deck involution / clashes / 8 T closed", f"{deck} / {clash} / {cl}")
gate("K4 the 8 decks assemble into one involution exactly in gluing A",
     [t for t, (d, _) in rows.items() if d] == ["A"])
gate("control: the consistency test fails somewhere", any(not d for d, _ in rows.values()))
gate("K5 across the six gluings, 'one deck' and 'closed' co-occur (both only in A)",
     all(d == c for d, c in rows.values()))
gate("ablation: A with Fano faces only -- one deck, NOT closed (shared deck is not sufficient)",
     one_deck(loc_A)[0] and not closed(loc_A, fano))

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
