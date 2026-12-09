"""Does the handshake still close when the gluing group is Q8 instead of F2^3?

`eight_translates_of_the_handshake.py`: the 8 translates T + b (b in F2^3) cover every triple
exactly twice, sum of classes = 0.  `the_passport_sphere_in_every_dimension.py` reading: the
8 vertices of the passport S^3 are also Q8 = {+-1, +-i, +-j, +-k}, where the deck is -1 = i^2
(non-split S⁰-extension of V4) while in F2^3 the deck 111 has no square root (split).
Test: replace translation by left multiplication in Q8.

Search space = claim space.  A bijection phi: F2^3 -> Q8 is admissible iff the deck goes to -1:
phi(x + 111) = -phi(x).  All admissible bijections are enumerated (8 * 6 * 4 * 2 = 384 = all
bijections sending the 4 deck pairs to the 4 {q, -q} pairs with either orientation).
Copies: g . phi(T), g in Q8.

Reduction (proved in the docstring, checked in the run): Q8 acts freely on 3-subsets (a
setwise-fixed triple forces g^3 = 1, and Q8 has no element of order 3), so the 56 triples
form 7 orbits of size 8 and  sum_g [g.F] = [orbit of F].  Hence
      sum_g [g . phi(T)]  =  sum over orbits O of  n_O [O],   n_O = #faces of phi(T) in O,
and closure (every triple of even multiplicity) <=> every n_O is even.
The same reduction for F2^3 translations gives n_O = 2 for all 7 orbits.

Predictions registered before the run: none on the outcome (the reading).  Reported:
  Q1  liveness: Q8 multiplication table is a group of order 8 with unique involution -1;
      the free-action claim (7 orbits of size 8 on triples) for Q8 and for F2^3.
  Q2  control: F2^3 translations reproduce n_O = (2,...,2), closed.
  Q3  measured: over the 384 admissible bijections, the distribution of the orbit-hit
      vector n_O and how many close.
  Q4  measured: the same over all 8! = 40320 bijections (deck not required to go to -1).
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
pts = list(range(1, 8))
fano = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}
twin = {frozenset(inv(x) for x in L) for L in fano}
T = fano | twin
E7 = 1

# Q8 as unit quaternions with integer coordinates
units = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
Q = [tuple(s * c for c in u) for u in units for s in (1, -1)]


def qmul(p, q):
    a1, b1, c1, d1 = p
    a2, b2, c2, d2 = q
    return (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2, a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
            a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2, a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2)


qi = {q: i for i, q in enumerate(Q)}
M = [[qi[qmul(Q[a], Q[b])] for b in range(8)] for a in range(8)]
ONE, NEG = qi[(1, 0, 0, 0)], qi[(-1, 0, 0, 0)]
closed_mul = all(M[a][b] in range(8) for a in range(8) for b in range(8))
invols = [a for a in range(8) if a != ONE and M[a][a] == ONE]
gate("Q1 Q8: closed table, unique involution -1, and -1 = i^2", closed_mul and invols == [NEG] and M[qi[(0, 1, 0, 0)]][qi[(0, 1, 0, 0)]] == NEG)

triples = [frozenset(c) for c in itertools.combinations(range(8), 3)]


def orbits(act):
    seen, orbs = set(), []
    for t in triples:
        if t in seen:
            continue
        o = {frozenset(act(g, x) for x in t) for g in range(8)}
        seen |= o
        orbs.append(o)
    return orbs


orbQ = orbits(lambda g, x: M[g][x])
orbF = orbits(lambda g, x: g ^ x)
gate("Q1 free action on triples: 7 orbits of size 8 (Q8 and F2^3)",
     sorted(map(len, orbQ)) == [8] * 7 and sorted(map(len, orbF)) == [8] * 7)
oidQ = {t: i for i, o in enumerate(orbQ) for t in o}
oidF = {t: i for i, o in enumerate(orbF) for t in o}


def hits(faces, oid):
    c = Counter(oid[f] for f in faces)
    return tuple(sorted(c.get(i, 0) for i in range(7)))


def closed_direct(faces, act):
    m = Counter(frozenset(act(g, x) for x in f) for g in range(8) for f in faces)
    return all(v % 2 == 0 for v in m.values()), m


hF = hits(T, oidF)
cF, _ = closed_direct(T, lambda g, x: g ^ x)
gate("Q2 control: F2^3 translations give n_O = (2,...,2) and close", hF == (2,) * 7 and cF, str(hF))

# admissible bijections: deck pairs {x, x^E7} -> {q, -q}
pairsF = sorted({tuple(sorted((x, x ^ E7))) for x in range(8)})
pairsQ = sorted({tuple(sorted((q, M[NEG][q]))) for q in range(8)})
admissible = []
for perm in itertools.permutations(range(4)):
    for flips in itertools.product((0, 1), repeat=4):
        phi = {}
        for (x, y), k, f in zip(pairsF, perm, flips):
            q, nq = pairsQ[k]
            phi[x], phi[y] = (q, nq) if not f else (nq, q)
        admissible.append(phi)
gate("liveness: 384 admissible bijections, each sends the deck to -1",
     len(admissible) == 384 and all(phi[x ^ E7] == M[NEG][phi[x]] for phi in admissible for x in range(8)))


def evaluate(phis, check_direct=0):
    dist, n_closed, agree = Counter(), 0, True
    for idx, phi in enumerate(phis):
        img = [frozenset(phi[x] for x in f) for f in T]
        h = hits(img, oidQ)
        cl = all(v % 2 == 0 for v in h)
        dist[h] += 1
        n_closed += cl
        if idx < check_direct:
            agree &= closed_direct(img, lambda g, x: M[g][x])[0] == cl
    return dist, n_closed, agree


if __name__ == "__main__":
    distA, nA, agreeA = evaluate(admissible, check_direct=384)
    gate("check: orbit-parity criterion agrees with direct multiplicity count (384/384)", agreeA)
    measured("Q3 admissible (deck -> -1): closed / total", f"{nA} / 384")
    measured("Q3 admissible: orbit-hit vectors n_O (sorted) -> count", str(dict(distA.most_common())))
    allb = [dict(zip(range(8), p)) for p in itertools.permutations(range(8))]
    distB, nB, _ = evaluate(allb)
    measured("Q4 all 8! bijections: closed / total", f"{nB} / 40320")
    measured("Q4 all bijections: orbit-hit vectors n_O -> count", str(dict(distB.most_common(6))) + " ...")

    n = sum(v for _, v in VERDICTS)
    print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
