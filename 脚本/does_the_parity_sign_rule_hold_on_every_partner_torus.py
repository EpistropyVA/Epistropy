"""Does the sign rule read off tonight hold on every handshake torus, not just T = F ∪ m(F)?

Rule (pre-registered, from `where_do_the_next_period_edges_cross`): a collision centre is lifted along e4 by s·1/2 with
    s = (-1)^(dim of the cube cell it is the centre of)   (up to one global flip)
i.e. the kind of centre is carried by the S^0 sign (binary first), not by the 1/2-vs-1 coordinate.
Carriers: F = linear Fano on F2^3\\0 at K coordinates (`谱序列 ⟦锚:定向由闭合给出⟧`); its 8 partners G (Fano planes sharing no line
with F, `谱序列 ⟦锚:σ住不进环面⟧`). All share the edge set K7 ⟹ the same collision centres; triangles differ.
Cells:
    A1 rule configuration: 0 edge–edge crossings and embeds in R^4 (LP of `does_the_next_period_plug_in_through_the_body_centre`)
       on every partner — FAIL cell: any partner with a crossing or an LP failure
    A2 every crossing point of every other configuration has denominator 3 — FAIL cell: any other denominator
    A3 zero-crossing configurations are exactly the rule pair — FAIL cell: any other zero-crossing configuration
Exact rationals throughout for crossings (Fraction, Cramer on 2x2 minors).
"""
import itertools
from fractions import Fraction as Fr
from math import lcm

import numpy as np

import does_the_next_period_plug_in_through_the_body_centre as M

PTS = list(range(1, 8))                              # nonzero vectors of F2^3 as ints 1..7, bit i = axis i
vec = lambda v: tuple((v >> i) & 1 for i in range(3))


def fano_planes():
    """all 30 Fano planes on the 7 labels: line sets closed as a projective plane (each pair in exactly one line)."""
    triples = list(itertools.combinations(PTS, 3))
    out = []

    def rec(lines, covered):
        if len(lines) == 7:
            out.append(frozenset(lines))
            return
        pair = next(p for p in itertools.combinations(PTS, 2) if frozenset(p) not in covered)
        for t in triples:
            if set(pair) <= set(t):
                ps = {frozenset(q) for q in itertools.combinations(t, 2)}
                if not ps & covered and all(len(set(t) & set(L)) <= 1 for L in lines):
                    rec(lines + [t], covered | ps)

    rec([], set())
    return list(set(out))


PLANES = fano_planes()
F = frozenset(tuple(sorted((a, b, a ^ b))) for a in PTS for b in PTS if a < b)
assert len(PLANES) == 30 and F in PLANES
PARTNERS = [G for G in PLANES if not (G & F)]
assert len(PARTNERS) == 8

mid = lambda a, b: tuple(Fr(x + y, 2) for x, y in zip(vec(a), vec(b)))
EDGES = list(itertools.combinations(PTS, 2))
use = {}
for e in EDGES:
    use.setdefault(mid(*e), []).append(e)
CENTRES = sorted(c for c, es in use.items() if len(es) >= 2)
BLOCKED = [e for e in EDGES if mid(*e) in CENTRES]
cell_dim = lambda c: sum(1 for x in c if x.denominator == 2)
RULE = tuple((-1) ** cell_dim(c) for c in CENTRES)
RULE_PAIR = {RULE, tuple(-s for s in RULE)}


def build(faces, signs):
    V = {k: list(map(Fr, vec(k))) + [Fr(0)] for k in PTS}
    newv = {}
    for e in BLOCKED:
        i = CENTRES.index(mid(*e))
        newv[e] = ("c", i)
        V[("c", i)] = list(CENTRES[i]) + [Fr(signs[i], 2)]
    tris = []
    for (a, b, c) in faces:
        cut = {frozenset(e): newv[e] for e in BLOCKED if set(e) <= {a, b, c}}
        m = lambda x, y: cut.get(frozenset((x, y)))
        mab, mbc, mca = m(a, b), m(b, c), m(c, a)
        n = sum(x is not None for x in (mab, mbc, mca))
        if n == 0:
            tris.append((a, b, c))
        elif n == 3:
            tris += [(a, mab, mca), (b, mbc, mab), (c, mca, mbc), (mab, mbc, mca)]
        else:
            for (p, q, r, mpq, mqr, mrp) in ((a, b, c, mab, mbc, mca), (b, c, a, mbc, mca, mab), (c, a, b, mca, mab, mbc)):
                if n == 1 and mpq is not None:
                    tris += [(p, mpq, r), (mpq, q, r)]
                    break
                if n == 2 and mpq is not None and mqr is not None:
                    tris += [(mpq, q, mqr), (p, mpq, mqr), (p, mqr, r)]
                    break
    return V, tris


def seg_cross(P0, P1, Q0, Q1):
    """exact: P0 + s(P1-P0) = Q0 + t(Q1-Q0), s,t in [0,1]; None if no point or collinear overlap (flagged separately)."""
    u = [b - a for a, b in zip(P0, P1)]
    v = [b - a for a, b in zip(Q0, Q1)]
    w = [b - a for a, b in zip(P0, Q0)]           # s u - t v = w
    for i, j in itertools.combinations(range(len(u)), 2):
        det = u[i] * (-v[j]) - (-v[i]) * u[j]
        if det != 0:
            s = (w[i] * (-v[j]) - (-v[i]) * w[j]) / det
            t = (u[i] * w[j] - w[i] * u[j]) / det
            if all(s * u[k] - t * v[k] == w[k] for k in range(len(u))) and 0 <= s <= 1 and 0 <= t <= 1:
                return tuple(a + s * x for a, x in zip(P0, u))
            return None
    # parallel: collinear overlap?
    rank1 = all(w[i] * u[j] == w[j] * u[i] for i, j in itertools.combinations(range(len(u)), 2))
    return "collinear" if rank1 else None


def crossings(V, tris):
    E = {frozenset(e) for t in tris for e in itertools.combinations(t, 2)}
    out = []
    for e1, e2 in itertools.combinations(E, 2):
        if e1 & e2:
            continue
        (a, b), (c, d) = tuple(e1), tuple(e2)
        p = seg_cross(V[a], V[b], V[c], V[d])
        if p is not None:
            out.append(p)
    return out


def embeds_lp(V, tris):
    Vf = {k: np.array([float(x) for x in v]) for k, v in V.items()}
    for t1, t2 in itertools.combinations(tris, 2):
        if len(set(t1) & set(t2)) == 3:
            continue
        if M.bad_pair(Vf, t1, t2) or M.bad_pair(Vf, t2, t1):
            return False
    return True


if __name__ == "__main__":
    print(f"centres {[tuple(map(str, c)) for c in CENTRES]} · cell dims {[cell_dim(c) for c in CENTRES]} · rule {RULE} · blocked {len(BLOCKED)}")
    # gate: tonight's carrier is one of the partners and reproduces tonight's readings
    toint = lambda k: sum(b << i for i, b in enumerate(M.coord[k]))
    TONIGHT = frozenset(tuple(sorted(toint(k) for k in L)) for L in M.G)
    assert frozenset(tuple(sorted(toint(k) for k in L)) for L in M.F) == F and TONIGHT in PARTNERS, "gate: tonight's carrier"
    print(f"gate: tonight's T = F ∪ m(F) is partner {PARTNERS.index(TONIGHT)}")
    a1 = a2 = a3 = True
    for gi, G in enumerate(PARTNERS):
        faces = sorted(F | G)
        zero, dens, collin = [], set(), 0
        for signs in itertools.product((1, -1), repeat=len(CENTRES)):
            V, tris = build(faces, signs)
            cr = crossings(V, tris)
            collin += sum(1 for p in cr if p == "collinear")
            pts = [p for p in cr if p != "collinear"]
            dens |= {lcm(*(x.denominator for x in p)) for p in pts}
            if not cr:
                zero.append(signs)
        rule_emb = [embeds_lp(*build(faces, s)) for s in sorted(RULE_PAIR)]
        ok1 = set(RULE_PAIR) <= set(zero) and all(rule_emb)
        ok2 = dens <= {3}
        ok3 = set(zero) == RULE_PAIR
        a1, a2, a3 = a1 and ok1, a2 and ok2, a3 and ok3
        print(f"partner {gi}: zero-crossing configs {len(zero)} {zero if not ok3 else ''} · rule embeds (LP) {rule_emb} · "
              f"crossing denominators {sorted(dens)} · collinear overlaps {collin} · A1 {ok1} A2 {ok2} A3 {ok3}")
    print(f"A1 {a1} · A2 {a2} · A3 {a3}")
