"""Realise T = F ∪ m(F) not on one SC cube but on a glued block: each vertex is lifted from its F2^3 address (K coordinates) to Z^3,
coordinates congruent mod 2 (address kept, carry chosen), inside a block of side N (coords in {0..N}).
N = 2 is the W^3 block of 8 unit cubes (`互洽（二） ⟦锚:共享的是甲板⟧`: its 8 cube centres are distinct, all reduce to x -> x+111 mod 2).
Does T embed linearly in R^3?  (Abstract T embeds in R^3: Császár.)
Gate: N = 1 (= K, single cube) must fail.  FAIL cell for 'gluing resolves the deck collision': 0 embedding lifts at N = 2.
Read: embedding lifts per N; how many are invariant under the Frobenius coordinate rotation (phi stays an isometry;
⚠ only isometries of the form 'coordinate rotation + translation' are checked, more general ones are not);
whether the three edges {x, x+1} keep a common midpoint.
"""
import itertools
import sys

import numpy as np

import does_the_next_period_plug_in_through_the_body_centre as M


def lifts(v, N):
    return [w for w in itertools.product(*[range(b, N + 1, 2) for b in v])]


def embeds(P):
    V = {k: np.array([*P[k], 0.0], float) for k in range(7)}
    for t1, t2 in itertools.combinations(M.faces, 2):
        if M.bad_pair(V, t1, t2) or M.bad_pair(V, t2, t1):
            return False
    return True


rot = lambda w: (w[2], w[0], w[1])
phi_k = lambda k: (2 * k) % 7


def phi_invariant(P):
    # phi maps vertex k to 2k and must act as the coordinate rotation (about the block's 111 diagonal)
    return all(rot(P[k]) == P[phi_k(k)] or P[phi_k(k)] == (rot(rot(P[k]))) for k in range(7)) and \
        len({tuple(np.subtract(P[phi_k(k)], rot(P[k]))) for k in range(7)}) == 1


if __name__ == "__main__":
    assert not embeds({k: M.coord[k] for k in range(7)}), "gate: single cube must fail"
    print("gate: N = 1 (K) does not embed — ok")
    for N in [int(x) for x in sys.argv[1:]] or [2]:
        opts = [lifts(M.coord[k], N) for k in range(7)]
        total = int(np.prod([len(o) for o in opts]))
        hits = []
        for combo in itertools.product(*opts):
            P = dict(enumerate(combo))
            if embeds(P):
                hits.append(P)
        inv = [P for P in hits if phi_invariant(P)]
        common = sum(1 for P in hits if len({tuple((np.add(P[a], P[b])) / 2) for a, b in ((1, 5), (2, 3), (4, 6))}) == 1)
        print(f"N = {N}: lifts {total} · embedding {len(hits)} · phi-invariant (phi an isometry) {len(inv)} · "
              f"embedders keeping one common deck midpoint for {{x,x+1}} {common}")
        for P in hits[:3]:
            print("   e.g.", {k: P[k] for k in range(7)})
