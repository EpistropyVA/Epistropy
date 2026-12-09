"""Exhaustive backtracking version of `does_a_glued_block_of_cubes_embed_the_handshake_torus` for larger blocks (side N):
vertices lifted from K mod 2 into {0..N}^3; a face pair is tested as soon as all its vertices are placed (memoised on coordinates).
Gate: N = 2 must reproduce 0 (as the plain enumeration).  Read: embedding lifts per N, phi-invariant ones, translation classes.
"""
import itertools
import sys
from functools import lru_cache

import numpy as np

import does_the_next_period_plug_in_through_the_body_centre as M
from does_a_glued_block_of_cubes_embed_the_handshake_torus import lifts, phi_invariant

ORDER = [0, 1, 2, 4, 3, 6, 5]
PAIRS = [(a, b) for a, b in itertools.combinations(M.faces, 2)]
NEED = {k: [] for k in ORDER}
for a, b in PAIRS:
    last = max(set(a) | set(b), key=ORDER.index)
    NEED[last].append((a, b))


@lru_cache(maxsize=None)
def pair_bad(a, b, pa, pb):
    V = {}
    for k, p in zip(a, pa):
        V[k] = np.array([*p, 0.0], float)
    for k, p in zip(b, pb):
        V[k] = np.array([*p, 0.0], float)
    return M.bad_pair(V, a, b) or M.bad_pair(V, b, a)


def search(N):
    opts = {k: lifts(M.coord[k], N) for k in range(7)}
    P, out = {}, []

    def rec(i):
        if i == 7:
            out.append(dict(P))
            return
        k = ORDER[i]
        for w in opts[k]:
            P[k] = w
            if all(not pair_bad(a, b, tuple(P[x] for x in a), tuple(P[x] for x in b)) for a, b in NEED[k]):
                rec(i + 1)
        P.pop(k, None)

    rec(0)
    return out


if __name__ == "__main__":
    for N in [int(x) for x in sys.argv[1:]]:
        hits = search(N)
        inv = [P for P in hits if phi_invariant(P)]
        norm = {tuple(tuple(np.subtract(P[k], np.min([P[j] for j in range(7)], axis=0))) for k in range(7)) for P in hits}
        print(f"N = {N}: embedding lifts {len(hits)} · up to translation {len(norm)} · phi-invariant {len(inv)} · LP cache {pair_bad.cache_info().currsize}")
        for P in hits[:3]:
            print("   e.g.", P)
        sys.stdout.flush()
