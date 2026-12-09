"""3D glued blocks need N = 3 (27 cubes) to embed T (N = 2: 0/512). Does borrowing a 4th axis replace that decompression?
Vertices: first three coords as in the N-block lifts (≡ address mod 2, in {0..N}^3), 4th coord in {0..h}. Embedding judged in R^4 by the
LP `does_the_next_period_plug_in_through_the_body_centre.bad_pair` (both directions), backtracking with per-pair memo.
Gates: (N=1, h=0) = K must give 0 · (N=3, h=0) must reproduce 156 is too slow here — instead the known N=3 embedding (x4 = 0) must pass.
Pre-registered FAIL cell for '4th axis replaces 3D decompression': (N=2, h=1) gives 0. Also reported: (N=1, h=1), (N=2, h=2)."""
import itertools, sys
from functools import lru_cache
import numpy as np
import does_the_next_period_plug_in_through_the_body_centre as M
from does_a_glued_block_of_cubes_embed_the_handshake_torus import lifts
from does_a_bigger_glued_block_embed_the_handshake_torus import ORDER, NEED, PAIRS
@lru_cache(maxsize=None)
def bad(a, b, pa, pb):
    V = {k: np.array(p, float) for k, p in zip(a, pa)}
    V.update({k: np.array(p, float) for k, p in zip(b, pb)})
    return M.bad_pair(V, a, b) or M.bad_pair(V, b, a)
def ok(P):
    return all(not bad(a, b, tuple(P[x] for x in a), tuple(P[x] for x in b)) for a, b in PAIRS)
def search(N, h):
    opts = {k: [(*w, t) for w in lifts(M.coord[k], N) for t in range(h + 1)] for k in range(7)}
    P, out = {}, []
    def rec(i):
        if i == 7:
            out.append(dict(P)); return
        k = ORDER[i]
        for w in opts[k]:
            if w in P.values():
                continue
            P[k] = w
            if all(not bad(a, b, tuple(P[x] for x in a), tuple(P[x] for x in b)) for a, b in NEED[k]):
                rec(i + 1)
        P.pop(k, None)
    rec(0)
    return out, opts
known = {0: (1, 1, 1), 1: (1, 0, 0), 2: (0, 3, 0), 4: (2, 2, 1), 3: (1, 2, 1), 6: (1, 1, 2), 5: (2, 1, 3)}
assert ok({k: (*v, 0) for k, v in known.items()}), "positive control: known N=3 embedding must pass in R^4 with x4 = 0"
print("positive control passed", flush=True)
for N, h in [(1, 0), (1, 1), (2, 1), (2, 2)]:
    hits, opts = search(N, h)
    nopt = [len(opts[k]) for k in range(7)]
    print(f"N={N} h={h}: options {nopt} · configs {int(np.prod(nopt))} · embeddings {len(hits)}", flush=True)
    if (N, h) == (1, 0):
        assert len(hits) == 0, "K control"
    for P in hits[:2]:
        print("   e.g.", P, flush=True)
