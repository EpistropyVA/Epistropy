"""V's configuration: cubes stacked along 111, SC#j = j·111 + {0,1}^3, consecutive cubes glued at a corner (SC#j's 111 = SC#j+1's 000).
Real origins = body centres (j+1/2)·111; glue points j·111 are integer points (their reflection ≡ identity mod 2: virtual origin).
Vertex k (address a_k) is placed at a point of the chain with coordinate ≡ a_k mod 2 — one per cube; e7 (111) only at glue/corner points.
Count embeddings of T for chain length L = 1, 2, 3 (L = 1 is K: must be 0, control). Embedding judge = LP of
`does_a_bigger_glued_block_embed_the_handshake_torus.pair_bad` (x4 = 0).
Pre-registered FAIL cell for 'two real origins suffice': L = 2 gives 0. Also read: deck-pair centres per embedding."""
import collections, itertools
import numpy as np
import does_the_next_period_plug_in_through_the_body_centre as M
from does_a_bigger_glued_block_embed_the_handshake_torus import pair_bad, PAIRS
def options(k, L):
    a = np.array(M.coord[k])
    pts = {tuple(int(x) for x in j * np.ones(3) + c) for j in range(L) for c in itertools.product((0, 1), repeat=3)}
    return sorted(p for p in pts if all((p[i] - a[i]) % 2 == 0 for i in range(3)))
for L in (1, 2, 3):
    opts = {k: options(k, L) for k in range(7)}
    hits = []
    for choice in itertools.product(*(opts[k] for k in range(7))):
        P = dict(enumerate(choice))
        if len(set(choice)) < 7:
            continue
        if all(not pair_bad(a, b, tuple(P[x] for x in a), tuple(P[x] for x in b)) for a, b in PAIRS):
            hits.append(P)
    cen = collections.Counter(tuple(sorted(tuple((np.add(P[a], P[b]) / 2).tolist()) for a, b in ((1, 5), (2, 3), (4, 6)))) for P in hits)
    print(f"L = {L}: options per vertex {[len(opts[k]) for k in range(7)]} · configs {np.prod([len(opts[k]) for k in range(7)])} · embeddings {len(hits)}", flush=True)
    for c, n in cen.most_common(4):
        print(f"    deck centres {c}: {n}")
    for P in hits[:2]:
        print("    e.g.", P)
