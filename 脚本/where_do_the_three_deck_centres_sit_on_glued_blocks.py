"""N=3 glued-block embeddings of T (156): no O_h ⋉ Z^3 element realizes the deck (`which_cube_symmetry_carries_the_deck_on_glued_blocks_results.txt`,
positive control K -> inversion found). The deck survives only pairwise: each deck pair (1,5), (2,3), (4,6) has its own midpoint = a unit-cube
centre (forced by coord ≡ address mod 2), three distinct (forced by embedding). Informative read: geometry of the three centres —
collinear? direction of their line (111-type or not)? block centre (3/2)·111 among them? Saves the embeddings to _hits.json.
Pre-registered: reading 'two origins on one 111 line' fails if no embedding has two centres on a common 111-direction line."""
import collections, json
import numpy as np
from does_a_bigger_glued_block_embed_the_handshake_torus import search
hits = search(3)
json.dump([{str(k): list(v) for k, v in P.items()} for P in hits], open("where_do_the_three_deck_centres_sit_on_glued_blocks_hits.json", "w"))
C = collections.Counter()
for P in hits:
    p = {k: np.array(v, float) for k, v in P.items()}
    c = [(p[a] + p[b]) / 2 for a, b in ((1, 5), (2, 3), (4, 6))]
    d1, d2 = c[1] - c[0], c[2] - c[0]
    col = np.linalg.matrix_rank(np.c_[d1, d2], tol=1e-9) <= 1
    on111 = sum(1 for i, j in ((0, 1), (0, 2), (1, 2)) if np.allclose(np.abs(c[i] - c[j]), abs((c[i] - c[j])[0])))
    blk = sum(np.allclose(x, 1.5) for x in c)
    C[(f"collinear={col}", f"pairs on a 111-type line={on111}", f"block centre={blk}")] += 1
print(f"N=3 embeddings {len(hits)}")
for k, v in sorted(C.items(), key=lambda kv: -kv[1]):
    print(f"  {v:3d}  {k}")
