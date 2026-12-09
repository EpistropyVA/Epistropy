"""On the N=3 glued-block embeddings of T (SC lattice coordinates ≡ address mod 2, no phi imposed; 156 per
`does_a_bigger_glued_block_embed_the_handshake_torus_results.txt`): which element g = (A ∈ O_h signed permutation, t ∈ Z^3) maps every
vertex to its deck partner (1<->5, 2<->3, 4<->6)? Classify A by (det, trace) -> conjugacy class of O_h.
Gate (proof): inversion -I never occurs (three deck edges would share a midpoint). Pre-registered FAIL cell for 'deck lifts along a
coordinate C4 axis': class C4 (det +1, trace 1) count = 0. Also reported: image of e7 under g (where NULL would sit)."""
import collections
import itertools
import numpy as np
from does_a_bigger_glued_block_embed_the_handshake_torus import search
DECK = {1: 5, 5: 1, 2: 3, 3: 2, 4: 6, 6: 4}
OH = [np.diag(s) @ np.eye(3)[list(p)] for p in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)]
CLS = {(1, 3): "E", (1, -1): "C2 (axis or edge)", (1, 0): "C3", (1, 1): "C4",
       (-1, -3): "inversion -I", (-1, 1): "mirror", (-1, 0): "S6", (-1, -1): "S4"}
def name(A):
    d, tr = round(np.linalg.det(A)), int(round(np.trace(A)))
    if (d, tr) == (1, -1):  # C2 about coordinate axis vs about face diagonal
        return "C2 coord axis" if np.allclose(np.abs(np.diag(A)), 1) else "C2' diagonal"
    if (d, tr) == (-1, 1):
        return "mirror coord" if np.allclose(np.abs(np.diag(A)), 1) else "mirror diag"
    return CLS[(d, tr)]
hits = search(3)
print(f"N = 3 embeddings: {len(hits)}", flush=True)
cnt, none, per = collections.Counter(), 0, []
for P in hits:
    p = {k: np.array(v, float) for k, v in P.items()}
    found = []
    for A in OH:
        t = p[5] - A @ p[1]
        if all(np.allclose(A @ p[k] + t, p[DECK[k]]) for k in DECK):
            found.append(name(A))
    none += not found
    cnt.update(set(found))
    per.append(tuple(sorted(found)))
print(f"no O_h ⋉ Z^3 element realizes the deck: {none} / {len(hits)}")
print("embeddings in which a class realizes the deck:", dict(cnt))
print("per-embedding class sets (top):", collections.Counter(per).most_common(6))
assert cnt.get("inversion -I", 0) == 0, "proof gate"
