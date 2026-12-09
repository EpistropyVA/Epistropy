"""Check of the parity argument behind `can_frobenius_be_an_isometry_of_an_embedded_handshake_torus` class (b):
T ∩ P = {V0, centroid(1,2,4), centroid(3,5,6)}; closed T · proper plane P = 0 ⟹ local indices sum to 0.
Face centroids are transverse (±1); vertex 0 contributes the winding w of its link (1 3 2 6 4 5) projected to Q ⟹ w ∈ {1, -2}.
Prediction: every embedding sample has w = -2 (sign convention: winding measured in the orientation of R on Q), and every w = 1 sample fails.
FAIL cell: an embedding sample with w = 1. Also: rerun the hits at EPS 1e-3.
"""
import numpy as np

import can_frobenius_be_an_isometry_of_an_embedded_handshake_torus as C

rng = np.random.default_rng(1)
LINK = [1, 3, 2, 6, 4, 5]


def winding(V):
    ang = [np.arctan2(V[k][1], V[k][0]) for k in LINK]     # Q = first two coordinates in class (b)
    tot = 0.0
    for a, b in zip(ang, ang[1:] + ang[:1]):
        d = (b - a + np.pi) % (2 * np.pi) - np.pi
        tot += d
    return round(tot / (2 * np.pi))


if __name__ == "__main__":
    from collections import Counter
    tab = Counter()
    eps_ok = 0
    hits = 0
    for _ in range(1500):
        v0 = np.r_[0, 0, rng.normal(size=2)]
        V = C.build(C.RB, v0, rng.normal(size=4), rng.normal(size=4))
        e = C.embeds(V)
        tab[(winding(V), e)] += 1
        if e:
            hits += 1
            orig = C.M.bad_pair
            eps_ok += all(not (orig(V, a, b, 1e-3) or orig(V, b, a, 1e-3)) for a, b in __import__("itertools").combinations(C.M.faces, 2))
    for k in sorted(tab):
        print(f"winding {k[0]:>2} · embeds {k[1]!s:<5}: {tab[k]}")
    print(f"FAIL cell (embeds with winding 1): {tab[(1, True)]} · hits robust at EPS 1e-3: {eps_ok}/{hits}")
