"""Can the deck (x -> x+111 on addresses: 1<->5, 2<->3, 4<->6, e7<->NULL) be kept as a geometric involution of an R^4 embedding of T
on which Frobenius phi is an isometry (R = rot120 on Q ⊕ I on P, `谱序列 ⟦锚:嵌入与Frobenius等距的取舍⟧`)?
Deck sigma(x) = S x + s commuting with R  ⟹  S|Q = eps·I (commutant of rot120 is C*, square 1 ⟹ ±1), S|P = B with B^2 = I, s ∈ P, (B+I)s = 0.
Types by dim Fix(sigma): 0 point reflection (centre a finite point) · 1, 2, 2', 3 (centre = the -1 eigenspace, at infinity).
Given V1 and sigma: V5 = sigma(V1), V3 = R V5 (since V5 = R^2 V3); the other deck pairs follow by commuting with R. NULL position = sigma(V0).
Proof gate: type 0 must give 0 (the three deck edges (1,5),(2,3),(4,6) are T-edges with common midpoint = the centre).
Pre-registered FAIL cells: 'deck must be dropped' fails if any dim>=1 type embeds; 'centre at infinity suffices' fails if all dim>=1 types give 0.
Positive control: unconstrained class b (V1, V3 free) must reproduce a nonzero rate (v563: 1001/3000).
"""
import sys

import numpy as np

from can_frobenius_be_an_isometry_of_an_embedded_handshake_torus import RB, build, embeds

rng = np.random.default_rng(1)
REFL = np.diag([1.0, -1.0])
TYPES = {  # name: (eps on Q, B on P, dim Fix)
    "dim0 point reflection (eps=-1, B=-I)": (-1, -np.eye(2), 0),
    "dim1 (eps=-1, B=refl)": (-1, REFL, 1),
    "dim2 fix P (eps=-1, B=I)": (-1, np.eye(2), 2),
    "dim2' fix Q+c (eps=+1, B=-I)": (+1, -np.eye(2), 2),
    "dim3 mirror (eps=+1, B=refl)": (+1, REFL, 3),
}


def sigma_of(eps, B):
    S = np.block([[eps * np.eye(2), np.zeros((2, 2))], [np.zeros((2, 2)), B]])
    # s in P with (B+I)s = 0: s = (0,0, w) with w in the -1 eigenspace of B
    w = rng.normal(size=2)
    w = w - (B @ w + w) / 2  # project onto -1 eigenspace
    s = np.r_[0.0, 0.0, w]
    assert np.allclose(S @ S, np.eye(4)) and np.allclose(S @ s + s, 0) and np.allclose(S @ RB, RB @ S)
    return lambda x: S @ x + s


def check_deck(V, sig):
    for a, b in ((1, 5), (2, 3), (4, 6)):
        assert np.allclose(sig(V[a]), V[b]) and np.allclose(sig(V[b]), V[a])


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    ctrl = sum(embeds(build(RB, np.r_[0, 0, rng.normal(size=2)], rng.normal(size=4), rng.normal(size=4))) for _ in range(N))
    print(f"positive control (class b, no deck): {ctrl} / {N} embed")
    assert ctrl > 0
    for name, (eps, B, d) in TYPES.items():
        hits, null_on_vertex = 0, 0
        ex = None
        for _ in range(N):
            sig = sigma_of(eps, B)
            v1 = rng.normal(size=4)
            v0 = np.r_[0, 0, rng.normal(size=2)]
            V = build(RB, v0, v1, RB @ sig(v1))
            check_deck(V, sig)
            if embeds(V):
                hits += 1
                ex = ex or (V, sig(v0))
        print(f"{name}: {hits} / {N} embed")
        if ex:
            V, null = ex
            print("   e.g. V0", np.round(V[0], 3).tolist(), " NULL=sigma(V0)", np.round(null, 3).tolist(),
                  " NULL==V0:", bool(np.allclose(null, V[0])))
        if d == 0:
            assert hits == 0, "proof gate: point-reflection deck cannot embed"
