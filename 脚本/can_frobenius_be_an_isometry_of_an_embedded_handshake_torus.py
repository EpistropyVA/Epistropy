"""Is there a linear embedding of T = F ∪ m(F) in R^4 on which Frobenius phi (beta^k -> beta^2k) acts as an isometry?
(K cube: phi isometric, T not embedded; ∂C(7,4): T embedded, phi not isometric — `谱序列 ⟦锚:维数梯与三族排序⟧`; v562 geometry arm: no
framework coordinates with both.)
phi on vertices: 0 fixed, (1 2 4), (3 6 5). Equivariant ansatz V[2k mod 7] = R V[k], R in O(4) of order 3, two classes:
    (a) R = rot120 ⊕ rot120  — Fix R = 0 ⟹ V0 = 0 (centre), free V1, V3 (8 params)   [rot120 ⊕ rot240 is O(4)-conjugate: same answer]
    (b) R = rot120 ⊕ I2      — V0 in Fix R (2 params), free V1, V3 (10 params)
Random Gaussian sampling, N per class; embedding judged by the LP of `does_the_next_period_plug_in_through_the_body_centre` (both directions).
Gate (positive control): trig moment model with frequencies (1,2) embeds (it is ×2-equivariant? no — it is only a control for the judge).
Pre-registered: FAIL cell for 'compatible' = 0 hits in both classes (then compatibility unsupported, not disproved).
"""
import itertools
import sys

import numpy as np

import does_the_next_period_plug_in_through_the_body_centre as M

rng = np.random.default_rng(0)
c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
r120 = np.array([[c, -s], [s, c]])
Z = np.zeros((2, 2))
RA = np.block([[r120, Z], [Z, r120]])
RB = np.block([[r120, Z], [Z, np.eye(2)]])


def embeds(V):
    for t1, t2 in itertools.combinations(M.faces, 2):
        if M.bad_pair(V, t1, t2) or M.bad_pair(V, t2, t1):
            return False
    return True


def build(R, v0, v1, v3):
    V = {0: v0, 1: v1, 3: v3}
    for k in (1, 3):
        x = V[k]
        for _ in range(2):
            k2 = (2 * k) % 7
            V[k2] = R @ x
            x, k = V[k2], k2
    assert len(V) == 7
    return V


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    ctrl = {k: np.array([f(2 * np.pi * q * k / 7) for q in (1, 2) for f in (np.cos, np.sin)]) for k in range(7)}
    assert embeds(ctrl), "positive control"
    for name, R in (("a rot120+rot120", RA), ("b rot120+id", RB)):
        assert np.allclose(np.linalg.matrix_power(R, 3), np.eye(4))
        hits = []
        for _ in range(N):
            v0 = np.zeros(4) if name.startswith("a") else np.r_[0, 0, rng.normal(size=2)]
            V = build(R, v0, rng.normal(size=4), rng.normal(size=4))
            # phi must map faces to faces (sanity: equivariance is only meaningful if phi ∈ Aut(T))
            if embeds(V):
                hits.append(V)
        print(f"class {name}: {len(hits)} / {N} embed")
        if hits:
            V = hits[0]
            print("   example:", {k: np.round(v, 3).tolist() for k, v in sorted(V.items())})
    phi_ok = {tuple(sorted((2 * x) % 7 for x in f)) for f in M.faces} == set(M.faces)
    print(f"sanity: phi maps the 14 faces onto themselves: {phi_ok}")
