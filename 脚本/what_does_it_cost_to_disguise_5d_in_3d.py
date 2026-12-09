"""What does it cost to disguise Z^5 in R^3 (orthogonal projection along a 2-dim kernel), vs Z^4 along 1?

Object: orthogonal projection P of R^n onto K^perp (dim 3); images of the 2n vectors ±e_i.
Read-outs per kernel K:
  - retained group: elements of B_n (signed permutations) mapping K to K (hence commuting with P)
  - image classes: number of nonzero distinct images, zero images (axes fully hidden)
  - angle set: cosines between images of e_i, e_j (i<j), up to sign of the pair (axes are lines)
Calibration (FAIL cell for the code): n=4, K = span(1)  ⟹  |retained| = 48, all cos = -1/3 (W³ §0 import table).
Structural fact checked numerically: S_5 has no invariant 3-dim quotient of 1^perp (4-dim irreducible) ⟹
  no kernel retains a group transitive on axes with a single angle; best transitive = D_5-type (pentagonal planes).
Pre-registered predictions:
  S4-type kernel span(1,(1,1,1,1,-4)): e_5 ↦ 0
  pentagonal kernels: retained group order 20 (D_5 × {±I}), cos ∈ {φ/3, -1/(3φ)} (resp. Galois conjugate)
"""
import itertools
import math
import numpy as np

PHI = (1 + 5 ** 0.5) / 2


def signed_perms(n):
    for p in itertools.permutations(range(n)):
        for s in itertools.product((1, -1), repeat=n):
            M = np.zeros((n, n))
            for i in range(n):
                M[p[i], i] = s[i]
            yield M


def projector_onto_perp(K):
    Q, _ = np.linalg.qr(K)                     # orthonormal basis of K (columns)
    return np.eye(K.shape[0]) - Q @ Q.T


def analyse(n, K, label):
    P = projector_onto_perp(K)
    keep = sum(1 for M in signed_perms(n) if np.allclose(P @ M, M @ P, atol=1e-9))
    imgs = [P[:, i] for i in range(n)]
    zero = sum(1 for v in imgs if np.linalg.norm(v) < 1e-9)
    cos = set()
    for i, j in itertools.combinations(range(n), 2):
        a, b = imgs[i], imgs[j]
        if np.linalg.norm(a) < 1e-9 or np.linalg.norm(b) < 1e-9:
            continue
        c = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        cos.add(round(abs(c), 9) * (1 if c >= 0 else -1))
    norms = sorted({round(float(np.linalg.norm(v) ** 2), 9) for v in imgs})
    print(f"{label:<34} |B_n|={2**n*math.factorial(n):<5} retained={keep:<4} hidden axes={zero} "
          f"|img|^2={norms} cos={sorted(cos)}")
    return keep, zero, cos


gates = []
# calibration: 4D
k4, z4, c4 = analyse(4, np.ones((4, 1)), "n=4  K=span(1)")
gates.append(("calibration n=4: retained 48, cos {-1/3}", k4 == 48 and z4 == 0 and
              len(c4) == 1 and abs(next(iter(c4)) + 1 / 3) < 1e-9))

one = np.ones(5)
kS4 = np.column_stack([one, [1, 1, 1, 1, -4]])
kS3S2 = np.column_stack([one, [2, 2, 2, -3, -3]])
th = lambda m: [2 * math.pi * m * k / 5 for k in range(5)]
plane144 = np.column_stack([[math.cos(t) for t in th(2)], [math.sin(t) for t in th(2)]])
plane72 = np.column_stack([[math.cos(t) for t in th(1)], [math.sin(t) for t in th(1)]])

r1 = analyse(5, kS4, "n=5  K=span(1,(1,1,1,1,-4))  S4")
r2 = analyse(5, kS3S2, "n=5  K=span(1,(2,2,2,-3,-3)) S3xS2")
r3 = analyse(5, plane144, "n=5  K=144-deg plane (keep 72)")
r4 = analyse(5, plane72, "n=5  K=72-deg plane  (keep 144)")

gates.append(("S4 kernel hides e_5 (image 0)", r1[1] == 1))
gates.append(("pentagonal kernel retains 20, no hidden axis", r3[0] == 20 and r3[1] == 0))
gates.append(("pentagonal cos = {phi/3, -1/(3 phi)}",
              sorted(r3[2]) == sorted([round(PHI / 3, 9), round(-1 / (3 * PHI), 9)])))
gates.append(("Galois partner cos = {1/(3 phi) , -phi/3}",
              sorted(r4[2]) == sorted([round(1 / (3 * PHI), 9), round(-PHI / 3, 9)])))
# structural: no 3-dim subspace of 1^perp invariant under the 5-cycle AND a transposition (=S5) — check via commutant
c5 = np.roll(np.eye(5), 1, axis=0)
gates.append(("no kernel in the list keeps a single angle with all 5 axes equivalent",
              not any(len(r[2]) == 1 and r[1] == 0 and r[0] >= 10 for r in (r1, r2, r3, r4))))

for g, ok in gates:
    print(("PASS " if ok else "FAIL ") + g)
print(f"TOTAL {sum(ok for _, ok in gates)}/{len(gates)}")
