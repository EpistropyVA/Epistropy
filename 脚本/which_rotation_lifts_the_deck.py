"""Sweep Delta = Q-angle from V1 to its deck partner V5 on R^4 Frobenius-isometric realizations (R = rot120 ⊕ I2), embed rate per Delta.
Readings (pre-registered): 'deck lifts to i' (`互洽（终） ⟦锚:降维不是除法⟧` i -> e mod 2; `⟦锚:护照球⟧` deck = i^2) predicts a peak at 90;
'deck shadow = phi' predicts a peak at 120; flat inside (60,180) = neither (FAIL cell for both). Control: Delta outside (60,180) must give 0.
Construction: V5 = (r·rot_Delta(q1), p5), r ~ lognormal, p5 ~ N; V3 = R V5 (V5 = R^2 V3)."""
import sys
import numpy as np
from can_frobenius_be_an_isometry_of_an_embedded_handshake_torus import RB, build, embeds
rng = np.random.default_rng(3)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
rot = lambda d: np.array([[np.cos(d), -np.sin(d)], [np.sin(d), np.cos(d)]])
for D in [30, 55, 65, 75, 90, 105, 120, 135, 150, 165, 175, 185]:
    h = 0
    for _ in range(N):
        v1 = rng.normal(size=4)
        q5 = np.exp(rng.normal(0, .5)) * rot(np.radians(D)) @ v1[:2]
        v5 = np.r_[q5, rng.normal(size=2)]
        h += embeds(build(RB, np.r_[0, 0, rng.normal(size=2)], v1, RB @ v5))
    print(f"Delta {D:3d}: {h:3d} / {N}  ({h / N:.3f})", flush=True)
