"""On R^4 Frobenius-isometric samples (R = rot120 ⊕ I2), read Delta = Q-angle from V1 to its deck partner V5 (mod 360, in (-180,180]).
Claim (from w = -2 necessity): embedded ⟹ Delta ∈ (60°, 180°); w = +1 ⟺ Delta outside. An involution commuting with R acts on Q as ±I ⟹ Delta ∈ {0, 180}.
Pre-registered FAIL cell: any embedded sample with Delta outside (60,180)."""
import numpy as np
from can_frobenius_be_an_isometry_of_an_embedded_handshake_torus import RB, build, embeds
rng = np.random.default_rng(2)
ang = lambda v: np.degrees(np.arctan2(v[1], v[0]))
emb, non = [], []
for _ in range(600):
    V = build(RB, np.r_[0, 0, rng.normal(size=2)], rng.normal(size=4), rng.normal(size=4))
    d = (ang(V[5]) - ang(V[1]) + 180) % 360 - 180
    (emb if embeds(V) else non).append(d)
emb, non = np.array(emb), np.array(non)
inside = lambda a: (a > 60) & (a < 180)
print(f"embedded {len(emb)}: Delta in (60,180) {inside(emb).sum()} · range [{emb.min():.1f}, {emb.max():.1f}]")
print(f"not embedded {len(non)}: Delta in (60,180) {inside(non).sum()}")
