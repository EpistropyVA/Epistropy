"""Delta = 120 (deck shadow on Q = phi itself) gave 0/400 inside an otherwise saturated band (`which_rotation_lifts_the_deck_results.txt`).
(1) narrow sweep 119, 119.9, 120, 120.1, 121 — isolated point (degeneracy) or a band;  (2) at Delta = 120, which face pairs collide (both directions).
At Delta = 120 the Q-angles of V5, V3, V6 equal those of V2, V4, V1: T-edges (2,5), (3,4), (1,6) each lie in one closed half-3-space ray × P."""
import collections
import numpy as np
import does_the_next_period_plug_in_through_the_body_centre as M
from can_frobenius_be_an_isometry_of_an_embedded_handshake_torus import RB, build, embeds
rng = np.random.default_rng(4)
rot = lambda d: np.array([[np.cos(d), -np.sin(d)], [np.sin(d), np.cos(d)]])
def sample(D):
    v1 = rng.normal(size=4)
    v5 = np.r_[np.exp(rng.normal(0, .5)) * rot(np.radians(D)) @ v1[:2], rng.normal(size=2)]
    return build(RB, np.r_[0, 0, rng.normal(size=2)], v1, RB @ v5)
for D in [119, 119.9, 120, 120.1, 121]:
    print(f"Delta {D}: {sum(embeds(sample(D)) for _ in range(200))} / 200", flush=True)
cnt = collections.Counter()
for _ in range(60):
    V = sample(120)
    bad = M.improper_pairs(V, M.faces)
    cnt[tuple(sorted(tuple(sorted(p)) for p in bad))] += 1
print("collision patterns at Delta=120 (pattern: count):")
for k, v in cnt.most_common(5):
    print(f"  {v:3d}  {k}")
