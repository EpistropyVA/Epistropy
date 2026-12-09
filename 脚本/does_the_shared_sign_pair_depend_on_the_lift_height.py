"""Shared interface (`does_the_next_period_plug_in_through_the_body_centre` (a)): does the 2/16 pair (body opposite the three face
centres) depend on the lift height 1/2?  Heights: body hb, faces hf (all positive magnitudes, sign from the configuration).
Pre-registered: at hb = hf = 1/2 must reproduce 2/16 {(1,-1,-1,-1), (-1,1,1,1)} (FAIL cell = harness drift).
Read: for each (hb, hf), number of embedding sign configurations and whether they are exactly the pair.
"""
import itertools

import numpy as np

import does_the_next_period_plug_in_through_the_body_centre as M
import do_private_interfaces_embed_at_distinct_heights as P

PAIR = {(1, -1, -1, -1), (-1, 1, 1, 1)}
body = P.body


def run(hb, hf):
    good = []
    for s in itertools.product((1, -1), repeat=4):
        V, tris = M.build(s, True)
        for i in range(4):
            V[("c", i)][3] = s[i] * (hb if i == body else hf)
        if not M.improper_pairs(V, tris, only=lambda a, b: not (all(isinstance(x, int) for x in a) and all(isinstance(x, int) for x in b))):
            good.append(s)
    return good


if __name__ == "__main__":
    g = run(0.5, 0.5)
    print(f"GATE hb=hf=1/2: {len(g)}/16 {g}")
    assert set(g) == PAIR
    for hb, hf in [(h, h) for h in (0.05, 0.25, 1, 2, 10)] + [(0.5, 0.25), (0.25, 0.5), (0.5, 1), (1, 0.5), (0.1, 2), (2, 0.1)]:
        g = run(hb, hf)
        print(f"hb={hb:<5} hf={hf:<5}: {len(g)}/16 · exactly the pair: {set(g) == PAIR} {'' if set(g) == PAIR else g}")
