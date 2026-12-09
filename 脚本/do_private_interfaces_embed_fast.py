"""Fast rerun of `do_private_interfaces_embed_at_distinct_heights` stage 2 (same model, same EPS).
Simplification: a triangle pair's verdict depends only on the heights of the cut vertices it contains
  ⟹ memoise bad_pair on (pair, local heights); coincident-vertex check is per centre.
Symmetry read (not used to prune, used as a check): Frobenius φ = cyclic shift of K coordinates (`谱序列 ⟦锚:定向由闭合给出⟧`, φ ∈ Aut(T))
  and x4 ↦ -x4; embedding counts must be invariant, orbit counts reported.
Gate: must reproduce the slow script's stage-1 0/512 and its ARM; full stage-2 count compared with the slow run when both exist.
"""
import itertools
from collections import Counter
from functools import lru_cache

import numpy as np

import does_the_next_period_plug_in_through_the_body_centre as M
import do_private_interfaces_embed_at_distinct_heights as P

# fixed triangle list (topology does not depend on heights)
_, TRIS = P.build([0.1 * (i + 1) for i in range(9)])
cut_of = lambda t: tuple(sorted(x[1] for x in t if not isinstance(x, int)))
PAIRS = [(a, b) for a, b in itertools.combinations(TRIS, 2)
         if not (all(isinstance(x, int) for x in a) and all(isinstance(x, int) for x in b))]
PAIR_CUTS = [tuple(sorted(set(cut_of(a)) | set(cut_of(b)))) for a, b in PAIRS]


@lru_cache(maxsize=None)
def pair_bad(i, local):
    a, b = PAIRS[i]
    h = dict(zip(PAIR_CUTS[i], local))
    V = {k: np.array([*M.coord[k], 0.0]) for k in range(7)}
    for k, z in h.items():
        V[("e", k)] = np.array([*M.mid3(*M.blocked[k]), z])
    return M.bad_pair(V, a, b) or M.bad_pair(V, b, a)


def embeds(heights):
    for i in range(4):  # coincidence only possible within one centre column
        hs = [heights[k] for k in P.by_centre[i]]
        if len(set(hs)) < len(hs):
            return False
    for i, cuts in enumerate(PAIR_CUTS):
        if pair_bad(i, tuple(heights[k] for k in cuts)):
            return False
    return True


# Frobenius on edges: x -> 2x on exponents; check it is a coordinate cyclic shift
phi = lambda k: (2 * k) % 7
shift = lambda v: (v[2], v[0], v[1])
assert all(M.coord[phi(k)] in {shift(M.coord[k]), shift(shift(M.coord[k]))} for k in range(7))
edge_img = [M.blocked.index(tuple(sorted((phi(a), phi(b))))) for a, b in M.blocked]

if __name__ == "__main__":
    arm = sum(embeds([s * 0.5 for s in sg]) for sg in itertools.product((1, -1), repeat=9))
    h0 = P.magnitudes({i: tuple(range(len(P.by_centre[i]))) for i in range(4)})
    st1 = sum(embeds([a * b for a, b in zip(sg, h0)]) for sg in itertools.product((1, -1), repeat=9))
    print(f"ARM all 1/2: {arm}/512 (must 0) · stage 1: {st1}/512 (slow run: 0)")
    assert arm == 0 and st1 == 0
    perms = {i: list(itertools.permutations(range(len(P.by_centre[i])))) for i in range(4)}
    orders = [dict(zip(range(4), c)) for c in itertools.product(*(perms[i] for i in range(4)))]
    good, pats = [], Counter()
    for sg in itertools.product((1, -1), repeat=9):
        for od in orders:
            h = [a * b for a, b in zip(sg, P.magnitudes(od))]
            if embeds(h):
                good.append(tuple(h))
                pats[P.pattern(sg)] += 1
    print(f"stage 2: embedding {len(good)} / {512 * len(orders)} · LP calls {pair_bad.cache_info().currsize}")
    # symmetry check: image of an embedder under phi / x4 flip must embed (heights are a free real labelling, so test directly)
    G = set(good)
    img = lambda h: tuple(h[edge_img.index(k)] for k in range(9))
    sym_ok = all(embeds(list(img(h))) and embeds([-z for z in h]) for h in good)
    print(f"symmetry (phi, x4 flip) closes the embedders: {sym_ok}")
    for p, n in pats.most_common():
        print(f"    body,face,face,face = {p} : {n}")


# 补出处（v643）：稳健性——同一 harness（embeds／pair_bad 不动），换体心／面心高度幅值两组、换 EPS 一组，重数 stage 2 嵌入数与体心符号型
if __name__ == "__main__":
    # 预注册：存档手附段逐字值
    EXPECTED = [
        "    body (0.2,0.5,0.9) face (0.3,0.8) EPS 1e-4 -> 12 · body sign pattern {'+-': 12}",
        "    body (0.1,0.4,0.95) face (0.15,0.7) EPS 1e-4 -> 108 · {'+': 6, '+-': 96, '-': 6}",
        "    body (1/4,1/2,3/4) face (1/3,2/3) EPS 1e-3 -> 12 · {'+-': 12}",
        "⟹ count depends on the height values, not only on their order: not a combinatorial invariant. Robust: private interfaces embed (>0 in all).",
    ]

    def mags_with(bv, fv):
        """P.magnitudes with the two value tuples replaced (same per-centre ordering semantics)."""
        def f(order):
            h = [0.0] * 9
            for i in range(4):
                vals = bv if i == P.body else fv
                for k, v in zip(P.by_centre[i], order[i]):
                    h[k] = vals[v]
            return h
        return f

    def count(mag_fn):
        n, bp = 0, Counter()
        for sg in itertools.product((1, -1), repeat=9):
            for od in orders:
                if embeds([a * b for a, b in zip(sg, mag_fn(od))]):
                    n += 1
                    bp[P.pattern(sg)[0]] += 1
        return n, dict(sorted(bp.items()))

    # gate: the counting loop reproduces stage 2 at the script's own magnitudes (cache is warm, no new LPs)
    assert count(P.magnitudes)[0] == len(good), "gate: count() does not reproduce stage 2"
    assert mags_with((0.25, 0.5, 0.75), (1 / 3, 2 / 3))(orders[0]) == P.magnitudes(orders[0])
    print("robustness (same harness; magnitudes and EPS swapped in code, 补出处 v643):")
    runs = []
    for bl, bv, fl, fv, el, ev, lab in (("(0.2,0.5,0.9)", (0.2, 0.5, 0.9), "(0.3,0.8)", (0.3, 0.8), "1e-4", 1e-4, "body sign pattern "),
                                        ("(0.1,0.4,0.95)", (0.1, 0.4, 0.95), "(0.15,0.7)", (0.15, 0.7), "1e-4", 1e-4, ""),
                                        ("(1/4,1/2,3/4)", (1 / 4, 1 / 2, 3 / 4), "(1/3,2/3)", (1 / 3, 2 / 3), "1e-3", 1e-3, "")):
        _bad = M.bad_pair
        M.bad_pair = lambda V, t1, t2, eps=ev: _bad(V, t1, t2, eps)    # pair_bad looks M.bad_pair up at call time
        pair_bad.cache_clear()                                       # cache key (pair, heights) carries no EPS
        try:
            n, bp = count(mags_with(bv, fv))
        finally:
            M.bad_pair = _bad
            pair_bad.cache_clear()
        runs.append(n)
        line = f"    body {bl} face {fl} EPS {el} -> {n} · {lab}{bp}"
        print(line)
        exp = EXPECTED[len(runs) - 1]
        print("        MATCH" if line == exp else f"        MISMATCH 预期 {exp} 实得 {line}")
    allr = runs + [len(good)]
    same_eps_counts = {len(good), runs[0], runs[1]}                  # EPS 1e-4, three magnitude sets, same orderings
    concl = ("⟹ " + ("count depends on the height values, not only on their order: not a combinatorial invariant."
                     if len(same_eps_counts) > 1 else "count identical across the three height-value sets at EPS 1e-4.")
             + (" Robust: private interfaces embed (>0 in all)." if min(allr) > 0 else " NOT robust: some run gives 0."))
    print(concl)
    print("    MATCH" if concl == EXPECTED[3] else f"    MISMATCH 预期 {EXPECTED[3]} 实得 {concl}")
