"""The 6 twice-cut faces of T = F ∪ m(F) each need a diagonal: it joins ONE of the two cut vertices (a centre) to the far
original vertex — the 'hub' of that face. 2^6 subdivisions × 16 sign configs, exact crossings (`does_the_parity_sign_rule...` seg_cross).
Read per subdivision: is the rule pair (cell-dim parity, `does_the_parity_sign_rule_hold_on_every_partner_torus`) crossing-free;
is the zero-crossing set exactly the rule pair (A3); hub kinds (body / face) of the subdivisions that pass.
Gate: the subdivision tonight's script happened to use must give A3 True (tonight: exactly the pair).
"""
import itertools
from collections import Counter

import does_the_parity_sign_rule_hold_on_every_partner_torus as R

toint = lambda k: sum(b << i for i, b in enumerate(R.M.coord[k]))
G = frozenset(tuple(sorted(toint(k) for k in L)) for L in R.M.G)
FACES = sorted(R.F | G)
cuts_of = lambda f: [e for e in R.BLOCKED if set(e) <= set(f)]
N2 = [f for f in FACES if len(cuts_of(f)) == 2]
kind = lambda e: "B" if R.cell_dim(R.mid(*e)) == 3 else "F"


def build(signs, hubs):
    """hubs[j] = index (0/1) of the cut edge of N2[j] whose centre is the hub."""
    V, _ = R.build([], signs)
    for e in R.BLOCKED:
        i = R.CENTRES.index(R.mid(*e))
        V[("c", i)] = list(R.CENTRES[i]) + [R.Fr(signs[i], 2)]
    cv = lambda e: ("c", R.CENTRES.index(R.mid(*e)))
    tris = []
    for f in FACES:
        cs = cuts_of(f)
        if not cs:
            tris.append(f)
        elif len(cs) == 1:
            (a, b), = cs
            c = next(x for x in f if x not in (a, b))
            tris += [(a, cv((a, b)), c), (cv((a, b)), b, c)]
        elif len(cs) == 3:
            a, b, c = f
            m = lambda x, y: cv(tuple(sorted((x, y))))
            tris += [(a, m(a, b), m(a, c)), (b, m(a, b), m(b, c)), (c, m(a, c), m(b, c)), (m(a, b), m(b, c), m(a, c))]
        else:
            q = next(x for x in f if all(x in e for e in cs))          # shared vertex of the two cut edges
            e_h, e_o = (cs[0], cs[1]) if hubs[N2.index(f)] == 0 else (cs[1], cs[0])
            far = next(x for x in e_o if x != q)                       # original vertex on the other cut edge
            near = next(x for x in e_h if x != q)
            h, o = cv(e_h), cv(e_o)
            tris += [(q, h, o), (h, o, far), (h, far, near)]
    return V, tris


def key(hubs):
    return "".join(kind(cuts_of(f)[hubs[j]]) + kind(cuts_of(f)[1 - hubs[j]]) for j, f in enumerate(N2))


if __name__ == "__main__":
    print("twice-cut faces, kinds of their two centres:", [kind(e1) + kind(e2) for e1, e2 in map(cuts_of, N2)])
    passes, rule_free = [], 0
    for hubs in itertools.product((0, 1), repeat=len(N2)):
        zero = [s for s in itertools.product((1, -1), repeat=4) if not R.crossings(*build(s, hubs))]
        rule_free += R.RULE_PAIR <= set(zero)
        if set(zero) == R.RULE_PAIR:
            passes.append(hubs)
    print(f"subdivisions 64 · rule pair crossing-free in {rule_free} · zero set exactly the rule pair (A3) in {len(passes)}")
    print("hub/other kinds per twice-cut face for A3 passes:")
    for k, n in Counter(key(h) for h in passes).most_common():
        print("   ", k, n)


# 补出处（v643）：两种无标号细分（hub 全取体心／全取面心）的零交叉集与 LP 嵌入集，及今晚脚本（M.build，β^k 标号）那套细分的键与零交叉集
if __name__ == "__main__":
    # 预注册：存档手附段逐字值（rerun/_diff.txt 的 '-' 行）；下面算出同格式的行，逐字比
    EXPECTED = [
        "all hubs = body centre: zero-crossing configs 16 [(1, 1, 1, 1), (1, 1, 1, -1), (1, 1, -1, 1), (1, 1, -1, -1), (1, -1, 1, 1), (1, -1, 1, -1), (1, -1, -1, 1), (1, -1, -1, -1), (-1, 1, 1, 1), (-1, 1, 1, -1), (-1, 1, -1, 1), (-1, 1, -1, -1), (-1, -1, 1, 1), (-1, -1, 1, -1), (-1, -1, -1, 1), (-1, -1, -1, -1)] · rule pair [(-1, 1, 1, 1), (1, -1, -1, -1)] included: True",
        "all hubs = face centre: zero-crossing configs 0 [] · rule pair [(-1, 1, 1, 1), (1, -1, -1, -1)] included: False",
        "tonight's subdivision: FBBFFBBFFBBF · zero set: [(1, -1, -1, -1), (-1, 1, 1, 1)]",
        "LP all hubs = body: embedding configs 10 [(1, 1, 1, 1), (1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1), (1, -1, -1, -1), (-1, 1, 1, 1), (-1, 1, 1, -1), (-1, 1, -1, 1), (-1, -1, 1, 1), (-1, -1, -1, -1)]",
        "LP all hubs = face: embedding configs 0 []",
    ]
    S4 = list(itertools.product((1, -1), repeat=4))
    HUB_B = tuple(0 if kind(cuts_of(f)[0]) == "B" else 1 for f in N2)    # hub = the body-centre cut on every twice-cut face
    HUB_F = tuple(1 - h for h in HUB_B)                                 # hub = the face-centre cut
    rp = sorted(R.RULE_PAIR)
    got = []
    for name, hubs in (("body centre", HUB_B), ("face centre", HUB_F)):
        zero = [s for s in S4 if not R.crossings(*build(s, hubs))]
        got.append(f"all hubs = {name}: zero-crossing configs {len(zero)} {zero} · rule pair {rp} included: {R.RULE_PAIR <= set(zero)}")
    # tonight's subdivision = the one does_the_next_period_plug_in_through_the_body_centre.build produces (label-order diagonal),
    # carried to R labels (vertex beta^k -> toint, centre slot order checked equal); hubs read off by matching triangle sets
    assert [tuple(float(x) for x in c) for c in R.CENTRES] == list(R.M.collision), "centre slot order differs between M and R"
    _, mt = R.M.build((1,) * 4, True)
    MT = {frozenset(toint(x) if isinstance(x, int) else x for x in t) for t in mt}
    tonight = [h for h in itertools.product((0, 1), repeat=len(N2)) if {frozenset(t) for t in build((1,) * 4, h)[1]} == MT]
    assert len(tonight) == 1, f"M.build triangulation matches {len(tonight)} hub choices"
    zero_t = [s for s in S4 if not R.crossings(*build(s, tonight[0]))]
    got.append(f"tonight's subdivision: {key(tonight[0])} · zero set: {zero_t}")
    for name, hubs in (("body", HUB_B), ("face", HUB_F)):
        emb = [s for s in S4 if R.embeds_lp(*build(s, hubs))]
        got.append(f"LP all hubs = {name}: embedding configs {len(emb)} {emb}")
    print("— 补出处（v643）：以下各行由代码产出，取代存档手附段；每行后为对存档逐字值的预注册比对 —")
    for e, g in zip(EXPECTED, got):
        print(g)
        print("    MATCH" if g == e else f"    MISMATCH 预期 {e} 实得 {g}")
