"""（全）最深检出点（extra = 5，p = 5）的落点：L = 3, 6, 12, 24 各层 extra = 5 的点在 (𝔽₂₅^×)³ 里落在哪。
接 `scratch/2026-11-29/h28_p5_extra5_distinct.py`（同法重算链型，读源目录 cache 只读）；本脚本加 O_h 轨道分解与对角坐标。
运行：python where_do_the_sixteen_deepest_points_land.py

指数坐标：z = h_L^n，h_L = g^{(p²−1)/L}；换到 L = 24 坐标 m = n·(24/L) mod 24。
O_h 作用 ＝ 坐标置换 × 逐坐标取逆（n_i ↦ −n_i，即 z_i ↦ z_i⁻¹），48 元。

预注册（每格预期先写）：
P1 各 L 的 extra=5 点集与 cache 链型合计一致（同法重算）
P2 L = 6, 12, 24 各 16 点 ＝ 两条 O_h 8-轨道，代表元 (L/6)(1,1,1) 与 (L/3)(1,1,1)；L = 3 为一条，代表元 (L/3)(1,1,1)
P3 四层点集换到 L = 24 坐标后互为包含（3 ⊆ 6 ⊆ 12 ⊆ 24），并集 16 点
P4 对角坐标 w = z + z⁻¹（𝔽₂₅ 内）：(L/6) 壳 z 阶 6 ⟹ w = 1；(L/3) 壳 z 阶 3 ⟹ w = −1
P5 体对角多项式 g = −576 (w² − 16)(w² − 36)²（`边界层析 ⟦锚:对角线即透镜家族⟧`）在 𝔽₅ 上 ≡ −576 (w² − 1)³：两族根 w² = 16 与 w² = 36 合流；合流的奇素数只有 5（36 − 16 = 20 = 2²·5）
P6 体对角两支 f₊ = 3(w − 6)²(w + 4) · f₋ = 3(w − 4)(w + 6)²（同节 `记: w_i` 卡「体对角」行）在 𝔽₅ 上 ≡ 3(w − 1)³ · 3(w + 1)³：
   (L/6) 壳（w = 1）落 f₊ 的三重根，(L/3) 壳（w = −1）落 f₋ 的三重根
C1（证伪臂）把 L = 24 的 (4,4,4) 换成 (4,4,8) ⟹ P2 的轨道分解 FAIL
"""
import json, os, sys, itertools
from math import gcd
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import which_side_lights_frobenius_split_vs_inversion as W  # noqa: E402
import jordan_chains_and_primitive_zero_tower as J  # noqa: E402

p = 5
cache = json.load(open(os.path.join(HERE, "jordan_chains_and_primitive_zero_tower_cache.json"), encoding="utf-8"))
ctx = W.Ctx(p)
res, sets, raw = {}, {}, {}


def oh_orbits(S, L):
    S = set(S); out = []
    G = [(perm, sg) for perm in itertools.permutations(range(3)) for sg in itertools.product((1, -1), repeat=3)]
    while S:
        x = min(S)
        orb = {tuple((sg[i] * x[perm[i]]) % L for i in range(3)) for perm, sg in G}
        out.append((x, orb)); S -= orb
    return out


p1 = True
for L in (3, 6, 12, 24):
    e = cache[f"{p},{L}"]
    f = e["f"]; assert f == 2
    h = W.hroot(ctx, p, L, f)
    ns = np.array(list(itertools.product(range(L), repeat=3)), dtype=np.int64)
    zi = e["zidx"]; types = []
    for s in range(0, len(zi), 300):
        types += J.seq_types(J.Bmats(ctx, L, h, ns[zi[s:s + 300]], f), f, p, ctx.invp)
    hist, agg = {}, {}
    for t in types:
        hist[t[-1] - 6] = hist.get(t[-1] - 6, 0) + 1
    for k, v in e["chains"].items():
        agg[int(k.split(",")[-1]) - 6] = agg.get(int(k.split(",")[-1]) - 6, 0) + v
    p1 &= hist == agg
    ex5 = [tuple(int(x) for x in ns[zi[i]]) for i, t in enumerate(types) if t[-1] - 6 == 5]
    raw[L] = ex5
    sets[L] = {tuple((x * (24 // L)) % 24 for x in n) for n in ex5}
    prim = sum(1 for n in ex5 if gcd(gcd(n[0], n[1]), gcd(n[2], L)) == 1)
    print(f"L={L}: extra 直方 {dict(sorted(hist.items()))} · extra5 {len(ex5)} 点 · 本原 {prim}")
res["P1 链型同法重算一致"] = p1


def p2_check(raw):
    ok = True
    for L, pts in raw.items():
        orbs = oh_orbits(pts, L)
        reps = sorted(x for x, _ in orbs)
        want = [tuple([L // 3] * 3)] if L == 3 else sorted([tuple([L // 6] * 3), tuple([L // 3] * 3)])
        sizes = [len(o) for _, o in orbs]
        print(f"  L={L}: O_h 轨道 {len(orbs)} 条 · 大小 {sizes} · 代表元 {reps}")
        ok &= reps == want and all(sz == 8 for sz in sizes) and set().union(*[o for _, o in orbs]) == set(pts)
    return ok


res["P2 两条体对角 8-轨道（L=3 一条）"] = p2_check(raw)
res["P3 塔包含 · 并集 16"] = sets[3] <= sets[6] <= sets[12] <= sets[24] and len(set().union(*sets.values())) == 16

import galois  # noqa: E402
GF = galois.GF(25)
g = GF.primitive_element
z6, z3 = g ** 4, g ** 8                      # m = 4（L/6 壳）阶 6 · m = 8（L/3 壳）阶 3
w6, w3 = z6 + z6 ** -1, z3 + z3 ** -1
print(f"  w(阶 6 壳) = {int(w6)} · w(阶 3 壳) = {int(w3)}（𝔽₂₅ 内 −1 记作 {int(-GF(1))}）")
res["P4 壳的对角坐标 w = 1 ／ −1"] = (w6 == GF(1)) and (w3 == -GF(1)) and z6.multiplicative_order() == 6 and z3.multiplicative_order() == 3

wv = sp.symbols("w")
gpoly = sp.Poly(-576 * (wv**2 - 16) * (wv**2 - 36)**2, wv, modulus=5)
merged = sp.Poly(-576 * (wv**2 - 1)**3, wv, modulus=5)
odd_merge = [q for q in sp.primerange(3, 200) if (36 - 16) % q == 0]
print(f"  g mod 5 = {gpoly.as_expr()} · 两族合流的奇素数（<200）: {odd_merge}")
res["P5 g ≡ −576(w²−1)³ (mod 5) · 合流奇素数只有 5"] = gpoly == merged and odd_merge == [5]

fp = sp.Poly(3 * (wv - 6)**2 * (wv + 4), wv, modulus=5); fm = sp.Poly(3 * (wv - 4) * (wv + 6)**2, wv, modulus=5)
print(f"  f₊ mod 5 = {fp.as_expr()} · f₋ mod 5 = {fm.as_expr()}")
res["P6 f₊ ≡ 3(w−1)³ · f₋ ≡ 3(w+1)³ (mod 5)"] = fp == sp.Poly(3 * (wv - 1)**3, wv, modulus=5) and fm == sp.Poly(3 * (wv + 1)**3, wv, modulus=5)

bad = dict(raw); bad[24] = [x for x in raw[24] if x != (4, 4, 4)] + [(4, 4, 8)]
print("证伪臂:")
res["C1 证伪臂（应 FAIL）"] = p2_check(bad)
print()
for k, v in res.items():
    print(k, "PASS" if v else "FAIL")
