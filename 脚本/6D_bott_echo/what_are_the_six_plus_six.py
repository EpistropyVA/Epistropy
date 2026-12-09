# -*- coding: utf-8 -*-
"""Step 4 的 6/6 由什么组成？「每个原始 S² 生成 4 个副本（原＋反足＋2 混合）」对不对？

对象：§30 对称化级联 Step 4（17V）。K₀ ＝ 无 cube 面，K₁ ＝ 加 12 个三角形（默认剖分）。
三个原始 S²：c_Q ＝ v₈ 与 v₁₂ 双锥在 cube 面 Q 的边界 ∂Q 上（Q ∌ v₇）；σ 像在对面 σQ 上，锥顶 v₈ v₂₂。

写脚本前的推导（Euler）：每张面 ＋1 条对角边 ＋2 个三角形，χ＋1；若 ∂Q 已零调且不生 β₃ ⟹
6 张面恰 β₂＋6，σ 交换对面 ⟹ 增量是正则表示 3/3。于是 6/6 ＝ 3/3（K₀）＋ 3/3（面）。
机制预言：F_Q 把双锥切成两个半球 a_Q ＝ C₈∂Q − F_Q · b_Q ＝ C_w∂Q − F_Q（w ＝ v₁₂ 或 v₂₂），
c_Q ＝ a_Q − b_Q；12 个半球是 H₂(K₁) 的基。

预注册（FAIL 写在每行）：
  P1 K₀ 的 6 个 c_Q 是 H₂(K₀) 的基（rank 6 ＝ β₂）。FAIL ⟺ K₀ 的 3/3 另有来源。
  P2 12 个半球都是 cycle，且是 H₂(K₁) 的基（rank 12 ＝ β₂）。FAIL ⟺ 半球读法错。
  P3 按 σ 轨道（3 个）分：每轨道 + 侧 2、− 侧 2，合计 6/6。FAIL ⟺ 「每轨道 2 对称 2 反对称」不成立。
  P4 H₂(K₀)→H₂(K₁) 单：c_Q 的像 rank 6，余 6 维来自面。FAIL ⟺ 面杀掉了原始 cycle。
  P5 α（12 三角形的定向和）＝ −Σ ε_Q a_Q：cube 面球是 v₈ 半球之和。FAIL ⟺ α 与半球无关。
  P6 能锥过 ∂Q 的顶点恰 {v₈, w}：「混合」双锥（Q 上用 σ 侧锥顶）不存在。FAIL ⟺ 混合副本存在。
校准：Step 4 无面 3/3 · 有面 6/6（where_does_the_plus_one_come_from 同复形）。
臂：𝔽₃ 𝔽₅ 𝔽₇ 同跑（奇特征才有 C^±）。一次性测量，读数进 §30 F₃ 节。
"""
import os
from itertools import product

from what_helpers import CUBE_FACES, betti_split, build, rank_mod, sigma

HERE = os.path.dirname(os.path.abspath(__file__))
out = []


def say(s=""):
    print(s, flush=True)
    out.append(s)


def perm_sign(t):
    s = 1
    t = list(t)
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            if t[i] > t[j]:
                s = -s
    return s


def add(c, simplex, coef):
    k = tuple(sorted(simplex))
    v = c.get(k, 0) + perm_sign(simplex) * coef
    if v:
        c[k] = v
    else:
        c.pop(k, None)


def lin(*pairs):
    c = {}
    for coef, ch in pairs:
        for k, v in ch.items():
            add(c, k, coef * v)
    return c


def bd(c):
    r = {}
    for s, v in c.items():
        for i in range(len(s)):
            add(r, s[:i] + s[i + 1:], (-1) ** i * v)
    return r


def act(c):
    r = {}
    for s, v in c.items():
        add(r, tuple(sigma(x) for x in s), v)
    return r


def loop(Q):
    return [(Q[i], Q[(i + 1) % 4]) for i in range(4)]


def F(Q):
    a, b, c, d = Q
    r = {}
    add(r, (a, b, c), 1)
    add(r, (a, c, d), 1)
    return r


def cone(v, Q):
    r = {}
    for x, y in loop(Q):
        add(r, (v, x, y), 1)
    return r


def rank_in_h2(k, chains, p):
    tri = {s for s in k.s if len(s) == 3}
    for ch in chains:
        assert set(ch) <= tri, "链不在复形里"
        assert not {a: b for a, b in bd(ch).items() if b % p}, "不是 cycle"
    tets = [bd({s: 1}) for s in k.s if len(s) == 4]
    return rank_mod(tets + [dict(c) for c in chains], p) - rank_mod(tets, p)


SQUARES = [(CUBE_FACES[i][0], CUBE_FACES[i][1], CUBE_FACES[i][2], CUBE_FACES[i + 1][1]) for i in range(0, 12, 2)]


def main():
    fails = []

    def gate(name, ok, msg):
        say(f"  {name}: {'PASS' if ok else 'FAIL'} {msg}")
        if not ok:
            fails.append(name)

    say(f"六张面（顶点按圈序）：{SQUARES}")
    for Q in SQUARES:
        assert not {a: b for a, b in lin((1, bd(F(Q))), (-1, {tuple(sorted(e)): perm_sign(e) for e in loop(Q)})).items() if b}, Q
    orbits = [(Q, tuple(sigma(v) for v in Q)) for Q in SQUARES if 7 not in Q]
    say(f"σ 轨道 {len(orbits)} 个，每轨道 Q∌v₇ 用 v₁₂，σQ∋v₇ 用 v₂₂")

    for p in (3, 5, 7):
        say(f"\n── 𝔽_{p} ──")
        k0, k1 = build(4), build(4, CUBE_FACES)
        s0, s1 = betti_split(k0, p), betti_split(k1, p)
        say(f"校准：K₀ β₂ {s0[0][2]}/{s0[1][2]} · K₁ β₂ {s1[0][2]}/{s1[1][2]}")
        assert (s0[0][2], s0[1][2], s1[0][2], s1[1][2]) == (3, 3, 6, 6)

        def apex(Q):
            return 22 if 7 in Q else 12

        all_q = [q for pair in orbits for q in pair]
        c = {Q: lin((1, cone(8, Q)), (-1, cone(apex(Q), Q))) for Q in all_q}
        a = {Q: lin((1, cone(8, Q)), (-1, F(Q))) for Q in all_q}
        b = {Q: lin((1, cone(apex(Q), Q)), (-1, F(Q))) for Q in all_q}

        r1 = rank_in_h2(k0, list(c.values()), p)
        gate("P1", r1 == 6, f"6 个 c_Q 在 H₂(K₀) 的秩 {r1}")
        r2 = rank_in_h2(k1, list(a.values()) + list(b.values()), p)
        gate("P2", r2 == 12, f"12 个半球在 H₂(K₁) 的秩 {r2}")

        per = []
        for Q, R in orbits:
            sa, sb = act(a[Q]), act(b[Q])
            # σ 把 Q 上的半球送到 R 上的半球（差一个符号），± 组合即两扇区
            plus = [lin((1, a[Q]), (1, sa)), lin((1, b[Q]), (1, sb))]
            minus = [lin((1, a[Q]), (-1, sa)), lin((1, b[Q]), (-1, sb))]
            per.append((rank_in_h2(k1, plus, p), rank_in_h2(k1, minus, p)))
        all_p = sum(x for x, _ in per)
        all_m = sum(y for _, y in per)
        gate("P3", all(x == (2, 2) for x in per) and (all_p, all_m) == (6, 6), f"每轨道 (+,−) {per}")

        r4 = rank_in_h2(k1, list(c.values()), p)
        gate("P4", r4 == 6, f"c_Q 在 H₂(K₁) 的秩 {r4}，余 {12 - r4} 维来自面")

        found = None
        for eps in product((1, -1), repeat=6):
            alpha = lin(*[(e, F(Q)) for e, Q in zip(eps, all_q)])
            if not {x: y for x, y in bd(alpha).items() if y % p}:
                found = (eps, alpha)
                break
        ok = False
        if found:
            eps, alpha = found
            diff = lin((1, alpha), *[(e, a[Q]) for e, Q in zip(eps, all_q)])
            ok = not {x: y for x, y in diff.items() if y % p}
            pure = not {x: y for x, y in lin((1, act(alpha)), (1, alpha)).items() if y % p}
            gate("P5", ok and pure, f"α ＋ Σε a_Q ＝ 0：{ok} · σα ＝ −α：{pure}")
        else:
            gate("P5", False, "找不到定向")

        tri = {s for s in k1.s if len(s) == 3}
        apexes = {}
        for Q in all_q:
            apexes[Q] = [v for v in sorted(x[0] for x in k1.s if len(x) == 1) if v not in Q and all(tuple(sorted((v, x, y))) in tri for x, y in loop(Q))]
        gate("P6", all(apexes[Q] == sorted((8, apex(Q))) for Q in all_q), f"锥顶 {sorted(set(map(tuple, apexes.values())))}")

    say(f"\n{'全部 PASS' if not fails else 'FAIL: ' + str(sorted(set(fails)))}")
    with open(os.path.join(HERE, "what_are_the_six_plus_six_results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
