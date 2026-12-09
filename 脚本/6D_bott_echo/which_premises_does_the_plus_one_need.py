# -*- coding: utf-8 -*-
"""+1 偏移依赖哪些前提？哪些是构造的自由度，哪些是必需的？

where_does_the_plus_one_come_from 定位到：+1 ＝ cube 面 S²（α）的反足度 −1 ＋ v₈ 不动点。
cube 面是 task2_3_calc.py 在 Step 4 末手加的 12 个三角形，代码与文档都没有写推导。
本脚本把这一步拆成自由度，逐个换掉，看 Step 5–7 的 Δ₂＝β₂⁺−β₂⁻ 与 Δ₃。

枚举集：
  V1 无面（对照，已知 Δ₂＝0）。
  V2 三角剖分：σ 不变的剖分恰 2³＝8 种（三对对面，每对选一条对角线，对面由 σ 决定），全量。
  V3 实心：面在，且 v₈ 锥过 12 张面（补对角边的三角形与 12 个四面体）⟹ α 成边界。
  V4 时机：面在 Step 0（级联开始前）就在，8 种剖分全量，Step 1–7 的锥都看得见这些边。
  V5 单面对（σ 不变的部分壳）：只加三对对面中的一对 或 两对，共 6 种（默认剖分）⟹ 壳不闭合，没有 S²。

预注册：
  P1 V2 全 8 种 Δ₂＝+1：度是拓扑量，与剖分无关。FAIL ⟹ +1 依赖剖分，是选法伪影。
  P2 V3 Δ₂＝0：α 有界，球面被填。FAIL ⟹ 机制错。
  P3 V5 全 6 种 Δ₂＝0：不闭合的壳没有 2-圈。FAIL ⟹ 来源不是闭 S²。
  V4 只读数，不预言。
校准：默认剖分 ＝ where_does_the_plus_one_come_from 的 14/13 20/19 25/24 · 2/1。
"""
import os
from itertools import product

from where_does_the_plus_one_come_from import K, CUBE_E, SYM, CUBE_FACES, betti_split, is_sigma_inv, sigma

HERE = os.path.dirname(os.path.abspath(__file__))
out = []


def say(s=""):
    print(s, flush=True)
    out.append(s)


PAIRS = [((0, 1, 3, 2), (4, 5, 7, 6)), ((0, 1, 5, 4), (2, 3, 7, 6)), ((0, 2, 6, 4), (1, 3, 7, 5))]  # 对面对，顶点按环序


def tris_of(pair, choice):
    """一对对面的三角形：face 取 choice 号对角线，对面取其 σ 像。"""
    a, b, c, d = pair[0]
    F = [(a, b, c), (a, d, c)] if choice == 0 else [(b, c, d), (b, a, d)]
    G = [tuple(sigma(v) for v in t) for t in F]
    return [tuple(sorted(t)) for t in F + G]


def build(step, faces=(), solid=False, when=4):
    c = K(False)
    for i in range(9):
        c.add(i)
    for a, b in CUBE_E:
        c.add(a, b)
    for i in range(8):
        c.add(8, i)
    for a, b in CUBE_E:
        c.add(a, b, 8)

    def put():
        for f in faces:
            c.face(*f)
        if solid:
            for f in faces:
                c.face(8, *f)

    if when == 0:
        put()
    for st, cones in SYM:
        if st > step:
            break
        for v, S in cones:
            c.cone(v, S)
        if st == 4 and when == 4:
            put()
    return c


def read(faces, solid=False, when=4, p=3):
    res = {}
    for st in (4, 5, 6, 7):
        c = build(st, faces, solid, when)
        assert is_sigma_inv(c), "σ 不变性"
        sp = betti_split(c, p)
        res[st] = ((sp[0][2], sp[1][2]), (sp[0][3], sp[1][3]), (sp[0][1], sp[1][1]))
    return res


def line(tag, r):
    d2 = [r[s][0][0] - r[s][0][1] for s in (4, 5, 6, 7)]
    d3 = [r[s][1][0] - r[s][1][1] for s in (4, 5, 6, 7)]
    b = " ".join(f"{r[s][0][0]}/{r[s][0][1]}" for s in (4, 5, 6, 7))
    t = " ".join(f"{r[s][1][0]}/{r[s][1][1]}" for s in (4, 5, 6, 7))
    say(f"  {tag}: β₂ {b} · β₃ {t} · Δ₂ {d2} · Δ₃ {d3} · β₁@7 {r[7][2]}")
    return d2, d3


def main():
    for p in (3, 5):
        say(f"\n======== 𝔽{p} ========")
        d = sorted(tuple(sorted(f)) for f in CUBE_FACES)
        ref = line("默认剖分（校准）", read(d, p=p))
        assert ref[0][1:] == [1, 1, 1]
        line("V1 无面", read([], p=p))

        say("V2 σ 不变剖分 8 种 · Step 4 末加：")
        v2 = []
        for ch in product((0, 1), repeat=3):
            fs = sum((tris_of(P, c) for P, c in zip(PAIRS, ch)), [])
            v2.append(line(f"剖分 {ch}", read(fs, p=p)))
        say(f"  P1 Δ₂ Step 5–7 全 +1：{all(x[0][1:] == [1, 1, 1] for x in v2)}")

        say("V3 实心（v₈ 锥过 12 面）：")
        v3 = []
        for ch in product((0, 1), repeat=3):
            fs = sum((tris_of(P, c) for P, c in zip(PAIRS, ch)), [])
            v3.append(line(f"实心 {ch}", read(fs, solid=True, p=p)))
        say(f"  P2 Δ₂ 全 0：{all(x[0][1:] == [0, 0, 0] for x in v3)}")

        say("V4 面在 Step 0 就在：")
        for ch in product((0, 1), repeat=3):
            fs = sum((tris_of(P, c) for P, c in zip(PAIRS, ch)), [])
            line(f"Step0 {ch}", read(fs, when=0, p=p))

        say("V5 部分壳（σ 不变，壳不闭合）：")
        v5 = []
        for k, sel in ((1, [(0,), (1,), (2,)]), (2, [(0, 1), (0, 2), (1, 2)])):
            for idx in sel:
                fs = sum((tris_of(PAIRS[i], 0) for i in idx), [])
                v5.append(line(f"对面对 {idx}", read(fs, p=p)))
        say(f"  P3 Δ₂ 全 0：{all(x[0][1:] == [0, 0, 0] for x in v5)}")

    with open(os.path.join(HERE, "which_premises_does_the_plus_one_need_results.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
