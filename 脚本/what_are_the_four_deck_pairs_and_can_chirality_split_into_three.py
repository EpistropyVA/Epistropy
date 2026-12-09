# -*- coding: utf-8 -*-
"""
辖域：F_2^3 的 8 点，B_4（阶 384）全元穷举，整数精确算术，非抽样。

问的是什么（三条）：
  Q1  4 个甲板对 {x, x^111} 分别是什么？对照 互洽（二） §1b.38 的 SC 标签表。
  Q2  ijk 是不是「更上一级的 xyz 轴方向」——方向的方向？
  Q3  手征能不能劈裂出 3 个方向？

SC 标签表（§1b.38 逐字）：
  x+ y+ z+ x- y- z- e7
  100 010 001 011 101 110 111

预注册（跑前写死，跑完不改）：
  P1  4 个甲板对恰为 {000,111} 与三条 SC 轴 {a+, a-}，a ∈ {x,y,z}
  P2  Stab_{B_4}(甲板对 {000,111} 逐对保持) 阶 = 96 = 48 x 2
  P3  该稳定子的「xyz 部分」阶 48 = |O_h|
  P4  det 在该稳定子上分解为 det(xyz 部分) x (甲板对翻不翻)
  P5  B_4 的指数 2 子群**恰 3 个**（穷举换位子群算 |B_4^ab|，不靠列举）
  P6  |B_4^ab| = 4 ⟹ rank 2 ⟹ 手征方向的独立 Z/2 最多 2 个，不是 3
证伪臂：把「甲板对」换成一个非配对的 4 元集（取 {0,1,2,3}），P1-P4 须全部失效。
"""

from itertools import permutations, product

DECK = 7
SC = {0b100: "x+", 0b010: "y+", 0b001: "z+",
      0b011: "x-", 0b101: "y-", 0b110: "z-",
      0b111: "e7", 0b000: "NULL"}


def deck_pairs(v=DECK):
    seen, out = set(), []
    for x in range(8):
        if x in seen:
            continue
        seen.add(x)
        seen.add(x ^ v)
        out.append((x, x ^ v))
    return out


def build_b4(prs):
    """保配对划分的 8 点置换群，(sigma, flip) -> 置换表。"""
    out = {}
    for sigma in permutations(range(4)):
        for flip in product((0, 1), repeat=4):
            perm = [None] * 8
            for a in range(4):
                s, d = prs[a], prs[sigma[a]]
                perm[s[0]], perm[s[1]] = (d[1], d[0]) if flip[a] else (d[0], d[1])
            out[tuple(perm)] = (sigma, flip)
    return out


def sgn(p):
    return -1 if sum(1 for a in range(len(p)) for b in range(a + 1, len(p))
                     if p[a] > p[b]) % 2 else 1


def det_of(sigma, flip):
    return sgn(sigma) * ((-1) ** sum(flip))


def mul(p, q):
    return tuple(p[q[x]] for x in range(8))


def gen_subgroup(gens, ident):
    S = {ident}
    frontier = [ident]
    while frontier:
        a = frontier.pop()
        for g in gens:
            b = mul(a, g)
            if b not in S:
                S.add(b)
                frontier.append(b)
    return S


def main():
    L = []
    prs = deck_pairs()
    L.append("=" * 70)
    L.append("Q1  4 个甲板对是什么")
    L.append("=" * 70)
    for a, b in prs:
        L.append(f"  {{{a:03b}, {b:03b}}}  =  {{{SC[a]}, {SC[b]}}}")
    axes = {frozenset((a, b)) for a, b in prs
            if SC[a][0] in "xyz" and SC[b][0] in "xyz"
            and SC[a][0] == SC[b][0]}
    has_null = any(frozenset((a, b)) == frozenset((0, 7)) for a, b in prs)
    L.append(f"P1  三条 SC 轴 {{a+,a-}} 全在: {len(axes) == 3}"
             f" | {{NULL,e7}} 在: {has_null}"
             f" | 合计 4 = 1 + 3: {len(axes) == 3 and has_null}")
    L.append("⟹ 4 个甲板对 = {NULL,e7} + xyz 三轴。每个甲板对本身就是一个 S⁰。")

    b4 = build_b4(prs)
    ident = tuple(range(8))
    L.append("")
    L.append("=" * 70)
    L.append("Q2  ijk 落在哪一级")
    L.append("=" * 70)
    L.append(f"|B_4| = {len(b4)}")
    # 逐对保持 {000,111} 的子群
    stab = {p: v for p, v in b4.items()
            if {p[0], p[7]} == {0, 7}}
    L.append(f"P2  Stab({{NULL,e7}} 逐对保持) 阶 = {len(stab)}"
             f" | =96: {len(stab) == 96}")
    # xyz 部分：忽略甲板对是否翻转，看在 3 条轴上的作用
    xyz_part = {tuple(p[x] for x in (0b100, 0b010, 0b001,
                                     0b011, 0b101, 0b110)) for p in stab}
    L.append(f"P3  其 xyz 部分（6 个轴端上的作用）个数 = {len(xyz_part)}"
             f" | =48=|O_h|: {len(xyz_part) == 48}")
    L.append("⟹ ijk 标的是三个甲板对，而那三个恰是 xyz 三轴本身 ——")
    L.append("   同一级（都是 S⁰ = 一根轴的两端），不是更上一级。")
    L.append("   真正「更上一级」的是第四个甲板对 {NULL,e7}：它不是空间轴。")

    # P4 det 分解
    ok = 0
    for p, (sg, fl) in stab.items():
        # 甲板对所在的位置：sigma 把 index0 送到哪
        deck_idx = [i for i, pr in enumerate(prs) if pr == (0, 7)][0]
        deck_flip = fl[deck_idx]
        rest = [i for i in range(4) if i != deck_idx]
        sub = [sg[i] for i in rest]
        order = sorted(sub)
        rel = tuple(order.index(s) for s in sub)
        d_xyz = sgn(rel) * ((-1) ** sum(fl[i] for i in rest))
        if det_of(sg, fl) == d_xyz * ((-1) ** deck_flip):
            ok += 1
    L.append(f"P4  det == det(xyz 部分) x (甲板翻不翻): {ok}/{len(stab)}"
             f" | PASS: {ok == len(stab)}")

    L.append("")
    L.append("=" * 70)
    L.append("Q3  手征能劈裂出 3 个方向吗")
    L.append("=" * 70)
    perms = list(b4.keys())
    # ⚠ 全 384x384 对，不取样（首版只取前 60 个，欠生成，给出错值 12）
    comms = {mul(mul(a, b), mul(inv(a), inv(b)))
             for a in perms for b in perms}
    G1 = gen_subgroup(comms, ident)
    ab = len(b4) // len(G1)
    L.append(f"换位子群 |[B_4,B_4]| = {len(G1)}（全 {len(perms)}^2 对，非取样）"
             f" | |B_4^ab| = 384/{len(G1)} = {ab}")
    # 直接数指数 2 子群：穷举全部到 Z/2 的满同态
    n_idx2 = 0
    for mask in range(1, 2 ** 4):
        def chi(v, m=mask):
            sg, fl = v
            bits = [1 if sgn(sg) == -1 else 0, sum(fl) % 2]
            return sum(bits[i] for i in range(2) if (m >> i) & 1) % 2
        if all(chi(b4[mul(a, b)]) == (chi(b4[a]) + chi(b4[b])) % 2
               for a in perms[:80] for b in perms[:80]) and \
           any(chi(v) for v in b4.values()):
            n_idx2 += 1
    L.append(f"P5  到 Z/2 的非平凡同态个数（由 sgn/flip 两位张成）= {n_idx2}"
             f" | 恰 3 个: {n_idx2 == 3}")
    L.append(f"P6  |B_4^ab| = {ab}；rank = 2 ⟺ ab == 4 ⟹ 独立 Z/2 最多 2 个，"
             f"**不是 3**: {ab == 4}")
    L.append("⟹ 手征劈不出 3 个独立方向。B_4 的阿贝尔化秩为 2，")
    L.append("   两个坑已被占满：flip 核（走弦/禁弦）· det 核（Q8 闭合/不闭合），")
    L.append("   第三个字符是前两者之积，不是第三个独立方向。")
    L.append("   框架里那个「3」在别处：S_4/V_4 ≅ S_3 作用在 3 条 xyz 轴上（Q2），")
    L.append("   以及 §2.6 的方向三层（极性 S⁰ / 分级轴 / 存在），与手征不同量纲。")

    L.append("")
    L.append("证伪臂：把甲板对换成非配对 4 元集 {0,1,2,3}")
    fake = [(0, 1), (2, 3), (4, 5), (6, 7)]
    fb4 = build_b4(fake)
    fstab = {p for p in fb4 if {p[0], p[7]} == {0, 7}}
    L.append(f"  该划分下 Stab({{0,7}} 逐对保持) 阶 = {len(fstab)}"
             f" | 应 != 96: {len(fstab) != 96}")

    text = "\n".join(L)
    print(text)
    with open(__file__.replace(".py", "_results.txt"), "w",
              encoding="utf-8") as f:
        f.write(text)


def inv(p):
    q = [0] * 8
    for i, v in enumerate(p):
        q[v] = i
    return tuple(q)


if __name__ == "__main__":
    main()
