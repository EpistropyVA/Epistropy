# -*- coding: utf-8 -*-
"""
辖域：8 点集 = F_2^3 = {0..7}，全部群元穷举（S_8 不全枚举，只构造相关子群），非抽样。

问的是什么：本会话出现了三个 192，必须判它们是不是同一个对象，否则会被当成
一条规律引出去。三个是——
  (a) Stab_{AGL(3,2)}(111)，群阶 192（走弦 56 面裂成 24+32 的那个群）
  (b) B_4^+ = det=+1 的带符号置换，群阶 192（Q8 粘合 384 的那一半）
  (c) 闭合的 Q8 双射个数 192 —— 计数不是群阶，量纲不同，本脚本不碰它

预注册（跑前写死，跑完不改）：
  P1  4 个甲板对 {x, x^7} 构成 8 点的一个配对划分，保该划分的置换群阶 = 384 = |B_4|
  P2  Stab_{AGL}(111) 保该配对划分 ⟹ 是 B_4 的子群，指数 384/192 = 2
  P3  B_4 的指数 2 子群恰 3 个（B_4^ab = (Z/2)^2 ⟹ 3 个非平凡线性字符）
  P4  Stab_{AGL}(111) 与 B_4^+ 相等 / 不等 —— 逐元素判，不看阶
  P5  若不等，它是另外两个指数 2 子群中的哪一个（perm 奇偶核 / flip 奇偶核）
证伪臂：把 (a) 换成 Stab_{AGL}(001)（另一个方向），P2 须仍成立（方向无特权）；
  再换成整个 AGL(3,2)（阶 1344），P2 须 FAIL（1344 不整除 384，不可能是子群）。
"""

from itertools import permutations, product

PTS = list(range(8))
DECK = 7  # 甲板方向 111


def gl32():
    out = []
    for cols in product(range(8), repeat=3):
        act = []
        for x in PTS:
            y = 0
            for i in range(3):
                if (x >> i) & 1:
                    y ^= cols[i]
            act.append(y)
        if len(set(act)) == 8:
            out.append(tuple(act))
    return out


def agl32():
    out = []
    for lin in gl32():
        for t in PTS:
            out.append((tuple(lin[x] ^ t for x in PTS), lin))
    return out


def pairs_of(v):
    """方向 v 给出的配对划分。"""
    return {frozenset((x, x ^ v)) for x in PTS}


def preserves_pairing(perm, prs):
    return all(frozenset((perm[a], perm[b])) in prs
               for p in prs for a, b in [tuple(p)])


def build_b4(v):
    """保配对划分的全部 8 点置换 = B_4（作为 S_8 的子群），逐个构造。
    4 个对排序后，置换 = (4 对的置换) x (每对翻不翻)。"""
    prs = sorted(tuple(sorted(p)) for p in pairs_of(v))
    out = {}
    for sigma in permutations(range(4)):
        for flip in product((0, 1), repeat=4):
            perm = [None] * 8
            for a in range(4):
                src = prs[a]
                dst = prs[sigma[a]]
                if flip[a]:
                    perm[src[0]], perm[src[1]] = dst[1], dst[0]
                else:
                    perm[src[0]], perm[src[1]] = dst[0], dst[1]
            out[tuple(perm)] = (sigma, flip)
    return out, prs


def sgn(p):
    inv = sum(1 for a in range(len(p)) for b in range(a + 1, len(p))
              if p[a] > p[b])
    return -1 if inv % 2 else 1


def main():
    lines = []
    lines.append("=" * 70)
    lines.append("三个 192：哪些是同一个群，哪些只是同一个数")
    lines.append("=" * 70)

    b4, prs = build_b4(DECK)
    lines.append(f"甲板方向 {DECK:03b} 的 4 个配对: {prs}")
    lines.append(f"P1  保该配对划分的置换个数 |B_4| = {len(b4)}"
                 f" | =384: {len(b4) == 384}")

    full = agl32()
    stab = {p for p, m in full if m[DECK] == DECK}
    lines.append(f"(a) Stab_AGL(111) 阶 = {len(stab)}")
    inside = stab <= set(b4.keys())
    lines.append(f"P2  Stab_AGL(111) ⊆ B_4 : {inside}"
                 f" | 指数 384/{len(stab)} = {384 // len(stab)}")

    # 三个指数 2 子群
    ker_det = {p for p, (s, f) in b4.items()
               if sgn(s) * ((-1) ** sum(f)) == 1}
    ker_perm = {p for p, (s, f) in b4.items() if sgn(s) == 1}
    ker_flip = {p for p, (s, f) in b4.items() if sum(f) % 2 == 0}
    lines.append(f"P3  三个指数 2 子群阶: det核={len(ker_det)}"
                 f" perm核={len(ker_perm)} flip核={len(ker_flip)}"
                 f" | 三者互异: "
                 f"{len({frozenset(ker_det), frozenset(ker_perm), frozenset(ker_flip)}) == 3}")

    lines.append("")
    lines.append("P4/P5  Stab_AGL(111) 逐元素比对（不看阶，看集合）：")
    lines.append(f"   == B_4^+ (det 核)   : {stab == ker_det}")
    lines.append(f"   == perm 奇偶核      : {stab == ker_perm}")
    lines.append(f"   == flip 奇偶核      : {stab == ker_flip}")
    for name, K in [("det核", ker_det), ("perm核", ker_perm),
                    ("flip核", ker_flip)]:
        lines.append(f"   与 {name} 的交 = {len(stab & K)}"
                     f" / 对称差 = {len(stab ^ K)}")

    lines.append("")
    lines.append("证伪臂：")
    b4b, _ = build_b4(1)
    stabb = {p for p, m in full if m[1] == 1}
    lines.append(f"  换方向 001：Stab 阶 {len(stabb)}，⊆ B_4(001): "
                 f"{stabb <= set(b4b.keys())}（应 True，方向无特权）")
    allagl = {p for p, _ in full}
    lines.append(f"  换整个 AGL(3,2) 阶 {len(allagl)}，⊆ B_4(111): "
                 f"{allagl <= set(b4.keys())}（应 False）")

    lines.append("")
    lines.append("⚠ 量纲：(c) 的 192 是「闭合的双射个数」，是计数不是群阶，")
    lines.append("   与 (a)(b) 不可配对。本脚本不判它。")

    text = "\n".join(lines)
    print(text)
    with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
