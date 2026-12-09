# -*- coding: utf-8 -*-
"""
辖域：F_2^3 的 8 点与其全部 256 个子集，全穷举；ℤ 提升用整数精确算术，无浮点。

问的是什么：「补集和为 0」是不是第二次闭合，即 ∂∂=0 的那个 0？

对象定义（写死，不得中途换）：
  sigma : F_2^8 -> F_2^3,  S |-> XOR_{x in S} x      （子集 -> 它的 XOR 和）
  c     : 子集 -> 子集,     S |-> S^c                 （补集算子）
  已知：sigma(全空间) = 0  ⟹  sigma(S^c) = sigma(S)  ⟹ S 和为 0 ⟺ S^c 和为 0

预注册（跑前写死，跑完不改）：
  P1  c 是对合：c∘c = id（**不是** c∘c = 0）⟹ 与「幂零」不同型
  P2  c 在 256 个子集上是双射 ⟹ ker c 平凡 ⟹ **c 不可能是任何非零的 ∂**
      （∂∂=0 且 ∂≠0 ⟹ im ∂ ⊆ ker ∂ 非平凡 ⟹ ∂ 非单）
  P3  sigma(全空间) 在 F_2 上 = 0；把 8 个点按 0/1 坐标提升到 ℤ^3 后，
      同一个和 = (4,4,4) ≠ 0 ⟹ **这个 0 是 char-2 现象**
  P4  立方复形的 ∂∂ = 0 在 **ℤ 上带符号**成立（不需要 char 2）
      ⟹ P3 与 P4 的两个 0 **来源不同**
  P5  sigma ∘ ∂_1 ≠ 0（给出具体反例）⟹ sigma 不是任何 ∂ 的下一级
  P6  dim ker sigma = 5；dim im ∂_1（K_8 上，偶权子集）= 7 ⟹ 二者不等
证伪臂：若 V 对（补集闭合即 ∂∂），则应存在一个非零线性算子 d 使 d = c 且 d∘d = 0。
  P1+P2 若同时成立即证否；**两条都失败才说明本脚本没测到点上**。
"""

from itertools import combinations, product

PTS = list(range(8))


def bits(v):
    return ((v >> 2) & 1, (v >> 1) & 1, v & 1)


def sigma(S):
    x = 0
    for v in S:
        x ^= v
    return x


def main():
    L = []
    L.append("=" * 70)
    L.append("「补集和为 0」与「∂∂ = 0」是不是同一个 0")
    L.append("=" * 70)

    subsets = [frozenset(S) for k in range(9) for S in combinations(PTS, k)]
    L.append(f"子集总数: {len(subsets)} = 2^8")

    # P1 对合
    full = frozenset(PTS)
    cc_id = all(full - (full - S) == S for S in subsets)
    cc_zero = all(len(full - (full - S)) == 0 for S in subsets)
    L.append(f"P1  c∘c = id : {cc_id} | c∘c = 0 : {cc_zero}"
             f" | ⟹ 对合非幂零: {cc_id and not cc_zero}")

    # P2 双射
    images = {full - S for S in subsets}
    L.append(f"P2  c 的像个数 = {len(images)} / {len(subsets)}"
             f" | 双射: {len(images) == len(subsets)}")
    L.append(f"    ⟹ ker c 平凡 ⟹ c 不可能是任何非零 ∂"
             f"（∂∂=0 且 ∂≠0 ⟹ ∂ 非单）: {len(images) == len(subsets)}")

    # P3 全空间和：F_2 vs ℤ
    f2_sum = sigma(PTS)
    z_sum = [sum(bits(v)[i] for v in PTS) for i in range(3)]
    L.append("")
    L.append(f"P3  sigma(全空间) 在 F_2 上 = {f2_sum} | =0: {f2_sum == 0}")
    L.append(f"    同一个和提升到 ℤ（0/1 坐标） = {tuple(z_sum)}"
             f" | ≠0: {any(z_sum)}")
    L.append(f"    ⟹ 这个 0 是 char-2 现象（每坐标恰出现 4 次，偶）: "
             f"{f2_sum == 0 and any(z_sum)}")

    # P4 立方复形 ∂∂=0 在 ℤ 上
    # 3-cube: 顶点 0..7（位 = 坐标），边 = 差一位，面 = 固定一位
    # 用带符号 ∂1: edge(u,v) |-> v - u （u<v，按翻转位定向）
    edges = [(u, u ^ (1 << i)) for u in PTS for i in range(3)
             if u < (u ^ (1 << i))]
    faces = []
    for i in range(3):          # 固定第 i 位
        for b in (0, 1):
            vs = [v for v in PTS if ((v >> i) & 1) == b]
            faces.append((i, b, sorted(vs)))
    # ∂2(face) = 有向边环和；∂1 后应在 ℤ 上恒零
    dd_zero = True
    detail = []
    for i, b, vs in faces:
        others = [j for j in range(3) if j != i]
        a, c_ = others
        # 面上的四个顶点按环序：00,10,11,01（相对 a,c_ 两位）
        def mk(pa, pc):
            v = 0
            v |= (b << i)
            v |= (pa << a)
            v |= (pc << c_)
            return v
        cyc = [mk(0, 0), mk(1, 0), mk(1, 1), mk(0, 1)]
        acc = [0, 0, 0]
        for k in range(4):
            u, w = cyc[k], cyc[(k + 1) % 4]
            bu, bw = bits(u), bits(w)
            for t in range(3):
                acc[t] += bw[t] - bu[t]      # ∂1 带符号
        if any(acc):
            dd_zero = False
            detail.append((i, b, acc))
    L.append("")
    L.append(f"P4  立方复形 ∂∂ 在 **ℤ 上带符号** 恒零（6/6 个面）: {dd_zero}")
    if detail:
        L.append(f"    非零面: {detail}")
    L.append(f"    ⟹ ∂∂=0 不需要 char 2；P3 的 0 需要 ⟹ **两个 0 来源不同**: "
             f"{dd_zero and any(z_sum)}")

    # P5 sigma ∘ ∂1 ≠ 0
    counter = None
    for (u, w) in edges:
        # ∂1(edge) 作为 0-链 = {u, w}；sigma 之
        if sigma([u, w]) != 0:
            counter = (u, w, sigma([u, w]))
            break
    L.append("")
    L.append(f"P5  sigma ∘ ∂_1 ≠ 0，反例 edge{counter[:2]} -> "
             f"sigma = {counter[2]} ≠ 0 : {counter is not None}")
    L.append("    ⟹ sigma 不是任何 ∂ 的下一级（否则该合成须恒零）")

    # P6 维数
    ker_sigma = [S for S in subsets if sigma(S) == 0]
    even = [S for S in subsets if len(S) % 2 == 0]
    L.append("")
    L.append(f"P6  |ker sigma| = {len(ker_sigma)} = 2^{len(ker_sigma).bit_length()-1}"
             f" ⟹ dim = {len(ker_sigma).bit_length()-1}")
    L.append(f"    |im ∂_1 (K_8 上 = 偶权子集)| = {len(even)}"
             f" ⟹ dim = {len(even).bit_length()-1}")
    L.append(f"    二者不等: {len(ker_sigma) != len(even)}")

    L.append("")
    L.append("=" * 70)
    L.append("判定")
    L.append("=" * 70)
    L.append("  补集算子 c: **对合**（c²=id）· **双射**（ker 平凡）")
    L.append("  边界算子 ∂: **幂零**（∂²=0）· **非单**（im ⊆ ker，都非平凡）")
    L.append("  ⟹ 两者代数类型相反，c 不是任何 ∂。")
    L.append("  ⟹ 「S 和为 0」与「S^c 和为 0」**不是两步**，")
    L.append("     是 sigma(全空间)=0 这**一个事实的两个读法**。")
    L.append("  ⚠ 共有的只有「偶性相消」这个形状：")
    L.append("     ∂∂=0 的相消是『每个低维胞恰出现 2 次』（结构强制，ℤ 上即成立）；")
    L.append("     sigma(全)=0 的相消是『每个坐标恰出现 4 次』（计数，只在 mod 2 成立）。")
    L.append("     **形状同，机制不同，按住不焊。**")

    text = "\n".join(L)
    print(text)
    with open(__file__.replace(".py", "_results.txt"), "w",
              encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
