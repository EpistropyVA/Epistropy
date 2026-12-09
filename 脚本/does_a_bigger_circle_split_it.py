"""does_a_bigger_circle_split_it — 把符号群从 S^0 放大到 S^1 的有限层，补出现没有。

算什么：八元数（复化）的单项自同构写成 phi(e_u) = omega^{a_u} · e_{sigma(u)}，
        omega = exp(2πi/m)，八元数结构常数的符号 ±1 记为指数 0 或 m/2。
        对 m = 2, 4, 8, 16 各造一次群 G_m，量：
          |G_m| · 纯系数核 T_m 的阶 · 阶 168 且与 T_m 交为 1 的子群个数。
辖域：q = 2，标准 Cayley-Dickson 八元数；自同构限于单项（系数 × 基元置换）。
      m 取 2 的幂（S^1 的 2-primary 有限层）。不涉及非单项自同构。
      全程整数指数运算，零浮点。

预注册判据（写在跑之前；读数不得改动本段）：
  闸① m = 2 复现在册数：|G_2| = 1344 · |T_2| = 8 · 补 0 个
      （对照 `does_the_origin_split_agl.py` 两臂结果）。不符 ⟹ 本实现错，以下作废。
  闸② 核会不会长：|T_m| 随 m 增大而增大吗。
      T_m = {phi : sigma = id} = Hom((Z/2)^3, Z/m)。
      ⚠ 预期不长：指数 2 的群的特征标群仍是指数 2 ⟹ |T_m| = 8 恒定。
        若实测增大 ⟹ 本预期错，照报。
  闸③ 承重 —— 补出现没有：任一 m 上存在阶 168 且与 T_m 交为 1 的子群吗。
      出现 ⟹ **S^0 确实不够，放大符号群即够**，V 的猜想成立。
      不出现（全部 m） ⟹ **S^1 也不够**，且机制由闸② 给出：
        被寻址的空间自身是指数 2 的，放大圆周买不到任何东西。
        ⟹ 要更大的符号群必须先换地址空间（(Z/4)^3 而非 (Z/2)^3），
           即 `互洽（终） §1b.11b`「借一个原点 ＝ 借 2 的存在权」那一步。
  ⚠ 闸③ 的搜索用与前脚本相同的约化：每个补含一个 Sylow-7，Sylow-7 两两共轭，
    故固定一个 7 阶元 a，只搜含 a 的补即不失一般性。
  ⚠ **该约化还含一处未论证的一步**：只搜 <a,b> 形的 2-生成子群，
    而「补必是 2-生成」从未证。若补需要 ≥3 个生成元，本搜索会漏掉却仍报 0。
    **m=2 那一行已由外部独立臂用 3-生成随机搜索复算过（0 个补，且 168 阶子群全含 T）；
    m=4、8、16 三行未独立复算** —— 它们的「0 个补」在这一格上仍是单臂读数。

读数：逐 m 打印 |G_m| · |T_m| · 补的个数。
"""

import sys
from itertools import product


def cd_signs():
    """Cayley-Dickson 八元数的符号常数 c[u][v] ∈ {0,1}：e_u e_v = (-1)^{c} e_{u xor v}。"""
    N = 8

    def conj(v):
        return {i: (x if i == 0 else -x) for i, x in v.items()}

    def mul(x, y, dim):
        if dim == 1:
            return {0: x.get(0, 0) * y.get(0, 0)}
        h = dim // 2
        a = {i: t for i, t in x.items() if i < h}
        b = {i - h: t for i, t in x.items() if i >= h}
        c = {i: t for i, t in y.items() if i < h}
        d = {i - h: t for i, t in y.items() if i >= h}
        ac, dcb = mul(a, c, h), mul(conj(d), b, h)
        da, bcc = mul(d, a, h), mul(b, conj(c), h)
        first = {i: ac.get(i, 0) - dcb.get(i, 0) for i in set(ac) | set(dcb)}
        second = {i: da.get(i, 0) + bcc.get(i, 0) for i in set(da) | set(bcc)}
        out = {i: t for i, t in first.items() if t}
        for i, t in second.items():
            if t:
                out[i + h] = t
        return out

    c = [[0] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            r = {k: v for k, v in mul({i: 1}, {j: 1}, N).items() if v}
            (k, v), = r.items()
            assert k == (i ^ j), "下标不是 XOR —— CD 分次坏了"
            c[i][j] = 0 if v == 1 else 1
    return c


def gl32():
    """GL(3,2) 的全部 168 个元素，表示为 F_2^3 上的加法双射 sigma（长度 8 的元组）。"""
    out = []
    for cols in product(range(1, 8), repeat=3):
        span = {0}
        for b in cols:
            span |= {s ^ b for s in span}
        if len(span) != 8:
            continue
        sig = [0] * 8
        for x in range(8):
            v = 0
            for bit in range(3):
                if x >> bit & 1:
                    v ^= cols[bit]
            sig[x] = v
        out.append(tuple(sig))
    return out


def build(m, csigns, sigmas):
    """G_m：全部 (sigma, a)，a: F_2^3 -> Z/m，a_0 = 0，满足
       c[u][v]·(m/2) + a_{u xor v} ≡ a_u + a_v + c[sig u][sig v]·(m/2)  (mod m)。"""
    half = m // 2
    G = []
    # a 由 a_1, a_2, a_4 之外还有自由度（不必是同态），故直接枚举 a_1..a_7
    for sig in sigmas:
        for tail in product(range(m), repeat=7):
            a = (0,) + tail
            ok = True
            for u in range(8):
                for v in range(8):
                    lhs = (csigns[u][v] * half + a[u ^ v]) % m
                    rhs = (a[u] + a[v] + csigns[sig[u]][sig[v]] * half) % m
                    if lhs != rhs:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                G.append((sig, a))
    return G


def build_fast(m, csigns, sigmas):
    """同上，但先解出一个特解再加 Hom((Z/2)^3, Z/m)，避免 m^7 枚举。"""
    half = m // 2
    homs = []
    for h1, h2, h4 in product(range(m), repeat=3):
        if any((2 * x) % m for x in (h1, h2, h4)):
            continue          # 须是 (Z/2)^3 的同态 ⟹ 2h ≡ 0
        h = [0] * 8
        for x in range(8):
            s = 0
            if x & 1:
                s += h1
            if x & 2:
                s += h2
            if x & 4:
                s += h4
            h[x] = s % m
        # 验加性
        if all((h[u] + h[v]) % m == h[u ^ v] for u in range(8) for v in range(8)):
            homs.append(tuple(h))
    G = []
    for sig in sigmas:
        found = None
        # 特解：由 a_1, a_2, a_4 决定其余（沿 XOR 传播），再全验
        for a1, a2, a4 in product(range(m), repeat=3):
            a = [0] * 8
            a[1], a[2], a[4] = a1, a2, a4
            for x in (3, 5, 6, 7):
                bits = [b for b in (1, 2, 4) if x & b]
                acc, cur = a[bits[0]], bits[0]
                for b in bits[1:]:
                    acc = (acc + a[b] + csigns[sig[cur]][sig[b]] * half
                           - csigns[cur][b] * half) % m
                    cur ^= b
                a[x] = acc
            ok = all((csigns[u][v] * half + a[u ^ v]) % m
                     == (a[u] + a[v] + csigns[sig[u]][sig[v]] * half) % m
                     for u in range(8) for v in range(8))
            if ok:
                found = tuple(a)
                break
        if found is None:
            continue
        for h in homs:
            G.append((sig, tuple((found[i] + h[i]) % m for i in range(8))))
    return G, len(homs)


def compose(f, g, m):
    """(f∘g)(e_u) = f(omega^{a^g_u} e_{sig_g u}) = omega^{a^g_u + a^f_{sig_g u}} e_{sig_f sig_g u}"""
    sf, af = f
    sg, ag = g
    sig = tuple(sf[sg[u]] for u in range(8))
    a = tuple((ag[u] + af[sg[u]]) % m for u in range(8))
    return (sig, a)


def run(m, csigns, sigmas):
    G, nh = build_fast(m, csigns, sigmas)
    Gs = set(G)
    ident = (tuple(range(8)), tuple([0] * 8))
    T = {g for g in Gs if g[0] == tuple(range(8))}

    def order(x):
        o, y = 1, x
        while y != ident:
            y = compose(x, y, m)
            o += 1
        return o

    def gen(gs):
        seen = {ident}
        fr = [ident]
        while fr:
            nx = []
            for a in fr:
                for g in gs:
                    b = compose(g, a, m)
                    if b not in seen:
                        seen.add(b)
                        nx.append(b)
            fr = nx
        return seen

    a7 = next((g for g in Gs if order(g) == 7), None)
    comps = set()
    if a7 is not None:
        for b in Gs:
            H = gen([a7, b])
            if len(H) == 168 and (H & T) == {ident}:
                comps.add(frozenset(H))
    print(f"  m = {m:>3}  |G_m| = {len(Gs):>5}  |T_m| = {len(T):>3} "
          f"(Hom 数 {nh})  含 7 阶元 a 的补：{len(comps)}")
    return len(Gs), len(T), len(comps)


def main():
    csigns = cd_signs()
    sigmas = gl32()
    print(f"GL(3,2) 元素数 = {len(sigmas)}  （应为 168）\n")
    print("符号群 mu_m —— m=2 即 S^0，m 增大即向 S^1 逼近")
    rows = []
    for m in (2, 4, 8, 16):
        rows.append((m,) + run(m, csigns, sigmas))

    g2 = rows[0][1:] == (1344, 8, 0)
    print(f"\n闸① m=2 复现在册（1344 · 8 · 0 个补）：{'PASS' if g2 else 'FAIL —— 以下作废'}")
    if not g2:
        return 1
    grew = len({r[2] for r in rows}) > 1
    print(f"闸② 核随 m 变大吗：{'是' if grew else '**否**，|T_m| 恒 8'}"
          + ("" if grew else "  ⟹ 机制：Hom((Z/2)^3, Z/m) ≅ (Z/2)^3，"
                             "指数 2 的群其特征标群仍是指数 2"))
    any_comp = any(r[3] > 0 for r in rows)
    print(f"闸③ 承重 —— 任一 m 上出现补：{'**是** ⟹ S^0 不够，放大即够' if any_comp else '**否** ⟹ S^1 也不够'}")
    if not any_comp:
        print("     ⟹ 放大圆周买不到东西，因为被寻址的空间自身是指数 2 的。")
        print("     ⟹ 要更大的符号群，必须先换地址空间（(Z/4)^3 而非 (Z/2)^3）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
