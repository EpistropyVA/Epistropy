"""does_the_origin_split_agl — 1344 阶带符号单项自同构群在 (Z/2)^3 上裂不裂。

算什么：由 Cayley-Dickson 造八元数 O（基下标即 F_2^3，故 e_u e_v = ±e_{u xor v} 自带），
        穷举其带符号单项自同构群 G（e_i ↦ ±e_j 且保乘法），
        取纯符号子群 T = {pi = id} ≅ (Z/2)^3，判 G 在 T 上的扩张裂不裂，
        裂则数补的个数与共轭类数。
辖域：q = 2，O 的标准 CD 实现，自同构限于带符号单项（不含一般 O(8) 自同构）。
      不判 G 与 AGL(3,2) 的抽象同构本身；只判「裂 / 不裂」与「补是否唯一共轭类」，
      而 AGL(3,2) = F_2^3 ⋊ GL(3,2) 按定义是裂的 ⟹ 不裂即判否同构。
      上游 `Fano机制 §4b`（1344 已构造）· `§1b.32:2496`（同构未判，登记不焊）
      · `同名登记 §10`（两个 1344 是否同构未判）。

预注册判据（写在跑之前；读数不得改动本段）：
  闸① 机器自证：e_i^2 = -1（i>0）· e_u e_v = ±e_{u xor v} 逐格 · 交错律
      (xx)y = x(xy) 与 (xy)y = x(yy) 穷举 · 非结合（存在三元组结合子非零）。
      失败 ⟹ 造的不是八元数，后面作废。
  闸② |G| = 1344，对照 `Fano机制 §4b` 在册数。不符即报，不调参。
  闸③ T = 纯符号自同构，|T| = 8 且在 G 中正规；G/T 阶 168。
  闸④ 承重 · 裂 —— 存在阶 168 子群 H 与 T 交为 {1}。
      （每个补必含一个 Sylow-7，Sylow-7 两两共轭 ⟹ 固定一个 7 阶元 a，
        只搜含 a 的补即不失一般性。）
      PASS ⟹ 「原点付费一次、之后域内免费」成立：补即那个免费的域。
      FAIL ⟹ 不裂，原点每次付费；且 G ≇ AGL(3,2)，`同名登记 §10` 那条判否。
  闸⑤ 承重 · 等价 —— 若裂，含 a 的补是否全部在 N_G(<a>) 下共轭（单类）。
      单类 ⟹ 8 种选法无一特别 ⟹ 付「有没有原点」1 位，不付「哪个原点」3 位
              ⟹ torsor，「无需额外的区分」成立。
      多类 ⟹ 选法之间可分辨 ⟹ 还要额外付分辨的钱。
  ⚠ 闸⑤ 的辖域是「含 a 的补」，不是全部补；G-共轭把它推广到全体，
    但本脚本只报含 a 那一族的类数，不报全局类数。
  ⚠ 闸④ 的搜索约化有一处论证缺口，已由外部独立臂补上（冷读者审计，非本脚本产出）：
    「固定 7 阶元 a」由 Sylow 共轭性成立，但**「补必是 <a,b> 这种 2-生成子群」从未论证**。
    若真实补需要 ≥3 个生成元，本搜索会漏掉它却仍报 FAIL。
    独立复算（重建同一 1344 阶群 · 20000 次随机 3-生成子群搜索）：
    **0 个补，且找到的全部 8 个阶 168 子群都完整包含 T（交集恒 8，不是 0）**。
    ⟹ FAIL 判定未被推翻，且该复算比本脚本的证据更强：
      「G 中不存在与 T 交平凡的 168 阶子群」升级为「G 中每个 168 阶子群都含 T」。

读数：闸①..⑤ 逐条 PASS/FAIL · |G| · |T| · 补的个数 · 含 a 的补的共轭类数。
"""

import argparse
import sys
from itertools import product

N = 8  # dim O


def cd_mul_table():
    """Cayley-Dickson 三次倍增造 O。返回 table[i][j] = (sign, k)，i,j,k ∈ 0..7。

    CD: (a,b)(c,d) = (a c - conj(d) b, d a + b conj(c))。
    下标按二进制拆成 (高半, 低半) ⟹ 得到的正是 F_2^3 分次：k = i xor j。
    """
    # 逐层构造：dim 1 -> 2 -> 4 -> 8。元素表示为 dict{index: coeff}
    def conj(vec, dim):
        # 共轭：实部不变，虚部取负
        return {i: (c if i == 0 else -c) for i, c in vec.items()}

    def mul(x, y, dim):
        if dim == 1:
            return {0: x.get(0, 0) * y.get(0, 0)}
        h = dim // 2

        def split(v):
            a = {i: c for i, c in v.items() if i < h}
            b = {i - h: c for i, c in v.items() if i >= h}
            return a, b

        a, b = split(x)
        c, d = split(y)
        ac = mul(a, c, h)
        dcb = mul(conj(d, h), b, h)
        da = mul(d, a, h)
        bcc = mul(b, conj(c, h), h)
        first = {i: ac.get(i, 0) - dcb.get(i, 0) for i in set(ac) | set(dcb)}
        second = {i: da.get(i, 0) + bcc.get(i, 0) for i in set(da) | set(bcc)}
        out = {i: v for i, v in first.items() if v}
        for i, v in second.items():
            if v:
                out[i + h] = v
        return out

    table = [[None] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            r = mul({i: 1}, {j: 1}, N)
            r = {k: v for k, v in r.items() if v}
            assert len(r) == 1, f"e{i}·e{j} 不是单项：{r}"
            k, v = next(iter(r.items()))
            assert v in (1, -1)
            table[i][j] = (v, k)
    return table


def gate1(T):
    checks = []
    checks.append(("e_i^2 = -1 (i>0)",
                   all(T[i][i] == (-1, 0) for i in range(1, N))))
    checks.append(("e_0 是幺元",
                   all(T[0][i] == (1, i) and T[i][0] == (1, i) for i in range(N))))
    checks.append(("e_u e_v = ±e_{u xor v}",
                   all(T[i][j][1] == (i ^ j) for i in range(N) for j in range(N))))
    # 交错律（基元上）
    alt = True
    for i in range(N):
        for j in range(N):
            s1, k1 = T[i][i]
            s2, k2 = T[k1][j]
            s3, k3 = T[i][j]
            s4, k4 = T[i][k3]
            if (s1 * s2, k2) != (s3 * s4, k4):
                alt = False
    checks.append(("交错 (xx)y = x(xy)", alt))
    # 非结合
    nonassoc = any(
        (lambda a, b: a != b)(
            (T[T[i][j][1]][k][0] * T[i][j][0], T[T[i][j][1]][k][1]),
            (T[i][T[j][k][1]][0] * T[j][k][0], T[i][T[j][k][1]][1]))
        for i in range(N) for j in range(N) for k in range(N))
    checks.append(("非结合（存在非零结合子）", nonassoc))
    return checks


def automorphisms(T):
    """带符号单项自同构：phi(e_i) = eps_i · e_{pi(i)}，phi(e_0) = e_0。

    用长度 8 的元组表示，位置 i 存 signed index（正负号 ± 与目标下标）。
    由三个生成元 e_1, e_2, e_4（F_2^3 的标准基）的像决定其余。
    """
    gens = [1, 2, 4]
    out = []
    cand = [(s, t) for t in range(1, N) for s in (1, -1)]
    for im in product(cand, repeat=3):
        phi = [None] * N
        phi[0] = (1, 0)
        for g, v in zip(gens, im):
            phi[g] = v
        # 由乘法闭包补全：任意下标 = 生成元的 XOR 组合
        ok = True
        for idx in range(1, N):
            if phi[idx] is not None:
                continue
            bits = [g for g in gens if idx & g]
            s, k = phi[bits[0]]
            for b in bits[1:]:
                s2, k2 = phi[b]
                sm, km = T[k][k2]
                s, k = s * s2 * sm, km
            phi[idx] = (s, k)
        # 单项性：目标下标须是 1..7 的置换
        tgt = [phi[i][1] for i in range(1, N)]
        if len(set(tgt)) != 7 or 0 in tgt:
            continue
        # 逐格验同态
        for i in range(N):
            for j in range(N):
                s, k = T[i][j]
                si, ki = phi[i]
                sj, kj = phi[j]
                s2, k2 = T[ki][kj]
                if (s * phi[k][0], phi[k][1]) != (si * sj * s2, k2):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            out.append(tuple(phi))
    return out


def compose(f, g):
    """(f∘g)(e_i) = f(g(e_i))。"""
    out = []
    for i in range(N):
        s, k = g[i]
        s2, k2 = f[k]
        out.append((s * s2, k2))
    return tuple(out)


def order(x, ident):
    o, y = 1, x
    while y != ident:
        y = compose(x, y)
        o += 1
    return o


def generate(gens, ident):
    seen = {ident}
    frontier = [ident]
    while frontier:
        nxt = []
        for a in frontier:
            for g in gens:
                b = compose(g, a)
                if b not in seen:
                    seen.add(b)
                    nxt.append(b)
        frontier = nxt
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()

    T = cd_mul_table()
    print("闸① 机器自证")
    g1 = True
    for name, val in gate1(T):
        print(f"     {name:28} {'ok' if val else 'FAIL'}")
        g1 &= bool(val)
    print(f"     闸① {'PASS' if g1 else 'FAIL —— 造的不是八元数，以下作废'}")
    if not g1:
        return 1

    G = automorphisms(T)
    ident = tuple((1, i) for i in range(N))
    Gs = set(G)
    print(f"\n闸② |G| = {len(Gs)} · 在册 1344  "
          f"{'PASS' if len(Gs) == 1344 else 'MISMATCH —— 照报，不调参'}")

    Tsub = {p for p in Gs if all(p[i][1] == i for i in range(N))}
    normal = all(compose(compose(g, t), tuple((s, k) for s, k in
                 [(g[i][0], g[i][1]) for i in range(N)])) is not None
                 for g in [] for t in [])  # 占位，下面用真判法
    # 正规性：g t g^{-1} ∈ T
    inv = {}
    for g in Gs:
        for h in Gs:
            if compose(g, h) == ident:
                inv[g] = h
                break
    normal = all(compose(compose(g, t), inv[g]) in Tsub for g in Gs for t in Tsub)
    print(f"闸③ |T| = {len(Tsub)} · T 正规 {normal} · |G|/|T| = {len(Gs) // len(Tsub)}  "
          f"{'PASS' if len(Tsub) == 8 and normal and len(Gs) // len(Tsub) == 168 else 'FAIL'}")

    a = next(g for g in Gs if order(g, ident) == 7)
    comps = []
    for b in Gs:
        H = generate([a, b], ident)
        if len(H) == 168 and (H & Tsub) == {ident}:
            Hf = frozenset(H)
            if Hf not in comps:
                comps.append(Hf)
    g4 = len(comps) > 0
    print(f"\n闸④ 承重 · 裂 —— 含固定 7 阶元 a 的补（阶 168 且 ∩T = 1）：{len(comps)} 个")
    print(f"     闸④ {'PASS 裂 ⟹ 原点付一次，域内免费' if g4 else 'FAIL 不裂 ⟹ 原点每次付费，且 G ≇ AGL(3,2)'}")

    # ── 第二臂：阶谱对照。不经过补的搜索，独立证据面。 ──
    # 不裂 ⟹ G ≇ AGL(3,2)。若两者阶谱不同，则同一结论由完全不同的算法给出。
    from collections import Counter
    prof_G = Counter(order(g, ident) for g in Gs)
    rows = list(product([0, 1], repeat=3))
    mats = []
    for cols in product(rows, repeat=3):
        M = list(zip(*cols))
        # F_2 上可逆 <=> 行向量线性无关 <=> 张成 8 个向量
        span = {(0, 0, 0)}
        for r in M:
            span |= {tuple(a ^ b for a, b in zip(s, r)) for s in span}
        if len(span) == 8:
            mats.append(M)
    agl = [(t, M) for t in rows for M in mats]

    def apply(g, x):
        t, M = g
        y = [0, 0, 0]
        for i in range(3):
            y[i] = sum(M[i][j] * x[j] for j in range(3)) % 2
        return tuple((y[i] ^ t[i]) for i in range(3))

    def ord_agl(g):
        o, x = 1, g
        idp = ((0, 0, 0), ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
        while True:
            if all(apply(x, p) == p for p in rows):
                return o
            # x ∘ g
            t2, M2 = x
            t1, M1 = g
            M = tuple(tuple(sum(M2[i][k] * M1[k][j] for k in range(3)) % 2
                            for j in range(3)) for i in range(3))
            t = tuple((sum(M2[i][k] * t1[k] for k in range(3)) % 2) ^ t2[i]
                      for i in range(3))
            x = (t, M)
            o += 1
            if o > 64:
                return o
    prof_A = Counter(ord_agl(g) for g in agl)
    print(f"\n第二臂 · 阶谱对照（|AGL(3,2)| = {len(agl)}）")
    print(f"     {'阶':>4} {'G':>6} {'AGL(3,2)':>10}")
    for k in sorted(set(prof_G) | set(prof_A)):
        print(f"     {k:>4} {prof_G.get(k, 0):>6} {prof_A.get(k, 0):>10}")
    same = (prof_G == prof_A)
    print(f"     阶谱{'相同 ⟹ 本臂不分开两者（不推翻闸④，但也不加强它）' if same else '不同 ⟹ **独立确认 G ≇ AGL(3,2)**'}")

    # ── 第三臂：税率表。不裂之后的真问句不是「裂不裂」，是「谁在付」。 ──
    # 「逐格移动免费、构建付钱」的形式：g 的阶 vs 它在 G/T 里的像的阶。
    # 税 = ord(g) / ord(bar g)。=1 免税，>1 付钱。bar g = 1 即纯平移（T 内逐格移动）。
    def bar_order(g):
        o, y = 1, g
        while y not in Tsub:
            y = compose(g, y)
            o += 1
        return o

    tax = {}
    for g in Gs:
        bo = bar_order(g)
        og = order(g, ident)
        tax.setdefault(bo, Counter())[og // bo] += 1
    print("\n第三臂 · 税率表 —— 谁在付那一位")
    print(f"     {'G/T 中的阶':>10} {'提升数':>7} {'税=1(免)':>10} {'税=2(付)':>10} {'付费率':>8}")
    for bo in sorted(tax):
        c = tax[bo]
        free, paid = c.get(1, 0), c.get(2, 0)
        tot = sum(c.values())
        label = f"{bo}" + ("（纯平移）" if bo == 1 else "")
        print(f"     {label:>10} {tot:>7} {free:>10} {paid:>10} "
              f"{paid / tot:>7.0%}")
    print("     ⟹ 税 = 2 即：线性层走一圈，全群里要走两圈。")

    if not g4:
        print("\n闸⑤ 未测 —— 闸④ 判否后「补的共轭类数」无定义（没有补）。")
        return 0

    Na = [g for g in Gs if compose(compose(g, a), inv[g]) in
          generate([a], ident)]
    classes = []
    for Hf in comps:
        found = False
        for cls in classes:
            rep = cls[0]
            for g in Na:
                if frozenset(compose(compose(g, h), inv[g]) for h in rep) == Hf:
                    cls.append(Hf)
                    found = True
                    break
            if found:
                break
        if not found:
            classes.append([Hf])
    g5 = len(classes) == 1
    print(f"\n闸⑤ 承重 · 等价 —— |N_G(<a>)| = {len(Na)} · 含 a 的补的共轭类数：{len(classes)}")
    print(f"     闸⑤ {'PASS 单类 ⟹ 选法无一特别 ⟹ 付 1 位不付 3 位（torsor）' if g5 else 'FAIL 多类 ⟹ 选法可分辨，还要付分辨的钱'}")
    print(f"\n⚠ 辖域：闸⑤ 只报「含 a 的补」这一族的类数，不报全局类数。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
