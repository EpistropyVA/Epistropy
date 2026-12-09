"""局部无需定向，只有凑成全局时才要定向黏合吗？（v580，V 起弦）

四格，各带证伪臂：
  S1  ℤ/n 的「走一步」图（Cayley 图，生成元 1）：边无向 ⟺ n = 2（−1 = +1）
  S2  𝔽₂ 上两位置 (x, y)：+ 把 空/满 合一，× 恰把这一对拆开；先后（角色）谁也拆不开
  S3  D¹×D¹ 胞腔积：Leibniz 号 (−1)^{|a|} 在 ℤ 上是 ∂²=0 的必要条件，在 𝔽₂ 上可去
  S4  局部／全局：T²₇（握手环面）与 RP²₆ 的每个顶点星形、每条边的两面，都可在 ℤ 上
      定向（局部处处相同）；全局 ℤ 定向穷举 2^F 种面号：T² 恰 2（±o，一次全局约定），
      RP² 为 0。两者全体面之和在 𝔽₂ 上都闭合。
  S5  每个 ℤ 提升 Σ s_f f 的边界都是 2c；c mod 2 是不是 𝔽₂ 边界（Bockstein β 是否为 0），
      全部提升穷举：RP² 全非（β≠0，与提升选法无关），T² 全是。𝔽₂ 秩两臂（位掩码 · galois）

已有、不重做：S⁰ 一条边在 𝔽₂ 上两定向是同一向量 → s0_repair_orientation_arity.py (A3/A4)；
120 个握手环面 ℤ 可定向、RP²₆ 的 H₂(ℤ)=0 → does_the_char2_gauge_force_an_integral_orientation.py
"""
from itertools import combinations, product
import os

OUT = []


def say(s=""):
    OUT.append(s)
    print(s)


GATES = []


def gate(name, ok, note):
    GATES.append((name, ok))
    say(f"[{'PASS' if ok else 'FAIL'}] {name}  {note}")


# ---------------------------------------------------------------- S1
def s1():
    say("S1  ℤ/n 的 Cayley 图（生成元 1）")
    undirected = set()
    for n in range(2, 9):
        E = {(k, (k + 1) % n) for k in range(n)}
        und = all((b, a) in E for a, b in E)
        if und:
            undirected.add(n)
        say(f"  n = {n}: 有向边 {len(E)} 条 · 反向全在 = {und}")
    gate("S1", undirected == {2}, "边无向恰在 n = 2：退一步 ＝ 进一步，因一圈恰 2 步（2 = 0）")
    E3 = {(k, (k + 1) % 3) for k in range(3)}
    gate("S1 证伪臂", (1, 0) not in E3, "n = 3 时 0→1 的反向不在图里 ⟹ 能绕回不等于无定向（预期出现）")


# ---------------------------------------------------------------- S2
def partition(key):
    cls = {}
    for x, y in product([0, 1], repeat=2):
        cls.setdefault(key(x, y), set()).add((x, y))
    return sorted(sorted(c) for c in cls.values())


def s2():
    say("\nS2  𝔽₂ 上两位置 (x, y) 的 + 与 × 读数")
    for x, y in product([0, 1], repeat=2):
        say(f"  ({x},{y})  x+y = {(x + y) % 2}  x·y = {x * y}")
    p_add = partition(lambda x, y: (x + y) % 2)
    p_both = partition(lambda x, y: ((x + y) % 2, x * y))
    say(f"  + 分组：{p_add}")
    say(f"  (+,×) 分组：{p_both}")
    gate("S2a", p_add == [[(0, 0), (1, 1)], [(0, 1), (1, 0)]], "+ 把 空(0,0) 与 满(1,1) 读成同一个 0")
    gate("S2b", p_both == [[(0, 0)], [(0, 1), (1, 0)], [(1, 1)]],
         "× 恰把 空/满 拆开；(0,1)/(1,0) 仍同组 ⟹ 先后（角色）两者都看不见")
    # 对称函数 ＝ (e1, e2) 的函数：两边计数
    pts = list(product([0, 1], repeat=2))
    sym = 0
    for vals in product([0, 1], repeat=4):
        f = dict(zip(pts, vals))
        if f[(0, 1)] == f[(1, 0)]:
            sym += 1
    n_e = len({((x + y) % 2, x * y) for x, y in pts})
    gate("S2c", sym == 2 ** n_e == 8,
         f"对称函数 {sym} 个 ＝ (x+y, xy) 的函数 2^{n_e} 个 ⟹ + 与 × 合起来恰读出无序对（韦达）")
    xy = tuple(x * y for x, y in pts)
    aff = {tuple((a + b * x + c * y) % 2 for x, y in pts) for a, b, c in product([0, 1], repeat=3)}
    gate("S2d", xy not in aff and sorted({sum(f) for f in aff}) == [0, 2, 4] and sum(xy) == 1,
         "仿射函数（只用 +）取 1 的格数只有 0/2/4，xy 只 1 格 ⟹ × 写不成 +")
    gate("S2 证伪臂", p_add != p_both, "只用 + 拆空/满 ⟹ 拆不开（预期出现）")


# ---------------------------------------------------------------- S3
def s3():
    """D¹×D¹ 的胞腔链：链写成 {胞: 系数}，胞 ＝ (σ, τ)，σ,τ ∈ {'0','1','e'}"""
    say("\nS3  D¹×D¹ 胞腔积的 Leibniz 号")
    deg = {"0": 0, "1": 0, "e": 1}

    def d_int(c):  # ∂ on D¹：∂e = 1 − 0
        return {"1": 1, "0": -1} if c == "e" else {}

    def d_cell(cell, signed):
        s, t = cell
        out = {}
        for a, k in d_int(s).items():
            out[(a, t)] = out.get((a, t), 0) + k
        sgn = (-1) ** deg[s] if signed else 1
        for b, k in d_int(t).items():
            out[(s, b)] = out.get((s, b), 0) + sgn * k
        return out

    def d_chain(ch, signed):
        out = {}
        for cell, k in ch.items():
            for c2, k2 in d_cell(cell, signed).items():
                out[c2] = out.get(c2, 0) + k * k2
        return {c: v for c, v in out.items() if v != 0}

    sq = {("e", "e"): 1}
    for signed in (True, False):
        dd = d_chain(d_chain(sq, signed), signed)
        dd2 = {c: v % 2 for c, v in dd.items() if v % 2}
        say(f"  {'带号' if signed else '去号'}：∂∂(e×e) 在 ℤ 上 = {dd or 0} · 在 𝔽₂ 上 = {dd2 or 0}")
        if signed:
            gate("S3", not dd, "带号时 ℤ 上 ∂² = 0")
        else:
            gate("S3 证伪臂", bool(dd) and not dd2,
                 "去号后 ℤ 上 ∂² ≠ 0、𝔽₂ 上仍 = 0 ⟹ 乘法要的定向恰是这个号，𝔽₂ 上看不见（预期出现）")


# ---------------------------------------------------------------- S4
def face_boundary(f):
    a, b, c = sorted(f)
    return {(b, c): 1, (a, c): -1, (a, b): 1}


def edges_of(F):
    E = {}
    for f in F:
        for e in combinations(sorted(f), 2):
            E[e] = E.get(e, 0) + 1
    return E


def count_orientations(F, edges_to_cancel):
    """穷举面号 s ∈ {±1}^F，使 Σ s_f ∂f 在 edges_to_cancel 上全为 0（ℤ）；第一面不固定，±o 都数"""
    F = list(F)
    bd = [face_boundary(f) for f in F]
    n = 0
    for signs in product([1, -1], repeat=len(F)):
        tot = {}
        for s, b in zip(signs, bd):
            for e, k in b.items():
                if e in edges_to_cancel:
                    tot[e] = tot.get(e, 0) + s * k
        if all(v == 0 for v in tot.values()):
            n += 1
    return n


def s4():
    say("\nS4  局部 ℤ 定向处处可取，全局粘合才分家")
    T2 = [tuple(sorted({i % 7, (i + 1) % 7, (i + 3) % 7})) for i in range(7)] + \
         [tuple(sorted({i % 7, (i + 2) % 7, (i + 3) % 7})) for i in range(7)]
    RP2 = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
           (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]
    res = {}
    for name, F in (("T²₇", T2), ("RP²₆", RP2)):
        E = edges_of(F)
        V = {v for f in F for v in f}
        closed = all(k == 2 for k in E.values())
        chi = len(V) - len(E) + len(F)
        # 𝔽₂：全体面之和的边界
        f2 = {}
        for f in F:
            for e in face_boundary(f):
                f2[e] = (f2.get(e, 0) + 1) % 2
        f2_closed = not any(f2.values())
        # 局部：每条边的两面 · 每个顶点的星形（只要求含该点的内部边相消）
        edge_loc = [count_orientations([f for f in F if set(e) <= set(f)], {e}) for e in E]
        star_loc = []
        for v in sorted(V):
            st = [f for f in F if v in f]
            inner = {e for e in E if v in e}
            star_loc.append(count_orientations(st, inner))
        glob = count_orientations(F, set(E))
        res[name] = (closed, f2_closed, set(edge_loc), set(star_loc), glob)
        say(f"  {name}: 面 {len(F)} · 每边恰两面 = {closed} · χ = {chi} · 𝔽₂ 全和闭合 = {f2_closed}")
        say(f"        局部 ℤ 定向数：每条边 {sorted(set(edge_loc))} · 每个顶点星形 {sorted(set(star_loc))}")
        say(f"        全局 ℤ 定向数（穷举 2^{len(F)} = {2 ** len(F)}）：{glob}")
    t, r = res["T²₇"], res["RP²₆"]
    gate("S4a", t[0] and r[0] and t[1] and r[1], "两者都是闭曲面，全体面之和在 𝔽₂ 上都闭合（𝔽₂ 不问定向）")
    gate("S4b", t[2] == r[2] == {2} and t[3] == r[3] == {2},
         "局部处处恰 2 个 ℤ 定向（±），两者无差别 ⟹ 局部看不出谁能粘成全局")
    gate("S4c", t[4] == 2, "T² 全局恰 2 ＝ ±o：定向在粘合时才被要求，取哪个是一次全局约定")
    gate("S4 证伪臂", r[4] == 0,
         "RP² 全局 0 ⟹「局部可定向 ⟹ 全局可定向」不成立（预期出现）：𝔽₂ 闭链提不到 ℤ")


def f2_rank_bitmask(rows):
    rows = [r for r in rows if r]
    rank = 0
    while rows:
        piv = max(rows)
        hb = piv.bit_length() - 1
        rows = [r ^ piv if (r >> hb) & 1 else r for r in rows if r != piv]
        rows = [r for r in rows if r]
        rank += 1
    return rank


def f2_rank_galois(rows, n):
    import galois
    import numpy as np
    GF = galois.GF(2)
    M = GF(np.array([[(r >> i) & 1 for i in range(n)] for r in rows], dtype=int))
    return int(np.linalg.matrix_rank(M))


def s5():
    """每个 ℤ 提升 x̃ = Σ s_f f 的边界都是 2c；c mod 2 是否为 𝔽₂ 边界 ＝ Bockstein β[Σf] 是否为 0"""
    say("\nS5  提升的边界 ＝ 2c：两圈被 𝔽₂ 读成 0，Bockstein 把 c 读回来")
    T2 = [tuple(sorted({i % 7, (i + 1) % 7, (i + 3) % 7})) for i in range(7)] + \
         [tuple(sorted({i % 7, (i + 2) % 7, (i + 3) % 7})) for i in range(7)]
    RP2 = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
           (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]
    res = {}
    for name, F in (("T²₇", T2), ("RP²₆", RP2)):
        E = sorted(edges_of(F))
        idx = {e: i for i, e in enumerate(E)}
        im_rows = [sum(1 << idx[e] for e in face_boundary(f)) for f in F]
        r_im = f2_rank_bitmask(im_rows)
        r_im_g = f2_rank_galois(im_rows, len(E))
        bd = [face_boundary(f) for f in F]
        all_even, all_cycle, beta_zero, beta_nonzero, arms_agree = True, True, 0, 0, r_im == r_im_g
        for signs in product([1, -1], repeat=len(F)):
            tot = {}
            for s, b in zip(signs, bd):
                for e, k in b.items():
                    tot[e] = tot.get(e, 0) + s * k
            if any(v % 2 for v in tot.values()):
                all_even = False
                continue
            c = {e: v // 2 for e, v in tot.items() if v}
            vb = {}
            for (a, b), k in c.items():
                vb[a] = vb.get(a, 0) - k
                vb[b] = vb.get(b, 0) + k
            if any(vb.values()):
                all_cycle = False
            cm = sum(1 << idx[e] for e, k in c.items() if k % 2)
            r1 = f2_rank_bitmask(im_rows + [cm])
            if r1 == r_im:
                beta_zero += 1
            else:
                beta_nonzero += 1
        res[name] = (all_even, all_cycle, beta_zero, beta_nonzero)
        say(f"  {name}: 2^{len(F)} 个提升 · ∂x̃ 系数全偶 = {all_even} · c 皆为 ℤ 闭链 = {all_cycle}"
            f" · c mod 2 是边界（β=0）{beta_zero} · 不是（β≠0）{beta_nonzero}"
            f" · rank im∂₂(𝔽₂) 位掩码 {r_im} / galois {r_im_g}")
    t, r = res["T²₇"], res["RP²₆"]
    gate("S5a", t[0] and t[1] and r[0] and r[1],
         "两者每个提升的边界都是 2c，c 是 ℤ 闭链：𝔽₂ 读 2c = 0（两圈 ＝ 占满 ＝ 0），ℤ 记得是 2")
    gate("S5b", r[2] == 0 and r[3] == 2 ** len(RP2),
         "RP²：全部提升的 c mod 2 都不是边界 ⟹ β[Σf] ≠ 0，与提升选法无关——丢掉的那一圈有人记")
    gate("S5 证伪臂", t[3] == 0 and t[2] == 2 ** len(T2),
         "T²：全部提升的 c mod 2 都是边界 ⟹ β = 0，读不出漏圈（预期出现）")


if __name__ == "__main__":
    s1()
    s2()
    s3()
    s4()
    s5()
    n_ok = sum(ok for _, ok in GATES)
    say(f"\n闸门汇总：{n_ok}/{len(GATES)} PASS（证伪臂 PASS ＝ 预期的反向读数确实出现）")
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "is_orientation_only_needed_to_glue_the_local_f2_pieces_results.txt"),
              "w", encoding="utf-8") as fh:
        fh.write("\n".join(OUT) + "\n")
