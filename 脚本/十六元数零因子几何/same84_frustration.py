"""same84_frustration.py — box-kite 复形上的号积是一个 ℤ₂ 规范场：哪些面阻挫。

算什么：box-kite 复形（点 ＝ 42 条对角线 {a,b}，边 ＝ 84 个零因子构形，面 ＝ 56 个三角形）。
  对一张定号十六元数表，边 {A,B} 上取 x_A ＝ e_a + s_A e_b，零因子条件只约束号积 s_A·s_B ＝ f(A,B)。
  面 Δ ＝ {A,B,C} 的和乐 h(Δ) ＝ f(AB)·f(BC)·f(CA)：h ＝ +1 ⟺ 三边号可同时取到（无阻挫），h ＝ −1 ⟺ 阻挫。
预注册：
  F1 h 与选哪张号表无关（16 张表，号规范不变量）。
  F2 h ＝ −1 的面恰 28 个，且恰为 G 下 28＋28 两条三角形轨道之一（`same84_beyond_transitivity.py` P3b）。
  F3 每个八面体恰 4 个阻挫面，且两两不共边 ⟹ 恰为八面体面二染色的一个色类（棋盘式 π 磁通）。
  F4 每个八面体上 ∏_面 h ＝ +1（每边属两面，必然；作对照，非证据）。
  任一格不符即 FAIL，照报读数。F5、F6 为 F2、F3 落空后加的探索格，非预注册。
外部对照（不作证据）：de Marrais「box-kite」的 sails／vents（每 box-kite 4＋4）；ℤ₂ 格点规范的阻挫单格（Toulouse）。
辖域：号表取 CD 表的号规范类（16 张）；G 取块嵌入 GL(3,2)；整数精确。
调用方：一次性实验，产出 `same84_frustration_results.txt`，由 `互洽（二）` SAME-84 条引用。
"""
from itertools import combinations
from collections import defaultdict
import same84_beyond_transitivity as m
from same84_family_and_incidence import double


def main():
    lines = []
    def out(s=""):
        print(s); lines.append(s)
    def check(tag, cond, msg):
        out(f"[{'PASS' if cond else 'FAIL'}] {tag} {msg}")
        return cond

    X = m.zero_divisor_configs(m.cd_basis_table(4))
    diag = sorted({p for c in X for p in c}, key=sorted)
    adj = defaultdict(set)
    for c in X:
        p, q = tuple(c)
        adj[p].add(q); adj[q].add(p)
    tris = sorted({frozenset((p, q, r)) for p in diag for q in adj[p] for r in adj[p] & adj[q]},
                  key=lambda t: sorted(sorted(x) for x in t))

    tab8 = m.cd_basis_table(3)
    sig0 = {(i, j): tab8[(i, j)][1] for i in range(8) for j in range(8)}
    tables = []
    seen = set()
    for eps in range(0, 1 << 8, 2):
        e = lambda i: -1 if (eps >> i) & 1 else 1
        s = {(i, j): sig0[(i, j)] * e(i) * e(j) * e(i ^ j) for i in range(8) for j in range(8)}
        key = tuple(s[(i, j)] for i in range(8) for j in range(8))
        if key not in seen:
            seen.add(key); tables.append(s)

    def edge_sign(T16, A, B):
        a, b = sorted(A); c, d = sorted(B)
        def zero(s, t):
            r = defaultdict(int)
            for i, ci in ((a, 1), (b, s)):
                for j, cj in ((c, 1), (d, t)):
                    k, sg = T16[(i, j)]
                    r[k] += ci * cj * sg
            return not any(r.values())
        sols = [(s, t) for s in (1, -1) for t in (1, -1) if zero(s, t)]
        assert len(sols) == 2
        return sols[0][0] * sols[0][1]

    H = []
    for T in tables:
        T16 = double(T)
        H.append(tuple(edge_sign(T16, *sorted(pq, key=sorted)) * 1 if False else
                       (lambda A, B, C: edge_sign(T16, A, B) * edge_sign(T16, B, C) * edge_sign(T16, C, A))(*sorted(t, key=sorted))
                       for t in tris))
    check("F1", len(set(H)) == 1, f"16 张号表给出的面和乐向量互异数 {len(set(H))}（须 1）")
    h = H[0]
    frus = [k for k, v in enumerate(h) if v == -1]

    G3 = m.gl32_perms()
    act_tri = lambda g, t: frozenset(frozenset(m.act_index(g, i) for i in p) for p in t)
    Ti = {t: k for k, t in enumerate(tris)}
    orb0 = {Ti[act_tri(g, tris[frus[0]])] for g in G3} if frus else set()
    check("F2", len(frus) == 28 and orb0 == set(frus), f"阻挫面 {len(frus)} 个 · 恰为一条 G-轨道 {orb0 == set(frus)}")

    binof = lambda t: min(next(iter(t))) ^ max(next(iter(t)))
    ok3, per = True, []
    for u in sorted({binof(t) for t in tris}):
        fs = [tris[k] for k in frus if binof(tris[k]) == u]
        edges_of = lambda t: {frozenset(pq) for pq in combinations(t, 2)}
        disjoint = all(not (edges_of(x) & edges_of(y)) for x, y in combinations(fs, 2))
        per.append((len(fs), disjoint))
        ok3 &= len(fs) == 4 and disjoint
        prod = 1
        for t in tris:
            if binof(t) == u:
                prod *= h[Ti[t]]
        ok3 &= prod == 1
    check("F3", ok3, f"各八面体（阻挫面数, 两两不共边）：{per}")
    prods = []
    for u in sorted({binof(t) for t in tris}):
        p_ = 1
        for t in tris:
            if binof(t) == u:
                p_ *= h[Ti[t]]
        prods.append(p_)
    check("F4", all(p_ == 1 for p_ in prods), f"各八面体 ∏h ＝ +1（每边属两面，必然；对照）：{prods}")
    # F5（探索，看过 F2/F3 落空后加）：G 下 28＋28 两条三角形轨道是不是八面体面二染色的两个色类
    orbA = {Ti[act_tri(g, tris[0])] for g in G3}
    edges_of = lambda t: {frozenset(pq) for pq in combinations(t, 2)}
    colour_ok = len(orbA) == 28 and all(
        not (edges_of(tris[x]) & edges_of(tris[y])) for x, y in combinations(sorted(orbA), 2) if binof(tris[x]) == binof(tris[y]))
    check("F5", colour_ok, "（探索）G 的 28＋28 三角形轨道 ＝ 每个八面体面二染色的两个色类（同色两面不共边）")
    # F6（探索）：box-kite(w) ＝ 过 Fano 点 w 的三条线去 w 的 join（S⁰∗S⁰∗S⁰）；两色类 ＝ 不过 w 的 4 条线 / 和为 w 的 4 个三元组
    low = lambda p: min(p)
    ok6 = True
    for u in sorted({binof(t) for t in tris}):
        w = u ^ 8
        ds = [p for p in diag if (min(p) ^ max(p)) == u]
        ok6 &= sorted(low(p) for p in ds) == [a for a in range(1, 8) if a != w]
        for p in ds:
            non = [q for q in ds if q != p and q not in adj[p]]
            ok6 &= len(non) == 1 and (low(non[0]) ^ low(p)) == w
    def ftype(t):
        s_ = 0
        for p in t:
            s_ ^= low(p)
        return s_ == 0
    tA = {ftype(tris[k]) for k in orbA}
    tB = {ftype(t) for k, t in enumerate(tris) if k not in orbA}
    ok6 &= len(tA) == 1 and len(tB) == 1 and tA != tB
    check("F6", ok6, "（探索）box-kite(w) ＝ Fano 去点 w 的 Pasch 构形（完全四边形）：对径对 ＝ 过 w 的三线去 w，G 的两色各为纯一类：{和为 w 的 4 个三元组} ／ {不过 w 的 4 条 Fano 线}")
    out("读数：56 面全阻挫 ⟹ 每个 box-kite 上的号场与「全边 −1」规范等价（S² 上 H¹=0，磁通定场），即八面体图上的反铁磁 Ising；"
        "F2、F3 的预测（半数阻挫、棋盘式）不成立，照记。")

    with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
