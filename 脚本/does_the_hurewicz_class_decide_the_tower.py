"""does_the_hurewicz_class_decide_the_tower — 两区互斥的机制臂：Serre 谱序列 E³ 预测 vs (b,B) 实测。

上游：`do_pairs_interfere_on_the_cyclic_axis.py`（实测：S≠0 扇区恰为 w ∈ 2G，其上 S 满射；其外 S ≡ 0）。
机制候选（参数记忆，未核文献）：交换 G、扇区 w：HC_*^{(w)}(k[G]) ≅ H_*^{S¹}，
  Serre 谱序列 E²_{p,t} = u^p ⊗ H_t(BG; F_2)，d₂(u^p⊗h) = u^{p-1} ⊗ ([w]·h)，
  [w] ＝ w 在 H_1(G;F_2) ＝ G/2G 里的类，· ＝ Pontryagin 积。
  Pontryagin 环（参数记忆）：ℤ/2 → Γ[x₁]；ℤ/2^a (a≥2) → Λ[x₁] ⊗ Γ[y₂]；积群 → 张量积。
  假设 E³ = E^∞（d₂ ≠ 0 时 E³ 只剩第 0 列，高阶微分无处落脚；d₂ = 0 时为假设）。
  S 在 E^∞ 上 ＝ 列 p → p−1 ⟹ rank S_n ＝ Σ_{p≥1} E^∞_{p, n−2p}。

本臂与实测臂来源不同：本臂只用群同调的环结构与 [w]，不碰 Hochschild 链。

预注册（跑前写定）：
  闸① 预测的每扇区 HC_n 与 rank S_n 与实测逐格相等（六群 × 全部扇区 × 实测度数）。任一格不符 ⟹ 机制候选 FAIL。
  闸② 证伪臂：把 [w] 换成「w ≠ 0 即非零类」（忽略 mod 2）⟹ ℤ/4 扇区 2 必预测 S＝0，与实测 S 满射冲突 ⟹ 恰该格 FAIL。
      不 FAIL ⟹ 闸① 不分辨判据，读数作废。
  闸③ 闭式：总 HC(x) ＝ P_G(x)·[ |2G|/(1−x²) ＋ (|G|−|2G|)/(1+x) ]，P_G ＝ 1/(1−x)^r。
      对账 `谱序列 ⟦锚:循环轴读对数⟧` 的 k＝1 闭式 ⌈n/2⌉＋2[n偶] 与 k＝2 闭式 m(m+4)、(m+1)(m+4)，n ≤ 200。
      ⚠ k＝2 闭式在树里只验到 n ≤ 8；此处对账以机制成立为前提，是条件性延伸，不是证明。
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import do_pairs_interfere_on_the_cyclic_axis as M  # noqa: E402


def factor_basis(e, T):
    """单个循环因子 ℤ/2^e 的 Pontryagin 环基（deg ≤ T）：返回 [(deg, key)]。"""
    if e == 1:
        return [(i, ("g", i)) for i in range(T + 1)]
    out = []
    for eps in (0, 1):
        for j in range(T + 1):
            if eps + 2 * j <= T:
                out.append((eps + 2 * j, ("xg", eps, j)))
    return out


def factor_mul_gen(e, key):
    """key 乘以该因子的 1 次生成元（γ₁ 或 x₁），返回新 key 或 None（＝0）。"""
    if e == 1:
        i = key[1]
        return ("g", i + 1) if math.comb(i + 1, 1) % 2 else None
    _, eps, j = key
    return None if eps == 1 else ("xg", 1, j)


def hbg_basis(exps, T):
    """H_t(BG) 基：各因子 key 的元组，按 t 分组。"""
    import itertools
    per = [factor_basis(e, T) for e in exps]
    by_t = {t: [] for t in range(T + 1)}
    for combo in itertools.product(*per):
        t = sum(d for d, _ in combo)
        if t <= T:
            by_t[t].append(tuple(k for _, k in combo))
    return by_t


def mul_class(exps, wclass, mono):
    """[w]·mono，[w] ＝ Σ_{i∈wclass} (第 i 因子的 1 次生成元)。返回出现奇数次的单项式集合。"""
    out = {}
    for i in wclass:
        nk = factor_mul_gen(exps[i], mono[i])
        if nk is not None:
            m = mono[:i] + (nk,) + mono[i + 1:]
            out[m] = out.get(m, 0) ^ 1
    return [m for m, v in out.items() if v]


def rank_f2(rows):
    piv = {}
    for r in rows:
        while r:
            h = r.bit_length() - 1
            if h not in piv:
                piv[h] = r
                break
            r ^= piv[h]
    return len(piv)


def predict(exps, wclass, N):
    """E³ 维数 → 每度 HC_n 与 rank S_n。"""
    T = N
    by_t = hbg_basis(exps, T + 1)
    idx = {t: {m: i for i, m in enumerate(by_t[t])} for t in by_t}

    def d2_rank(t):  # H_t → H_{t+1}，乘 [w]
        if not wclass or t + 1 > T + 1:
            return 0
        rows = []
        for m in by_t[t]:
            r = 0
            for mm in mul_class(exps, wclass, m):
                r |= 1 << idx[t + 1][mm]
            rows.append(r)
        return rank_f2(rows)

    rk = {t: d2_rank(t) for t in range(T + 1)}
    dim = {t: len(by_t[t]) for t in by_t}

    def e3(p, t):
        out_rank = rk[t] if p >= 1 else 0          # d₂ 从 (p,t) 出去
        in_rank = rk[t - 1] if t >= 1 else 0       # d₂ 从 (p+1,t−1) 进来（列无穷，恒有）
        return dim[t] - out_rank - in_rank

    hc, sr = {}, {}
    for n in range(N + 1):
        terms = [(p, n - 2 * p) for p in range(n // 2 + 1)]
        hc[n] = sum(e3(p, t) for p, t in terms)
        sr[n] = sum(e3(p, t) for p, t in terms if p >= 1)
    return hc, sr


def wclass_true(G, w):
    return [i for i, c in enumerate(G.elems[w]) if c % 2 == 1]


def wclass_wrong(G, w):
    """证伪臂：忽略 mod 2，凡分量非零即算非零类。"""
    return [i for i, c in enumerate(G.elems[w]) if c != 0]


def main():
    print("闸① / 闸② —— 预测 vs 实测（每群每扇区逐度）")
    g1_all, g2_hit = True, []
    for name, exps in M.GROUPS.items():
        G = M.Group(exps)
        N = M.DEFAULT_MAXDEG[G.d]
        ok_true, bad_wrong = True, []
        for w in range(G.d):
            S = M.Sector(G, w, N)
            _, rk = M.hc_sector(S)
            hc_m = {n: rk[n][0] for n in rk}
            sr_m = {n: rk[n].get(1, 0) for n in rk}
            for fn, tag in ((wclass_true, "true"), (wclass_wrong, "wrong")):
                hc_p, sr_p = predict(exps, fn(G, w), N)
                same = all(hc_p[n] == hc_m[n] and (n < 2 or sr_p[n] == sr_m[n]) for n in range(N + 1))
                if tag == "true" and not same:
                    ok_true = False
                    print(f"   ✗ {name} w={G.label(w)} 预测 HC {list(hc_p.values())} S {list(sr_p.values())}"
                          f" ／ 实测 HC {list(hc_m.values())} S {list(sr_m.values())}")
                if tag == "wrong" and not same:
                    bad_wrong.append(G.label(w))
        g1_all &= ok_true
        g2_hit.append((name, bad_wrong))
        print(f"  {name:7s} N={N:2d}  真判据 {'全格相符' if ok_true else 'FAIL'}"
              f" · 证伪臂失配扇区 {bad_wrong if bad_wrong else '无'}")
    print(f"  闸① {'PASS' if g1_all else 'FAIL'}")
    z4 = dict(g2_hit)["Z4"]
    print(f"  闸② 证伪臂在 ℤ/4 扇区 2 失配：{'PASS' if '2' in z4 else 'FAIL —— 闸①不分辨'}"
          f"（全部失配：{[(n, b) for n, b in g2_hit if b]}）")

    print("\n闸③ —— 闭式 HC(x) ＝ P_G·[|2G|/(1−x²) ＋ (|G|−|2G|)/(1+x)]")
    import sympy as sp
    x = sp.symbols("x")
    NN = 200

    def series(r, nd, nn):
        f = (nd / (1 - x ** 2) + nn / (1 + x)) / (1 - x) ** r
        s = sp.series(f, x, 0, NN + 1).removeO()
        return [int(s.coeff(x, n)) for n in range(NN + 1)]
    k1 = series(1, 1, 1)
    want1 = [-(-n // 2) + 2 * (n % 2 == 0) for n in range(NN + 1)]
    k2 = series(2, 1, 3)
    want2 = [(lambda m: m * (m + 4))((n + 1) // 2) if n % 2 else (lambda m: (m + 1) * (m + 4))(n // 2)
             for n in range(NN + 1)]
    print(f"  k＝1 对 ⌈n/2⌉+2[n偶]（n≤{NN}）：{'PASS' if k1 == want1 else 'FAIL'}")
    print(f"  k＝2 对 m(m+4)／(m+1)(m+4)（n≤{NN}）：{'PASS' if k2 == want2 else 'FAIL'}"
          "   ⚠ 条件于机制，树里实算只到 n≤8")
    n = sp.symbols("n", integer=True)
    for nm in ("Z2^3", "Z4xZ2", "Z8", "Z4"):
        G = M.Group(M.GROUPS[nm])
        D = len({G.mul[g][g] for g in range(G.d)})
        s = series(G.r, D, G.d - D)
        print(f"  {nm:7s} |2G|={D}  总 HC_0..12 预测 {s[:13]}")
    # k=3 的拟多项式闭式：按奇偶拟合
    s3 = series(3, 1, 7)
    for par in (0, 1):
        pts = [(m, s3[2 * m + par]) for m in range(0, 8)]
        poly = sp.expand(sp.interpolate(pts, sp.Symbol("m")))
        chk = all(poly.subs(sp.Symbol("m"), m) == s3[2 * m + par] for m in range(0, NN // 2))
        print(f"  (ℤ/2)³ HC_{{2m{'+1' if par else ''}}} ＝ {sp.factor(poly)}   （对 n≤{NN} 逐项：{'PASS' if chk else 'FAIL'}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
