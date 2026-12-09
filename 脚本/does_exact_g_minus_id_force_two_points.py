"""does_exact_g_minus_id_force_two_points.py

算什么
  有限点集 X（n 个点，无任何别的结构）上的每个双射 g，取 N = g − id 作用在 R^X 上。
  问：哪些 (n, g, R) 让 N 自己就是一个「非零、幂零、正合」的算子，即
      N ≠ 0   且   N∘N = 0   且   ker N = im N
  再加「g 在 X 上传递（单轨道）」后还剩哪些。
  待验的说法：在最小背景上，「∂ ≠ 0 ∧ ∂∂ = 0 ∧ im ∂ = ker ∂」与「X 恰两点、g 是换位、系数 𝔽₂」是同一件事。

辖域
  搜索空间 ＝ n = 1..6 上的全部 n! 个双射 × 环 {ℤ, 𝔽₂, 𝔽₃, 𝔽₅, ℤ/4}。
  这覆盖 ≤6 点上全部循环群作用；不覆盖：非循环群的作用、n ≥ 7、其他环、不来自 g − id 的 ∂。
  ⚠ 「∂ 取 g − id 这个形状」是输入，不是本脚本的结论。脚本只回答：给定这个形状，谁过三条。
  ker / im 用穷举 R^n 的全部向量得到（有限环），不用任何线性代数库；ℤ 上只做 N、N∘N 的精确整数判定。

预注册（先写，后跑；括号里是「哪一格会 FAIL」）
  G0 存活：每个 n 枚举到 n! 个双射；且全表里 N≠0∧N²=0 的例子数 > 0（零基线则后面的闸全是空的）
  G1 [𝔽₂] N≠0 ∧ N²=0 ⟺ g 是非恒等对合（出现一个 3-轮换或 4-轮换过闸 ⟹ FAIL）
  G2 [𝔽₂] 再加 ker N = im N ⟺ g 是无不动点对合（带不动点的对合若正合 ⟹ FAIL）
  G3 [𝔽₂] 再加传递 ⟺ n = 2，全表恰一例（n = 4 或 6 出现传递例 ⟹ FAIL）
       竞争模型「凡无不动点对合皆可」与本条在 n = 4 的 (12)(34) 处分开：它正合但不传递
  G4 [ℤ, 𝔽₃, 𝔽₅, ℤ/4] N≠0 ∧ N²=0 的例子数 ＝ 0（任一例出现 ⟹ FAIL）
  G5 n = 2：im(τ − id) 与线段 D¹ 的单纯边界 ∂₁[v₀,v₁] = v₁ − v₀ 的像相等，四个有限环逐一穷举，
       ℤ 上比生成元到符号（两种构造各自独立写出）
  G6 n = 2，四个有限环：两箭头 (τ − id, τ + id) 交替正合，即 ker(τ−id) = im(τ+id) 且 ker(τ+id) = im(τ−id)
  读数（不设闸，只打印）：
  R7 n = 2..5 的全部 n-轮换 g，四个有限环：两箭头 (g − id, id + g + … + g^{n−1}) 是否交替正合。
       预期全部正合 ⟹ 交替正合不挑 n；挑出 n = 2 的是「两个箭头只差一个号」
  恒等式 (τ−id)(τ+id) = τ² − id 不设闸：两边同源，闸必过，0 bit。

变异臂
  --mutate ：G3 去掉「传递」这一条件。预期恰 G3 一格 FAIL（(12)(34) 等进来），其余不变。

调用方：一次性验证件，读数落 `does_exact_g_minus_id_force_two_points_results.txt`（并排）。
"""
import itertools
import math
import sys

RINGS = [("Z", None), ("F2", 2), ("F3", 3), ("F5", 5), ("Z/4", 4)]
FINITE = [(name, m) for name, m in RINGS if m is not None]
NMAX = 6


def cycle_type(g):
    n, seen, out = len(g), set(), []
    for i in range(n):
        if i in seen:
            continue
        j, length = i, 0
        while j not in seen:
            seen.add(j)
            j = g[j]
            length += 1
        out.append(length)
    return tuple(sorted(out, reverse=True))


def red(x, m):
    return x if m is None else x % m


def act(g, v):
    """(g v)[g[i]] = v[i] —— 把第 i 个点上的系数搬到 g(i)。"""
    w = [0] * len(v)
    for i, x in enumerate(v):
        w[g[i]] = x
    return w


def lin(g, coeffs, v, m):
    """Σ_k coeffs[k] · g^k v，逐分量在 R 里算。coeffs 是整数表。"""
    n = len(v)
    acc = [0] * n
    cur = list(v)
    for c in coeffs:
        if c:
            acc = [a + c * x for a, x in zip(acc, cur)]
        cur = act(g, cur)
    return tuple(red(a, m) for a in acc)


def basis(n):
    return [tuple(1 if i == j else 0 for i in range(n)) for j in range(n)]


def is_zero_map(g, coeffs, n, m):
    return all(not any(lin(g, coeffs, e, m)) for e in basis(n))


def compose_is_zero(g, c1, c2, n, m):
    """c2 之后再 c1：对每个基向量算 c1(c2(e))。ℤ 上是精确整数。"""
    return all(not any(lin(g, c1, lin(g, c2, e, m), m)) for e in basis(n))


def ker_im(g, coeffs, n, m):
    ker, im = set(), set()
    for v in itertools.product(range(m), repeat=n):
        w = lin(g, coeffs, v, m)
        im.add(w)
        if not any(w):
            ker.add(v)
    return ker, im


def main():
    mutate = "--mutate" in sys.argv
    lines = []
    P = lines.append
    verdict = {}

    N_COEFF = (-1, 1)  # N = g − id
    live_ok, nil_total = True, 0
    # found[ring] = list of (n, cycle_type, exact, transitive)
    found = {name: [] for name, _ in RINGS}
    for n in range(1, NMAX + 1):
        perms = list(itertools.permutations(range(n)))
        if len(perms) != math.factorial(n):
            live_ok = False
        for g in perms:
            ct = cycle_type(g)
            for name, m in RINGS:
                if is_zero_map(g, N_COEFF, n, m):
                    continue
                if not compose_is_zero(g, N_COEFF, N_COEFF, n, m):
                    continue
                nil_total += 1
                exact = None
                if m is not None:
                    ker, im = ker_im(g, N_COEFF, n, m)
                    exact = ker == im
                found[name].append((n, ct, exact, ct == (n,)))

    P(f"搜索空间：n = 1..{NMAX} 全部双射 {sum(math.factorial(k) for k in range(1, NMAX + 1))} 个 × 环 {[r for r, _ in RINGS]}")
    P(f"N≠0 ∧ N²=0 的 (n, g, 环) 总数：{nil_total}")
    P("")
    verdict["G0 存活"] = live_ok and nil_total > 0

    # ---- 𝔽₂ ----
    f2 = found["F2"]
    P("[F2] N≠0 ∧ N²=0 的例子，按 (n, 轮换型) 汇总： 例数 · 其中正合 · 其中正合且传递")
    table = {}
    for n, ct, exact, trans in f2:
        t = table.setdefault((n, ct), [0, 0, 0])
        t[0] += 1
        t[1] += bool(exact)
        t[2] += bool(exact and trans)
    for key in sorted(table):
        P(f"  n={key[0]} 型{key[1]}: {table[key][0]} · {table[key][1]} · {table[key][2]}")

    def is_invol(ct):
        return max(ct) == 2

    # G1：过闸的全是非恒等对合，且每个非恒等对合都过闸
    expect_invol = 0
    for n in range(1, NMAX + 1):
        for g in itertools.permutations(range(n)):
            if is_invol(cycle_type(g)):
                expect_invol += 1
    verdict["G1 F2 幂零⟺对合"] = all(is_invol(ct) for _, ct, _, _ in f2) and len(f2) == expect_invol
    P(f"  G1：过闸 {len(f2)} 例 · 非恒等对合共 {expect_invol} 个")

    # G2：正合 ⟺ 无不动点
    verdict["G2 F2 正合⟺无不动点对合"] = all(exact == (1 not in ct) for _, ct, exact, _ in f2)
    P(f"  G2：正合 {sum(bool(e) for _, _, e, _ in f2)} 例 · 无不动点对合 {sum(1 not in ct for _, ct, _, _ in f2)} 例")

    # G3：再加传递 ⟹ 只剩 n=2 一例
    if mutate:
        g3 = [(n, ct) for n, ct, exact, _ in f2 if exact]
    else:
        g3 = [(n, ct) for n, ct, exact, trans in f2 if exact and trans]
    verdict["G3 F2 正合且传递⟺n=2 恰一例"] = g3 == [(2, (2,))]
    P(f"  G3{'（变异：去掉传递）' if mutate else ''}：剩 {len(g3)} 例，按 n 计 { {n: sum(1 for a, _ in g3 if a == n) for n in sorted({a for a, _ in g3})} }")
    P("")

    # ---- 其余环 ----
    others = {name: len(found[name]) for name in ("Z", "F3", "F5", "Z/4")}
    verdict["G4 其余环 幂零例数=0"] = all(v == 0 for v in others.values())
    P(f"[Z, F3, F5, Z/4] N≠0 ∧ N²=0 的例数：{others}")
    P("")

    # ---- G5：im(τ−id) 对 单纯边界 ∂₁ 的像，n=2 ----
    tau = (1, 0)
    g5 = True
    P("[n=2] im(τ−id) 对 im ∂₁（线段 [v0,v1] ↦ v1 − v0，独立写出）")
    for name, m in FINITE:
        _, im_tau = ker_im(tau, N_COEFF, 2, m)
        im_d1 = {(red(-c, m), red(c, m)) for c in range(m)}  # c·(v1 − v0)
        same = im_tau == im_d1
        g5 &= same
        P(f"  {name}: |im(τ−id)|={len(im_tau)} |im ∂₁|={len(im_d1)} 相等={same}")
    cols = [lin(tau, N_COEFF, e, None) for e in basis(2)]
    z_same = all(c in ((-1, 1), (1, -1)) for c in cols)  # 每列都是 ±(v1 − v0) ⟹ 同一个秩 1 子群
    g5 &= z_same
    P(f"  Z: (τ−id) 的两列 = {cols}，均为 ±(v1−v0)：{z_same}")
    verdict["G5 n=2 im(τ−id)=im∂₁"] = g5
    P("")

    # ---- G6：n=2 两箭头交替正合 ----
    PLUS = (1, 1)  # τ + id
    g6 = True
    P("[n=2] 两箭头 (τ−id, τ+id)： N² 是否为零 · 交替是否正合")
    for name, m in FINITE:
        k_minus, i_minus = ker_im(tau, N_COEFF, 2, m)
        k_plus, i_plus = ker_im(tau, PLUS, 2, m)
        alt = (k_minus == i_plus) and (k_plus == i_minus)
        single = compose_is_zero(tau, N_COEFF, N_COEFF, 2, m)
        g6 &= alt
        P(f"  {name}: (τ−id)²=0 {single} · 交替正合 {alt} · τ−id 与 τ+id 是同一个映射 {i_minus == i_plus and all(lin(tau, N_COEFF, e, m) == lin(tau, PLUS, e, m) for e in basis(2))}")
    verdict["G6 n=2 交替正合（四个有限环）"] = g6
    P("")

    # ---- R7：n-轮换的两箭头，读数 ----
    P("[读数 R7] 全部 n-轮换 g：两箭头 (g−id, id+g+…+g^{n−1}) 交替正合的个数 / n-轮换个数")
    for n in range(2, 6):
        cycles = [g for g in itertools.permutations(range(n)) if cycle_type(g) == (n,)]
        norm = tuple([1] * n)
        row = []
        for name, m in FINITE:
            ok = 0
            for g in cycles:
                k1, i1 = ker_im(g, N_COEFF, n, m)
                k2, i2 = ker_im(g, norm, n, m)
                ok += (k1 == i2) and (k2 == i1)
            row.append(f"{name} {ok}/{len(cycles)}")
        P(f"  n={n}: " + " · ".join(row))
    P("")

    npass = sum(verdict.values())
    nfail = len(verdict) - npass
    for k, v in verdict.items():
        P(f"{'PASS' if v else 'FAIL'}  {k}")
    P(f"合计 PASS {npass} · FAIL {nfail} · 闸共 {len(verdict)}（R7 为读数，不计）" + ("  ［变异臂］" if mutate else ""))

    text = "\n".join(lines)
    print(text)
    if not mutate:
        out = __file__[:-3] + "_results.txt"
        with open(out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
