"""does_the_two_point_contraction_have_an_equivariant_witness.py

算什么
  两点 {1, 1′}、换位 σ（`互洽（起）§0.5` 的 σ）、系数 𝔽₂，N := σ − id。2-周期复形 … →N 𝔽₂² →N 𝔽₂² →N … 正合；
  它的见证 := 收缩同伦 h，即 2×2 矩阵 h 使 N h + h N = id。穷举全部 16 个 2×2 矩阵，问：
    (C1) 解有几个；有没有与 σ 交换的解（等变见证）；σ 共轭 h ↦ σhσ 在解集上怎么作用；
    (C2) 每个解的对称化 h + σhσ 是什么；
    (C3) 解里几个幂零、几个可逆；
    读数：每个解给闭链 z := 1 + 1′ 指定的来源 h(z)。
  另算三样与「g − id 当 ∂」逐级筛（`does_exact_g_minus_id_force_two_points.py`）配套、该脚本未覆盖的：
    (B1) 正合拆成 im N ⊆ ker N 与 ker N ⊆ im N 两半，连同「g 传递（单轨道）」共三条，各自能否单独失效
         ——三个手举例逐条判定，外加有限穷举里八种真值组合的计数；
    (B2) N² = 0 ⟹ g 双射：把 g 放宽到点集上的任意自映射，看 N² = 0 是否只落在双射上；
    (B3) σ 本身（任一解的对称化）不是解：N σ + σ N = 2σN = 0。

辖域
  C 段与 B3：只此一个模型（两点、σ、𝔽₂），16 个矩阵穷举。
  B1 段：n = 1..5 个点上的全部双射 g × 有限环 {𝔽₂, 𝔽₃, 𝔽₅, ℤ/4}，ker / im 穷举 R^n 全部向量得到；ℤ 与 n = 6 未算。
  B2 段：n = 1..4 个点上的全部 n^n 个自映射 g，g 作用为推前 e_i ↦ e_{g(i)}；环 {ℤ（精确整数）, 𝔽₂, 𝔽₃, ℤ/4}。
  ⚠ 「∂ 取 g − id 的形状」是输入，不是本脚本的结论（同 `does_exact_g_minus_id_force_two_points.py`）。

预注册（先写，后跑；括号里是「哪一格会 FAIL」）
  G0 存活：16 个矩阵全部枚举；解数 > 0；B1 穷举空间里每个环每个 n 都枚举到 n! 个双射；B2 枚举到非双射 > 0
  G1 [C1] 解恰 4 个（解数 ≠ 4 ⟹ FAIL）
  G2 [C2] 每个解 h + σhσ = σ（任一解给出 0、id 或 id + σ ⟹ FAIL）
       竞争模型「对称化后得到一个等变见证」在此分开：等变见证要求 h + σhσ 本身是解，σ 不是解（G4）
  G3 [C3] 幂零解恰 2 个、可逆解恰 2 个（任一计数 ≠ 2 ⟹ FAIL）
  G4 [B3] N σ + σ N = 0（≠ id）。⚠ 按构造必过，0 bit：σ 与 N 交换 ⟹ Nσ + σN = 2σN，𝔽₂ 上为 0。只核实现没走样，不是读数
  G5 [B1] 三个手举例各恰坏它那一条、另两条成立（任一例多坏一条或没坏它那条 ⟹ FAIL）：
         (12)(34)/𝔽₂ 只坏「传递」· 单点 g = id（N = 0）/四个有限环 只坏 ker ⊆ im · 3-轮换/𝔽₃ 与 4-轮换/𝔽₂ 只坏 im ⊆ ker
  G6 [B1] 穷举里「只坏 ker ⊆ im」的格恰为 n = 1、四个环各一例，全部 N = 0（出现 n ≥ 2 的例 ⟹ FAIL）
       ⚠ 与 `does_exact_g_minus_id_force_two_points.py` G1/G3 同源（N ≠ 0 ∧ N² = 0 只在 𝔽₂ 对合，传递对合只有 n = 2），
         方法相同（穷举 ker / im），算一次高度一致的重建，不算独立来源
  G7 [B2] 全部自映射里 N² = 0 的只有双射（任一非双射 N² = 0 ⟹ FAIL）。
       ⚠ 按构造必过，0 bit：(id + N)(id − N) = id − N² 是环恒等式，N² = 0 ⟹ g 的推前可逆 ⟹ 0/1 函数矩阵无零行 ⟹ 满射 ⟹ 双射。
         只核实现没走样，不是读数
  读数（不设闸，只打印）：
  R1 C1 后半：与 σ 交换的解个数；σ 共轭在解集上有无不动点、轨道数。预期 0 个、无不动点、2 条轨道。
       由 G2 推出（h 与 σ 交换 ⟹ h + σhσ = 2h = 0 ≠ σ），不计闸
  R2 每个解的 h(1 + 1′)，及它是否幂零
  R3 B1 穷举空间里 (im⊆ker, ker⊆im, 传递) 八种真值组合的计数，逐环

变异臂
  --mutate ：G2 里把共轭元 σ 换成 id（算 h + id·h·id ＝ 2h ＝ 0）；变异模式不写盘。预期恰 G2 一格 FAIL（四个解全得 0 ≠ σ），其余闸不变。

调用方：一次性验证件，读数落同名 `_results.txt`（并排）；`互洽（终）` 卡 ⟦锚:收缩同伦无等变选法⟧ 引 G1–G3、R1、R2，
  卡 ⟦锚:g减id逐级筛⟧ 引 G5、G6、R3。G4、G7 不作读数引用。
"""
import itertools
import math
import sys

# ---------- 2×2 over F2 ----------
def mul(a, b, m=2):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(2)) % m for j in range(2)) for i in range(2))


def add(a, b, m=2):
    return tuple(tuple((a[i][j] + b[i][j]) % m for j in range(2)) for i in range(2))


def apply(h, v, m=2):
    return tuple(sum(h[i][j] * v[j] for j in range(2)) % m for i in range(2))


I2 = ((1, 0), (0, 1))
S = ((0, 1), (1, 0))          # σ：交换 1 与 1′（列 = 基向量 e_1, e_1′ 的像）
Z2 = ((0, 0), (0, 0))
N2 = add(S, I2)               # 𝔽₂ 上 σ − id = σ + id


def name_vec(v):
    names = {(0, 0): "0", (1, 0): "1", (0, 1): "1′", (1, 1): "1+1′"}
    return names[v]


def describe(h):
    return f"1↦{name_vec((h[0][0], h[1][0]))}, 1′↦{name_vec((h[0][1], h[1][1]))}"


# ---------- point-set machinery (same conventions as does_exact_g_minus_id_force_two_points.py) ----------
FINITE = [("F2", 2), ("F3", 3), ("F5", 5), ("Z/4", 4)]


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


def push(g, v, m):
    """(g v)[g[i]] += v[i] —— 推前；g 可以不是双射。m=None 为 ℤ。"""
    w = [0] * len(v)
    for i, x in enumerate(v):
        w[g[i]] += x
    return tuple(w if m is None else [a % m for a in w])


def N_apply(g, v, m):
    gv = push(g, v, m)
    out = [a - b for a, b in zip(gv, v)]
    return tuple(out if m is None else [a % m for a in out])


def basis(n):
    return [tuple(1 if i == j else 0 for i in range(n)) for j in range(n)]


def N_is_zero(g, n, m):
    return all(not any(N_apply(g, e, m)) for e in basis(n))


def N2_is_zero(g, n, m):
    return all(not any(N_apply(g, N_apply(g, e, m), m)) for e in basis(n))


def ker_im(g, n, m):
    ker, im = set(), set()
    for v in itertools.product(range(m), repeat=n):
        w = N_apply(g, v, m)
        im.add(w)
        if not any(w):
            ker.add(v)
    return ker, im


def three(g, n, m):
    ker, im = ker_im(g, n, m)
    return (im <= ker, ker <= im, cycle_type(g) == (n,), not N_is_zero(g, n, m))


def main():
    mutate = "--mutate" in sys.argv
    lines = []
    P = lines.append
    verdict = {}

    # ================= C 段 =================
    mats = [((b[0], b[1]), (b[2], b[3])) for b in itertools.product((0, 1), repeat=4)]
    sols = [h for h in mats if add(mul(N2, h), mul(h, N2)) == I2]
    P(f"[C] 两点、σ、𝔽₂；N = σ+id = {N2}。16 个 2×2 矩阵中 N h + h N = id 的解：{len(sols)} 个")
    conj = S if not mutate else I2
    sym_ok = True
    nil, inv = 0, 0
    z = (1, 1)
    for h in sols:
        hs = mul(mul(conj, h), conj)
        sym = add(h, hs)
        sym_ok &= sym == S
        is_nil = mul(h, h) == Z2
        is_inv = (h[0][0] * h[1][1] + h[0][1] * h[1][0]) % 2 == 1
        nil += is_nil
        inv += is_inv
        P(f"  h: {describe(h)} · h²=0 {is_nil} · 可逆 {is_inv} · σhσ: {describe(mul(mul(S, h), S))}"
          f" · h+{'σ' if not mutate else 'id'}h{'σ' if not mutate else 'id'} = {sym}{'（=σ）' if sym == S else ''}"
          f" · h(1+1′) = {name_vec(apply(h, z))}")
    verdict["G0 存活"] = len(mats) == 16 and len(sols) > 0
    verdict["G1 C1 解恰 4 个"] = len(sols) == 4
    verdict["G2 C2 每个解 h+σhσ=σ"] = sym_ok and len(sols) > 0
    verdict["G3 C3 幂零 2 · 可逆 2"] = (nil, inv) == (2, 2)
    commuting = [h for h in sols if mul(S, h) == mul(h, S)]
    orbit_fixed = [h for h in sols if mul(mul(S, h), S) == h]
    orbits = {frozenset({h, mul(mul(S, h), S)}) for h in sols}
    P(f"  R1：与 σ 交换的解 {len(commuting)} 个 · σ 共轭的不动解 {len(orbit_fixed)} 个 · 轨道 {len(orbits)} 条"
      f"（由 G2 推出：h 与 σ 交换 ⟹ h+σhσ = 2h = 0 ≠ σ）")
    src = {}
    for h in sols:
        src.setdefault(name_vec(apply(h, z)), []).append(mul(h, h) == Z2)
    P("  R2：h(1+1′) 的取值 → 该类解个数 · 其中幂零：" +
      " · ".join(f"{k} → {len(v)} · {sum(v)}" for k, v in sorted(src.items())))
    # B3
    b3 = add(mul(N2, S), mul(S, N2))
    verdict["G4 B3 Nσ+σN=0（按构造必过）"] = b3 == Z2
    P(f"  B3：Nσ + σN = {b3}（σ 不是解；按构造必过）")
    P("")

    # ================= B1 段 =================
    P("[B1] 三条：a := im N ⊆ ker N（即 N²=0）· b := ker N ⊆ im N · c := g 传递。n = 1..5 全部双射 × {F2,F3,F5,Z/4}")
    live = True
    patterns = {name: {} for name, _ in FINITE}
    only_b_fail = []
    for n in range(1, 6):
        perms = list(itertools.permutations(range(n)))
        live &= len(perms) == math.factorial(n)
        for g in perms:
            for name, m in FINITE:
                a, b, c, nz = three(g, n, m)
                patterns[name][(a, b, c)] = patterns[name].get((a, b, c), 0) + 1
                if a and (not b) and c:
                    only_b_fail.append((n, cycle_type(g), name, nz))
    verdict["G0 存活"] &= live
    for name, _ in FINITE:
        row = " · ".join(f"{''.join('T' if x else 'F' for x in k)}:{patterns[name][k]}" for k in sorted(patterns[name], reverse=True))
        P(f"  R3 {name}（abc 真值:计数）{row}")
    hand = [
        ("(12)(34)/F2 只坏 c", (1, 0, 3, 2), 4, 2, (True, True, False)),
        ("单点 id/F2 只坏 b", (0,), 1, 2, (True, False, True)),
        ("单点 id/F3 只坏 b", (0,), 1, 3, (True, False, True)),
        ("单点 id/F5 只坏 b", (0,), 1, 5, (True, False, True)),
        ("单点 id/Z4 只坏 b", (0,), 1, 4, (True, False, True)),
        ("3-轮换/F3 只坏 a", (1, 2, 0), 3, 3, (False, True, True)),
        ("4-轮换/F2 只坏 a", (1, 2, 3, 0), 4, 2, (False, True, True)),
    ]
    g5 = True
    for label, g, n, m, want in hand:
        a, b, c, nz = three(g, n, m)
        ok = (a, b, c) == want
        g5 &= ok
        P(f"  手举例 {label}：(a,b,c) = {(a, b, c)} · N≠0 {nz} · {'符合' if ok else '不符'}")
    verdict["G5 B1 三手举例各只坏一条"] = g5
    P(f"  「只坏 b」全部格：{only_b_fail}")
    verdict["G6 B1 只坏 b 恰为 n=1 四例且 N=0"] = (
        sorted((n, r) for n, _, r, _ in only_b_fail) == sorted((1, r) for r, _ in FINITE)
        and not any(nz for *_, nz in only_b_fail))
    P("")

    # ================= B2 段 =================
    P("[B2] n = 1..4 全部自映射 g（推前），N = g − id：N² = 0 的映射是否全为双射")
    rings_b2 = [("Z", None), ("F2", 2), ("F3", 3), ("Z/4", 4)]
    nonbij_total, bad = 0, []
    nil_counts = {r: 0 for r, _ in rings_b2}
    for n in range(1, 5):
        for g in itertools.product(range(n), repeat=n):
            bij = len(set(g)) == n
            nonbij_total += not bij
            for r, m in rings_b2:
                if N2_is_zero(g, n, m):
                    nil_counts[r] += 1
                    if not bij:
                        bad.append((n, g, r))
    P(f"  非双射自映射共 {nonbij_total} 个（n = 1..4 合计）· N²=0（含 N=0）的 (g, 环) 数：{nil_counts} · 其中非双射：{len(bad)}")
    verdict["G0 存活"] &= nonbij_total > 0
    verdict["G7 B2 N²=0 ⟹ 双射（按构造必过）"] = not bad
    P("")

    npass = sum(verdict.values())
    nfail = len(verdict) - npass
    for k, v in verdict.items():
        P(f"{'PASS' if v else 'FAIL'}  {k}")
    P(f"合计 PASS {npass} · FAIL {nfail} · 闸共 {len(verdict)}（G4、G7 按构造必过；R1–R3 为读数，不计）" + ("  ［变异臂］" if mutate else ""))
    text = "\n".join(lines)
    print(text)
    if not mutate:
        with open(__file__[:-3] + "_results.txt", "w", encoding="utf-8") as f:
            f.write(text + "\n")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
