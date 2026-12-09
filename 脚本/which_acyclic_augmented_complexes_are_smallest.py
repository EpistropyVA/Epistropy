"""
which_acyclic_augmented_complexes_are_smallest.py

问句：从定义出发（不先给 S⁰），满足下列条件的增广链复形里，生成元最少的是哪些？

  对象：有限秩自由链复形 C_D → … → C_1 →∂₁ C_0 →ε R → 0，R ∈ {𝔽₂, ℤ}，
        ε 把 C_0 的每个基元送到 1（胞腔复形的增广）。
  条件：
    (i)   ∂ ≠ 0（某个 ∂_k, k ≥ 1, 非零）
    (ii)  ∂∂ = 0 且 ε∂₁ = 0
    (iii) 在每一度正合，含 C_0 处（ker ε = im ∂₁）与 R 处（ε 满）
  记满足 (i)–(iii) 者为「A₀ 型」。

算什么
  E1  𝔽₂：枚举秩向量 (r_0, …, r_D)，Σr ≤ 4，D ≤ 4，全部 ∂ 矩阵；列出生成元总数最小的秩向量与解数。
      预注册：最小总数 = 3；达到者恰为 (2,1)〔D¹〕与 (1,0,…,0,1,1)〔单顶点 D^{k+1} = v ∪ e^k ∪ e^{k+1}, k ≥ 1〕；
              每个秩向量解数 = 1。
  E2  𝔽₂：加条件「维数 D ≤ 1」。预注册：唯一解 (2,1)，∂₁ = [1,1]ᵀ。
  E3  ℤ：秩向量 (2,1) 与 (1,1,1)，系数取 {−2,…,2}，正合用 Smith 标准形判（无挠且秩对）。
      预注册：(2,1) 恰 2 解 ±(v₁ − v₀)；(1,1,1) 恰 2 解 ∂₂ = ±1。
证伪臂
  A1  去掉 (i)：预期最小总数降为 1（点：C_0 = R⟨v⟩, ε 同构）。
  A2  去掉 (i) 与 R 处正合（允许 C_0 = 0）：预期最小总数降为 0（∅：ε = 0，H̃₋₁(∅) = R）。
  A3  不要求 C_0 处正合（ker ε = im ∂₁ 一条去掉）：S⁰ = (2,) 的 ∂ = 0 仍被 (i) 排除。
      预注册：最小总数与达到者与 E1 相同（C_0 处正合在 Σr = 3 不起筛选作用；它筛掉的是 S⁰ 型 H̃₀ ≠ 0，
      而 (i) 已先筛掉 S⁰）。
  E4  三个退化复形 ∅ · 点 · S⁰（及 D¹ 作对照）逐条判违反 (i)／C_0 处正合／R 处正合 中的哪几条。
      预注册：∅ 只违反 R 处正合 · 点只违反 (i) · S⁰ 违反 (i) 与 C_0 处正合 · D¹ 无。
辖域：scan 在第一个有解的总数处即返回 ⟹ 实际枚举至 Σr ≤ 3（E1/A3）、Σr ≤ 1（A1），D ≤ 4；参数上限 4 不是覆盖集；ℤ 只到所列两个秩向量、系数 |a| ≤ 2（E3）。
     A2 的 ∅（总数 0）一格按定义判（C_0 = 0 ⟹ ε 不满、无 ∂），不是枚举所得；A2 只核「去掉两条后下界降到 0」。
     一般 k 的 (1,0,…,0,1,1) 只枚举到 k ≤ 3；对一切 k 成立是手证（∂_{k+1} = ±1 同构，其余 ∂ = 0）。
     不覆盖：非自由模、ε 不把基元送到 1 的增广、无穷秩。
"""
import itertools
import sys

import numpy as np
from sympy import Matrix
from sympy.matrices.normalforms import smith_normal_form
from sympy.polys.domains import ZZ


def f2_rank(M):
    if M.size == 0:
        return 0
    A = (M.copy() % 2).astype(np.int64)
    r = 0
    rows, cols = A.shape
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i, c]:
                piv = i
                break
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
        if r == rows:
            break
    return r


def compositions(total, maxlen):
    """秩向量 (r_0..r_D)，r_D ≥ 1（顶度非零），Σ = total，D+1 ≤ maxlen。"""
    out = []
    for length in range(1, maxlen + 1):
        for parts in itertools.product(range(total + 1), repeat=length):
            if sum(parts) == total and parts[-1] >= 1:
                out.append(parts)
    return out


def all_f2_matrices(m, n):
    if m == 0 or n == 0:
        yield np.zeros((m, n), dtype=np.int64)
        return
    for bits in itertools.product((0, 1), repeat=m * n):
        yield np.array(bits, dtype=np.int64).reshape(m, n)


def f2_solutions(rv, need_nonzero=True, need_exact_C0=True, need_exact_R=True):
    """枚举秩向量 rv 上满足条件的 ∂ 元组（𝔽₂），返回解数。"""
    D = len(rv) - 1
    r0 = rv[0]
    if need_exact_R and r0 == 0:
        return 0
    eps = np.ones((1, r0), dtype=np.int64)
    mats_choices = [list(all_f2_matrices(rv[k - 1], rv[k])) for k in range(1, D + 1)]
    count = 0
    for mats in itertools.product(*mats_choices) if D >= 1 else [()]:
        ok = True
        if D >= 1 and r0 > 0 and ((eps @ mats[0]) % 2).any():
            continue
        for k in range(1, D):
            if ((mats[k - 1] @ mats[k]) % 2).any():
                ok = False
                break
        if not ok:
            continue
        if need_nonzero and not any(M.any() for M in mats):
            continue
        ranks = [f2_rank(M) for M in mats]  # ranks[k-1] = rank ∂_k
        # C_0 处：dim ker ε = r0 − 1（r0>0），需 = rank ∂_1
        if need_exact_C0:
            rk1 = ranks[0] if D >= 1 else 0
            kerE = r0 - 1 if r0 > 0 else 0
            if kerE != rk1:
                continue
        # C_k 处（k ≥ 1）：r_k − rank ∂_k = rank ∂_{k+1}
        for k in range(1, D + 1):
            rk = ranks[k - 1]
            rk_next = ranks[k] if k < D else 0
            if rv[k] - rk != rk_next:
                ok = False
                break
        if not ok:
            continue
        count += 1
    return count


def scan(total_max, maxlen, **kw):
    for total in range(0, total_max + 1):
        hits = []
        if total == 0:
            # 空复形：C_0 = 0
            if not kw.get("need_exact_R", True) and not kw.get("need_nonzero", True):
                hits.append(((), 1))
        else:
            for rv in compositions(total, maxlen):
                n = f2_solutions(rv, **kw)
                if n:
                    hits.append((rv, n))
        if hits:
            return total, hits
    return None, []


def z_exact_ok(eps_row, mats):
    """ℤ 上：ε 满、链条件、各度正合（Smith 形无挠且秩对）。mats[k-1] = ∂_k。"""
    E = Matrix([eps_row])
    seq = [E] + [Matrix(M) for M in mats]  # seq[0]=ε: C0→R, seq[k]=∂_k
    # 链条件
    for a, b in zip(seq, seq[1:]):
        if any(x != 0 for x in (a * b)):
            return False
    # ε 满：gcd 为 1
    from math import gcd
    g = 0
    for x in eps_row:
        g = gcd(g, int(x))
    if g != 1:
        return False
    # 各度：rank ker(seq[k]) = rank seq[k+1] 且 coker 无挠 ⟺ H = 0
    for k in range(len(seq)):
        A = seq[k]
        B = seq[k + 1] if k + 1 < len(seq) else Matrix.zeros(A.shape[1], 0)
        dim = A.shape[1]
        rA = A.rank()
        rB = B.rank() if B.shape[1] else 0
        if dim - rA != rB:
            return False
        if B.shape[1] and rB:
            S = smith_normal_form(B, domain=ZZ)
            diag = [abs(S[i, i]) for i in range(min(S.shape)) if S[i, i] != 0]
            if any(d != 1 for d in diag):
                return False
    return True


def z_count(rv, rng=range(-2, 3)):
    D = len(rv) - 1
    shapes = [(rv[k - 1], rv[k]) for k in range(1, D + 1)]
    sols = []
    spaces = [list(itertools.product(rng, repeat=m * n)) for (m, n) in shapes]
    for combo in itertools.product(*spaces):
        mats = [np.array(c).reshape(m, n) for c, (m, n) in zip(combo, shapes)]
        if not any(M.any() for M in mats):
            continue
        if z_exact_ok([1] * rv[0], [M.tolist() for M in mats]):
            sols.append([M.tolist() for M in mats])
    return sols


def main():
    out = []
    p = out.append
    # E1
    tot, hits = scan(4, 5)
    p(f"E1 𝔽₂ 全条件：最小总数 = {tot}；达到者 = {hits}")
    pred_e1 = (tot == 3 and sorted(rv for rv, _ in hits) == sorted([(2, 1), (1, 1, 1), (1, 0, 1, 1), (1, 0, 0, 1, 1)])
               and all(n == 1 for _, n in hits))
    p(f"   预注册（3；(2,1)·(1,1,1)·(1,0,1,1)·(1,0,0,1,1)；解数皆 1）：{'HIT' if pred_e1 else 'MISS'}")
    # E2
    hits_d1 = [(rv, n) for rv, n in hits if len(rv) <= 2]
    p(f"E2 维数 ≤ 1：{hits_d1}")
    p(f"   预注册（唯一 (2,1)，解数 1）：{'HIT' if hits_d1 == [((2, 1), 1)] else 'MISS'}")
    # E3
    s21 = z_count((2, 1))
    s111 = z_count((1, 1, 1))
    p(f"E3 ℤ (2,1)：{len(s21)} 解 {s21}")
    p(f"   ℤ (1,1,1)：{len(s111)} 解 {s111}")
    ok3 = (sorted(map(str, s21)) == sorted(map(str, [[[[1], [-1]]], [[[-1], [1]]]]))) and len(s111) == 2
    p(f"   预注册（(2,1) 恰 ±(v₁−v₀) · (1,1,1) 恰 2 解）：{'HIT' if ok3 else 'MISS'}")
    # A1
    tA1, hA1 = scan(4, 5, need_nonzero=False)
    p(f"A1 去掉 ∂≠0：最小总数 = {tA1}；达到者 = {hA1}")
    p(f"   预注册（1，点）：{'HIT' if tA1 == 1 and hA1 == [((1,), 1)] else 'MISS'}")
    # A2
    tA2, hA2 = scan(4, 5, need_nonzero=False, need_exact_R=False)
    p(f"A2 去掉 ∂≠0 与 R 处正合：最小总数 = {tA2}；达到者 = {hA2}")
    p(f"   预注册（0，∅）：{'HIT' if tA2 == 0 else 'MISS'}")
    # A3
    tA3, hA3 = scan(4, 5, need_exact_C0=False)
    same = (tA3 == tot and sorted(hA3) == sorted(hits))
    p(f"A3 不要求 C_0 处正合：最小总数 = {tA3}；达到者 = {hA3}")
    p(f"   预注册（与 E1 相同）：{'HIT' if same else 'MISS'}")
    # E4 三个退化复形各违反哪几条（逐条单独判，不经 scan）
    def violations(name, r0, mats):
        eps_surj = r0 >= 1
        nonzero = any(np.array(M).any() for M in mats)
        rk1 = f2_rank(np.array(mats[0])) if mats else 0
        exact_c0 = (r0 - 1 if r0 else 0) == rk1
        bad = [lab for lab, ok in (("(i) ∂≠0", nonzero), ("C_0 处正合", exact_c0), ("R 处正合", eps_surj)) if not ok]
        return f"{name}: 违反 {bad}"
    p("E4 " + violations("∅", 0, []))
    p("   " + violations("点 pt", 1, []))
    p("   " + violations("S⁰", 2, []))
    p("   " + violations("D¹", 2, [[[1], [1]]]))
    got = {
        "∅": violations("∅", 0, []), "pt": violations("点 pt", 1, []),
        "S0": violations("S⁰", 2, []), "D1": violations("D¹", 2, [[[1], [1]]]),
    }
    pred = {
        "∅": "∅: 违反 ['R 处正合']", "pt": "点 pt: 违反 ['(i) ∂≠0']",
        "S0": "S⁰: 违反 ['(i) ∂≠0', 'C_0 处正合']", "D1": "D¹: 违反 []",
    }
    for key in pred:
        p(f"   预注册 {pred[key]} ：{'HIT' if got[key] == pred[key] else 'MISS'}")
    # E5（E4 MISS 后补，不计入预注册命中）：只违反 R 处正合的复形——无 0-胞、∂ ≠ 0
    e5 = f2_solutions((0, 1, 1), need_exact_R=False)
    e5_full = f2_solutions((0, 1, 1))
    p(f"E5 (0,1,1)〔无 0-胞，∂₂ 同构〕：去掉 R 处正合时解数 {e5} · 全条件解数 {e5_full}"
      f"  ⟹ R 处正合单独挡下的是无 0-胞的复形，不是 ∅（∅ 已被 (i) 挡下）")
    text = "\n".join(out)
    print(text)
    with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
