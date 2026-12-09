# -*- coding: utf-8 -*-
"""
does_isotropy_need_two_periods_orient_then_invert_two.py

算什么
  S⁰ 塔 ∂β^m（m 个 S⁰ 的联结 ≅ S^{m-1}）按对径 σ = −I 取商（RP^{m-1}），在三种系数下读同调：
    𝔽₂      −1 = 1：定向不可见
    ℤ       ±1 都在：定向可定义；2-挠（W³「−I 留为全局一位」）活着
    ℤ[½]   2 可逆：2-挠死，体心与平均可用
  判「先定向（ℤ），下一期求逆 2 才表现为同性（ℤ[½] 下商像球面）」是否随 m 的奇偶交替。

方法
  商的胞腔链复形 ＝ C_*(∂β^m) 在 σ 下的余不变量（σ 在单形上自由，带定向符号：
  σ[v₀…v_k] ＝ ε·[排序后的像]，ε 为排序置换的符号）。Smith 标准形给 ℤ 侧不变因子；
  𝔽₂ 侧走秩；ℤ[½] 侧 ＝ 自由秩 ＋ 奇数挠。

预注册（标准事实，n ＝ m−1；写在运行前）
  C1 m≥3 时 H₁(ℤ) 含 ℤ/2；m＝2 时 H₁(ℤ)＝ℤ、无挠
  C2 H_n(ℤ) ＝ ℤ ⟺ m 偶（定向类）
  C3 ℤ[½] 下 2-挠全无；m 偶时读数 (1,0,…,0,1)（像球面），m 奇时 (1,0,…,0)（像点）
  C4 𝔽₂ 下每阶维数 1，与 m 的奇偶无关
  存活闸 L0：商前 ∂β^m 的 ℤ 同调 ＝ S^{m-1}，且商的 f-向量恰为商前一半
  不变性臂（--order sign）：换顶点序（ε 非平凡），正确符号下仍须 5/5
  证伪臂 1（--order sign --arm unsigned）：丢掉排序符号 ⟹ C2、C3 至少一格 FAIL
  证伪臂 2（--arm minus_id）：σ 当链群上的 −id（附录 B 路径 1 的空论证）⟹ C2、C3 至少一格 FAIL
  ⚠ 默认顶点序（先轴后正负）下 ε 恒为 ＋1，丢符号与否读数相同——该序下 unsigned 臂是零基线控制臂，不开火

辖域
  m ＝ 2..7 逐个精确算（主张只量化这几个 m；一般 m 为文献值）。只读同调，不读上同调、杯积。
"""
import argparse
import itertools
import sys

from sympy import Matrix, ZZ
from sympy.matrices.normalforms import invariant_factors


def cross_polytope_boundary(m, vorder="axis"):
    """∂β^m 的全部单形：顶点 (i, ±1)，单形 ＝ 不含对径对的顶点子集（非空，至多 m 个）。
    vorder＝axis：先按轴再按正负（σ 不改单形内次序，ε 恒 ＋1）；sign：先全部正极再全部负极（ε 非平凡）。"""
    verts = [(i, s) for i in range(m) for s in (1, -1)] if vorder == "axis" else \
            [(i, 1) for i in range(m)] + [(i, -1) for i in range(m)]
    order = {v: k for k, v in enumerate(verts)}
    faces = {}
    for k in range(1, m + 1):
        for axes in itertools.combinations(range(m), k):
            for signs in itertools.product((1, -1), repeat=k):
                simp = tuple(sorted(((a, s) for a, s in zip(axes, signs)), key=order.get))
                faces.setdefault(k - 1, []).append(simp)
    return faces, order


def sigma_image(simp, order, signed=True):
    """signed＝True：正确的诱导链映射（排序置换的符号）· False：丢掉该符号 · "minus_id"：σ 当链群上的 −id（附录 B 路径 1 的空论证）。"""
    img = [(a, -s) for a, s in simp]
    perm = sorted(range(len(img)), key=lambda j: order[img[j]])
    inv = sum(1 for x in range(len(perm)) for y in range(x + 1, len(perm)) if perm[x] > perm[y])
    sign = -1 if signed == "minus_id" else (-1) ** inv if signed else 1
    return tuple(img[j] for j in perm), sign


def coinvariant_complex(faces, order, signed=True):
    """每个轨道取一个代表；返回各维代表列表与「单形 → (代表下标, 符号)」。"""
    rep, idx = {}, {}
    for d, simps in faces.items():
        reps = []
        for s in simps:
            if s in idx.get(d, {}):
                continue
            t, eps = sigma_image(s, order, signed)
            k = len(reps)
            reps.append(s)
            idx.setdefault(d, {})[s] = (k, 1)
            idx[d][t] = (k, eps)
        rep[d] = reps
    return rep, idx


def boundary_matrix(rep, idx, d):
    rows, cols = len(rep[d - 1]), len(rep[d])
    M = [[0] * cols for _ in range(rows)]
    for j, s in enumerate(rep[d]):
        for i in range(len(s)):
            face = s[:i] + s[i + 1:]
            r, eps = idx[d - 1][face]
            M[r][j] += (-1) ** i * eps
    return M


def plain_complex(faces):
    rep = {d: list(v) for d, v in faces.items()}
    idx = {d: {s: (k, 1) for k, s in enumerate(v)} for d, v in rep.items()}
    return rep, idx


def homology(rep, idx, top):
    """返回每阶 (自由秩, 挠不变因子列表, 𝔽₂ 维数)。"""
    ranks, invs, rank2 = {}, {}, {}
    for d in range(1, top + 1):
        M = Matrix(boundary_matrix(rep, idx, d))
        f = [abs(int(x)) for x in invariant_factors(M, domain=ZZ)] if M.rows and M.cols else []
        nz = [x for x in f if x != 0]
        ranks[d], invs[d] = len(nz), [x for x in nz if x != 1]
        rank2[d] = _rank_mod2(boundary_matrix(rep, idx, d))
    out = []
    for k in range(top + 1):
        n_k = len(rep[k])
        r_out = ranks.get(k, 0)        # rank ∂_k
        r_in = ranks.get(k + 1, 0)     # rank ∂_{k+1}
        free = n_k - r_out - r_in
        tors = invs.get(k + 1, [])
        f2 = n_k - rank2.get(k, 0) - rank2.get(k + 1, 0)
        out.append((free, tors, f2))
    return out


def _rank_mod2(M):
    A = [[x % 2 for x in row] for row in M]
    r, rows, cols = 0, len(A), len(A[0]) if A else 0
    for c in range(cols):
        p = next((i for i in range(r, rows) if A[i][c]), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        for i in range(rows):
            if i != r and A[i][c]:
                A[i] = [(x + y) % 2 for x, y in zip(A[i], A[r])]
        r += 1
    return r


def fmt(h):
    return " ".join(("ℤ" if f == 1 else f"ℤ^{f}" if f else "0") + "".join(f"+ℤ/{t}" for t in tors) for f, tors, _ in h)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["unsigned", "minus_id"])
    ap.add_argument("--order", choices=["axis", "sign"], default="axis")
    a = ap.parse_args()
    signed = {"unsigned": False, "minus_id": "minus_id"}.get(a.arm, True)
    print(f"σ 的符号模型: {signed} · 顶点序: {a.order}\n")
    verdict = []

    def gate(tag, cond, text):
        verdict.append((tag, cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {tag} {text}")

    rows = {}
    for m in range(2, 8):
        faces, order = cross_polytope_boundary(m, a.order)
        top = m - 1
        h_pre = homology(*plain_complex(faces), top)
        rep, idx = coinvariant_complex(faces, order, signed)
        halved = all(2 * len(rep[d]) == len(faces[d]) for d in faces)
        h = homology(rep, idx, top)
        z_half = [(f, [t for t in tors if t % 2]) for f, tors, _ in h]
        rows[m] = dict(h=h, pre=h_pre, halved=halved, half=z_half)
        print(f"m={m}  RP^{top}  f-向量 {[len(rep[d]) for d in sorted(rep)]}")
        print(f"   商前 ℤ: {fmt(h_pre)}")
        print(f"   ℤ    : {fmt(h)}")
        print(f"   ℤ[½] : {' '.join(str(f) + (('+奇挠' + str(t)) if t else '') for f, t in z_half)}")
        print(f"   𝔽₂   : {' '.join(str(x[2]) for x in h)}")

    def sphere(top):
        return [(1, [], 1)] + [(0, [], 0)] * (top - 1) + [(1, [], 1)]
    print()
    gate("L0", all(r["halved"] and [(f, t) for f, t, _ in r["pre"]] == [(f, t) for f, t, _ in sphere(m - 1)]
                   for m, r in rows.items()), "存活闸：商前为 S^{m-1}，商的 f-向量恰为一半")
    gate("C1", all(rows[m]["h"][1][1] == [2] for m in range(3, 8)) and rows[2]["h"][1] == (1, [], 1),
         "m≥3 时 H₁(ℤ) ＝ ℤ/2；m＝2 时 H₁(ℤ)＝ℤ 无挠")
    gate("C2", all((rows[m]["h"][m - 1][0] == 1) == (m % 2 == 0) for m in rows), "H_top(ℤ)＝ℤ ⟺ m 偶")
    gate("C3", all([f for f, _ in rows[m]["half"]] == ([1] + [0] * (m - 2) + [1] if m % 2 == 0 else [1] + [0] * (m - 1))
                   and not any(t for _, t in rows[m]["half"]) for m in rows),
         "ℤ[½] 下：m 偶像球面 (1,0,…,0,1)，m 奇像点 (1,0,…,0)")
    gate("C4", all(all(x[2] == 1 for x in rows[m]["h"]) for m in rows), "𝔽₂ 下每阶维数 1，不随奇偶")
    n_fail = sum(1 for _, ok in verdict if not ok)
    print(f"\nOVERALL: {'PASS' if n_fail == 0 else 'FAIL'} ({len(verdict) - n_fail}/{len(verdict)})")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
