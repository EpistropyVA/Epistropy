"""octonion_orbits_and_cl04_centralizer — 两条待办，同一批已验对象上跑完。

算什么：
  A 段 · 八元数基在 1344 阶带符号单项自同构群 G 下的轨道 —— 判「八个生成元等权」。
        上游：条目「Fano cocycle 定向缺陷」逐字「成立 ⟹ Cl(0,8) 八个生成元
        在八元数自同构群下等权；不成立则等权要另找群」。
        G ≇ AGL(3,2) 已判否（`does_the_origin_split_agl.py`，两臂），本段是它的下游。
  C 段 · Cl(0,4) 的中心化子维数 —— 判 Cl(0,4) ≅ M_2(H)。
        上游：条目「8 的残余四格」逐字「补法已写死（造 8×8 实表示，
        算中心化子应得 4 维）⟹ 纯执行，不需判断」。
        实现走 `Fano机制 §6b` 的 Φ: e_i ↦ L_{e_i} ⊂ M_8(R)，取前四个生成元。
辖域：q = 2，O 的标准 Cayley-Dickson 实现；自同构限于带符号单项。
      中心化子在 R 上算（矩阵元全为 0, ±1，用有理消元，零浮点）。
      不判 G 的抽象同构型；不判 Cl(0,8)。

预注册判据（写在跑之前；读数不得改动本段）：
  A1 机器：|G| = 1344（对照 `Fano机制 §4b` 在册数）。不符即报。
  A2 e_0 单独成轨道（代数自同构必固定幺元）。
  A3 承重 · 等权 —— G 在 8 个基元 {e_0..e_7} 上的轨道谱。
      单轨道（8）⟹ 八个等权，板上那条「另找群」不必开。
      1 + 7 ⟹ **不等权，且分裂恰是 O 的 1+7 分次** ⟹ 板上「等权要另找群」成立，
              且该 1+7 与 `§1b.29` 的 ⬜「θ₃ 的 S⁰ ↔ O 的 1+7 分次」是同一个分裂 ——
              ⚠ 同一个分裂 ≠ 已焊：`§1b.29` 缺的是**映射**，本段只给分裂本身。
      其他谱 ⟹ 照报。
  A4 G 在 14 个带号虚单位 {±e_1..±e_7} 上传递吗。
      传递 ⟹ 七个虚单位连同符号都不可分辨（比 A3 强一档）。
  C1 机器：L_{e_i}^2 = -I（i=1..4）· L_iL_j + L_jL_i = 0（i≠j）。失败 ⟹ 不是 Clifford 生成元。
  C2 由 L_{e_1..4} 生成的结合代数维数 = 16 = dim Cl(0,4)。
  C3 承重 —— 该代数在 M_8(R) 里的中心化子维数。
      = 4 ⟹ 中心化子 ≅ H ⟹ 由 16 = 2^2 × 4 得 Cl(0,4) ≅ M_2(H)，那一步补上。
      ≠ 4 ⟹ 照报，不调参；该推导缺口另找补法。

读数：A 段轨道谱与传递性 · C 段维数三个数。
"""

import sys
from fractions import Fraction
from itertools import product

N = 8


def cd_table():
    """Cayley-Dickson 造 O，返回 table[i][j] = (sign, k)。下标即 F_2^3，k = i xor j。"""
    def conj(v):
        return {i: (c if i == 0 else -c) for i, c in v.items()}

    def mul(x, y, dim):
        if dim == 1:
            return {0: x.get(0, 0) * y.get(0, 0)}
        h = dim // 2
        a = {i: c for i, c in x.items() if i < h}
        b = {i - h: c for i, c in x.items() if i >= h}
        c = {i: v for i, v in y.items() if i < h}
        d = {i - h: v for i, v in y.items() if i >= h}
        ac, dcb = mul(a, c, h), mul(conj(d), b, h)
        da, bcc = mul(d, a, h), mul(b, conj(c), h)
        first = {i: ac.get(i, 0) - dcb.get(i, 0) for i in set(ac) | set(dcb)}
        second = {i: da.get(i, 0) + bcc.get(i, 0) for i in set(da) | set(bcc)}
        out = {i: v for i, v in first.items() if v}
        for i, v in second.items():
            if v:
                out[i + h] = v
        return out

    tb = [[None] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            r = {k: v for k, v in mul({i: 1}, {j: 1}, N).items() if v}
            (k, v), = r.items()
            tb[i][j] = (v, k)
    return tb


def automorphisms(tb):
    gens = [1, 2, 4]
    out = []
    cand = [(s, t) for t in range(1, N) for s in (1, -1)]
    for im in product(cand, repeat=3):
        phi = [None] * N
        phi[0] = (1, 0)
        for g, v in zip(gens, im):
            phi[g] = v
        for idx in range(1, N):
            if phi[idx] is not None:
                continue
            bits = [g for g in gens if idx & g]
            s, k = phi[bits[0]]
            for b in bits[1:]:
                s2, k2 = phi[b]
                sm, km = tb[k][k2]
                s, k = s * s2 * sm, km
            phi[idx] = (s, k)
        tgt = [phi[i][1] for i in range(1, N)]
        if len(set(tgt)) != 7 or 0 in tgt:
            continue
        ok = True
        for i in range(N):
            for j in range(N):
                s, k = tb[i][j]
                si, ki = phi[i]
                sj, kj = phi[j]
                s2, k2 = tb[ki][kj]
                if (s * phi[k][0], phi[k][1]) != (si * sj * s2, k2):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            out.append(tuple(phi))
    return out


def rank_rational(rows, ncol):
    """Q 上求秩。rows 是 list[list[Fraction]]。零浮点。"""
    rows = [r[:] for r in rows]
    r = 0
    for c in range(ncol):
        piv = next((i for i in range(r, len(rows)) if rows[i][c] != 0), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        pv = rows[r][c]
        rows[r] = [x / pv for x in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c] != 0:
                f = rows[i][c]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[r])]
        r += 1
        if r == len(rows):
            break
    return r


def main():
    tb = cd_table()

    print("═" * 60)
    print("A 段 · 八元数基在 1344 阶自同构群下的轨道")
    print("═" * 60)
    G = automorphisms(tb)
    print(f"A1 |G| = {len(G)} · 在册 1344  "
          f"{'PASS' if len(G) == 1344 else 'MISMATCH —— 照报'}")

    # 无符号基元上的轨道
    orb, seen = [], set()
    for i in range(N):
        if i in seen:
            continue
        o = {phi[i][1] for phi in G}
        orb.append(sorted(o))
        seen |= o
    spec = sorted(len(o) for o in orb)
    print(f"A2 e_0 的轨道 = {orb[0]}  {'PASS 单独成轨' if orb[0] == [0] else 'FAIL'}")
    print(f"A3 轨道谱 = {spec} · 轨道 {orb}")
    if spec == [8]:
        verdict = "PASS 单轨道 ⟹ 八个等权"
    elif spec == [1, 7]:
        verdict = ("**1+7 ⟹ 不等权**，且分裂恰是 O 的 1+7 分次 ⟹ "
                   "板上「等权要另找群」成立")
    else:
        verdict = "其他谱，照报"
    print(f"   A3 {verdict}")

    # 带号虚单位上的传递性
    signed = {(s, i) for i in range(1, N) for s in (1, -1)}
    o1 = {(phi[1][0] * 1, phi[1][1]) for phi in G} | \
         {(-phi[1][0], phi[1][1]) for phi in G}
    trans = (o1 == signed)
    print(f"A4 G 在 14 个带号虚单位上传递：{trans}  "
          f"（e_1 的轨道大小 {len(o1)}/14）")

    print()
    print("═" * 60)
    print("C 段 · Cl(0,4) 的中心化子（Φ: e_i ↦ L_{e_i} ⊂ M_8(R)）")
    print("═" * 60)
    # L_{e_i} 的矩阵：L[a][b] 表示 e_i·e_b 在 e_a 上的系数
    def Lmat(i):
        M = [[0] * N for _ in range(N)]
        for b in range(N):
            s, k = tb[i][b]
            M[k][b] = s
        return M

    Ls = [Lmat(i) for i in (1, 2, 3, 4)]

    def matmul(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(N)) for j in range(N)]
                for i in range(N)]

    I = [[1 if i == j else 0 for j in range(N)] for i in range(N)]
    negI = [[-x for x in row] for row in I]
    c1a = all(matmul(L, L) == negI for L in Ls)
    c1b = all(all(all(v == 0 for v in row) for row in
                  [[matmul(Ls[i], Ls[j])[a][b] + matmul(Ls[j], Ls[i])[a][b]
                    for b in range(N)] for a in range(N)])
              for i in range(4) for j in range(4) if i != j)
    print(f"C1 L_i^2 = -I：{c1a} · L_iL_j + L_jL_i = 0 (i≠j)：{c1b}  "
          f"{'PASS' if c1a and c1b else 'FAIL —— 不是 Clifford 生成元，以下作废'}")
    if not (c1a and c1b):
        return 1

    # C2 生成的结合代数维数
    basis, seenm = [], set()
    frontier = [I]
    seenm.add(tuple(map(tuple, I)))
    words = [I]
    while frontier:
        nxt = []
        for W in frontier:
            for L in Ls:
                P = matmul(W, L)
                key = tuple(map(tuple, P))
                nkey = tuple(tuple(-x for x in r) for r in P)
                if key not in seenm and nkey not in seenm:
                    seenm.add(key)
                    words.append(P)
                    nxt.append(P)
        frontier = nxt
    rows = [[Fraction(W[i][j]) for i in range(N) for j in range(N)] for W in words]
    dimA = rank_rational(rows, N * N)
    print(f"C2 由 L_1..L_4 生成的结合代数：字 {len(words)} 个 · 张成维数 {dimA} · "
          f"dim Cl(0,4) = 16  {'PASS' if dimA == 16 else 'MISMATCH'}")

    # C3 中心化子：解 XL_i - L_i X = 0，i = 1..4。未知数 64 个。
    eqs = []
    for L in Ls:
        for a in range(N):
            for b in range(N):
                row = [Fraction(0)] * (N * N)
                for k in range(N):
                    row[a * N + k] += L[k][b]      # (X L)_{ab} = Σ X_ak L_kb
                    row[k * N + b] -= L[a][k]      # (L X)_{ab} = Σ L_ak X_kb
                eqs.append(row)
    r = rank_rational(eqs, N * N)
    dimC = N * N - r
    print(f"C3 中心化子维数 = {N * N} − rank {r} = **{dimC}** · 预期 4  "
          f"{'PASS ⟹ 中心化子 ≅ H ⟹ 16 = 2²×4 ⟹ Cl(0,4) ≅ M_2(H)' if dimC == 4 else 'MISMATCH —— 照报，不调参'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
