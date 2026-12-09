# -*- coding: utf-8 -*-
"""8D 闭合依赖 7D 选法吗？「β₂=3 是最小闭合」在全部 v₁₁ 配置上还成立吗？

对象：BCC ＋ v₉→{3,5,6} ＋ v₁₀→{1,2,4,9} ＋ v₁₁→S₁₁ ＋ v₁₂→S₁₂。
枚举集（＝主张集）：S₁₁ 取 {0..10} 全部 2047 个非空子集里 β₁≥8 者（预期 12 个），
S₁₂ 取 {0..11} 全部 4095 个非空子集。

「最小闭合」的定义是本脚本要钉死的东西。旧脚本 bott_echo_8D_closure.py 只建到 2 维，
closing 判据是 β₁=0；所以它的 β₂ 不含四面体的杀伤。triage t1 沿用了这个口径。
两种口径都算：
  2D 口径：只加边与三角形（旧脚本 ·  t1）
  3D 口径：锥到底，S₁₂ 内三角形补四面体（§30 表与 v₁₂–v₈ 边的读数用的口径）
「包含极小闭合」＝ S 闭合（β₁=0，β₀=1），且 S 的任一真子集不闭合。

预注册：
  校准 C1：12 个 v₁₁ 配置，β₁=8 者 10 个、β₁=9 者 2 个（§28）。
  校准 C2：v₁₁→{0,3,5,6} 的 2D 口径闭合恰 4 个，β₂ 为 3/5/9/12（旧结果文件）。
  校准 C3：同一配置 3D 口径下 S∪{8} 的 β₂ 为 0（§30「加 v₁₂–v₈ 边 ⟹ β₂=0」）。
  判据 F1（triage #1 的主张）：存在 v₁₁ 使包含极小闭合 β₂≠3 ⟹「β₂=3」非典范。
  对立模型：若全部 12 配置的包含极小闭合 β₂ 恒 3 ⟹ triage #1 的 FAIL 是口径伪影。
  判据 F2：2D 与 3D 口径在「不含 8 的 S」上读数相同；不同 ⟹ 旧口径连 β₂=3 也不可信。
臂：A 位掩码 𝔽₂ · B 带号稀疏消元 mod p（p=2,3）· 见证格再过 galois（第三实现）。
读数不用欧拉闸：β 由「维数−秩−秩」定义，欧拉恒成立，是空闸。
"""
import os
import time
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
out = []


def say(s=""):
    print(s, flush=True)
    out.append(s)


CUBE = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
E0 = set(CUBE) | {(i, 8) for i in range(8)}
F0 = {tuple(sorted((a, b, 8))) for a, b in CUBE}


def cone(E, F, T, v, S, fill3):
    E, F, T = set(E), set(F), set(T)
    S = sorted(S)
    for s in S:
        E.add((s, v))
    for a, b in combinations(S, 2):
        if (a, b) in E:
            F.add((a, b, v))
    if fill3:
        for a, b, c in combinations(S, 3):
            if (a, b, c) in F:
                T.add((a, b, c, v))
    return E, F, T


# ---------- 臂 A：位掩码 𝔽₂ ----------
def rank_bits(cols):
    piv = {}
    r = 0
    for c in cols:
        while c:
            h = c.bit_length() - 1
            if h in piv:
                c ^= piv[h]
            else:
                piv[h] = c
                r += 1
                break
    return r


def betti_a(nv, E, F, T):
    E, F, T = sorted(E), sorted(F), sorted(T)
    ei = {e: i for i, e in enumerate(E)}
    fi = {f: i for i, f in enumerate(F)}
    r1 = rank_bits([(1 << a) | (1 << b) for a, b in E])
    r2 = rank_bits([(1 << ei[(a, b)]) | (1 << ei[(a, c)]) | (1 << ei[(b, c)]) for a, b, c in F])
    d3 = []
    for t in T:
        m = 0
        for f in combinations(t, 3):
            m |= 1 << fi[f]
        d3.append(m)
    r3 = rank_bits(d3)
    return (nv - r1, len(E) - r1 - r2, len(F) - r2 - r3, len(T) - r3)


# ---------- 臂 B：带号稀疏 mod p ----------
def rank_mod(cols, p):
    piv = {}
    rank = 0
    for col in cols:
        c = {k: v % p for k, v in col.items() if v % p}
        while c:
            l = max(c)
            if l not in piv:
                inv = pow(c[l], p - 2, p)
                piv[l] = {k: v * inv % p for k, v in c.items()}
                rank += 1
                break
            q = piv[l]
            f = c[l]
            for k, v in q.items():
                nv = (c.get(k, 0) - f * v) % p
                if nv:
                    c[k] = nv
                else:
                    c.pop(k, None)
    return rank


def bd_cols(hi, lo):
    idx = {s: i for i, s in enumerate(lo)}
    cols = []
    for s in hi:
        cols.append({idx[s[:k] + s[k + 1:]]: (-1) ** k for k in range(len(s))})
    return cols


def betti_b(nv, E, F, T, p):
    V = [(i,) for i in range(nv)]
    E, F, T = sorted(E), sorted(F), sorted(T)
    r1 = rank_mod(bd_cols(E, V), p)
    r2 = rank_mod(bd_cols(F, E), p)
    r3 = rank_mod(bd_cols(T, F), p) if T else 0
    return (nv - r1, len(E) - r1 - r2, len(F) - r2 - r3, len(T) - r3)


def betti_galois(nv, E, F, T, p):
    import galois
    import numpy as np
    GF = galois.GF(p)

    def rk(hi, lo):
        if not hi:
            return 0
        idx = {s: i for i, s in enumerate(lo)}
        M = np.zeros((len(lo), len(hi)), dtype=int)
        for j, s in enumerate(hi):
            for k in range(len(s)):
                M[idx[s[:k] + s[k + 1:]], j] = (-1) ** k % p
        return int(np.linalg.matrix_rank(GF(M)))

    V = [(i,) for i in range(nv)]
    E, F, T = sorted(E), sorted(F), sorted(T)
    r1, r2, r3 = rk(E, V), rk(F, E), rk(T, F)
    return (nv - r1, len(E) - r1 - r2, len(F) - r2 - r3, len(T) - r3)


def subsets(n):
    for mask in range(1, 1 << n):
        yield tuple(i for i in range(n) if mask >> i & 1)


def main():
    t0 = time.time()
    # 前缀：v₉ v₁₀
    E, F, T = cone(E0, F0, set(), 9, (3, 5, 6), True)
    E, F, T = cone(E, F, T, 10, (1, 2, 4, 9), True)

    configs = []
    for S in subsets(11):
        e, f, t = cone(E, F, T, 11, S, True)
        b = betti_a(12, e, f, t)
        if b[1] >= 8:
            configs.append((b[1], S, e, f, t))
    configs.sort(key=lambda r: (r[0], r[1]))
    n8 = sum(c[0] == 8 for c in configs)
    n9 = sum(c[0] == 9 for c in configs)
    say(f"C1 校准 v₁₁ 配置：β₁=8 {n8} 个 · β₁=9 {n9} 个 · 共 {len(configs)}（预期 10 · 2 · 12）")
    assert (n8, n9) == (10, 2)

    disagree = 0
    checked = 0
    table = []
    for b1, S11, e, f, t in configs:
        closers = {}  # S12 -> (2D β, 3D β)
        for S12 in subsets(12):
            e2, f2, t2 = cone(e, f, t, 12, S12, False)
            b2d = betti_a(13, e2, f2, t2)
            e3, f3, t3 = cone(e, f, t, 12, S12, True)
            b3d = betti_a(13, e3, f3, t3)
            if b2d[1] == 0 or b3d[1] == 0:
                closers[S12] = (b2d, b3d, (e3, f3, t3))
        # 臂 B 只在闭合格上逐一复算：闭合集里全部复形 p=2、3 两读
        for S12, (b2d, b3d, (e3, f3, t3)) in closers.items():
            r2 = betti_b(13, e3, f3, t3, 2)
            r3 = betti_b(13, e3, f3, t3, 3)
            checked += 1
            if r2 != b3d or r3 != b3d:
                disagree += 1
                say(f"  ✗ 臂不一致 v₁₁={S11} S₁₂={S12} A={b3d} B₂={r2} B₃={r3}")
        cl = sorted(closers, key=lambda s: (len(s), s))
        cset = [frozenset(s) for s in cl]
        minimal = [s for s in cl if not any(c < frozenset(s) for c in cset)]
        rec = {
            "S11": S11,
            "b1": b1,
            "n": len(cl),
            "all": [(s, closers[s][0][2], closers[s][1][2]) for s in cl],
            "minimal": [(s, closers[s][0][2], closers[s][1][2], closers[s]) for s in minimal],
        }
        table.append(rec)
    say(f"臂 B 复算闭合格 {checked} 个 · 不一致 {disagree}（A 𝔽₂ vs B 𝔽₂／𝔽₃）")
    assert disagree == 0 and checked > 0

    say("\n每个 v₁₁ 配置的闭合集（β₂ 2D 口径／3D 口径）：")
    for r in table:
        says = " ".join(f"{list(set(range(12)) - set(s))}:{a}/{b}" for s, a, b in r["all"])
        say(f"  v₁₁→{list(r['S11'])} β₁={r['b1']} 闭合 {r['n']} 个 · 按「排除集:β₂(2D)/β₂(3D)」 {says}")
    say("\n包含极小闭合（S 的真子集都不闭合）：")
    dist = {}
    for r in table:
        for s, a, b, _ in r["minimal"]:
            dist[(a, b)] = dist.get((a, b), 0) + 1
        say(f"  v₁₁→{list(r['S11'])}: " + " · ".join(
            f"排除{sorted(set(range(12)) - set(s))} |S|={len(s)} β₂ {a}/{b}" for s, a, b, _ in r["minimal"]))
    say(f"  β₂(2D)/β₂(3D) 分布 {dict(sorted(dist.items()))}")

    # 校准 C2 C3
    A = next(r for r in table if r["S11"] == (0, 3, 5, 6))
    vals2 = sorted(a for _, a, _ in A["all"])
    say(f"\nC2 v₁₁→{{0,3,5,6}} 2D 口径 β₂ 列 {vals2}（预期 [3, 5, 9, 12]）")
    assert vals2 == [3, 5, 9, 12]
    base = (0, 1, 2, 3, 4, 5, 6, 9, 10, 11)
    plus8 = tuple(sorted(base + (8,)))
    v = {s: (a, b) for s, a, b in A["all"]}
    say(f"C3 S={list(base)} 2D/3D {v[base]} · S∪{{8}} 2D/3D {v[plus8]}（预期 3D 口径 S∪{{8}} 得 0）")
    assert v[plus8][1] == 0

    # F2：不含 8 的 S 上两口径相同
    bad = [(r["S11"], s, a, b) for r in table for s, a, b in r["all"] if 8 not in s and a != b]
    say(f"F2 不含 8 的闭合 S 上 2D≠3D 的格数 {len(bad)} {bad[:4]}")

    # 最小 β₂ 见证过第三实现
    say("\n极小闭合里 β₂≠3 的见证 · galois 第三实现：")
    for r in table:
        for s, a, b, (bd2, bd3, (e3, f3, t3)) in r["minimal"]:
            if b != 3:
                g2 = betti_galois(13, e3, f3, t3, 2)
                g3 = betti_galois(13, e3, f3, t3, 3)
                say(f"  v₁₁→{list(r['S11'])} 排除{sorted(set(range(12)) - set(s))}: A {bd3} · galois 𝔽₂ {g2} · 𝔽₃ {g3}")
                assert g2 == bd3 and g3 == bd3
    say(f"\n耗时 {time.time() - t0:.1f}s")
    with open(os.path.join(HERE, "does_the_8d_closure_depend_on_the_7d_choice_results.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
