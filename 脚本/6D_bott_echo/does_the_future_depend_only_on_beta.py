# -*- coding: utf-8 -*-
"""cascade 的未来只取决于当前 β 吗？（§30「栈模型与 Markov 性」的 ◇ 读法）

对象：§30 的 126 条 build 路径（9D/10D/11D 击中 β₂=16/24/34，S 避开 v₈ v₁₂，S 内无三角形）。
它们同为 β=(1,0,34,0)，即 state=β 下是同一状态。
未来：在第 16 号新顶点上做「排 x 闭合」，x 取 0..15 全部 16 个，读 β₂，得一条 16 维未来向量。
枚举集 ＝ 126×16 ＝ 主张量化的集合（state=β 时同状态的全部路径 × 全部单顶点排除）。

Markov 主张的原文没定义 state。两档：
  state＝β：同 β 的路径未来向量应相同。
  state＝复形（模 Aut(8D 基)≅S₃）：同类路径未来向量差一个顶点重标 ⟹ 恒真，不是读数。

预注册：
  校准：路径数 126；排 v₈ 恒 5（文档 L95 邻近读数）；x 全不闭合（126×16 无 0）。
  判据：不同未来向量数 > 1 ⟹ state＝β 判否。
  对立模型：𝔽₃ 上向量数塌为 1 ⟹ triage #12 的 FAIL 是 𝔽₂ 伪影。
  ⚠ 排序多重集个数（triage 的「42」）不是「模顶点重标」：只排序不等于存在一个保结构的重标。
    本脚本同时读 S₃ 轨道数，两数不等 ⟹ triage 那句措辞要改。
臂：A 位掩码 𝔽₂ · B 带号稀疏消元 mod 3（独立实现）。
"""
import os
import time
import collections
from itertools import combinations, permutations

HERE = os.path.dirname(os.path.abspath(__file__))
out = []


def say(s=""):
    print(s, flush=True)
    out.append(s)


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


def betti_f2(nv, E, F, T):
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


def beta2_modp(nv, E, F, T, p):
    E, F, T = sorted(E), sorted(F), sorted(T)
    ei = {e: i for i, e in enumerate(E)}
    fi = {f: i for i, f in enumerate(F)}
    d2 = [{ei[(s[1], s[2])]: 1, ei[(s[0], s[2])]: -1, ei[(s[0], s[1])]: 1} for s in F]
    d3 = [{fi[s[:k] + s[k + 1:]]: (-1) ** k for k in range(4)} for s in T]
    return len(F) - rank_mod(d2, p) - rank_mod(d3, p)


CUBE = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
E0 = set(CUBE) | {(i, 8) for i in range(8)}
F0 = {tuple(sorted((a, b, 8))) for a, b in CUBE}


def cone(E, F, T, v, S):
    E, F, T = set(E), set(F), set(T)
    S = sorted(S)
    for s in S:
        E.add((s, v))
    for a, b in combinations(S, 2):
        if (a, b) in E:
            F.add((a, b, v))
    for a, b, c in combinations(S, 3):
        if (a, b, c) in F:
            T.add((a, b, c, v))
    return E, F, T


def step(Eb, Fb, Tb, v, target):
    res = []
    pool = [i for i in range(v) if i not in (8, 12)]
    for mask in range(1, 1 << len(pool)):
        S = [pool[i] for i in range(len(pool)) if mask >> i & 1]
        if any(t in Fb for t in combinations(S, 3)):
            continue
        En, Fn, Tn = cone(Eb, Fb, Tb, v, S)
        if len(Tn) != len(Tb):
            continue
        b = betti_f2(v + 1, En, Fn, Tn)
        if b[1] == 0 and b[2] == target:
            res.append((tuple(S), En, Fn, Tn))
    return res


def s3_perms():
    """Aut(8D 基)≅S₃：坐标置换作用在立方顶点上；v₈ v₁₂ 不动；v₉ v₁₀ v₁₁ 不动（§30：整群保 {8,12}）。"""
    res = []
    for p in permutations(range(3)):
        m = {}
        for x in range(8):
            y = 0
            for i in range(3):
                if x >> i & 1:
                    y |= 1 << p[i]
            m[x] = y
        for v in range(8, 17):
            m[v] = v
        res.append(m)
    return res


def main():
    t0 = time.time()
    E, F, T = set(E0), set(F0), set()
    for v, S in ((9, (3, 5, 6)), (10, (1, 2, 4, 9)), (11, (0, 3, 5, 6)), (12, (0, 1, 2, 3, 4, 5, 6, 9, 10, 11))):
        E, F, T = cone(E, F, T, v, S)
    say(f"8D 基 β {betti_f2(13, E, F, T)}（预期 (1,0,3,0)）")
    assert betti_f2(13, E, F, T) == (1, 0, 3, 0)

    paths = []
    for S13, E1, F1, T1 in step(E, F, T, 13, 16):
        for S14, E2, F2, T2 in step(E1, F1, T1, 14, 24):
            for S15, E3, F3, T3 in step(E2, F2, T2, 15, 34):
                paths.append(((S13, S14, S15), E3, F3, T3))
    say(f"路径数 {len(paths)}（预期 126）· {time.time() - t0:.1f}s")
    assert len(paths) == 126

    rows2, rows3 = [], []
    for (name, Ep, Fp, Tp) in paths:
        r2, r3 = [], []
        for x in range(16):
            S = [i for i in range(16) if i != x]
            En, Fn, Tn = cone(Ep, Fp, Tp, 16, S)
            b = betti_f2(17, En, Fn, Tn)
            r2.append(b[2])
            r3.append(beta2_modp(17, En, Fn, Tn, 3))
        rows2.append(tuple(r2))
        rows3.append(tuple(r3))
    say(f"126×16 读完 · {time.time() - t0:.1f}s")
    same = sum(a == b for a, b in zip(rows2, rows3))
    say(f"𝔽₂／𝔽₃ 未来向量逐路径相同 {same}/126")

    for label, rows in (("𝔽₂", rows2), ("𝔽₃", rows3)):
        say(f"\n{label}：不同未来向量 {len(set(rows))} · 排序多重集 {len(set(tuple(sorted(r)) for r in rows))} · 全局最小 β₂ {min(min(r) for r in rows)} · 含 0：{any(0 in r for r in rows)}")
        for x in range(16):
            say(f"  排 v{x}: β₂ 取值 {sorted(set(r[x] for r in rows))}")

    # S₃ 轨道：路径 → 邻集三元组在 S₃ 下的类；同类路径未来向量应差一个重标
    perms = s3_perms()

    def act_path(m, name):
        return tuple(tuple(sorted(m[i] for i in S)) for S in name)

    names = [p[0] for p in paths]
    idx = {n: i for i, n in enumerate(names)}
    orbit = {}
    for n in names:
        rep = min(act_path(m, n) for m in perms)
        orbit.setdefault(rep, []).append(n)
    say(f"\nS₃ 轨道数（路径）{len(orbit)}（预期 54）· 轨道大小分布 {dict(sorted(collections.Counter(len(v) for v in orbit.values()).items()))}")

    def act_vec(m, vec):
        res = [0] * 16
        for x in range(16):
            res[m[x]] = vec[x]
        return tuple(res)

    # 恒真检查：同轨道的路径未来向量差 S₃ 重标（state＝复形这一档）。不是读数，是 state 档的空性见证。
    viol = 0
    for rep, members in orbit.items():
        n0 = members[0]
        v0 = rows2[idx[n0]]
        for n in members:
            ok = False
            for m in perms:
                if act_path(m, n0) == n and act_vec(m, v0) == rows2[idx[n]]:
                    ok = True
                    break
            viol += not ok
    say(f"同轨道路径未来向量差一个 S₃ 重标：违例 {viol}/126（state＝复形档恒真）")
    vec_orbits = {min(act_vec(m, v) for m in perms) for v in rows2}
    say(f"未来向量模 S₃ 重标：{len(vec_orbits)} 类（对照：排序多重集 {len(set(tuple(sorted(r)) for r in rows2))}）")

    # 闭式：排 x 闭合 X＝K∪C(K−x) ≃ K/(K−x) ≃ Σ lk x ⟹ β₂(X)＝β̃₁(lk x)。逐格直读 link，不经闭合复形。
    def beta1_link(Ep, Fp, Tp, x):
        vs = sorted({a for e in Ep if x in e for a in e if a != x})
        es = sorted(tuple(a for a in f if a != x) for f in Fp if x in f)
        fs = sorted(tuple(a for a in t if a != x) for t in Tp if x in t)
        vi = {v: i for i, v in enumerate(vs)}
        ei = {e: i for i, e in enumerate(es)}
        r1 = rank_bits([(1 << vi[a]) | (1 << vi[b]) for a, b in es])
        r2 = rank_bits([(1 << ei[(a, b)]) | (1 << ei[(a, c)]) | (1 << ei[(b, c)]) for a, b, c in fs])
        return len(es) - r1 - r2, len(vs) - r1

    viol = 0
    comps = collections.Counter()
    for (name, Ep, Fp, Tp), row in zip(paths, rows2):
        for x in range(16):
            b1, b0 = beta1_link(Ep, Fp, Tp, x)
            comps[b0] += 1
            viol += (b1 != row[x])
    say(f"\n闭式 β₂(排 x)＝β₁(lk x)：违例 {viol}/{126 * 16} · link 连通分支数分布 {dict(sorted(comps.items()))}")
    Ep, Fp, Tp = paths[0][1], paths[0][2], paths[0][3]
    lk8_e = sorted(tuple(a for a in f if a != 8) for f in Fp if 8 in f)
    say(f"lk v₈ 边集 ＝ Q₃：{lk8_e == sorted(CUBE)} ⟹ 排 v₈ 恒 5 ＝ β₁(Q₃)＝12−8+1（build 避开 v₈，此格恒真）")
    say(f"\n耗时 {time.time() - t0:.1f}s")
    with open(os.path.join(HERE, "does_the_future_depend_only_on_beta_results.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
