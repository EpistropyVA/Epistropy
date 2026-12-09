"""same84_common_space.py — 零因子体与 Klein 体要比，得放进什么空间：加法层装不下 Klein 的顶点，定向层装得下吗。

算什么（块嵌入 GL(3,2) 作用在十六元数指标 𝔽₂⁴ 上）：
  T1 加法层：𝔽₂⁴ 的全部线性子空间、全部仿射子空间、全部线性旗（子空间链）的 G-稳定子阶。
     Klein 顶点 ＝ G/ℤ₇（稳定子 7）、其按 Sylow-7 分的 8 类 ＝ G/(ℤ₇⋊ℤ₃)（稳定子 21）。
     预注册：上述对象的稳定子阶中**不出现 7 与 21**（7 阶元只固定 G-不变对象）⟹ 加法层装不下 Klein 的顶点层。
     出现 7 或 21 ⟹ FAIL（加法层就够，下一格不必要）。
  T2 定向层：八元数乘法号表 σ 在号规范（e_i ↦ ±e_i）类内的 16 张表上，GL(3,2)（纯指标置换，不改号）的轨道与稳定子。
     预注册：稳定子阶 21、含 7 阶元、两条 8-轨道（两种手征）⟹ 每张定号表一一对应一个 Sylow-7 ＝ Klein 一组顶点
     （一个 7 阶旋转在曲面上固定 3 个顶点，Riemann–Hurwitz，文献值）。
     其他读数照报。⚠ 8-集在 G 下唯一（`同名登记 §29`「8 唯一」），故 T2 若成立，表 ↔ Sylow-7 的对应是群论白给的；
     T2 的内容是「定向层**有**传递 8-集而加法层没有」，不是那个对应本身。
  T3 两层的计数表（点 · 边 · 面 · 体 · χ）：零因子 box-kite 复形 vs Klein {3,7} 剖分。
辖域：GL(3,2) 以块嵌入作用（低三位线性，第 4 位不动）；号表只取 Cayley–Dickson 表的号规范类；整数精确。
对照：T1 用同一例程数 𝔽₂⁴ 子空间总数须为 67（1+15+35+15+1）；T2 的 16 ＝ 2⁷ 个号函数 ／ 2³ 个特征标。
调用方：一次性实验，产出 `same84_common_space_results.txt`，由 `互洽（二）` SAME-84 条引用。
"""
from itertools import combinations
from collections import Counter
import same84_beyond_transitivity as m


def span(vecs):
    S = {0}
    for v in vecs:
        S |= {s ^ v for s in S}
    return frozenset(S)


def main():
    lines = []
    def out(s=""):
        print(s); lines.append(s)
    def check(tag, cond, msg):
        out(f"[{'PASS' if cond else 'FAIL'}] {tag} {msg}")
        return cond

    G3 = m.gl32_perms()
    G = [tuple(((i >> 3) << 3) | g[i & 7] for i in range(16)) for g in G3]

    # ---------- T1 加法层 ----------
    subs = set()
    for k in range(0, 5):
        for vs in combinations(range(1, 16), k):
            subs.add(span(vs))
    subs = sorted(subs, key=lambda s: (len(s), sorted(s)))
    check("T1ctl", len(subs) == 67, f"𝔽₂⁴ 线性子空间 {len(subs)}（须 67）")
    affs = sorted({frozenset(x ^ t for x in s) for s in subs for t in range(16)}, key=lambda s: (len(s), sorted(s)))
    def stab_order(obj, act):
        return sum(1 for g in G if act(g, obj) == obj)
    act_set = lambda g, s: frozenset(g[x] for x in s)
    flags = [(a, b) for a in subs for b in subs if a < b] + \
            [(a, b, c) for a in subs for b in subs for c in subs if a < b < c]
    act_flag = lambda g, f: tuple(act_set(g, s) for s in f)
    so_sub = Counter(stab_order(s, act_set) for s in subs)
    so_aff = Counter(stab_order(s, act_set) for s in affs)
    so_flag = Counter(stab_order(f, act_flag) for f in flags)
    out(f"T1 线性子空间稳定子阶：{dict(sorted(so_sub.items()))}")
    out(f"T1 仿射子空间（{len(affs)} 个）稳定子阶：{dict(sorted(so_aff.items()))}")
    out(f"T1 线性旗（长 2、3，共 {len(flags)}）稳定子阶：{dict(sorted(so_flag.items()))}")
    bad = {7, 21} & (set(so_sub) | set(so_aff) | set(so_flag))
    check("T1", not bad, f"稳定子阶 7 或 21 出现：{sorted(bad) or '无'}（无 ⟹ 加法层装不下 Klein 顶点层）")

    # ---------- T2 定向层（八元数） ----------
    tab = m.cd_basis_table(3)
    sb = {(i, j): int(tab[(i, j)][1] < 0) for i in range(8) for j in range(8)}
    tables = set()
    for eps in range(1 << 8):
        if eps & 1:
            continue
        e = lambda i: (eps >> i) & 1
        tables.add(tuple(sb[(i, j)] ^ e(i) ^ e(j) ^ e(i ^ j) for i in range(8) for j in range(8)))
    tables = sorted(tables)
    check("T2ctl", len(tables) == 16, f"号规范类内互异号表 {len(tables)}（须 16）")
    Ti = {t: k for k, t in enumerate(tables)}
    def act_tab(g, t):
        gi = m.inverse(g)
        return tuple(t[8 * gi[i] + gi[j]] for i in range(8) for j in range(8))
    perm = {g: tuple(Ti.get(act_tab(g, t), -1) for t in tables) for g in G3}
    closed = all(-1 not in p for p in perm.values())
    orbits, seen = [], set()
    for k in range(16):
        if k in seen:
            continue
        o = {perm[g][k] for g in G3}
        seen |= o; orbits.append(sorted(o))
    stabs = [[g for g in G3 if perm[g][k] == k] for k in range(16)]
    st_ord = Counter(len(s) for s in stabs)
    has7 = all(any(m.order(g) == 7 for g in s) for s in stabs)
    out(f"T2 G 保这 16 张表的集合：{closed} · 轨道 {[len(o) for o in orbits]} · 稳定子阶 {dict(st_ord)} · 每个稳定子含 7 阶元 {has7}")
    sylow_of = []
    for s in stabs:
        g7 = [x for x in s if m.order(x) == 7][0] if has7 else None
        sub = frozenset()
        if g7:
            x, acc = g7, set()
            for _ in range(7):
                acc.add(x); x = m.compose(g7, x)
            sub = frozenset(acc)
        sylow_of.append(sub)
    per_orbit = [len({sylow_of[k] for k in o}) for o in orbits]
    check("T2", closed and sorted(len(o) for o in orbits) == [8, 8] and set(st_ord) == {21} and has7 and per_orbit == [8, 8],
          f"两条 8-轨道 · 稳定子 21 ⊃ ℤ₇ · 每条轨道上表 ↦ Sylow-7 为双射（各轨道像 {per_orbit}，全体 Sylow-7 共 8 个）")

    # ---------- T3 两体计数 ----------
    X = m.zero_divisor_configs(m.cd_basis_table(4))
    diag = {p for c in X for p in c}
    adj = {p: set() for p in diag}
    for c in X:
        p, q = tuple(c)
        adj[p].add(q); adj[q].add(p)
    tris = {frozenset((p, q, r)) for p in diag for q in adj[p] for r in adj[p] & adj[q]}
    bins = {min(p) ^ max(p) for p in diag}
    out(f"T3 零因子 box-kite 复形：点 {len(diag)} · 边 {len(X)} · 面 {len(tris)} · 体 {len(bins)}（各八面体 χ=2）· χ {len(diag)-len(X)+len(tris)}")
    out(f"T3 Klein {{3,7}}：点 24 · 边 84 · 面 56 · 体 1 · χ −4（剖分由 same84_beyond_transitivity.py P4ctl 实建）")

    with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
