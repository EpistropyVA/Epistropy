# -*- coding: utf-8 -*-
"""握手环面 T 在 ∂C(7,4) 中分出的两侧，是不是都是实心环（不只同调层）。

载体：循环 4-多胞形 C(7,4) 的边界（Gale 偶性条件取 14 个面），7 顶点三角剖分的 S³。
环面：A = {i, i+1, i+3} · B = {i, i+2, i+3}（i ∈ ℤ/7），对 5040 个重标号取落在 ∂C(7,4) 里的那些
（同 does_the_seven_vertex_torus_split_the_cyclic_polytope_into_two_kernels.py 的构造；该脚本闸 G2
名为 two solid-torus sides，实际只查 H₁(侧) = ℤ）。两侧 ＝ 隔着非 T 三角形相邻的四面体连通分支。

判法（标准事实，文献）：PL 紧 3-流形若单纯塌缩到一个圆，它是该圆的正则邻域；可定向时即实心环 D²×S¹。
故每侧逐项查：
  M  是带边 PL 3-流形：每个三角形在 1 或 2 个四面体里（1 ⟺ 属 T）；每个顶点的链环是圆盘（连通 · 每条链环边属 1 或 2 个链环三角形 · 每个链环顶点的链环是连通的路或圈〔无捏合〕· χ = 1 ⟹ 圆盘）
  O  可定向：沿内部三角形传播定向无矛盾
  C  存在一种初等塌缩次序，塌到恰一个圈（无 2、3 维单形 · 连通 · 每个顶点度 2）
随机次序重试至多 2000 次；塌不到不判「非实心环」，只报「本次序族未塌到」。

预注册（每格预期先写）：
  G0 ∂C(7,4)：14 个面，每个三角形恰在 2 个面里
  P1 落在 ∂C(7,4) 里的不同环面 ≥ 1，每个分出恰 2 侧，每侧 7 个四面体（对上旧结果文件）
  P2 每侧 M 成立
  P3 每侧 O 成立
  P4 每侧 C 成立 ⟹ 两侧皆实心环
  对照 C1（预期 FAIL）：整个 ∂C(7,4)（闭流形，无自由面）走同一塌缩判定 ⟹ 塌不到圈
  对照 C2（预期 FAIL）：一侧去掉一个四面体后仍查 M 中「每个三角形属 1 或 2 个四面体且 1 ⟺ 属 T」⟹ 必失败（新露出的三角形不在 T）
运行：python are_both_heegaard_sides_solid_tori.py
"""
import os
import random
from itertools import combinations, permutations

HERE = os.path.dirname(os.path.abspath(__file__))
out = []


def say(s=""):
    print(s)
    out.append(s)


n = 7


def gale(S):
    S = set(S)
    rest = [x for x in range(n) if x not in S]
    for i, j in combinations(rest, 2):
        if sum(1 for s in S if i < s < j) % 2:
            return False
    return True


facets = [tuple(S) for S in combinations(range(n), 4) if gale(S)]
tri_in = {}
for f in facets:
    for t in combinations(f, 3):
        tri_in.setdefault(t, []).append(f)
G0 = len(facets) == 14 and all(len(v) == 2 for v in tri_in.values())

A0 = [tuple(sorted((i % n, (i + 1) % n, (i + 3) % n))) for i in range(n)]
B0 = [tuple(sorted((i % n, (i + 2) % n, (i + 3) % n))) for i in range(n)]
tori = set()
for p in permutations(range(n)):
    T = frozenset(tuple(sorted(p[v] for v in t)) for t in A0 + B0)
    if all(t in tri_in for t in T):
        tori.add(T)


def sides(T):
    left = set(facets)
    comps = []
    while left:
        stack = [left.pop()]
        comp = set(stack)
        while stack:
            f = stack.pop()
            for t in combinations(f, 3):
                if t in T:
                    continue
                for g in tri_in[t]:
                    if g in left:
                        left.remove(g)
                        comp.add(g)
                        stack.append(g)
        comps.append(comp)
    return comps


def closure(tets):
    K = set()
    for f in tets:
        for k in range(1, 5):
            for s in combinations(f, k):
                K.add(frozenset(s))
    return K


def euler(K):
    return sum((-1) ** (len(s) - 1) for s in K)


def is_manifold(tets, T):
    cnt = {}
    for f in tets:
        for t in combinations(f, 3):
            cnt[t] = cnt.get(t, 0) + 1
    if any(c not in (1, 2) or ((c == 1) != (t in T)) for t, c in cnt.items()):
        return False
    verts = {v for f in tets for v in f}
    for v in verts:
        link_tris = [tuple(x for x in f if x != v) for f in tets if v in f]
        L = closure(link_tris)
        edges = [s for s in L if len(s) == 2]
        ecount = {e: sum(1 for t in link_tris if e <= frozenset(t)) for e in edges}
        if any(c not in (1, 2) for c in ecount.values()):
            return False
        if euler(L) != 1:
            return False
        bd = [e for e, c in ecount.items() if c == 1]
        bv = {}
        for e in bd:
            for x in e:
                bv[x] = bv.get(x, 0) + 1
        if not bd or any(d != 2 for d in bv.values()) or len(bv) != len(bd):
            return False
        lv = {x for s in L for x in s}
        for x in lv:  # 链环是曲面：每个链环顶点的链环是一条连通的路或圈（排除捏合点）
            opp = [tuple(y for y in t if y != x) for t in link_tris if x in t]
            od = {}
            for a, b in opp:
                od.setdefault(a, set()).add(b); od.setdefault(b, set()).add(a)
            if any(len(s) > 2 for s in od.values()):
                return False
            ov, ost = set(), [next(iter(od))]
            while ost:
                y = ost.pop()
                if y in ov:
                    continue
                ov.add(y); ost.extend(od[y] - ov)
            if ov != set(od):
                return False
        adj = {x: set() for x in lv}
        for e in edges:
            a, b = tuple(e)
            adj[a].add(b); adj[b].add(a)
        seen, st = set(), [next(iter(lv))]
        while st:
            x = st.pop()
            if x in seen:
                continue
            seen.add(x); st.extend(adj[x] - seen)
        if seen != lv:
            return False
    return True


def perm_sign(seq, ref):
    idx = [ref.index(x) for x in seq]
    s = 1
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            if idx[i] > idx[j]:
                s = -s
    return s


def orientable(tets):
    tets = list(tets)
    orient = {tets[0]: 1}
    stack = [tets[0]]
    while stack:
        f = stack.pop()
        for k in range(4):
            face = tuple(x for i, x in enumerate(f) if i != k)
            ind_f = orient[f] * ((-1) ** k)
            for g in tets:
                if g == f or not set(face) <= set(g):
                    continue
                kg = [i for i, x in enumerate(g) if x not in face][0]
                need = -ind_f * ((-1) ** kg)  # 相邻两四面体在公共面上诱导相反定向
                if g in orient:
                    if orient[g] != need:
                        return False
                else:
                    orient[g] = need
                    stack.append(g)
    return len(orient) == len(tets)


def collapse_to_circle(tets, rng, tries=2000):
    base = closure(tets)
    for _ in range(tries):
        K = set(base)
        changed = True
        while changed:
            changed = False
            faces = list(K)
            rng.shuffle(faces)
            for s in faces:
                if s not in K:
                    continue
                co = [t for t in K if len(t) == len(s) + 1 and s < t]
                if len(co) != 1:
                    continue
                t = co[0]
                if any(len(u) == len(t) + 1 and t < u for u in K):
                    continue
                K.discard(s); K.discard(t)
                changed = True
                break
        if any(len(s) >= 3 for s in K):
            continue
        V = [s for s in K if len(s) == 1]
        E = [s for s in K if len(s) == 2]
        deg = {next(iter(v)): 0 for v in V}
        for e in E:
            for x in e:
                deg[x] += 1
        if V and len(V) == len(E) and all(d == 2 for d in deg.values()):
            return True, sorted(tuple(sorted(e)) for e in E)
    return False, None


rng = random.Random(0)
say(f"G0 ∂C(7,4)：面 {len(facets)} · 三角形 {len(tri_in)} · 每个三角形恰在 2 个面里 {G0}")
say(f"落在 ∂C(7,4) 里的不同环面：{len(tori)}")
p1 = p2 = p3 = p4 = True
for ti, T in enumerate(sorted(tori, key=sorted)):
    S = sides(T)
    sizes = sorted(len(s) for s in S)
    p1 &= (len(S) == 2 and sizes == [7, 7])
    for si, side in enumerate(S):
        m = is_manifold(side, T)
        o = orientable(side)
        c, cyc = collapse_to_circle(side, rng)
        p2 &= m; p3 &= o; p4 &= c
        say(f"  环面 {ti} 侧 {si}：四面体 {len(side)} · M {m} · O {o} · 塌到圈 {c} · 圈 {cyc}")
p1 &= len(tori) >= 1

c1, _ = collapse_to_circle(set(facets), rng, tries=50)
T0 = sorted(tori, key=sorted)[0]
side0 = sorted(sides(T0), key=lambda s: sorted(s))[0]
c2 = is_manifold(set(list(side0)[1:]), T0)

for name, ok in (("G0 ∂C(7,4) 闭伪流形", G0), ("P1 恰 2 侧 · 各 7 四面体", p1),
                 ("P2 每侧带边 PL 3-流形（顶点链环皆圆盘）", p2), ("P3 每侧可定向", p3),
                 ("P4 每侧塌缩到一个圈 ⟹ 实心环", p4)):
    say(f"{'PASS' if ok else 'FAIL'}  {name}")
say(f"{'FAIL' if not c1 else 'PASS(异常)'}  对照 C1：整个 ∂C(7,4) 塌到圈（预期 FAIL：闭流形无自由面）")
say(f"{'FAIL' if not c2 else 'PASS(异常)'}  对照 C2：一侧去掉一个四面体仍过 M 的边界条件（预期 FAIL）")

with open(os.path.join(HERE, "are_both_heegaard_sides_solid_tori_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
