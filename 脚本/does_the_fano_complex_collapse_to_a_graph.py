"""does_the_fano_complex_collapse_to_a_graph.py

算什么：W² 的 2-复形 K（7 点 · K₇ 全部 21 边 · 7 条 Fano 线作三角形）能否经初等坍缩化成图；
        若能，π₁(K) 为自由群，秩 ＝ b₁，S¹ 探针（π₁）读到的完全由 S⁰ 探针（H₁ 秩）决定。
辖域：组合坍缩（删一个含自由边的三角形连同该边），𝔽₂ 与 ℚ 两路求秩；只判 K 与两个对照，不推广。
预注册：
  A  K 每条边恰属 1 个三角形（Fano 公理：两点定一线）；坍缩到 7 点 14 边的连通图，b₁ = 8。
  B  对照：握手环面 T（Fano ∪ 一个无公共三元组的伙伴 STS(7)，14 面）每边恰属 2 面，无自由边，坍缩 0 步；
     b₁(T) = 2、b₂(T) = 1。
  C  变异：K 中换掉一条线为非线三元组 ⟹「每边恰 1 面」须 FAIL（至少一边属 0 面、一边属 2 面）。
调用方：一次性，读数供对话（v618）判断「S¹ 探针在 K 上是否多读到东西」，产出已消费。
"""
from itertools import combinations
from fractions import Fraction

PTS = list(range(1, 8))                      # 𝔽₂³∖{0} 以整数 1..7 编码
FANO = [t for t in combinations(PTS, 3) if t[0] ^ t[1] ^ t[2] == 0]
EDGES = list(combinations(PTS, 2))


def edge_face_count(faces):
    return {e: sum(1 for f in faces if set(e) <= set(f)) for e in EDGES}


def collapse(faces, edges):
    faces, edges, steps = [tuple(f) for f in faces], set(edges), 0
    while True:
        cnt = {e: sum(1 for f in faces if set(e) <= set(f)) for e in edges}
        hit = next(((f, e) for f in faces for e in combinations(f, 2) if cnt[e] == 1), None)
        if hit is None:
            return faces, edges, steps
        f, e = hit
        faces.remove(f)
        edges.discard(e)
        steps += 1


def rank(rows, field):
    m = [[(x % 2) if field == 2 else Fraction(x) for x in r] for r in rows]
    r = 0
    ncol = len(m[0]) if m else 0
    for c in range(ncol):
        p = next((i for i in range(r, len(m)) if m[i][c] != 0), None)
        if p is None:
            continue
        m[r], m[p] = m[p], m[r]
        for i in range(len(m)):
            if i != r and m[i][c] != 0:
                k = m[i][c] / m[r][c] if field != 2 else 1
                m[i] = [((a - k * b) % 2) if field == 2 else a - k * b for a, b in zip(m[i], m[r])]
        r += 1
    return r


def betti(verts, edges, faces, field):
    E, F = sorted(edges), [tuple(sorted(f)) for f in faces]
    d1 = [[(1 if v == e[1] else -1 if v == e[0] else 0) for e in E] for v in verts]
    d2 = []
    for e in E:
        row = []
        for a, b, c in F:
            row.append(1 if e == (b, c) else -1 if e == (a, c) else 1 if e == (a, b) else 0)
        d2.append(row)
    r1 = rank(d1, field) if E else 0
    r2 = rank(d2, field) if F and E else 0
    return len(verts) - r1, len(E) - r1 - r2, len(F) - r2   # b0, b1, b2


def components(verts, edges):
    par = {v: v for v in verts}

    def f(x):
        while par[x] != x:
            x = par[x]
        return x
    for a, b in edges:
        par[f(a)] = f(b)
    return len({f(v) for v in verts})


def partner():
    non = [t for t in combinations(PTS, 3) if t not in FANO]
    for S in combinations(non, 7):
        if all(sum(1 for t in S if set(e) <= set(t)) == 1 for e in EDGES):
            return list(S)


out = []
ok = True
# A
cntK = edge_face_count(FANO)
a1 = set(cntK.values()) == {1}
fK, eK, sK = collapse(FANO, EDGES)
bq, b2f = betti(PTS, eK, fK, 0), betti(PTS, eK, fK, 2)
a2 = (not fK) and len(eK) == 14 and components(PTS, eK) == 1 and bq == (1, 8, 0) == b2f
b_orig = betti(PTS, EDGES, FANO, 0), betti(PTS, EDGES, FANO, 2)
out.append(f"A K: 边属面数 {sorted(set(cntK.values()))} · 坍缩 {sK} 步 → {len(fK)} 面 {len(eK)} 边，连通分支 {components(PTS, eK)}")
out.append(f"  坍缩后 (b0,b1,b2) ℚ {bq} · 𝔽₂ {b2f} · 坍缩前 ℚ {b_orig[0]} · 𝔽₂ {b_orig[1]}  ⟹ {'PASS' if a1 and a2 else 'FAIL'}")
ok &= a1 and a2
# B
P = partner()
T = FANO + P
cntT = edge_face_count(T)
fT, eT, sT = collapse(T, EDGES)
bT = betti(PTS, EDGES, T, 0), betti(PTS, EDGES, T, 2)
b_ok = set(cntT.values()) == {2} and sT == 0 and bT[0] == (1, 2, 1) == bT[1]
out.append(f"B T（伙伴 {P}）: 边属面数 {sorted(set(cntT.values()))} · 坍缩 {sT} 步 · (b0,b1,b2) ℚ {bT[0]} · 𝔽₂ {bT[1]}  ⟹ {'PASS' if b_ok else 'FAIL'}")
ok &= b_ok
# C
mut = [t for t in FANO if t != FANO[0]] + [next(t for t in combinations(PTS, 3) if t not in FANO)]
cntM = edge_face_count(mut)
c_fail = set(cntM.values()) != {1} and 0 in cntM.values() and 2 in cntM.values()
out.append(f"C 变异（{FANO[0]} → {mut[-1]}）: 边属面数分布 {sorted(set(cntM.values()))}  ⟹ 闸 {'FAIL（预期）' if c_fail else '未 FAIL（闸空）'}")
ok &= c_fail
out.append("全部 " + ("PASS" if ok else "FAIL"))
print("\n".join(out))
