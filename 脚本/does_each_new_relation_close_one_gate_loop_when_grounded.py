"""加一的三本账 · 关系账 Δ＝n 是不是「门」回路数（补偿回路）。

主张：n 个点两两相连且每点有一条腿连到 0D（接地）。加第 n+1 个点（连 0D ＋ 连全部 n 点）
⟹ 新增独立回路 Δb₁ ＝ n ＝ Δ关系；不接地时 Δb₁ ＝ n−1。
b₁ ＝ dim ker ∂₁（𝔽₂），两臂：① 闭式 E − V + 连通分支数 ② 𝔽₂ 上 ∂₁ 位掩码消元求秩。
证伪臂：去掉 0D 的腿 ⟹ 「Δb₁ ＝ n」那一列须在每一行 FAIL（得 n−1）。
门三型（增益恒 +1，新地址 2／1／0）：在单根 S⁰ {X,0D} 上逐型加，读 Δb₁。
"""
from itertools import combinations


def rank_f2(rows):
    rows = [r for r in rows if r]
    rank = 0
    while rows:
        piv = rows.pop()
        if not piv:
            continue
        rank += 1
        low = piv & -piv
        rows = [r ^ piv if r & low else r for r in rows]
        rows = [r for r in rows if r]
    return rank


def b1_rank(nv, edges):
    # ∂₁ 列 ＝ 边，ker 维 ＝ E − rank
    cols = [(1 << a) | (1 << b) for a, b in edges]
    return len(edges) - rank_f2(cols)


def b1_formula(nv, edges):
    parent = list(range(nv))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        parent[find(a)] = find(b)
    comps = len({find(i) for i in range(nv)})
    return len(edges) - nv + comps


def graph(n, grounded):
    # 顶点 0 ＝ 0D（接地时），点 1..n
    edges = list(combinations(range(1, n + 1), 2))
    if grounded:
        edges += [(0, i) for i in range(1, n + 1)]
    return n + 1, edges


fails = 0
print("n | 接地 Δb₁(秩/闭式) | 不接地 Δb₁(秩/闭式) | Δ关系=n 接地 | 证伪臂(不接地≠n)")
for n in range(1, 13):
    row = []
    for g in (True, False):
        v0, e0 = graph(n, g)
        v1, e1 = graph(n + 1, g)
        dr = b1_rank(v1, e1) - b1_rank(v0, e0)
        df = b1_formula(v1, e1) - b1_formula(v0, e0)
        assert dr == df, (n, g, dr, df)
        row.append(dr)
    ok = row[0] == n
    falsify = row[1] != n
    fails += (not ok) + (not falsify)
    print(f"{n:2d} | {row[0]:3d} | {row[1]:3d} | {'PASS' if ok else 'FAIL'} | {'FAIL(预期)' if falsify else '未FAIL'}")

# 门三型：基底 S⁰ {X=1, 0D=0} 带一条腿 (0,1)
base = [(0, 1)]
forms = {
    "门字（谱序列§8.5：2新点3新边）": (4, base + [(0, 2), (2, 3), (3, 1)], 2),
    "补偿回路（1新点2新边，借原腿作柱）": (3, base + [(0, 2), (2, 1)], 1),
    "压扁的门（平行边，0新点）": (2, base + [(0, 1)], 0),
}
b0 = b1_rank(2, base)
print("\n门三型 | Δb₁(秩/闭式) | 新地址")
for name, (nv, edges, addr) in forms.items():
    dr = b1_rank(nv, edges) - b0
    df = b1_formula(nv, edges) - b0
    assert dr == df == 1, (name, dr, df)
    print(f"{name} | {dr}/{df} | {addr}")

print("\n总计 FAIL:", fails)
assert fails == 0
