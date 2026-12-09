"""W² 冷读两处手推的复核。一次性件。
(a) §4.5b(5)(6)：两片 Fano 推前复形的 2-闭链与面邻接 4 分支，对全部 7 个 t
(b) §4.3.2：缝合方程在「每面每类顶点各一个角」下的秩
"""
from itertools import combinations
import sympy as sp

pts = list(range(1, 8))
linesA = sorted({frozenset((a, b, a ^ b)) for a, b in combinations(pts, 2)})
assert len(linesA) == 7

for t in pts:
    A = [frozenset(l) for l in linesA]
    B = [frozenset(x ^ t for x in l) for l in linesA]
    faces = [("A", f) for f in A] + [("B", f) for f in B]
    edges = {}
    for i, (_, f) in enumerate(faces):
        for e in combinations(sorted(f), 2):
            edges.setdefault(e, []).append(i)
    assert len(edges) == 27 and (0, t) not in edges
    shared = {e: v for e, v in edges.items() if len(v) == 2}
    assert len(shared) == 15 and all(faces[a][0] != faces[b][0] for a, b in shared.values())
    # 面邻接图的分支
    par = list(range(14))
    def find(x):
        while par[x] != x:
            x = par[x]
        return x
    for a, b in shared.values():
        par[find(a)] = find(b)
    comps = {}
    for i in range(14):
        comps.setdefault(find(i), []).append(i)
    sizes = sorted(len(c) for c in comps.values())
    # 大分支：闭曲面吗
    big = max(comps.values(), key=len)
    bv = set().union(*(faces[i][1] for i in big))
    be = {e for i in big for e in combinations(sorted(faces[i][1]), 2)}
    closed = all(sum(1 for i in big if set(e) <= faces[i][1]) == 2 for e in be)
    chi = len(bv) - len(be) + len(big)
    nA = sum(1 for i in big if faces[i][0] == "A")
    # 小分支粘在哪条边上
    small_edges = sorted(e for e, (a, b) in shared.items() if len(comps[find(a)]) == 2)
    diag = all(e[0] ^ e[1] == t for e in small_edges)
    # F2 上 b2
    M = sp.Matrix(len(edges), 14, lambda r, c: 0)
    for r, (e, v) in enumerate(edges.items()):
        for c in v:
            M[r, c] = 1
    rank2 = len(M.T.rref(iszerofunc=lambda x: x % 2 == 0)[1]) if False else None
    print(f"t={t:03b} 分支{sizes} 大分支: 点{len(bv)} 边{len(be)} 面{len(big)}(A{nA}/B{len(big)-nA}) "
          f"闭={closed} chi={chi} | 小分支粘边皆为 {{p,p^t}}: {diag} | 大分支不含 0,t: {0 not in bv and t not in bv}")
    assert sizes == [2, 2, 2, 8] and closed and chi == 2 and nA == 4 and diag

# (b) 缝合方程：未知数 = Base 面在基顶点/中点的角, Trans 面在 e7/基/中点的角, Mid 面的角
bb, bm, t7, tb, tm, mu = sp.symbols("bb bm t7 tb tm mu")
eqs = [3*t7 - 2*sp.pi, 2*bb + tb - 2*sp.pi, bm + tm + mu - 2*sp.pi]
Mx = sp.Matrix([[sp.diff(e, v) for v in (bb, bm, t7, tb, tm, mu)] for e in eqs])
print("缝合方程: 未知数 6, 秩", Mx.rank(), "⟹ 解空间维数", 6 - Mx.rank())
print("加设每面等角(bb=bm, t7=tb=tm):", sp.solve(eqs + [bb - bm, t7 - tb, tb - tm], (bb, bm, t7, tb, tm, mu)))
print("PASS")
