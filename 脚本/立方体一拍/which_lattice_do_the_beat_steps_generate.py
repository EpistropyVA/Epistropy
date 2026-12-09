"""四种「一拍」的步各生成哪种格；H24 的影子与 BCC 配位壳的关系；四轴同拍凸包的 14 个顶点是什么。

BCC（晶胞棱 1）:= {x ∈ (½ℤ)³ : 2x 的三个坐标同奇偶}；SC := ℤ³。
预注册：
  G1 ±aᵢ 的投影生成 BCC；{−1,0,1}⁴∖0 的投影生成同一个 BCC
  G2 3D 轴向 6 步与 26 邻各生成 SC
  G3 H24 的影子（作为集合）= {0} ∪ BCC 第一配位壳（8 个，长² 3/4）∪ 第二配位壳（6 个，长² 1）
  G4 四轴同拍凸包的 14 个顶点 = 2 ×（第一配位壳 ∪ 第二配位壳）
  证伪格：把投影方向换成 (1,1,1,0)，像格的最短向量不再是 8 个（不再是 BCC）
"""
import itertools
from fractions import Fraction as Fr
import sympy as sp

half = Fr(1, 2)
B = [[half, half, -half, -half], [half, -half, half, -half], [half, -half, -half, half]]
def proj(s, M=B):
    return tuple(sum(Fr(r[i]) * Fr(s[i]) for i in range(4)) for r in M)
def lattice_basis(vectors):
    # 有理向量集的整系数张成：乘 2 化整后取 Hermite 标准形
    M = sp.Matrix([[int(2 * c) for c in v] for v in vectors])
    from sympy.matrices.normalforms import hermite_normal_form
    H = hermite_normal_form(M.T).T
    rows = [tuple(H.row(i)) for i in range(H.rows) if any(H.row(i))]
    return sorted(rows)
def is_bcc(v):
    t = [2 * c for c in v]
    return all(x.denominator == 1 for x in t) and len({int(x) % 2 for x in t}) == 1
bcc_gen = [(half, half, half), (half, -half, -half), (-half, half, -half)]
sc_gen = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
ref_bcc, ref_sc = lattice_basis(bcc_gen), lattice_basis(sc_gen)

A8 = [tuple((sg if j == i else 0) for j in range(4)) for i in range(4) for sg in (1, -1)]
A80 = [s for s in itertools.product((-1, 0, 1), repeat=4) if any(s)]
g1 = lattice_basis([proj(s) for s in A8]) == ref_bcc and lattice_basis([proj(s) for s in A80]) == ref_bcc
print("G1", "PASS" if g1 else "FAIL", "· 两种 4D 步集的投影都生成 BCC")
ax6 = [s for s in itertools.product((-1, 0, 1), repeat=3) if sum(map(abs, s)) == 1]
n26 = [s for s in itertools.product((-1, 0, 1), repeat=3) if any(s)]
print("G2", "PASS" if lattice_basis(ax6) == ref_sc and lattice_basis(n26) == ref_sc else "FAIL", "· 轴向 6 步与 26 邻都生成 SC")

H24 = A8 + [tuple(half * c for c in s) for s in itertools.product((1, -1), repeat=4)]
shadow = {proj(s) for s in H24}
# BCC 的配位壳：枚举小范围格点按长² 排
pts = [tuple(Fr(a, 2) for a in t) for t in itertools.product(range(-4, 5), repeat=3)]
pts = [p for p in pts if is_bcc(p) and any(p)]
by_len = {}
for p in pts:
    by_len.setdefault(sum(c * c for c in p), []).append(p)
lens = sorted(by_len)
shell1, shell2 = set(by_len[lens[0]]), set(by_len[lens[1]])
g3 = shadow == {(Fr(0),) * 3} | shell1 | shell2
print("G3", "PASS" if g3 else "FAIL", f"· 壳长² {lens[0]}（{len(shell1)} 个）· {lens[1]}（{len(shell2)} 个）")
V14 = {tuple(2 * c for c in p) for p in shell1 | shell2}
img = {proj(s) for s in A80}
# 凸包顶点：像集中不落在其余点凸包内者；用支撑函数判——顶点 ⟺ 存在方向使其为唯一最大
import numpy as np
P = np.array([[float(c) for c in p] for p in img])
rng = np.random.default_rng(0); verts = set()
for u in rng.normal(size=(40000, 3)):
    verts.add(tuple(Fr(x).limit_denominator(4) for x in P[np.argmax(P @ u)]))
print("G4", "PASS" if verts == V14 else "FAIL", f"· 凸包顶点 {len(verts)} 个 = 2×(第一壳 ∪ 第二壳): {verts == V14}")

# 证伪臂：换投影方向 (1,1,1,0)。判据 = 像格的最短向量个数（BCC 为 8）
def min_vectors(Bmat):
    gens = [np.array(Bmat, float) @ np.eye(4)[i] for i in range(4)]
    best = {}
    for c in itertools.product(range(-2, 3), repeat=4):
        v = sum(ci * g for ci, g in zip(c, gens)); L = round(float(v @ v), 9)
        if L > 1e-9:
            best.setdefault(L, set()).add(tuple(np.round(v, 6)))
    L0 = min(best); return L0, len(best[L0])
good = min_vectors([[float(c) for c in r] for r in B])
Bbad = [[0, 0, 0, 1], [2 ** -0.5, -2 ** -0.5, 0, 0], [6 ** -0.5, 6 ** -0.5, -2 * 6 ** -0.5, 0]]   # (1,1,1,0) 垂面的正交归一基
bad = min_vectors(Bbad)
print(f"对照：沿 𝟙 投，最短向量长² {good[0]}、{good[1]} 个（BCC 为 3/4、8 个）:", "PASS" if good == (0.75, 8) else "FAIL")
print(f"证伪臂：沿 (1,1,1,0) 投，最短向量长² {bad[0]}、{bad[1]} 个 ⟹", "非 BCC（预期）" if bad[1] != 8 else "仍为 8 个（不该）")
