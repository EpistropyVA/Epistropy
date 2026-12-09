"""I8: 阶 6 残留群的两个提升。一次性件。
在 O_h(48) 里穷举：
  A = 七点集合(正卦限坐标)的集合稳定子
  B = O(det=+1) 内体对角线 ±(1,1,1) 的稳定子
比较：det 谱 · 在 ±e_i 六邻居上的轨道 · 在七个 F2 标号(按支集，忽略符号)上诱导的置换群
"""
from itertools import permutations, product
from fractions import Fraction as Fr

def mats():
    for p in permutations(range(3)):
        for s in product((1, -1), repeat=3):
            yield tuple(tuple(s[i] if p[i] == j else 0 for j in range(3)) for i in range(3))

def act(m, v):
    return tuple(sum(m[i][j] * v[j] for j in range(3)) for i in range(3))

def det(m):
    a, b, c = m
    return (a[0]*(b[1]*c[2]-b[2]*c[1]) - a[1]*(b[0]*c[2]-b[2]*c[0]) + a[2]*(b[0]*c[1]-b[1]*c[0]))

h, t = Fr(1, 2), Fr(2, 5)  # t 取泛型值，避开 1/3 与 1/2
pts = [(1,0,0),(0,1,0),(0,0,1),(0,h,h),(h,0,h),(h,h,0),(t,t,t)]
label = lambda v: tuple(1 if x != 0 else 0 for x in v)
labels = [label(p) for p in pts]
assert len(set(labels)) == 7

G = list(mats()); assert len(G) == 48
A = [m for m in G if {act(m, p) for p in pts} == set(pts)]
B = [m for m in G if det(m) == 1 and act(m, (1,1,1)) in ((1,1,1), (-1,-1,-1))]

def orbits(H, X):
    X = set(X); out = []
    while X:
        x = X.pop(); o = {act(m, x) for m in H}; X -= o; out.append(len(o))
    return sorted(out)

nbrs = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]
def perm7(m):  # 忽略符号后在七标号上的置换；不保集合则 None
    try:
        return tuple(labels.index(label(act(m, p))) for p in pts)
    except ValueError:
        return None

for name, H in (("A 七点集合稳定子", A), ("B O内体对角稳定子", B)):
    print(name, "| 阶", len(H), "| det 谱", sorted(det(m) for m in H),
          "| 六邻居轨道", orbits(H, nbrs),
          "| 逐点保七点集", all({act(m, p) for p in pts} == set(pts) for m in H))
PA, PB = {perm7(m) for m in A}, {perm7(m) for m in B}
print("A∩B 阶", len(set(A) & set(B)))
print("七标号上诱导的置换群相同:", PA == PB, "| 阶", len(PA), len(PB))
print("B = {det(g)·g : g∈A}:", {tuple(tuple(det(m)*x for x in r) for r in m) for m in A} == set(B))
# 证伪格：若两提升在六邻居上轨道相同，或标号层诱导群不同，则下面 FAIL
assert orbits(A, nbrs) == [3, 3] and orbits(B, nbrs) == [6]
assert PA == PB and len(PA) == 6
print("PASS")
