"""
is_the_stabilising_c3_the_galois_of_f8.py

算什么：号 3:1、ν＝0 的 8 个 4-份并，稳定 U 的线性 3 阶元限制到落单拷贝 T，以 T 的域标号（𝔽₈^* 元，loc_B 的自变量）读，
        是否恰为 x↦x² 或 x↦x⁴（Gal(𝔽₈/𝔽₂)），不经任意图同构。
辖域：面集与标号同 `is_the_class_intersection_a_sphere_with_eight_holes.py`；线性元取 O_h 带号置换。全量。
预注册：16 个 3 阶元全为 x↦x² 或 x↦x⁴。FAIL 格：出现「其他」（含带平移者）。
"""
import io, itertools, contextlib, runpy
from collections import Counter
BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
g0 = runpy.run_path(BASE + "is_the_class_intersection_a_sphere_with_eight_holes.py")
src = io.open(g0["SRC"], encoding="utf-8").read(); h = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src[:src.index("for k in range(2, 9):")], g0["SRC"], "exec"), h)
FACES_OF, LOC, ns = h["FACES_OF"], h["LOC"], h["ns"]
f8mul = ns["f8mul"]; lab = ns["lab"]
AX = [(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]
Z0 = next(x for x in range(8) if lab[x] == (0,0,0))
sg = {}
for b in range(8):
    d = ns["loc_B"](b, Z0)[1:]
    for i,t in enumerate(AX):
        if d == t: sg[b]=(i,1)
        if tuple(-x for x in d) == t: sg[b]=(i,-1)
lin = [(p,s) for p in itertools.permutations(range(3)) for s in itertools.product((1,-1),repeat=3)]
act = lambda g,p: tuple(g[1][i]*p[g[0][i]] for i in range(3))
sq = lambda x: f8mul(x,x)
res = Counter()
for S in itertools.combinations(range(8),4):
    sc = Counter(sg[x][1] for x in S)
    if sorted(sc.values()) != [1,3]: continue
    ax = Counter(sg[x][0] for x in S)
    if any(v==2 for v in ax.values()): continue
    lone = next(x for x in S if sc[sg[x][1]]==1)
    FS = {frozenset(f) for x in S for f in FACES_OF[x]}
    inv = {LOC[lone][x]: x for x in range(1,8)}   # 位置 -> 𝔽₈ 元
    for g in lin:
        if {frozenset(act(g,p) for p in f) for f in FS} != FS: continue
        perm = {x: inv[act(g, LOC[lone][x])] for x in range(1,8)}
        if all(perm[x]==x for x in perm): continue
        kind = "x↦x²" if all(perm[x]==sq(x) for x in perm) else ("x↦x⁴" if all(perm[x]==sq(sq(x)) for x in perm) else "其他")
        res[(lone, kind)] += 1
print(res)
print("总:", Counter(k for _,k in res))
ok = set(k for _,k in res) <= {"x↦x²","x↦x⁴"} and sum(res.values()) == 16
print("总判 :", "PASS" if ok else "FAIL")
