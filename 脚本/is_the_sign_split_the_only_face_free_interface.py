"""
is_the_sign_split_the_only_face_free_interface.py

算什么：W³ 8 份拷贝的全部 4＋4 分法（35 种）逐个读 Mayer–Vietoris 交 I 的 (V, E, F)、H₁(I)、两半 b₂ 之和。
        检验 `W³ ⟦锚:跨类七即八面体骨架⟧` 的 ε 劈分（按拷贝在体对角轴 tᵢ 上的号，即 ℤ⁴ 核线 ε）是否为唯一给出无面交界的分法。
辖域：4＋4 分法全量 35 种；面集同 `is_the_class_intersection_a_sphere_with_eight_holes.py`；𝔽₂。
预注册（运行前写）：ε 劈分是唯一一种 I 无面且 H₁(I) ＝ 7 的分法。FAIL 格：另有分法 I 无面且 H₁(I) ＝ 7。
读数（照报）：各类分法的 I 规模、H₁(I)、b₂(A)＋b₂(B)。
"""
import runpy, io, contextlib, itertools
from collections import Counter
B = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
g = runpy.run_path(B + "is_the_class_intersection_a_sphere_with_eight_holes.py")
s = io.open(g["SRC"], encoding="utf-8").read(); h = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(s[:s.index("for k in range(2, 9):")], g["SRC"], "exec"), h)
FACES_OF, lab = h["FACES_OF"], h["ns"]["lab"]
AX = [(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]
Z0 = next(x for x in range(8) if lab[x]==(0,0,0)); ax = {}
for b in range(8):
    d = h["ns"]["loc_B"](b, Z0)[1:]
    for i,t in enumerate(AX):
        if d==t: ax[b]=(i,1)
        if tuple(-x for x in d)==t: ax[b]=(i,-1)
Cx, rank = g["Cx"], g["rank"]
LOG = []
rows = []
for A in itertools.combinations(range(8), 4):
    if 0 not in A: continue
    Bc = tuple(b for b in range(8) if b not in A)
    P = Cx(set().union(*(FACES_OF[b] for b in A))); M = Cx(set().union(*(FACES_OF[b] for b in Bc)))
    F = set(P.F)&set(M.F); E = sorted(set(P.E)&set(M.E)); V = sorted(set(P.V)&set(M.V))
    ei = {e:i for i,e in enumerate(E)}; vi = {v:i for i,v in enumerate(V)}
    r1 = rank([(1<<vi[a])|(1<<vi[b]) for a,b in E])
    r2 = rank([sum(1<<ei[tuple(sorted(e))] for e in itertools.combinations(f,2)) for f in F])
    b1 = len(E)-r1-r2
    zP, zM = P.betti()[2], M.betti()[2]
    kind = "ε 劈分" if len({ax[b][1] for b in A})==1 else ("轴对劈分" if len({ax[b][0] for b in A})==2 and all(sum(1 for c in A if ax[c][0]==ax[b][0])==2 for b in A) else "混合")
    rows.append((kind, len(V), len(E), len(F), b1, zP+zM, 29-(zP+zM)+0))
c = Counter(rows)
for k,n in sorted(c.items()):
    LOG.append(f"×{n:2d} {k[0]}：I 的 V{k[1]} E{k[2]} F{k[3]} · H₁(I) {k[4]} · b₂(A)+b₂(B) {k[5]}")
LOG.append(f"共 {len(rows)} 种分法")
uniq = [k for k in c if k[3] == 0 and k[4] == 7]
ok = len(uniq) == 1 and uniq[0][0] == "ε 劈分" and c[uniq[0]] == 1
LOG.append(f"预注册 ε 劈分唯一无面且 H₁＝7 —— {'PASS' if ok else 'FAIL'}")
print("\n".join(LOG))
io.open(B + "is_the_sign_split_the_only_face_free_interface_results.txt", "w", encoding="utf-8").write("\n".join(LOG) + "\n")
