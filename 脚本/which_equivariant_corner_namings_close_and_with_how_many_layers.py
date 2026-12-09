"""等变命名全搜：8 个卦限三角形的角按任一平移等变规则命名，哪些闭成曲面、各几层 k？

问句来源：v642 W² 决定书 D1（`closure/W²_v641/decisions_seed.md`「### D1 · v642 午」第 3 条 ⚠ 搜索空间）。
前一支 `does_labelling_corners_by_comparison_force_two_tetrahedra.py` 只搜了「顶点集 ＝ 正则 torsor」一族
（对照标号，336 个，全为两个四面体 k＝2）。本支把搜索空间扩到全部平移等变命名。

记号：面 a ∈ 𝔽₂³；角 c ∈ {0,1,2}。等变命名 ＝ 把三个角分进若干「拷贝」（同一拷贝的角共用一个商集），
每个拷贝取子群 H ≤ 𝔽₂³，角 c 给偏移 w_c；面 a 的角 c ＝ 该拷贝里的陪集 a⊕w_c＋H。
  b ＝ log₂|𝔽₂³/H| ＝ 顶点读数保留的位数：b＝3（H 平凡）＝ 完整的差 ＝ 对照；b＝1 ＝ 一个线性读数的值（轴读）。
  两面共边 ⟺ 共两个顶点名（复形由命名定，无另给的缝合数据；因此无重边）。
搜索空间：5 种拷贝划分 × 每拷贝 16 个子群 × 每角全部偏移，共 165033 个命名（退化三角另计）。

手算（先写，脚本不读它）：
  顶点度 ＝ |H|·m（m ＝ 共用该拷贝的角数）⟹ 光滑时 n ＝ 2^{3−b}·m。
  ⚠ 计数强制，不是检验：8 面、无重边 ⟹ 光滑只可能 n∈{2,3,4}（n≥6 时 V＝24/n≤4，C(V,2)＜12）⟹ k＝12/n−2 ∈ {4,2,1}；
     且 n＝3 ⟹ |H|·m＝3 ⟹ H 平凡、三角共一份拷贝。
  k＝1：三角各一份、各记 1 位（|H_c|＝4），读数 f_c（H_c 的零化子）线性无关 ⟹ 面 a ↦ (f₀,f₁,f₂)(a) 两两不同 ⟹ 八面体；
     有序 (H₀,H₁,H₂) ＝ 对偶空间的有序基 ＝ |GL(3,2)| ＝ 168，偏移 2³ ⟹ 1344。
  k＝4：三角各一份、各记 2 位（|H_c|＝2）；面 a 与 a⊕h 共三顶点 ⟺ h ∈ ∩H_c ⟹ 须 H₀＝H₁＝H₂（7 种），偏移 4³ ⟹ 448。

预注册（先写 FAIL 格）：
  [1] 校准：H 平凡且三角共一份拷贝 ⟹ 336 个，全为两个四面体（复现前一支）
  [2] 每个闭合命名的每个顶点度 ＝ |H|·m（计数恒等式，自检）
  [3] 光滑 k＝2 ⟺ H 平凡且三角共一份拷贝（⚠ 计数强制）
  [4] 光滑 k＝1 ⟺ 三角各一份、|H_c|＝4、三个读数线性无关；有序 (H₀,H₁,H₂) 恰 168 个，命名恰 1344 个
      ——实质预测：「八面体 ⟺ 选一组坐标系」（GL(3,2) 的一个元素）
  [5] 光滑 k＝4 ⟺ 三角各一份、|H_c|＝2、H₀＝H₁＝H₂；H 恰 7 种，命名恰 448 个
  [6] 闭合命名总数 ＝ 336＋1344＋448 ＝ 2128，此外无闭合；闭而分歧（度不全等）0 个 —— 风险最大的一格
  证伪臂：
  [F] 植入一个非等变的闭而分歧复形（一个四面体 ＋ 两个二面体，度 3 与 2 混）⟹ 分类器须报「闭 · 度不全等」；
      报不出 ⟹ [6]「分歧 0」读数无效
辖域：𝔽₂³ 八卦限、三角形面、命名对 𝔽₂³ 平移等变、复形由顶点名定（无重边，Δ-复形不在内；
  前一支 (σ,v,t) 缝合族含重边，如 n＝6 平环面，不在本搜索空间）。
"""
import itertools
from collections import Counter, defaultdict

G = list(itertools.product((0, 1), repeat=3))
ZERO = (0, 0, 0)
xor = lambda a, b: tuple(x ^ y for x, y in zip(a, b))
dot = lambda a, b: (a[0] & b[0]) ^ (a[1] & b[1]) ^ (a[2] & b[2])
fails = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


def components(nodes, pairs):
    adj = {n: set() for n in nodes}
    for x, y in pairs:
        adj[x].add(y)
        adj[y].add(x)
    seen, comps = set(), []
    for n in nodes:
        if n in seen:
            continue
        comp, stack = {n}, [n]
        seen.add(n)
        while stack:
            u = stack.pop()
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    comp.add(w)
                    stack.append(w)
        comps.append(comp)
    return comps


def classify(faces):
    """faces: dict 面 -> 三个顶点名。返回 None（退化）或分类。"""
    if any(len(set(f)) < 3 for f in faces.values()):
        return None
    edge_faces = defaultdict(list)
    for a, f in faces.items():
        for i, j in ((0, 1), (0, 2), (1, 2)):
            edge_faces[frozenset((f[i], f[j]))].append(a)
    closed = all(len(v) == 2 for v in edge_faces.values())
    verts = defaultdict(list)
    for a, f in faces.items():
        for x in f:
            verts[x].append(a)
    degs = {x: len(v) for x, v in verts.items()}
    links_single = None
    if closed:
        links_single = True
        for x, fs in verts.items():
            pairs = [(a, b) for a in fs for y in faces[a] if y != x
                     for b in edge_faces[frozenset((x, y))] if b != a]
            if len(components(fs, pairs)) != 1:
                links_single = False
                break
    ncomp = len(components(list(faces), [(fs[0], b) for fs in edge_faces.values() for b in fs[1:]]))
    V, E = len(verts), len(edge_faces)
    return dict(closed=closed, links_single=links_single, degs=degs, V=V, E=E, chi=V - E + len(faces), ncomp=ncomp)


# 子群 ＝ 含 0 且对 ⊕ 封闭的子集（全部 255 个非空子集里筛）
SUB = []
for mask in range(1, 2 ** 8):
    S = frozenset(G[i] for i in range(8) if mask >> i & 1)
    if ZERO in S and all(xor(x, y) in S for x in S for y in S):
        SUB.append(S)
SUB.sort(key=lambda S: (len(S), sorted(S)))
assert len(SUB) == 16 and Counter(len(S) for S in SUB) == Counter({1: 1, 2: 7, 4: 7, 8: 1})
canon = lambda x, H: min(xor(x, h) for h in H)
OFFS = [sorted({canon(x, H) for x in G}) for H in SUB]
annihilator = lambda H: [f for f in G if f != ZERO and all(dot(f, h) == 0 for h in H)]

PARTITIONS = [((0, 1, 2),), ((0, 1), (2,)), ((0, 2), (1,)), ((1, 2), (0,)), ((0,), (1,), (2,))]
total = degenerate = 0
closed_rows = []
for P in PARTITIONS:
    for hs in itertools.product(range(16), repeat=len(P)):
        copy_of = {}
        for bi, block in enumerate(P):
            for c in block:
                copy_of[c] = (bi, hs[bi])
        for ws in itertools.product(*[OFFS[copy_of[c][1]] for c in range(3)]):
            total += 1
            faces = {a: tuple((copy_of[c][0], copy_of[c][1], canon(xor(a, ws[c]), SUB[copy_of[c][1]]))
                              for c in range(3)) for a in G}
            cx = classify(faces)
            if cx is None:
                degenerate += 1
                continue
            if cx["closed"]:
                m = {c: len(P[copy_of[c][0]]) for c in range(3)}
                closed_rows.append(dict(P=P, hs=hs, ws=ws, cx=cx, faces=faces, m=m,
                                        Hc=tuple(copy_of[c][1] for c in range(3))))
print(f"等变命名共 {total} 个 · 退化（某面三顶点不互异）{degenerate} · 闭合 {len(closed_rows)}")

# [2] 度 ＝ |H|·m
ok2 = True
for r in closed_rows:
    for (bi, hi, _), d in r["cx"]["degs"].items():
        if d != len(SUB[hi]) * len(r["P"][bi]):
            ok2 = False
check("[2] 闭合命名的每个顶点度 ＝ |H|·m", ok2)

smooth = [r for r in closed_rows if r["cx"]["links_single"] and len(set(r["cx"]["degs"].values())) == 1]
branched = [r for r in closed_rows if r not in smooth]
by_k = defaultdict(list)
for r in smooth:
    n = next(iter(r["cx"]["degs"].values()))
    by_k[12 / n - 2].append(r)
print("光滑闭合按 k：", {k: len(v) for k, v in sorted(by_k.items())}, f"· 闭而非光滑 {len(branched)}")
table = Counter((r["P"], tuple(len(SUB[h]) for h in r["Hc"]), r["cx"]["links_single"] and r in smooth) for r in closed_rows)
for (P, hsz, sm), cnt in sorted(table.items(), key=str):
    print(f"  拷贝划分 {P} · |H_c| {hsz} · {'光滑' if sm else '非光滑'} : {cnt}")

# 读数（跑后补的描述行，不改任何判定）：闭而非光滑按型拆开
kinds = Counter()
for r in branched:
    ds = sorted(set(r["cx"]["degs"].values()))
    kinds[("度全等但 link 非单圈（捏点）" if len(ds) == 1 else "度不全等（分歧）"), tuple(ds),
          tuple(len(SUB[h]) for h in r["Hc"]), r["P"]] += 1
print("闭而非光滑拆型：")
for (kind, ds, hsz, P), cnt in sorted(kinds.items(), key=str):
    print(f"  {kind} · 度 {ds} · |H_c| {hsz} · 拷贝 {P} : {cnt}")

# [1] 校准
torsor = [r for r in closed_rows if r["P"] == ((0, 1, 2),) and len(SUB[r["hs"][0]]) == 1]
check("[1] H 平凡共一份 ⟹ 336 个全为两个四面体",
      len(torsor) == 336 and all(r in smooth and r["cx"]["V"] == 8 and r["cx"]["ncomp"] == 2 for r in torsor))
# [3]
check("[3] 光滑 k＝2 ⟺ H 平凡共一份", set(map(id, by_k.get(2.0, []))) == set(map(id, torsor)))
# [4]
k1 = by_k.get(1.0, [])
def independent(Hc):
    fs = [annihilator(SUB[h]) for h in Hc]
    if any(len(f) != 1 for f in fs):
        return False
    f0, f1, f2 = fs[0][0], fs[1][0], fs[2][0]
    span = {ZERO}
    for f in (f0, f1, f2):
        span |= {xor(x, f) for x in span}
    return len(span) == 8
k1_ok = all(r["P"] == ((0,), (1,), (2,)) and all(len(SUB[h]) == 4 for h in r["Hc"]) and independent(r["Hc"]) for r in k1)
k1_frames = {r["Hc"] for r in k1}
print(f"  k＝1：命名 {len(k1)} · 有序 (H₀,H₁,H₂) {len(k1_frames)} · V {sorted({r['cx']['V'] for r in k1})}")
check("[4] 光滑 k＝1 皆为三角各一份、各记 1 位、读数线性无关", k1_ok and len(k1) > 0)
check("[4] 有序坐标系恰 168 ＝ |GL(3,2)|，命名恰 1344", len(k1_frames) == 168 and len(k1) == 1344)
# [5]
k4 = by_k.get(4.0, [])
k4_ok = all(r["P"] == ((0,), (1,), (2,)) and len(SUB[r["Hc"][0]]) == 2 and len(set(r["Hc"])) == 1 for r in k4)
print(f"  k＝4：命名 {len(k4)} · H 种数 {len({r['Hc'][0] for r in k4})}")
check("[5] 光滑 k＝4 皆为三角各一份、|H|＝2 且三 H 相同；7 种、448 个",
      k4_ok and len({r["Hc"][0] for r in k4}) == 7 and len(k4) == 448)
# [6]
check("[6] 闭合总数 2128，闭而非光滑 0", len(closed_rows) == 2128 and len(branched) == 0)

# 证伪臂
print("\n== [F] 植入：一个四面体 ＋ 两个二面体（非等变）==")
plant = {0: ("p", "q", "r"), 1: ("p", "q", "s"), 2: ("p", "r", "s"), 3: ("q", "r", "s"),
         4: ("x", "y", "z"), 5: ("x", "y", "z"), 6: ("u", "v", "w"), 7: ("u", "v", "w")}
cxp = classify(plant)
print(f"  闭 {cxp['closed']} · link 单圈 {cxp['links_single']} · 度 {sorted(set(cxp['degs'].values()))} · 分支 {cxp['ncomp']}")
check("[F] 分类器报「闭 · 度不全等」", cxp["closed"] and len(set(cxp["degs"].values())) > 1)

print("\n" + ("全部通过" if not fails else f"FAIL {len(fails)} 项：{fails}"))
