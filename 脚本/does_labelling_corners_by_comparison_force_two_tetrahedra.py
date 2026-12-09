"""角也按对照标号：8 个卦限三角形的角只用「差」命名，缝合是否被唯一定成两个四面体（k＝2）？

问句来源：v642 W² 决定书 D1（`closure/W²_v641/decisions_seed.md`「射线不分歧」条）。
前一支 `do_comparison_only_gluings_of_the_eight_octants_ever_branch.py` 只要求缝合向量平移不变（σ, v, t），
预注册 [2]「不分歧」FAIL：1428/3332 分歧，端点方向 t 是 v 之外多出的数据。事后候选（当时未预注册）：
角也按对照标号。本脚本是那条候选的独立预注册检验（v642 午）。

记号：面 a ∈ 𝔽₂³；角 c ∈ {0,1,2}。对照标号 ＝ 有序三元 W＝(w₀,w₁,w₂)，wᵢ ∈ 𝔽₂³ 两两不同；
面 a 的角 c 是顶点 a⊕w_c（「a 比 a⊕w_c，差 w_c」）。顶点 ＝ 标号；两面共边 ⟺ 共两个标号。缝合不另给数据。
不排除 w＝0：顶点名与面名是两套名字，全局平移 u（W ↦ W⊕u）只是改名，「w ≠ 0」不是平移不变的条件。

手算（先写；脚本不读它）：标号 x 被面 a 用 ⟺ a ∈ x⊕W ⟹ 每个标号恰 3 面 ⟹ V＝8、n＝3
  ⚠ 这一条是计数（24 角 ／ 8 名），不是检验；它把「对照标号」翻成「顶点名与面名同一个群 ⟹ V＝F」。
  边 {x,y} 有 x⊕y＝wᵢ⊕wⱼ，含它的面恰 x⊕wᵢ、x⊕wⱼ 两个 ⟹ 闭曲面，无需端点方向数据；
  诱导缝合 σ＝id，v_k＝wᵢ⊕wⱼ，v₀⊕v₁⊕v₂＝0 ⟹ {v} 是一条 Fano 线 ⟹ 分支数 ＝ [𝔽₂³ : span v]＝2。
  面陪集 ＝ 顶点陪集 ⟺ w₀ ∈ span{v} ⟺ 0 ∈ W 或 w₀⊕w₁⊕w₂＝0 ⟹ 有序计数 126＋42＝168 相同、168 相异。

预注册（先写 FAIL 格）：
  [1] 全部 336 个有序对照标号都闭：每条边恰在 2 面，每个顶点 link 为单圈
  [2] 全部 V＝8 · E＝12 · 顶点度全为 3 · χ＝4 · 分支 2 · 每支 4 面 4 顶点（四面体）⟹ k＝12/n−2＝2
  [3] 诱导缝合与面无关（平移不变）且 σ＝id、t＝(1,1,1)、{v} 为 Fano 线；不同的 v 三元恰 42 个，每个 8 个标号
  [4] 这 42 个诱导缝合 ＝ 前一支穷举里「分支 2 · 顶点度全为 3」的全部（前一支读数 42 个）
  [5] 面陪集与顶点陪集「相同」168、「相异」168 ⟹ v642 夜 [6]「每个卦限一层作面、另一层作顶点」依 W 而定，
      是标号约定，非内禀
  校准 [C]：本脚本另写的 (σ,v,t) 穷举复现前一支读数：合法 3332 · 流形 3332 · 分歧 1428 · 「分支 2 · 度 3」42
  证伪臂：
  [F1] 绝对标号（角 c 的顶点 ＝ 轴点 (c, a_c)）⟹ 八面体：V＝6 · 度 4 · 分支 1 · k＝1（闸能给出非 k＝2）
  [F2] 随机标号（每面三角各取 𝔽₂³ 中互异三点，不要求平移不变；固定种子 20000 例）⟹ 预期出现
      非闭（某边不在恰 2 面）与度不全等；若 0 例，[1][2] 判别力不足，结论作废
辖域：𝔽₂³ 八卦限、三角形面、角的标号取自 𝔽₂³（与面同一个群），「对照」只形式化为平移不变标号。
  主张只量化到这一形式化：别的「对照」形式化（标号取自别的集合、非平移不变的相对读法）不在搜索空间。
"""
import itertools
import random
from collections import Counter

G = list(itertools.product((0, 1), repeat=3))
ZERO = (0, 0, 0)
xor = lambda a, b: tuple(x ^ y for x, y in zip(a, b))
EDGE_ENDS = {k: tuple(c for c in range(3) if c != k) for k in range(3)}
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


# ── 标号 → 复形 ──
def complex_from_labels(lab):
    """lab: (face, corner) -> 顶点标号。两面共边 ⟺ 共两个标号。"""
    faces = {a: tuple(lab[(a, c)] for c in range(3)) for a in G}
    if any(len(set(f)) < 3 for f in faces.values()):
        return None
    edge_faces = {}
    for a, f in faces.items():
        for i, j in ((0, 1), (0, 2), (1, 2)):
            edge_faces.setdefault(frozenset((f[i], f[j])), []).append(a)
    closed = all(len(v) == 2 for v in edge_faces.values())
    verts = {}
    for a, f in faces.items():
        for x in f:
            verts.setdefault(x, []).append(a)
    degs = tuple(sorted(len(v) for v in verts.values()))
    links_single = None
    if closed:
        links_single = True
        for x, fs in verts.items():
            pairs = []
            for a in fs:
                for y in faces[a]:
                    if y != x:
                        pairs += [(a, b) for b in edge_faces[frozenset((x, y))] if b != a]
            if len(components(fs, pairs)) != 1:
                links_single = False
                break
    fcomps = components(G, [(fs[0], b) for fs in edge_faces.values() for b in fs[1:]])
    shapes = tuple(sorted((len(c), len({x for a in c for x in faces[a]})) for c in fcomps))
    V, E = len(verts), len(edge_faces)
    return dict(closed=closed, links_single=links_single, V=V, E=E, chi=V - E + 8, degs=degs,
                ncomp=len(fcomps), shapes=shapes, faces=faces, edge_faces=edge_faces, fcomps=fcomps)


def induced_gluing(cx):
    """从标号复形读出 (σ, v, t)，约定同前一支：面 a 的边 k（端点 EDGE_ENDS[k] 升序）缝面 b 的边 σ(k)，
    t＝0 ⟺ 小端对小端。若随面而变 ⟹ 返回 None（非平移不变）。"""
    out = None
    for a in G:
        f = cx["faces"][a]
        row = []
        for k in range(3):
            i, j = EDGE_ENDS[k]
            (b,) = [x for x in cx["edge_faces"][frozenset((f[i], f[j]))] if x != a]
            g = cx["faces"][b]
            r, s = g.index(f[i]), g.index(f[j])
            k2 = 3 - r - s
            t = 0 if (r, s) == EDGE_ENDS[k2] else 1
            row.append((k2, xor(a, b), t))
        sig = tuple(x[0] for x in row)
        v = tuple(x[1] for x in row)
        t = tuple(x[2] for x in row)
        if out is None:
            out = (sig, v, t)
        elif out != (sig, v, t):
            return None
    return out


# ── [1]–[5] 对照标号穷举 ──
labelings = [W for W in itertools.permutations(G, 3)]
print(f"有序对照标号 {len(labelings)} 个")
res = []
for W in labelings:
    cx = complex_from_labels({(a, c): xor(a, W[c]) for a in G for c in range(3)})
    res.append((W, cx))
check("[1] 全部闭（每边恰 2 面）且每个 link 为单圈",
      all(cx is not None and cx["closed"] and cx["links_single"] for _, cx in res))
check("[2] 全部 V＝8 · E＝12 · 度全 3 · χ＝4 · 两支各 4 面 4 顶点",
      all(cx["V"] == 8 and cx["E"] == 12 and set(cx["degs"]) == {3} and cx["chi"] == 4
          and cx["shapes"] == ((4, 4), (4, 4)) for _, cx in res))
n_vals = {cx["degs"][0] for _, cx in res}
print(f"  顶点度取值 {n_vals} ⟹ k＝12/n−2 ＝ {[12 // n - 2 for n in n_vals]}")

ind = [induced_gluing(cx) for _, cx in res]
fano_line = lambda v: len(set(v)) == 3 and ZERO not in v and xor(xor(v[0], v[1]), v[2]) == ZERO
check("[3] 诱导缝合平移不变 · σ＝id · t＝(1,1,1) · {v} 为 Fano 线",
      all(g is not None and g[0] == (0, 1, 2) and g[2] == (1, 1, 1) and fano_line(g[1]) for g in ind))
cls = Counter(g for g in ind)
check("[3] 不同诱导缝合恰 42 个，每个 8 个标号", len(cls) == 42 and set(cls.values()) == {8})

same = 0
for W, cx in res:
    comp_faces = cx["fcomps"][0]
    comp_verts = {x for a in comp_faces for x in cx["faces"][a]}
    same += comp_faces == comp_verts
print(f"  面陪集 ＝ 顶点陪集：{same} · 相异：{len(res) - same}")
check("[5] 相同 168 · 相异 168", same == 168 and len(res) - same == 168)
ham1 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
cx_h = dict(res)[ham1]
cf = cx_h["fcomps"][0]
print(f"  汉明-1 标号（v642 夜 k＝2 显式构造）：面陪集 {'＝' if cf == {x for a in cf for x in cx_h['faces'][a]} else '≠'} 顶点陪集")


# ── [C] 校准：另写的 (σ,v,t) 穷举 ──
def analyse_gluing(glue):
    corners = [(a, c) for a in G for c in range(3)]
    ident = []
    for (a, k), (b, k2, t) in glue.items():
        p, q = EDGE_ENDS[k]
        r, s = EDGE_ENDS[k2]
        if t:
            r, s = s, r
        ident += [((a, p), (b, r)), ((a, q), (b, s))]
    vclasses = components(corners, ident)
    # link：同一顶点类内，经同一对缝合边相接的两个角相邻；每角恰两条边 ⟹ link 是若干圈，单圈 ⟺ 连通
    manifold = all(len(components(list(C), [(x, y) for x, y in ident if x in C])) == 1 for C in vclasses)
    fcomps = components(G, [(a, b) for (a, _), (b, _, _) in glue.items()])
    degs = tuple(sorted(len(C) for C in vclasses))
    return dict(manifold=manifold, degs=degs, ncomp=len(fcomps), V=len(vclasses))


INVOLUTIONS = [(0, 1, 2), (1, 0, 2), (2, 1, 0), (0, 2, 1)]
nonzero = [v for v in G if v != ZERO]
legal = man = branched = 0
two_tetra = set()
for sig in INVOLUTIONS:
    free = sorted({min(i, sig[i]) for i in range(3)})
    for vs in itertools.product(nonzero, repeat=len(free)):
        vmap = {}
        for i, v in zip(free, vs):
            vmap[i] = vmap[sig[i]] = v
        for ts in itertools.product((0, 1), repeat=len(free)):
            tmap = {}
            for i, t in zip(free, ts):
                tmap[i] = tmap[sig[i]] = t
            glue = {(a, i): (xor(a, vmap[i]), sig[i], tmap[i]) for a in G for i in range(3)}
            legal += 1
            r = analyse_gluing(glue)
            if r["manifold"]:
                man += 1
                if len(set(r["degs"])) > 1:
                    branched += 1
                elif r["ncomp"] == 2 and r["degs"][0] == 3:
                    two_tetra.add((sig, tuple(vmap[i] for i in range(3)), tuple(tmap[i] for i in range(3))))
print(f"\n[C] 另写 (σ,v,t) 穷举：合法 {legal} · 流形 {man} · 分歧 {branched} · 「分支 2 · 度 3」{len(two_tetra)}")
check("[C] 复现前一支 3332 · 3332 · 1428 · 42", (legal, man, branched, len(two_tetra)) == (3332, 3332, 1428, 42))
check("[4] 对照标号诱导的 42 个 ＝ 「分支 2 · 度 3」全部", set(cls) == two_tetra)

# ── 证伪臂 ──
print("\n== [F1] 绝对标号 ==")
cx_abs = complex_from_labels({(a, c): ("轴", c, a[c]) for a in G for c in range(3)})
k_abs = 12 // cx_abs["degs"][0] - 2 if len(set(cx_abs["degs"])) == 1 else None
print(f"  V={cx_abs['V']} · 度 {set(cx_abs['degs'])} · 分支 {cx_abs['ncomp']} · χ={cx_abs['chi']} · k={k_abs}")
check("[F1] 绝对标号给出八面体 k＝1（闸能给出非 k＝2）",
      cx_abs["closed"] and cx_abs["links_single"] and cx_abs["V"] == 6 and set(cx_abs["degs"]) == {4}
      and cx_abs["ncomp"] == 1 and k_abs == 1)

print("\n== [F2] 随机标号（不平移不变）==")
rng = random.Random(20000)
not_closed = uneven = 0
for _ in range(20000):
    lab = {}
    for a in G:
        for c, x in enumerate(rng.sample(G, 3)):
            lab[(a, c)] = x
    cx = complex_from_labels(lab)
    if not cx["closed"]:
        not_closed += 1
    if len(set(cx["degs"])) > 1:
        uneven += 1
print(f"  20000 例：非闭 {not_closed} · 度不全等 {uneven}")
check("[F2] 闸能开火：随机标号出现非闭", not_closed > 0)
check("[F2] 闸能开火：随机标号出现度不全等", uneven > 0)

print("\n" + ("全部通过" if not fails else f"FAIL {len(fails)} 项：{fails}"))
