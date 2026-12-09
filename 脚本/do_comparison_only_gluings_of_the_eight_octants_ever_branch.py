"""8 个卦限三角形只按「对照」缝合（平移不变：面 a 的第 i 条边缝到面 a⊕vᵢ），会不会在 link 顶点上分歧？

问句来源：v642 W² 决定书 D1。排除表里 k＝3 被「link 顶点不分歧」排掉；问：分歧为什么不许——
「实际上并没有分歧，只不过把虚拟的可能性纳入了？」
读法：「只做对照」＝ 缝合数据只依赖差 a⊕c（对 𝔽₂³ 平移不变）。若在此类缝合里分歧从不出现、k 只取 2 的幂，
则 k＝3 的亏格 2 锥曲面需要「对照以外」的缝合数据（虚拟可能性），不必另立「不许分歧」前提。

记号：面 a ∈ 𝔽₂³；角 c ∈ {0,1,2}（角 c 在第 c 根轴上）；边 i 对着角 i、连两角 j<k（＝ 跨第 i 个坐标面 ＝ 翻第 i 位）。
平移不变缝合 ＝ (σ, v, t)：σ 为 {0,1,2} 上对合，vᵢ ∈ 𝔽₂³∖{0}（「a 比 b」要两个不同的东西）且 v_{σ(i)}＝vᵢ，
tᵢ ∈ {0,1} 端点直连／交叉且 t_{σ(i)}＝tᵢ。面 a 的边 i 缝面 a⊕vᵢ 的边 σ(i)。

预注册（先写 FAIL 格）：
  [1] 全部平移不变缝合中，分支数恒为 2 的幂且 ＝ [𝔽₂³ : span{vᵢ}]
  [2] 凡顶点 link 为单圈（流形）者，顶点度全等（不分歧）；度只取 4、3、2，对应 k_面积 ＝ 12/n − 2 ＝ 1、2、4
  [3] 无一缝合给出 k_面积 ＝ 3，亦无一连通亏格 2
  [4] 汉明三型（d＝1,2,3：σ＝id，vᵢ＝eᵢ／vᵢ＝111⊕eᵢ／vᵢ＝111）在其中，且分别落在 n＝4、3、2
  证伪臂（闸能不能开火）：
  [F] 不要求平移不变：24 个边侧的随机完美配对 ＋ 随机端点方向（固定种子 20000 例）⟹ 预期出现「流形但度不全等」（分歧）
      与非 2 的幂分支数；若 0 例，则 [2][3] 的判别力不足，结论作废
辖域：𝔽₂³ 八卦限、等边三角形、缝合只在边上；v＝0（面与自身缝）不纳入。
"""
import itertools
import random
from collections import Counter

OCT = list(itertools.product((0, 1), repeat=3))
IDX = {a: n for n, a in enumerate(OCT)}
xor = lambda a, b: tuple(x ^ y for x, y in zip(a, b))
EDGE_ENDS = {i: tuple(c for c in range(3) if c != i) for i in range(3)}
INVOLUTIONS = [(0, 1, 2), (1, 0, 2), (2, 1, 0), (0, 2, 1)]
fails = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def f(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def u(self, a, b):
        self.p[self.f(a)] = self.f(b)


def analyse(glue):
    """glue: dict (face_idx, edge) -> (face_idx', edge', twist)，须为对合。返回分类。"""
    for key, (b, j, t) in glue.items():
        if glue.get((b, j)) != (key[0], key[1], t):
            return None
    corner = lambda f, c: 3 * f + c
    uf = UF(24)
    fuf = UF(8)
    for (a, i), (b, j, t) in glue.items():
        (p, q), (r, s) = EDGE_ENDS[i], EDGE_ENDS[j]
        if t:
            r, s = s, r
        uf.u(corner(a, p), corner(b, r))
        uf.u(corner(a, q), corner(b, s))
        fuf.u(a, b)
    classes = {}
    for f in range(8):
        for c in range(3):
            classes.setdefault(uf.f(corner(f, c)), []).append((f, c))
    # 顶点 link：同一顶点类里的角，经「共享一条含该顶点的缝合边」相邻
    manifold = True
    for cls in classes.values():
        members = set(cls)
        adj = {m: set() for m in members}
        for (a, i), (b, j, t) in glue.items():
            (p, q), (r, s) = EDGE_ENDS[i], EDGE_ENDS[j]
            if t:
                r, s = s, r
            for x, y in ((p, r), (q, s)):
                if (a, x) in members and (b, y) in members:
                    adj[(a, x)].add((b, y))
                    adj[(b, y)].add((a, x))
        # 流形：每个角在 link 里度 2（两条边各缝一侧）且 link 连通成单圈
        if any(len(v) != 2 for v in adj.values()) and len(members) > 2:
            manifold = False
            break
        start = next(iter(members))
        seen, stack = {start}, [start]
        while stack:
            u = stack.pop()
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        if seen != members:
            manifold = False
            break
    comps = len({fuf.f(f) for f in range(8)})
    V = len(classes)
    chi = V - 12 + 8
    degs = sorted(len(c) for c in classes.values())
    return dict(comps=comps, V=V, chi=chi, degs=tuple(degs), manifold=manifold)


def span_index(vs):
    span = {(0, 0, 0)}
    for v in vs:
        span |= {xor(x, v) for x in span}
    return 8 // len(span)


# ── 平移不变缝合穷举 ──
results = []
nonzero = [v for v in OCT if any(v)]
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
            glue = {(IDX[a], i): (IDX[xor(a, vmap[i])], sig[i], tmap[i]) for a in OCT for i in range(3)}
            r = analyse(glue)
            if r is None:
                continue
            r.update(sig=sig, v=tuple(vmap[i] for i in range(3)), t=tuple(tmap[i] for i in range(3)),
                     index=span_index(vmap.values()))
            results.append(r)

print(f"平移不变缝合（合法对合）共 {len(results)} 个")
check("[1] 分支数恒 ＝ [𝔽₂³ : span v] 且为 2 的幂",
      all(r["comps"] == r["index"] and r["comps"] in (1, 2, 4, 8) for r in results))
man = [r for r in results if r["manifold"]]
branched = [r for r in man if len(set(r["degs"])) > 1]
smooth = [r for r in man if len(set(r["degs"])) == 1]
print(f"其中流形 {len(man)} 个：顶点度全等 {len(smooth)} · 度不全等（分歧）{len(branched)} · 非流形 {len(results) - len(man)}")
tally = Counter((r["comps"], r["degs"][0], r["chi"]) for r in smooth)
for (k, n, chi), cnt in sorted(tally.items()):
    print(f"  分支 {k} · 顶点度 n={n} · χ={chi} · k_面积=12/n−2={12 // n - 2 if 12 % n == 0 else f'12/{n}−2'} : {cnt} 个")
check("[2] 流形者顶点度全等（不分歧）", len(branched) == 0)
check("[2] 度只取 4,3,2", {r["degs"][0] for r in smooth} <= {4, 3, 2})
check("[2] k_面积 与分支数一致（每支为球面）", all(12 // r["degs"][0] - 2 == r["comps"] and r["chi"] == 2 * r["comps"] for r in smooth))
check("[3] 无 k_面积＝3、无连通亏格 2",
      all(not (12 % r["degs"][0] == 0 and 12 // r["degs"][0] - 2 == 3) for r in smooth)
      and not any(r["comps"] == 1 and r["chi"] == -2 for r in man))
e = [(0, 0, 1), (0, 1, 0), (1, 0, 0)]
e = {0: (1, 0, 0), 1: (0, 1, 0), 2: (0, 0, 1)}
ham_types = {1: tuple(e[i] for i in range(3)), 2: tuple(xor((1, 1, 1), e[i]) for i in range(3)), 3: ((1, 1, 1),) * 3}
for d, vv in ham_types.items():
    hits = [r for r in smooth if r["sig"] == (0, 1, 2) and r["v"] == vv]
    ns = {r["degs"][0] for r in hits}
    print(f"  汉明 d={d}：命中 {len(hits)} 个（端点方向不同的变体），顶点度 {ns}")
    check(f"[4] 汉明 d={d} 在列且 n={ {1: 4, 2: 3, 3: 2}[d] }", {1: 4, 2: 3, 3: 2}[d] in ns)

# ── 证伪臂：不要求平移不变 ──
print("\n== [F] 随机缝合（不平移不变）==")
rng = random.Random(20000)
sides = [(f, i) for f in range(8) for i in range(3)]
rand_branched = rand_nonpow2 = rand_man = 0
rand_k3 = 0
for _ in range(20000):
    order = sides[:]
    rng.shuffle(order)
    glue = {}
    ok = True
    for x, y in zip(order[0::2], order[1::2]):
        if x[0] == y[0] and x[1] == y[1]:
            ok = False
            break
        t = rng.randint(0, 1)
        glue[x] = (y[0], y[1], t)
        glue[y] = (x[0], x[1], t)
    if not ok:
        continue
    r = analyse(glue)
    if r is None:
        continue
    if r["comps"] not in (1, 2, 4, 8):
        rand_nonpow2 += 1
    if r["manifold"]:
        rand_man += 1
        if len(set(r["degs"])) > 1:
            rand_branched += 1
        if r["comps"] == 1 and r["chi"] == -2:
            rand_k3 += 1
print(f"随机 20000 例：流形 {rand_man} · 其中分歧（度不全等）{rand_branched} · 分支数非 2 的幂 {rand_nonpow2} · 连通亏格 2 {rand_k3}")
check("[F] 闸能开火：随机缝合出现分歧", rand_branched > 0)
check("[F] 闸能开火：随机缝合出现非 2 的幂分支数", rand_nonpow2 > 0)

print("\n" + ("全部通过" if not fails else f"FAIL {len(fails)} 项：{fails}"))
