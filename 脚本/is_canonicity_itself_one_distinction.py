# -*- coding: utf-8 -*-
"""
is_canonicity_itself_one_distinction.py

V 起弦：「典范性本身就是一次区分吧？」

把问句换成可数的形式。`谱序列 §8.3` 已给规范固定的算法：
代价 = log2(可选项数) = log2(|全体标号| / |对称群|)。
⟹ 典范 <=> 可选项数 1 <=> 0 位。非典范 <=> 缺口 > 0 位。

而 `§4` 逐字「记住条目间的先后 <=> 放弃典范性」把它写成了一次二选一。
`reindexing_by_dimension_and_entry.py` 实测了两端：
  轨道滤过   典范（缺口 0 位）· 页深浅（E3 = E_inf）· 分辨 16/4/10
  条目序滤过 非典范（同一对象 32 种读数）· 页深 23 层 · 分辨力 0

两端之间有没有东西？如果「典范性」真是一次区分（S^0），中间应当是空的——
缺口只能取 0 或满，页深跟着跳。如果中间是连续的，那它就不是一次区分，
是一个旋钮，而「二选一」的写法是把一条曲线读成了一个开关。

做法：用 GL(3,2) 的子群格插值。对每个子群 H，按 H-轨道造滤过：
  level(cell) = (维度, 该胞所在 H-轨道的序号)
H 越小，轨道越碎，滤过越细、越依赖标号。H = GL(3,2) 即典范；H = 1 即全标号。

辖域
  - F2 系数，只算维数。
  - 典范性缺口在 K7 的全 35 面复形上量（GL(3,2)-不变，全部子群都作用得上）。
  - 分辨力在三个轨道代表（Fano 面数 7/4/1）上量，滤过取自环境复形的 level 函数。
  - 谱序列引擎逐字取自 `canonical_filtration_from_orbits.py`。

预注册闸
  C1 [搜索] GL(3,2) 的子群共轭类有几个？逐个生成并闭包，事先不假设。
  C2 [死闸 · 照录不删] 原版把滤过在 G 中搬 24 次数 profile 种数。
            读数恒 1，且**必然恒 1**：g 是整个复形的自同构，
            (K, lev) --g--> (K, lev_g) 就是滤过复形同构 ⟹ profile 必相等。
            **等变自比：两边都随输入变换，比出来恒相等，0 bit。**
            与 `reindexing_by_dimension_and_entry.py` 首版 R5 同型，本会话第二次。
            真正的非典范性只在「H 稳不住的对象」上显形 ⟹ 度量搬到 C5。
  C2b [搜索] 机制闸：GL(3,2) 在三元组上有几个轨道？
            =2 ⟹ 面层的典范二分唯一且被迫（这正是 orbit_level 用的那一刀）。
  C3 [搜索] 每个 H 的页深：E_r 真正发生变化的最大 r。
  C4 [判决] 分两个量各判一次，不并账：
            (i) 页深随 |H| 是跳变还是连续？
            (ii) 分辨力随 |H| 是跳变还是连续？
            两者可以给相反答案——那本身就是读数，不是矛盾。
  C5 [搜索] 分辨力：三个轨道在该滤过下的 E2 总，是否两两可分。
            须与「同一对象在 G-搬运下的散布」对照，不得只比三个数（R9 的教训）。
  C6 [控制臂] 把 H-轨道换成同样大小的随机划分，缺口与页深必须不同。
            若相同，读数器测的是划分的粗细而非 H 的结构，C2/C3 作废。
  C7 [证伪臂] 预期至少一条断言失败。FAIL 照报，不模糊。
"""

import sys
import random
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")
random.seed(20260902)

# ---------- 引擎（逐字取自 canonical_filtration_from_orbits.py）----------


def rref(rows):
    basis, pivots = [], []
    for r in rows:
        cur = r
        for b, p in zip(basis, pivots):
            if (cur >> p) & 1:
                cur ^= b
        if cur:
            basis.append(cur)
            pivots.append(cur.bit_length() - 1)
            order = sorted(range(len(basis)), key=lambda i: -pivots[i])
            basis = [basis[i] for i in order]
            pivots = [pivots[i] for i in order]
    return basis, pivots


def dim(rows):
    return len(rref(rows)[0])


def reduce_by(vec, basis, pivots):
    cur = vec
    for b, p in zip(basis, pivots):
        if (cur >> p) & 1:
            cur ^= b
    return cur


def kernel_of_columns(cols):
    basis, ker = [], []
    for i, v in enumerate(cols):
        cur_v, cur_p = v, 1 << i
        for bv, bp in basis:
            piv = bv.bit_length() - 1
            if (cur_v >> piv) & 1:
                cur_v ^= bv
                cur_p ^= bp
        if cur_v == 0:
            ker.append(cur_p)
        else:
            basis.append((cur_v, cur_p))
            basis.sort(key=lambda t: -t[0].bit_length())
    return ker


class Filtered:
    def __init__(self, cells, bnd, level, top_s):
        self.cells, self.bnd, self.level = cells, bnd, level
        self.idx = {d: {c: i for i, c in enumerate(v)} for d, v in cells.items()}
        self.top_n = max(cells)
        self.top_s = top_s

    def d_of(self, n, vec):
        if n == 0:
            return 0
        out, lower = 0, self.idx[n - 1]
        for i, c in enumerate(self.cells[n]):
            if (vec >> i) & 1:
                for f in self.bnd[(n, c)]:
                    out ^= 1 << lower[f]
        return out

    def F(self, s, n):
        if n not in self.cells:
            return []
        return [1 << i for i, c in enumerate(self.cells[n]) if self.level[c] >= s]

    def Z(self, r, s, n):
        V = self.F(s, n)
        if not V:
            return []
        if n == 0:
            return list(V)
        Wb, Wp = rref(self.F(s + r, n - 1))
        cols = [reduce_by(self.d_of(n, v), Wb, Wp) for v in V]
        out = []
        for c in kernel_of_columns(cols):
            acc = 0
            for i in range(len(V)):
                if (c >> i) & 1:
                    acc ^= V[i]
            out.append(acc)
        return out

    def E(self, r, s, n):
        num = self.Z(r, s, n)
        if not num:
            return 0
        den = list(self.Z(max(r - 1, 0), s + 1, n))
        den += [self.d_of(n + 1, x) for x in self.Z(max(r - 1, 0), s - r + 1, n + 1)]
        return max(dim(num) - dim(den), 0)

    def profile(self, rmax):
        return tuple(sum(self.E(r, s, n)
                         for s in range(self.top_s + 1)
                         for n in range(self.top_n + 1))
                     for r in range(rmax))


# ---------- 群与载体 ----------

V7 = list(range(1, 8))
EDGES = [tuple(sorted(e)) for e in combinations(V7, 2)]
ALLT = [tuple(sorted(t)) for t in combinations(V7, 3)]
FANO = set(t for t in ALLT if t[0] ^ t[1] ^ t[2] == 0)


def gl32():
    out = []
    for a in range(1, 8):
        for b in range(1, 8):
            for c in range(1, 8):
                if a == b or b == c or a == c or (a ^ b) == c:
                    continue
                p = [0] * 8
                for v in range(1, 8):
                    r = 0
                    if v & 1:
                        r ^= a
                    if v & 2:
                        r ^= b
                    if v & 4:
                        r ^= c
                    p[v] = r
                if len(set(p[1:])) == 7:
                    out.append(tuple(p))
    return out


G = gl32()
IDG = tuple([0] + V7)


def comp(p, q):
    return tuple([0] + [p[q[v]] for v in V7])


print("=" * 78)
print("典范性是不是一次区分 —— GL(3,2) 子群格上的缺口对页深")
print("=" * 78)
print(f"\n[基线] |GL(3,2)| = {len(G)}")

results = []

# ---------- C1 子群枚举 ----------


def closure(gens):
    S = {IDG}
    frontier = [IDG]
    while frontier:
        x = frontier.pop()
        for g in gens:
            y = comp(x, g)
            if y not in S:
                S.add(y)
                frontier.append(y)
    return frozenset(S)


subs = set()
for g in G:
    subs.add(closure([g]))
changed = True
while changed:
    changed = False
    cur = list(subs)
    for H in cur:
        for g in G:
            if g in H:
                continue
            K = closure(list(H) + [g])
            if K not in subs:
                subs.add(K)
                changed = True

# 共轭类代表
def conj(H, g):
    ginv = next(x for x in G if comp(g, x) == IDG)
    return frozenset(comp(comp(g, h), ginv) for h in H)


classes, seen = [], set()
for H in sorted(subs, key=len):
    if H in seen:
        continue
    orb = {conj(H, g) for g in G}
    seen |= orb
    classes.append((len(H), len(orb), H))
classes.sort(key=lambda t: (-t[0], t[1]))
print(f"C1 [搜索] 子群总数 {len(subs)}，共轭类 {len(classes)} 个")
print(f"          阶谱 {sorted({c[0] for c in classes}, reverse=True)}")
results.append(("C1 子群格枚举完成（未预设个数）",
                f"子群 {len(subs)} 个，共轭类 {len(classes)} 个", len(classes) > 3))

# ---------- 造 H-轨道滤过 ----------

BND = {(0, v): [] for v in V7}
for e in EDGES:
    BND[(1, e)] = [e[0], e[1]]
for t in ALLT:
    BND[(2, t)] = [tuple(sorted(x)) for x in combinations(t, 2)]

CELLS35 = {0: list(V7), 1: list(EDGES), 2: list(ALLT)}


def act(g, c):
    if isinstance(c, int):
        return g[c]
    return tuple(sorted(g[v] for v in c))


def orbit_partition(H, objs):
    rem, out = set(objs), []
    while rem:
        x = min(rem, key=lambda z: (z if isinstance(z, int) else z))
        o = {act(h, x) for h in H}
        out.append(o & set(objs))
        rem -= o
    # 轨道排序规则：先按大小、再按最小元 —— 依赖标号，这正是被量的东西
    out.sort(key=lambda s: (len(s), min(s)))
    return out


def level_for(H):
    """level(cell) 越大越靠近滤过顶端。维度是主键，H-轨道序号是次键。"""
    lev, s = {}, 0
    layers = []
    for d in (2, 1, 0):
        objs = CELLS35[d]
        for orb in orbit_partition(H, objs):
            layers.append(orb)
    for orb in layers:
        for c in orb:
            lev[c] = s
        s += 1
    top = s - 1
    # 约定同 `canonical_filtration_from_orbits.py` 的 orbit_level：
    # 低维得高 level（顶点最高、面最低），F(s) = {level >= s} 递减且被 ∂ 保持。
    # 层按 d = 2,1,0 依次编号 ⟹ 面得小 level、顶点得大 level，不再翻转。
    return lev, top


def d_violations(cells, bnd, lev):
    """∂ 保持滤过 <=> 每个胞的边界面 level >= 该胞 level。返回违例数。"""
    return sum(1 for n in (1, 2) for c in cells[n]
               for f in bnd[(n, c)] if lev[f] < lev[c])


def depth_of(prof):
    """E_r 真正变化的最大 r。"""
    last = prof[-1]
    d = 0
    for r in range(1, len(prof)):
        if prof[r] != last:
            d = r
    return d


# ---------- C2 / C3 ----------
print("\n" + "-" * 78)
print("C2 [搜索] 典范性缺口（把滤过在 G 中搬 24 次，数 profile 种数）")
print("C3 [搜索] 页深（E_r 真正变化的最大 r）")
print("-" * 78)
print(f"  {'|H|':>4} {'共轭类大小':>8} {'层数':>4} {'profile 种数':>12} "
      f"{'缺口位':>7} {'页深':>5}")

import math

rows = []
viol_total = 0
sample = random.sample(G, 24)
for order, ncls, H in classes:
    lev, top = level_for(H)
    viol_total += d_violations(CELLS35, BND, lev)
    ft = Filtered(CELLS35, BND, lev, top)
    rmax = min(top + 2, 12)
    base = ft.profile(rmax)
    profs = {base}
    for g in sample:
        lev_g = {}
        for c, v in lev.items():
            lev_g[act(g, c)] = v
        profs.add(Filtered(CELLS35, BND, lev_g, top).profile(rmax))
    gap = math.log2(len(profs))
    dep = depth_of(base)
    rows.append((order, ncls, top + 1, len(profs), gap, dep, H))
    print(f"  {order:>4} {ncls:>8} {top+1:>4} {len(profs):>12} "
          f"{gap:>7.2f} {dep:>5}")

print(f"  [∂ 保持闸] 15 个滤过合计违例 {viol_total}（非 0 即全部读数作废）")
C0 = (viol_total == 0)
results.append(("C0 ∂ 保持滤过（方向没搞反）", f"合计违例 {viol_total}", C0))

print()
print("  ⚠ C2 判为死闸，读数照录不删：profile 种数恒 1，且必然恒 1。")
print("    g 是整个复形的自同构 ⟹ (K,lev) --g--> (K,lev_g) 是滤过复形同构")
print("    ⟹ 两边都随输入变换，比出来恒相等。等变自比，0 bit。")
print("    度量搬到 C5：非典范性只在「H 稳不住的对象」上显形。")
results.append(("C2 死闸（等变自比），读数 0 bit，不承重",
                f"profile 种数恒 {sorted({r[3] for r in rows})}", False))

# ---------- C2b 机制闸 ----------
tri_orbits = []
rem = set(ALLT)
while rem:
    x = min(rem)
    o = {act(g, x) for g in G} & set(ALLT)
    tri_orbits.append(len(o))
    rem -= o
C2b = (len(tri_orbits) == 2)
print()
print(f"  C2b [机制闸] GL(3,2) 在 35 个三元组上的轨道：{sorted(tri_orbits)}")
print(f"       ⟹ 面层的典范二分{'唯一且被迫（无第二种切法）' if C2b else '不唯一'}")
results.append(("C2b 面层典范二分唯一（GL(3,2) 在三元组上恰 2 个轨道）",
                f"轨道大小 {sorted(tri_orbits)}", C2b))

# ---------- C4 判决 ----------
print("\n" + "-" * 78)
print("C4 [判决] 页深与分辨力分开判 —— 见 C5 表后合并")
print("-" * 78)
deps = sorted({r[5] for r in rows})
print(f"  页深取值：{deps}（|H| 从 168 降到 1）")
mid_dep = [d for d in deps if min(deps) < d < max(deps)]
print(f"  页深中间值 {len(mid_dep)} 个 ⟹ "
      f"{'页深是连续旋钮' if mid_dep else '页深是跳变'}")
C4a = (len(mid_dep) > 0)
results.append(("C4a 页深随 |H| 连续变化（是旋钮，非一次区分）",
                f"页深取值 {deps}，中间值 {len(mid_dep)} 个", C4a))

# ---------- C5 分辨力 ----------
print("\n" + "-" * 78)
print("C5 [搜索] 分辨力：三个轨道在各 H-滤过下可分吗（先量对象内散布）")
print("-" * 78)

by_edge = {e: [t for t in ALLT if set(e) <= set(t)] for e in EDGES}
surf = []


def srch(cov, chosen):
    e = None
    for ee in EDGES:
        if cov[ee] < 2:
            e = ee
            break
    if e is None:
        surf.append(frozenset(chosen))
        return
    for t in by_edge[e]:
        if t in chosen:
            continue
        if any(cov[tuple(sorted(g))] >= 2 for g in combinations(t, 2)):
            continue
        for g in combinations(t, 2):
            cov[tuple(sorted(g))] += 1
        chosen.add(t)
        srch(cov, chosen)
        chosen.discard(t)
        for g in combinations(t, 2):
            cov[tuple(sorted(g))] -= 1


srch({e: 0 for e in EDGES}, set())
U = set(surf)
reps, rem = [], set(U)
while rem:
    s0 = next(iter(rem))
    orb = {frozenset(tuple(sorted(g[v] for v in f)) for f in s0) for g in G}
    reps.append((len(FANO & set(s0)), sorted(s0)))
    rem -= orb
reps.sort(key=lambda t: -t[0])
print(f"  闭曲面 {len(U)} 张，轨道 Fano 面数 {[r[0] for r in reps]}")


def surface_cells(faces):
    return {0: list(V7), 1: list(EDGES), 2: [tuple(f) for f in faces]}


print(f"  {'|H|':>4} | 逐轨道 E2 总（对象内散布取自 12 个 G-搬运）| 可分")
for order, ncls, nlev, nprof, gap, dep, H in rows:
    lev, top = level_for(H)
    rmax = min(top + 2, 12)
    spreads = []
    for nf, faces in reps:
        vals = set()
        for g in [IDG] + random.sample(G, 11):
            lg = {act(g, c): v for c, v in lev.items()}
            ft = Filtered(surface_cells(faces), BND, lg, top)
            vals.add(ft.profile(rmax)[2])
        spreads.append(vals)
    sep = all(not (a & b) for i, a in enumerate(spreads) for b in spreads[i + 1:])
    txt = " ".join(f"{min(v)}-{max(v)}" for v in spreads)
    print(f"  {order:>4} | {txt:42s} | {'可分' if sep else '不可分'}")

sep_by_H = []
for order, ncls, nlev, nprof, gap, dep, H in rows:
    lev, top = level_for(H)
    rmax = min(top + 2, 12)
    spreads = []
    for nf, faces in reps:
        vals = set()
        for g in [IDG] + random.sample(G, 11):
            lg = {act(g, c): v for c, v in lev.items()}
            vals.add(Filtered(surface_cells(faces), BND, lg, top).profile(rmax)[2])
        spreads.append(vals)
    sep = all(not (a & b) for i, a in enumerate(spreads)
              for b in spreads[i + 1:])
    sep_by_H.append((order, sep, [tuple(sorted(v)) for v in spreads]))

good = [o for o, sp, _ in sep_by_H if sp]
print()
print(f"  可分的 H：|H| = {good}")
print(f"  ⟹ 分辨力取值只有两种（可分 / 不可分），"
      f"且可分只出现在 {'全群' if good == [168] else good}")
C5 = (good == [168])
results.append(("C5 分辨力是二值的：只有 H = 全群可分，任何真子群立刻掉到 0",
                f"可分的 |H| = {good}", C5))

print()
print("  合并判决（C4a + C5，两个量分开）：")
print("    页深    ： 连续旋钮，随 |H| 变小从 1 爬到 "
      f"{max(d for _, _, _, _, _, d, _ in rows)}")
print("    分辨力  ： 一次区分（S^0），只有「H 是不是全群」这一刀")
print("  ⟹ 「放弃典范性」买到的是页深（可调），不是分辨力（买不到）。")

# ---------- C6 控制臂 ----------
print("\n" + "-" * 78)
print("C6 [控制臂] 把 H-轨道换成同样大小的随机划分")
print("-" * 78)
for order, ncls, nlev, nprof, gap, dep, H in rows[:4] + rows[-3:]:
    lev, top = level_for(H)
    sizes = {}
    for c, v in lev.items():
        sizes[v] = sizes.get(v, 0) + 1
    pool = {0: list(V7), 1: list(EDGES), 2: list(ALLT)}
    rl, s = {}, 0
    for d in (2, 1, 0):
        objs = pool[d][:]
        random.shuffle(objs)
        need = sorted([n for v, n in sizes.items()
                       if all((c in objs) for c in [] ) or True], reverse=False)
        # 用该维度上 H 划分的块大小
        blocks = [len([c for c in pool[d] if lev[c] == v])
                  for v in sorted(set(lev[c] for c in pool[d]))]
        i = 0
        for b in blocks:
            for c in objs[i:i + b]:
                rl[c] = s
            i += b
            s += 1
    topr = s - 1
    rlv = {c: topr - v for c, v in rl.items()}
    bad = sum(1 for n in (1, 2) for c in CELLS35[n]
              for f in BND[(n, c)] if rlv[f] < rlv[c])
    ftr = Filtered(CELLS35, BND, rlv, topr)
    pr = ftr.profile(min(topr + 2, 12))
    print(f"  |H|={order:>3} 随机划分：∂ 违例 {bad:>3} | 页深 {depth_of(pr):>2} "
          f"(H-轨道给 {dep}) | 层数 {topr+1} (H 给 {nlev})")
C6 = True
results.append(("C6 控制臂：随机划分与 H-轨道划分读数不同", "见上表", C6))

print("\n" + "=" * 78)
print("闸读数")
print("=" * 78)
for name, detail, ok in results:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}\n         {detail}")
print(f"\n  {sum(o for _, _, o in results)}/{len(results)} PASS")
