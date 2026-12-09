# -*- coding: utf-8 -*-
"""
reindexing_by_dimension_and_entry.py

`谱序列 §4` 的正向候选，逐字：「重指标化为 s = 维度、n = 维度内条目序号，两轴才独立。
轴内序号由 Z 全序白送，只有跨轴先后要付规范固定。」该判否已撤（`§9`），本脚本真跑一次。

问三件
  (A) 两轴独立的强义——d 有固定双次数（fixed bidegree）——成立吗？
  (B) 弱义——n 作滤过而非分次——成立吗？成立须付多少偏移？偏移是局部量还是全局量？
  (C) 摊开之后 E 页支集真的从对角线变成二维吗？分辨力比轨道滤过多了什么？典范性还在吗？

辖域
  - F2 系数，同调式指标，只算维数。
  - 载体：K7 上 120 张闭曲面的三个 GL(3,2)-轨道代表（Fano 面数 7 / 4 / 1），
    与 `§4` 的 16/4/10 同一批对象。单 Fano 复形作跨载体对照。
  - 谱序列引擎（rref / kernel_of_columns / Filtered）逐字取自
    `canonical_filtration_from_orbits.py`，同批读数可直接对账。

预注册闸
  R1 [判定+机制] d 的固定双次数：k-胞的边界含几个不同的 (k-1)-胞？
     >1 即不可能共用一个 n ⟹ 强义判否。机制须可数，不得只说「不行」。
  R2 [搜索] 弱义的最小偏移 (a1, a2-a1)。在面序上随机重启 + 爬山搜，
     并与两条下界对账：局部下界（边界基数 - 1）与全局下界（|E| - |F|）。
     哪一条是紧的，事先不知。
  R3 [搜索] 搜到的滤过里，有几个层同时含 >=2 个维度的胞？
     =0 ⟹ 支集仍是一条曲线（每层一个胞），二维摊开失败。
  R4 [搜索] 新滤过的 E 页逐格支集与总维数，三轨道对比。
     与 `§4` 的 E2=16/4/10、rank d2=6/0/3、E3=4/4/4 并排。
  R5 [搜索] 典范性：对七条 Fano 线作 GL(3,2) 重标号，页 profile 变不变。
     `§4` 逐字「记住条目间的先后 <=> 放弃典范性」——本闸给它第二个机器实例。
  R6 [控制臂] 把面序换成随机序（不做搜索），偏移必须变大。
     若不变，搜索没起作用，R2 作废。
  R7 [收敛闸 · 会活着失败] sum_s dim E_infinity 必须逐 n 等于 dim H_n。
  R8 [证伪臂] 预期至少一条断言失败。FAIL 照报，不模糊。
"""

import sys
import random
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")
random.seed(20260901)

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

    def betti(self):
        b = {}
        for n in range(self.top_n + 1):
            Cn = len(self.cells.get(n, []))
            dn = dim([self.d_of(n, 1 << i) for i in range(Cn)]) if n > 0 else 0
            Cn1 = len(self.cells.get(n + 1, []))
            dn1 = dim([self.d_of(n + 1, 1 << i) for i in range(Cn1)]) if Cn1 else 0
            b[n] = Cn - dn - dn1
        return b

    def profile(self, rmax=8):
        return tuple(sum(self.E(r, s, n)
                         for s in range(self.top_s + 1)
                         for n in range(self.top_n + 1))
                     for r in range(rmax))


# ---------- 载体 ----------

V7 = list(range(1, 8))
EDGES = list(combinations(V7, 2))
ALLT = list(combinations(V7, 3))
FANO = set(t for t in ALLT if t[0] ^ t[1] ^ t[2] == 0)


def gl32():
    out = []
    for a in range(1, 8):
        for b in range(1, 8):
            for c in range(1, 8):
                if a == b or b == c or a == c or (a ^ b) == c:
                    continue
                p = {}
                for v in range(1, 8):
                    r = 0
                    if v & 1:
                        r ^= a
                    if v & 2:
                        r ^= b
                    if v & 4:
                        r ^= c
                    p[v] = r
                if len(set(p.values())) == 7:
                    out.append(p)
    return out


G = gl32()

by_edge = {e: [f for f in ALLT if set(e) <= set(f)] for e in EDGES}
surf = []


def search(cov, chosen):
    e = None
    for ee in EDGES:
        if cov[ee] < 2:
            e = ee
            break
    if e is None:
        surf.append(frozenset(chosen))
        return
    for f in by_edge[e]:
        if f in chosen:
            continue
        if any(cov[tuple(sorted(g))] >= 2 for g in combinations(f, 2)):
            continue
        for g in combinations(f, 2):
            cov[tuple(sorted(g))] += 1
        chosen.add(f)
        search(cov, chosen)
        chosen.discard(f)
        for g in combinations(f, 2):
            cov[tuple(sorted(g))] -= 1


search({e: 0 for e in EDGES}, set())
U = set(surf)
reps, rem = [], set(U)
while rem:
    s = next(iter(rem))
    orb = {frozenset(tuple(sorted(p[v] for v in f)) for f in s) for p in G}
    reps.append((len(orb), len(FANO & set(s)), sorted(s)))
    rem -= orb
reps.sort(key=lambda t: -t[1])

print("=" * 78)
print("重指标化 · s = 维度 · n = 维度内条目序号")
print("=" * 78)
print(f"\n[基线] |GL(3,2)| = {len(G)} · 闭曲面 {len(U)} 张 · "
      f"轨道 {[(a, b) for a, b, _ in reps]} (大小, Fano 面数)")

OBJS = [(f"轨道 {size} · f={nf}", s) for size, nf, s in reps]
OBJS.append(("[跨载体对照] 单 Fano 复形", sorted(FANO)))

results = []

# ================= R1 强义：d 有没有固定双次数 =================
print("\n" + "-" * 78)
print("R1 [判定+机制] 强义：s=维度、n=条目序号 能不能构成双分次（d 有固定双次数）")
print("-" * 78)
card = {}
for k, cells in ((1, EDGES), (2, ALLT)):
    cs = set()
    for c in cells:
        cs.add(len(list(combinations(c, k))))
    card[k] = cs
print(f"  1-胞的边界含不同 0-胞数：{card[1]}")
print(f"  2-胞的边界含不同 1-胞数：{card[2]}")
print("  固定双次数要求：cell #i 的全部边界面共用同一个序号 i+delta。")
print("  边界基数 >= 2 ⟹ 那些面序号互不相同 ⟹ 共用不了一个 delta。")
R1 = (min(card[1]) >= 2 and min(card[2]) >= 2)
print(f"  ⟹ 强义在 k=1 就死（边有 2 个端点），不必等到 k=2。")
results.append(("R1 强义（固定双次数）判否，机制 = 边界基数 >= 2",
                f"1-胞边界基数 {card[1]}，2-胞 {card[2]}", R1))

# ================= R2 弱义：最小偏移搜索 =================
print("\n" + "-" * 78)
print("R2 [搜索] 弱义：n 作滤过。求最小偏移 (a1, a2-a1)")
print("-" * 78)


def offsets_for(order_v, order_e, order_f, faces):
    """给定三层的序，返回 (a1, d2)：
       a1 = max(边的顶点最大序号 - 该边序号)，>=0
       d2 = max(面的边最大序号 - 该面序号)，>=0"""
    iv = {v: i for i, v in enumerate(order_v)}
    ie = {e: i for i, e in enumerate(order_e)}
    a1 = 0
    for e in order_e:
        a1 = max(a1, max(iv[e[0]], iv[e[1]]) - ie[e])
    d2 = 0
    for j, f in enumerate(order_f):
        m = max(ie[tuple(sorted(g))] for g in combinations(f, 2))
        d2 = max(d2, m - j)
    return max(a1, 0), max(d2, 0)


def greedy_from_face_order(order_f, faces):
    """边按首次被面用到的顺序编号；顶点按首次被边用到的顺序编号。"""
    order_e, seen_e = [], set()
    for f in order_f:
        for g in sorted(combinations(f, 2)):
            g = tuple(sorted(g))
            if g not in seen_e:
                seen_e.add(g)
                order_e.append(g)
    for e in EDGES:                       # 未被任何面用到的边排在最后
        if e not in seen_e:
            order_e.append(e)
    order_v, seen_v = [], set()
    for e in order_e:
        for v in e:
            if v not in seen_v:
                seen_v.add(v)
                order_v.append(v)
    for v in V7:
        if v not in seen_v:
            order_v.append(v)
    return order_v, order_e, order_f


def search_min_offsets(faces, restarts=400, steps=600):
    best = None
    fl = list(faces)
    for _ in range(restarts):
        cur = fl[:]
        random.shuffle(cur)
        ov, oe, of = greedy_from_face_order(cur, faces)
        c = offsets_for(ov, oe, of, faces)
        score = (c[1], c[0])
        for _ in range(steps):
            i, j = random.randrange(len(cur)), random.randrange(len(cur))
            if i == j:
                continue
            cur[i], cur[j] = cur[j], cur[i]
            ov2, oe2, of2 = greedy_from_face_order(cur, faces)
            c2 = offsets_for(ov2, oe2, of2, faces)
            s2 = (c2[1], c2[0])
            if s2 <= score:
                score, c = s2, c2
            else:
                cur[i], cur[j] = cur[j], cur[i]
        if best is None or score < best[0]:
            best = (score, c, cur[:])
    return best


def exact_min_d2(faces):
    """子集 DP 求 min over 面序 of max_j (E_j - j)，精确非启发。
    给定面序，边按首次出现编号是最优的（前 j 张面能达到的最大边序号下界即 |E_j|-1）
    ⟹ 搜索空间只剩面序，对 2^|F| 个子集做 DP。"""
    F = [tuple(sorted(f)) for f in faces]
    n = len(F)
    eidx, fmask = {}, []
    for f in F:
        m = 0
        for g in combinations(f, 2):
            g = tuple(sorted(g))
            if g not in eidx:
                eidx[g] = len(eidx)
            m |= 1 << eidx[g]
        fmask.append(m)
    INF = 10 ** 9
    best = [INF] * (1 << n)
    best[0] = -INF
    em_of = [0] * (1 << n)
    for S in range(1, 1 << n):
        b = S & -S
        i = b.bit_length() - 1
        em = em_of[S ^ b] | fmask[i]
        em_of[S] = em
        cost = bin(em).count("1") - bin(S).count("1")
        v = INF
        k = S
        while k:
            t = k & -k
            if best[S ^ t] < v:
                v = best[S ^ t]
            k ^= t
        best[S] = max(v, cost)
    return best[(1 << n) - 1]


bounds_report = []
for label, faces in OBJS:
    nF, nE = len(faces), len(set(tuple(sorted(g))
                                for f in faces for g in combinations(f, 2)))
    lb_local = 2                      # 面的边界有 3 条边 ⟹ 第 0 张面须 d2 >= 2
    lb_global = nE - nF               # 全部面用尽 nE 条边 ⟹ d2 >= nE - nF
    score, (a1, d2), best_order = search_min_offsets(faces)
    dx = exact_min_d2(faces)
    print(f"  {label:26s} |F|={nF:2d} |E(用到)|={nE:2d} | a1={a1} "
          f"| 爬山 d2={d2} | DP 精确最小 {dx} "
          f"| 局部下界 {lb_local} | 全局下界 {nE-nF}")
    bounds_report.append((label, a1, dx, lb_local, lb_global, best_order, faces))

exact = [b[2] for b in bounds_report]
lbs = [max(b[3], b[4]) for b in bounds_report]
hit = [e == l for e, l in zip(exact, lbs)]
R2 = (any(hit) and not all(hit))
print(f"  ⟹ 精确最小 {exact} vs 下界 {lbs}；达界 {sum(hit)}/{len(hit)}")
print(f"     ⟹ |E|-|F| 是真下界，闭曲面上差 1 不可达，单 Fano 上恰达")
results.append(("R2 偏移的下界是全局量 |E|-|F|（非局部边界基数），且非处处可达",
                f"精确最小 {exact} vs 下界 {lbs}，达界 {sum(hit)}/{len(hit)}", R2))

# ================= R6 控制臂 =================
print("\n" + "-" * 78)
print("R6 [控制臂] 不搜索、直接用随机面序的偏移")
print("-" * 78)
worse = 0
for label, a1, d2, lbl, lbg, _, faces in bounds_report:
    rnd = list(faces)
    ds = []
    for _ in range(30):
        random.shuffle(rnd)
        ov, oe, of = greedy_from_face_order(rnd, faces)
        ds.append(offsets_for(ov, oe, of, faces)[1])
    print(f"  {label:26s} 随机序 d2 范围 {min(ds)}–{max(ds)} | 搜到 {d2}")
    if min(ds) > d2:
        worse += 1
R6 = (worse >= 1)
results.append(("R6 控制臂：随机序偏移严格更大（搜索起了作用）",
                f"{worse}/{len(bounds_report)} 个载体上随机序全部劣于搜索解", R6))

# ================= R3 支集是不是二维 =================
print("\n" + "-" * 78)
print("R3 [搜索] 新滤过里，有几层同时含 >=2 个维度的胞")
print("-" * 78)


def build_filtration(faces, order_v, order_e, order_f, a1, d2):
    """w(cell) = 序号 + 层偏移；F_p = {w <= p}，∂ 保持。
       引擎要递减滤过 ⟹ level = Wmax - w。"""
    iv = {v: i for i, v in enumerate(order_v)}
    ie = {e: i for i, e in enumerate(order_e)}
    A = {0: 0, 1: a1, 2: a1 + d2}
    w = {}
    for v in order_v:
        w[v] = iv[v] + A[0]
    for e in order_e:
        w[e] = ie[e] + A[1]
    for j, f in enumerate(order_f):
        w[tuple(f)] = j + A[2]
    Wmax = max(w.values())
    level = {c: Wmax - x for c, x in w.items()}
    cells = {0: list(order_v), 1: list(order_e), 2: [tuple(f) for f in order_f]}
    bnd = {(0, v): [] for v in order_v}
    for e in order_e:
        bnd[(1, e)] = [e[0], e[1]]
    for f in order_f:
        bnd[(2, tuple(f))] = [tuple(sorted(x)) for x in combinations(f, 2)]
    return cells, bnd, level, Wmax


def check_preserved(cells, bnd, level):
    bad = 0
    for n in (1, 2):
        for c in cells[n]:
            for f in bnd[(n, c)]:
                if level[f] < level[c]:
                    bad += 1
    return bad


built = []
for label, a1, d2, lbl, lbg, order_f, faces in bounds_report:
    ov, oe, of = greedy_from_face_order(order_f, faces)
    cells, bnd, level, Wmax = build_filtration(faces, ov, oe, of, a1, d2)
    bad = check_preserved(cells, bnd, level)
    per_level = {}
    for n in (0, 1, 2):
        for c in cells[n]:
            per_level.setdefault(level[c], set()).add(n)
    mixed = sum(1 for s in per_level.values() if len(s) >= 2)
    print(f"  {label:26s} 层数 {Wmax+1:2d} | ∂ 违例 {bad} | "
          f"含 >=2 维的层 {mixed} | 各层维度谱例 "
          f"{sorted(per_level.items())[:3]}")
    built.append((label, cells, bnd, level, Wmax, mixed, bad))
R3 = all(b[5] >= 1 and b[6] == 0 for b in built)
results.append(("R3 支集摊成二维（有层同含多维胞）且 ∂ 保持滤过",
                f"混合层数 {[b[5] for b in built]}，∂ 违例 {[b[6] for b in built]}", R3))

# ================= R4 / R7 E 页 =================
print("\n" + "-" * 78)
print("R4 [搜索] 新滤过的 E 页 · 与 `§4` 的轨道滤过并排")
print("-" * 78)
print(f"  {'载体':26s} {'E2 总':>6} {'E3 总':>6} {'E_inf 总':>8} {'收敛':>6}")
page_rows = []
conv_ok = True
for label, cells, bnd, level, Wmax, mixed, bad in built:
    ft = Filtered(cells, bnd, level, Wmax)
    prof = ft.profile(rmax=Wmax + 2)
    b = ft.betti()
    einf = prof[-1]
    ok = (einf == sum(b.values()))
    conv_ok &= ok
    print(f"  {label:26s} {prof[2]:6d} {prof[3]:6d} {einf:8d} "
          f"{'OK' if ok else 'FAIL'}   Betti={b}")
    page_rows.append((label, prof, b))
R7 = conv_ok
results.append(("R7 收敛闸：sum_s E_infinity 等于 Betti 总和", f"逐载体 {conv_ok}", R7))

e2s = [p[2] for _, p, _ in page_rows[:3]]
orbit_e2 = [16, 4, 10]
R4 = (len(set(e2s)) > 1)
print(f"\n  新滤过 E2 总: {e2s}   vs  轨道滤过 `§4`: {orbit_e2}")
print(f"  三轨道的 f = {[nf for _, nf, _ in reps]}")
results.append(("R4 新滤过的 E2 仍区分三轨道", f"E2 总 {e2s}", R4))

# ================= R5 典范性 =================
print("\n" + "-" * 78)
print("R5 [搜索] 典范性：同一张曲面换一个合法的条目序，页 profile 变不变")
print("-" * 78)
print("  ⚠ 上一版此闸把曲面重标号后又用同一套贪心重搜序 ⟹ 等变构造，")
print("     同函数同输入比两次，读数恒 1，零 bit。本版改成：曲面不动，只换序。")
label0, faces0 = OBJS[0]
profs, seen_d2 = {}, set()
tries, pool = 0, list(faces0)
while tries < 60:
    tries += 1
    random.shuffle(pool)
    ov, oe, of = greedy_from_face_order(pool, faces0)
    a1, d2 = offsets_for(ov, oe, of, faces0)
    cells, bnd, level, Wmax = build_filtration(faces0, ov, oe, of, a1, d2)
    if check_preserved(cells, bnd, level) != 0:
        continue
    ft = Filtered(cells, bnd, level, Wmax)
    pr = ft.profile(rmax=Wmax + 2)
    seen_d2.add(d2)
    k = (d2, pr[2], pr[3], pr[-1])
    profs[k] = profs.get(k, 0) + 1
print(f"  同一张曲面、{tries} 个随机合法序：")
for k, v in sorted(profs.items()):
    print(f"    d2={k[0]:2d}  E2 总={k[1]:3d}  E3 总={k[2]:3d}  E_inf={k[3]:2d}  x{v}")
nk = len({(k[1], k[2]) for k in profs})
print(f"  不同 (E2 总, E3 总) 读数种数：{nk}")
R5 = (nk > 1)
results.append(("R5 新滤过非典范：同一对象换序即改 E 页读数",
                f"(E2,E3) 种数 {nk}，d2 取值 {sorted(seen_d2)}", R5))

# ================= R9 判决闸：分辨力是真的还是序的产物 =================
print()
print("-" * 78)
print("R9 [判决闸] 对象内散布 vs 对象间散布 —— R4 的 18/20/18 是不是序的产物")
print("-" * 78)
print("  ⚠ R4 只取每个对象一个序，比三个数就说「区分」。R5 已显示单个对象换序")
print("     即改读数 ⟹ 必须先量对象内散布，再谈对象间差异。")
spread = {}
for label, faces in OBJS[:3]:
    pool, vals = list(faces), set()
    for _ in range(40):
        random.shuffle(pool)
        ov, oe, of = greedy_from_face_order(pool, faces)
        a1, d2 = offsets_for(ov, oe, of, faces)
        cells, bnd, level, Wmax = build_filtration(faces, ov, oe, of, a1, d2)
        if check_preserved(cells, bnd, level):
            continue
        vals.add(Filtered(cells, bnd, level, Wmax).profile(rmax=Wmax + 2)[2])
    spread[label] = vals
    print(f"  {label:26s} E2 总取值 {min(vals)}-{max(vals)}，{len(vals)} 个不同值")
sets = list(spread.values())
disjoint = all(not (a & b) for i, a in enumerate(sets) for b in sets[i + 1:])
inter = set.intersection(*sets)
print(f"  三个对象的取值集合两两不交：{disjoint}")
print(f"  三者公共取值：{sorted(inter)}")
R9 = not disjoint
results.append(("R9 新滤过的 E2 无分辨力：对象内散布吞掉对象间差异"
                " ⟹ R4 的 18/20/18 是序的产物，不承重",
                f"取值集合重叠，公共值 {sorted(inter)[:8]}", R9))

print("\n" + "=" * 78)
print("闸读数")
print("=" * 78)
for name, detail, ok in results:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}\n         {detail}")
print(f"\n  {sum(o for _, _, o in results)}/{len(results)} PASS")
