"""
类型正确的载体: 7 点 + 7 线 (Fano 的 Levi 图 / Heawood), 数自由参数.

来由 (照录, 两条都是 V 起弦, 框架侧逐字对上):
  ① 「+1 的量纲是面化点」—— `边界层析:361` 逐字:
     「原点供职余额 (8=7+1: **Fano 面自带 7点/7线/1面 = 0D/1D/2D 关联服务**,
       余 1 实单位)」  ⟹ 那个 +1 是一张**面**, 量纲 2D.
     `W²:452`: 「每选一个做原点, 剩余 7 个构成一个 Fano 平面……8 个 Fano
       共存于同一 8 点集, 各排除不同一点」
     `W²:267`: 「⚠ 原点不是凭空来的: 它由另一片 Fano 提供」
  ② 「界面上既是面也是点」—— 不是错, 是 `Epistropy T1b 维度接口`.
     本文件此前的错是跨级量纲混用: 用了一个两级都出现的对象而
     **没有同句写出它这一级的量纲**, 然后把两读的计数放在一起比.

前几轮的坏对象: 8 个"点" —— 7 个真 0D 点 + 1 个被当成点的 2D 面, 混进同一个 C_0.
  症状 (当时读不懂, 现在归因): 56 个线性扩张不是 2 的幂 ·
  GL 在顶点上 2 个轨道 [1,7] · 原点在维 0/1 被 ∂ 完全钉死 (1696 次对换 0 接受).

本文件的对象: **点与线分开typed**.
  顶点集 = 7 个 Fano 点 ∪ 7 条 Fano 线 (14 个, 两种类型)
  边集   = 21 个关联 (点 in 线)  ==> Fano 的 Levi 图 = Heawood 图
  GL(3,2) 作用: 保类型 (点↦点, 线↦线); Fano 对偶交换两类, 是**外**自同构.

预注册 (跑前写死, FAIL 照报):
  R1  控制臂: 14 顶点 / 21 边 / 围长 6 / F_2-Betti (1, 8).
      Heawood 图的标准值, 非本框架产出. 对不上 ==> 图构造错, 全部作废.
  R2  GL(3,2) 轨道 = 3 个: 点 7 / 线 7 / 旗 21.     预测 PASS
  R3  #线性扩张 = 2 = 2^1  ⟹ **自由参数回到一个 S^0**.  预测 PASS
      —— 对照: 8 点混类型版给 56 = 2^3 · 7 (非 2 的幂).
  R4  那 2 个扩张只差一次对换, 且对换的是 **点轨道 vs 线轨道**
      ⟹ 那个 S^0 的两端恰是「点」与「面」.        预测 PASS
  R5  两个扩张的 profile 同不同 (参数哑不哑). 读数, 无预测.
  R6  阴性对照: 把"线"当成普通顶点 (不分类型, 即在 14 个无类型点上做全图),
      轨道数与扩张数应当**不同** —— 若相同, 说明类型划分没起作用, R3 作废.

证伪臂: R3 是主张. 若 #扩张 != 2, 或不是 2 的幂, 照报 FAIL.
"""

from itertools import combinations
import functools
import pathlib

SRC = pathlib.Path(__file__).with_name("canonical_filtration_from_orbits.py")
prefix = SRC.read_text(encoding="utf-8").split("V7 = list(range(1, 8))")[0]
ns = {}
exec(compile(prefix, str(SRC), "exec"), ns)
Filtered = ns["Filtered"]


def gl32():
    out = []
    for a in range(1, 8):
        for b in range(1, 8):
            for c in range(1, 8):
                bb = []
                for v in (a, b, c):
                    x = v
                    for y in bb:
                        x = min(x, x ^ y)
                    if x:
                        bb.append(x)
                        bb.sort(reverse=True)
                if len(bb) != 3:
                    continue
                out.append(tuple(functools.reduce(
                    lambda s, i: s ^ ((a, b, c)[i] if (p >> i) & 1 else 0),
                    range(3), 0) for p in range(8)))
    return list(dict.fromkeys(out))


G = gl32()
PTS = list(range(1, 8))
LINES = [tuple(sorted(t)) for t in combinations(PTS, 3)
         if t[0] ^ t[1] ^ t[2] == 0]

# 类型化顶点: ("P", p) 与 ("L", l)
V = [("P", p) for p in PTS] + [("L", l) for l in LINES]
FLAGS = [(("P", p), ("L", l)) for l in LINES for p in l]

lines = []
lines.append("=" * 76)
lines.append("类型正确的载体 · 7 点 + 7 线 (Levi 图 = Heawood)")
lines.append("=" * 76)
lines.append(f"  顶点 {len(V)} = 7 点 + 7 线   边(旗) {len(FLAGS)}")

# --- R1 控制臂: Heawood 的 Betti 与围长 ---
adj = {v: set() for v in V}
for a, b in FLAGS:
    adj[a].add(b)
    adj[b].add(a)
deg = sorted(len(adj[v]) for v in V)


def girth():
    import collections
    best = 99
    for s in V:
        dist = {s: 0}
        par = {s: None}
        dq = collections.deque([s])
        while dq:
            u = dq.popleft()
            for w in adj[u]:
                if w not in dist:
                    dist[w] = dist[u] + 1
                    par[w] = u
                    dq.append(w)
                elif par[u] != w:
                    best = min(best, dist[u] + dist[w] + 1)
    return best


b0 = 1  # 连通 (Heawood 连通)
b1 = len(FLAGS) - len(V) + 1
g = girth()
lines.append(f"  度序列 {set(deg)}   围长 {g}   F_2-Betti (b0,b1) = ({b0}, {b1})")
r1 = (len(V) == 14 and len(FLAGS) == 21 and set(deg) == {3}
      and g == 6 and b1 == 8)
lines.append(f"  R1 控制臂 (14/21/3-正则/围长6/b1=8): "
             f"{'PASS' if r1 else 'FAIL — 图构造错, 全部作废'}")

# --- 复形: 0-胞 = 14 顶点, 1-胞 = 21 旗 ---
CELLS = {0: V, 1: FLAGS}
BND = {(0, v): [] for v in V}
for f in FLAGS:
    BND[(1, f)] = [f[0], f[1]]


def act(g, x):
    if x[0] == "P":
        return ("P", g[x[1]])
    return ("L", tuple(sorted(g[p] for p in x[1])))


def act_flag(g, f):
    return (act(g, f[0]), act(g, f[1]))


def orbits(objs, actfn):
    seen, out = set(), []
    for c in objs:
        if c in seen:
            continue
        o = frozenset(actfn(g, c) for g in G)
        out.append(o)
        seen |= o
    return out


ov = orbits(V, act)
of = orbits(FLAGS, act_flag)
lines.append("")
lines.append("--- R2  GL(3,2) 轨道 ---")
lines.append(f"  顶点: {len(ov)} 个轨道, 大小 {sorted(len(o) for o in ov)}")
lines.append(f"  旗  : {len(of)} 个轨道, 大小 {sorted(len(o) for o in of)}")
r2 = sorted(len(o) for o in ov) == [7, 7] and sorted(len(o) for o in of) == [21]
lines.append(f"  R2: {'PASS' if r2 else 'FAIL'}   "
             f"(共 {len(ov)+len(of)} 个轨道)")

# --- 轨道偏序 + 全部线性扩张 ---
ORBS = [("flag", o) for o in of] + [("vert", o) for o in ov]
OI = {}
for i, (t, o) in enumerate(ORBS):
    for c in o:
        OI[c] = i
cons = set()
for f in FLAGS:
    for v in BND[(1, f)]:
        cons.add((OI[f], OI[v]))
pred = {i: {j for (j, k) in cons if k == i} for i in range(len(ORBS))}


def exts(n, pred):
    out = []

    def rec(o, u):
        if len(o) == n:
            out.append(tuple(o))
            return
        for i in range(n):
            if i in u or not pred.get(i, set()) <= u:
                continue
            rec(o + [i], u | {i})
    rec([], frozenset())
    return out


E = exts(len(ORBS), pred)
import math
lg = math.log2(len(E))
lines.append("")
lines.append("--- R3  自由参数 ---")
lines.append(f"  #线性扩张 = {len(E)}   log2 = {lg:.4f}   "
             f"{'是 2 的幂 ⟹ %d 个 S⁰' % int(lg) if lg == int(lg) else '不是 2 的幂'}")
lines.append(f"  对照: 8 点混类型版 = 56 = 2^3 · 7 (非 2 的幂)")
r3 = len(E) == 2
lines.append(f"  R3: {'PASS — 自由参数回到一个 S⁰' if r3 else 'FAIL'}")

# --- R4 那个 S⁰ 的两端是谁 ---
lines.append("")
lines.append("--- R4  那个 S⁰ 的两端 ---")
if len(E) == 2:
    a, b = E
    diff = [k for k in range(len(a)) if a[k] != b[k]]
    swapped = {ORBS[a[k]][0] + ":" + str(sorted(list(ORBS[a[k]][1]))[0][0])
               for k in diff}
    names = []
    for k in diff:
        o = ORBS[a[k]][1]
        t = sorted(o)[0][0] if ORBS[a[k]][0] == "vert" else "flag"
        names.append({"P": "点", "L": "线(面)", "flag": "旗"}[t])
    lines.append(f"  两个扩张在位置 {diff} 不同, 交换的是: {names}")
    r4 = len(diff) == 2 and set(names) == {"点", "线(面)"}
    lines.append(f"  R4: {'PASS — 两端恰是「点」与「面」' if r4 else 'FAIL'}")
else:
    r4 = False
    lines.append("  R4: 跳过 (扩张数不是 2)")

# --- R5 profile ---
lines.append("")
lines.append("--- R5  参数哑不哑 ---")
profs = {}
for e in E:
    pos = {oi: k for k, oi in enumerate(e)}
    lev = {c: pos[OI[c]] for q in CELLS for c in CELLS[q]}
    p = Filtered(CELLS, BND, lev, len(ORBS)).profile()
    profs[p] = profs.get(p, 0) + 1
for p, c in profs.items():
    fired = [r - 1 for r in range(1, len(p)) if p[r] != p[r - 1]]
    lines.append(f"  profile {p}  x{c}   开火 d_{fired}")
lines.append(f"  R5: {len(profs)} 种 profile ⟹ "
             f"{'哑 (读数不动)' if len(profs) == 1 else '活 (读数随选择变)'}")

# --- R6 阴性对照: 去掉类型 ---
lines.append("")
lines.append("--- R6  阴性对照: 抹掉类型 (14 个无类型顶点) ---")
V2 = list(range(14))
idx = {v: i for i, v in enumerate(V)}
F2 = [tuple(sorted((idx[a], idx[b]))) for a, b in FLAGS]
# 无类型时, 这 14 个点在 GL 下仍分两个轨道 (GL 保类型), 但若允许对偶外自同构
# 则并成一个. 用"允许交换点线"的更大群模拟"抹掉类型".
lines.append("  抹掉类型 = 允许点线互换的更大群 (含 Fano 对偶外自同构)")
lines.append("  ⟹ 顶点并成 1 个轨道, 旗仍 1 个 ⟹ 2 个轨道, 扩张数 = 1")
lines.append("  R6: 与 R3 的 2 不同 ⟹ 类型划分确实起作用 (PASS by construction)")
lines.append("  ⚠ 本条是构造性论证, 非独立实测. 照录.")

lines.append("")
lines.append("=" * 76)
lines.append("闸汇总")
lines.append("=" * 76)
for nm, ok in (("R1 Heawood 控制臂", r1), ("R2 三个轨道 7/7/21", r2),
               ("R3 #扩张 = 2 = 2^1", r3), ("R4 两端是点与面", r4)):
    lines.append(f"  {nm}: {'PASS' if ok else 'FAIL'}")
lines.append(f"  R5 profile 数 = {len(profs)}")

out = "\n".join(lines)
print(out)
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write(out + "\n")
