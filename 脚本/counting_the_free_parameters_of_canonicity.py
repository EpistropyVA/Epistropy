"""
数「唯一」这个定语作用在什么上: 轨道偏序的线性扩张个数.

来由 (照录):
  `Epistropy` θ₂ 行逐字: "minimal solution d_1=[1,1]^T unique -> D^1 ·
  **zero free params** · **uniqueness is clamped, not preferred**".
  ⟹ 「唯一」修饰的不是区分本身, 是**剩余自由参数的个数**.

  由此把 the_lever_subgroup_slider_on_eight_points.py 那一列坏读数换掉:
  该文件的 "不同 profile 数" 十五行里十一行等于抽样数 (饱和), 是抽样下界不是读数;
  而「有几个自由参数」可以**精确数**, 且不必跑谱序列 —— 数轨道偏序的线性扩张.

两层, 必须分开 (7 点案例逼出来的):
  第一层  参数在不在   = #线性扩张 是否 = 1
  第二层  参数哑不哑   = 那些扩张给出的 profile 是否全同
  7 点上 canonical_filtration_from_orbits.py 的 orbit_level 带一个 swap 开关
  (两个三元组轨道可互换) 而其 G2 报 profile 唯一 ==> 预期「参数在, 但哑」.

预注册 (跑前写死, FAIL 照报):
  P1  控制臂: 7 点 H=GL(3,2) 的轨道数 = 4 (顶点1/边1/三元组2),
      抄自 canonical_filtration_from_orbits_results.txt. 对不上 ==> 全部作废.
  P2  7 点 H=GL: #线性扩张 = 2 (两个三元组轨道可互换).   预测 PASS
  P3  7 点 H=GL: 那 2 个扩张给出的 profile 全同 (参数是哑的). 预测 PASS
      —— 若 FAIL, 则框架「典范」二字的辖域要收窄, 照报.
  P4  8 点 H=GL: #线性扩张 = 56, profile 数 = 42 (穷举, 非抽样).
      复现 orbit_filtration_with_the_origin_included.py. 对不上 ==> 作废.
  P5  逐子群精确数 #线性扩张, 7 点与 8 点并排. 读数, 无预测.
      问: 有没有 H 使 #扩张 = 1 (真正零自由参数).

⚠ 标号: profile[r] != profile[r-1] 意味 d_{r-1} 开火. 本文件按真标号输出.
"""

from itertools import combinations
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
                out.append(tuple(
                    (lambda p: __import__("functools").reduce(
                        lambda s, i: s ^ ((a, b, c)[i] if (p >> i) & 1 else 0),
                        range(3), 0))(p) for p in range(8)))
    return list(dict.fromkeys(out))


G = gl32()
ID = tuple(range(8))
comp = lambda x, y: tuple(x[y[p]] for p in range(8))


def closure(gens):
    S, fr = {ID}, [ID]
    while fr:
        nf = []
        for s in fr:
            for g in gens:
                t = comp(s, g)
                if t not in S:
                    S.add(t)
                    nf.append(t)
        fr = nf
    return frozenset(S)


subs = set()
for a in G:
    subs.add(closure([a]))
    for b in G:
        subs.add(closure([a, b]))
subs = list(subs)


def conj(H, g):
    gi = [0] * 8
    for p in range(8):
        gi[g[p]] = p
    gi = tuple(gi)
    return frozenset(comp(comp(g, h), gi) for h in H)


classes, seen = [], set()
for H in sorted(subs, key=len):
    if H in seen:
        continue
    cl = {conj(H, g) for g in G}
    classes.append(H)
    seen |= cl


def make(pts):
    verts = list(pts)
    edges = [tuple(sorted(e)) for e in combinations(pts, 2)]
    tris = [tuple(sorted(t)) for t in combinations(pts, 3)]
    cells = {0: verts, 1: edges, 2: tris}
    bnd = {(0, v): [] for v in verts}
    for e in edges:
        bnd[(1, e)] = [e[0], e[1]]
    for t in tris:
        bnd[(2, t)] = [tuple(sorted(x)) for x in combinations(t, 2)]
    return cells, bnd


def orbits_on(cells, H):
    seen, out = set(), []
    for c in cells:
        if c in seen:
            continue
        o = (frozenset(h[c] for h in H) if isinstance(c, int)
             else frozenset(tuple(sorted(h[p] for p in c)) for h in H))
        out.append(o)
        seen |= o
    return out


def poset(cells, bnd, H):
    orb = {q: orbits_on(cells[q], H) for q in cells}
    ORBS = [(q, o) for q in sorted(cells, reverse=True) for o in orb[q]]
    OI = {}
    for i, (q, o) in enumerate(ORBS):
        for c in o:
            OI[c] = i
    cons = set()
    for q in sorted(cells, reverse=True):
        for c in cells[q]:
            for f in bnd[(q, c)]:
                cons.add((OI[c], OI[f]))
    pred = {i: {j for (j, k) in cons if k == i} for i in range(len(ORBS))}
    return ORBS, OI, pred


def count_exts(n, pred, cap=200000):
    out = []

    def rec(order, used):
        if len(out) >= cap:
            return
        if len(order) == n:
            out.append(tuple(order))
            return
        for i in range(n):
            if i in used or not pred.get(i, set()) <= used:
                continue
            rec(order + [i], used | {i})
    rec([], frozenset())
    return out


def profiles_of(cells, bnd, OI, exts, n):
    seen = {}
    for e in exts:
        pos = {oi: k for k, oi in enumerate(e)}
        lev = {c: pos[OI[c]] for q in cells for c in cells[q]}
        p = Filtered(cells, bnd, lev, n).profile()
        seen[p] = seen.get(p, 0) + 1
    return seen


lines = []
lines.append("=" * 78)
lines.append("「唯一」这个定语作用在什么上 · 数轨道偏序的线性扩张")
lines.append("=" * 78)
lines.append(f"  |GL(3,2)| = {len(G)}   子群 {len(subs)}   共轭类 {len(classes)}")

C7 = make(list(range(1, 8)))
C8 = make(list(range(8)))

# --- P1..P3 : 7 点全群 ---
O7, OI7, PR7 = poset(*C7, frozenset(G))
E7 = count_exts(len(O7), PR7)
lines.append("")
lines.append("--- 7 点 · H = GL(3,2) ---")
lines.append(f"  轨道数 = {len(O7)}   (期 4)")
lines.append(f"  P1: {'PASS' if len(O7) == 4 else 'FAIL — 全部作废'}")
lines.append(f"  #线性扩张 = {len(E7)}   (期 2)")
lines.append(f"  P2: {'PASS' if len(E7) == 2 else 'FAIL'}")
pr7 = profiles_of(*C7, OI7, E7, len(O7))
for p, c in pr7.items():
    fired = [r - 1 for r in range(1, len(p)) if p[r] != p[r - 1]]
    lines.append(f"    profile {p}  x{c}   开火 d_{fired}")
lines.append(f"  P3 参数哑不哑: {len(pr7)} 种 profile ⟹ "
             f"{'哑 (参数在, 读数不动) — PASS' if len(pr7) == 1 else '活 — FAIL'}")

# --- P4 : 8 点全群, 穷举 ---
O8, OI8, PR8 = poset(*C8, frozenset(G))
E8 = count_exts(len(O8), PR8)
pr8 = profiles_of(*C8, OI8, E8, len(O8))
lines.append("")
lines.append("--- 8 点 · H = GL(3,2) ---")
lines.append(f"  轨道数 = {len(O8)}   #线性扩张 = {len(E8)} (期 56)   "
             f"profile 数 = {len(pr8)} (期 42)")
p4 = len(E8) == 56 and len(pr8) == 42
lines.append(f"  P4: {'PASS' if p4 else 'FAIL'}")

# --- P5 : 逐子群精确数扩张 ---
lines.append("")
lines.append("--- P5  逐子群 · #线性扩张 (精确, 上限 200000) ---")
lines.append("   |H|    7点轨道  7点#扩张      8点轨道  8点#扩张")
for H in sorted(classes, key=lambda h: -len(h)):
    o7, _, p7_ = poset(*C7, H)
    o8, _, p8_ = poset(*C8, H)
    e7 = count_exts(len(o7), p7_)
    e8 = count_exts(len(o8), p8_)
    t7 = f"{len(e7)}" + ("+" if len(e7) >= 200000 else "")
    t8 = f"{len(e8)}" + ("+" if len(e8) >= 200000 else "")
    lines.append(f"  {len(H):>4}      {len(o7):>4}   {t7:>10}      "
                 f"{len(o8):>4}   {t8:>10}")

lines.append("")
lines.append("=" * 78)
lines.append("读数")
lines.append("=" * 78)
lines.append("  「唯一」= 零自由参数 (Epistropy θ₂: uniqueness is clamped, not preferred).")
lines.append("  两层分开: #扩张 = 参数个数 · profile 数 = 参数活不活.")
lines.append("  ⟹ 有没有 H 给 #扩张 = 1: 见上表.")

out = "\n".join(lines)
print(out)
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write(out + "\n")
