#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算什么: ⓧ 首条 —— 「F2 侧与 R 侧的五处差异共用同一个 mod2 机制」是不是真的。
  登记原文把五条挂在 互锁:177 的鸽笼 2-to-1 上, 标「候选, 未证五条同因」。
  本脚本不去论证同因, 去找能把它们劈开的载体。

辖域: 只判「同不同因」, 不判任何一条自身的对错。五条各自的读数在
  互洽（起） §1b.11(2) / §1b.12(4,5) / 互锁 §6 :215(1) / §6 表(3) 已落, 不重复。

五条 (照 ⓧ 编号):
  (1) 体心: R 侧 (1/2)^3 是不动点; F2 侧只能由 (111) 代理
  (2) 链映射符号: Z 侧必须带 (-1)^k; F2 侧裸置换即链映射
  (3) 射影化: PG(2,F2) 七点 vs AG(3,F2) 八点
  (4) 迹配对档数: Z 侧 6 档零格子 0/36; F2 侧 2 档零格子 13/36
  (5) Tate: char2 有 H^ != 0; char != 2 时 N 可逆 => H^ = 0

探针 (五个系数环, 三个独立性质):
                  2 可逆   2 = 0   R^x 平凡
    Q               Y        N        N
    Z               N        N        N
    Z/4             N        N        N
    F2              N        Y        Y
    F4              N        Y        N
  Z 与 Z/4 那两行看着一样, 但 (2) 那条要区分「2 不可逆」与「2=0」时它们同侧;
  真正劈开 (2) 的是 char, 劈开 (1)(5) 的是可逆性 —— 这正是待测的。

预注册 (跑之前钉死; 预期至少一条会 FAIL, FAIL 照报不要模糊):
  P0  自检: 立方体 tr(s0,s1,s2,s3) = (0,0,0,-1), 实心 Lambda = 1
            (对 互洽（起） §1b.11 已落的表; 不合 => 复形建错, 后面全部作废)
  P1  (2) 裸置换是链映射 <=> 2 = 0 于 R。故 Q/Z/Z4 假, F2/F4 真。
  P2  (5) H^ = 0 <=> 2 于 R 可逆。故只有 Q 得 0; **Z 也非零**。
      => 若真, 互洽（终） §1b.12 与 §1b.6 写的「char != 2 => 对消型 => H=0」条件写错了,
         正确条件是 |G| 于系数环可逆, 不是 char。Z 是 char 0 而 H^ != 0 的反例。
  P3  (1) 特征子空间直和 V+ (+) V- 的指数: Q 得 1, Z/Z4 得 2, F2/F4 根本不直和。
      => (1) 分出三档, 比 (5) 细 => **(1) 与 (5) 不同组**（与先前的 {1,5} 分组相反）
  P4  (4) F4 侧读数与 F2 侧逐格相同 (矩阵元在素域内); Z/4 侧介于 Z 与 F2 之间。
      => (4) 与 (2) 在 Z/4 处分家 => **(2) 与 (4) 不同组**（与先前的 {2,4} 分组相反）
  P5  (3) |PG(2,q)| = |A^3\\0| 只在 q=2 成立 => (3) 独占一列
  P6  五条的列模式互不相同 (即无两条同因)

结论怎么读: 两条内容同因 <=> 它们在五个环上的读数模式**逐格相同**。
  模式不同 => 判死同因。模式相同 => 只是没被这组探针分开, 不等于同因。
"""
import sys, io, os
sys.stdout.reconfigure(encoding='utf-8')

_buf = io.StringIO()
def P(*a):
    s = " ".join(str(x) for x in a)
    print(s); _buf.write(s + "\n")

def H(t):
    P("\n" + "=" * 78); P(t); P("=" * 78)

RINGS = ["Q", "Z", "Z/4", "F2", "F4"]

# ============================================================
# 环的三个性质 (直接由定义写, 不由推断)
# ============================================================
H("(0) 五个系数环的三个性质")
props = {
    #        2 可逆, 2 = 0, R^x 平凡
    "Q":   (True,  False, False),
    "Z":   (False, False, False),
    "Z/4": (False, False, False),
    "F2":  (False, True,  True ),
    "F4":  (False, True,  False),
}
P("  环      2 可逆   2 = 0   R^x 平凡   |R^x|")
units = {"Q": "无穷", "Z": "2 (+-1)", "Z/4": "2 (1,3)", "F2": "1", "F4": "3"}
for r in RINGS:
    a, b, c = props[r]
    P(f"  {r:<6}  {str(a):<7} {str(b):<7} {str(c):<9}  {units[r]}")
P("  ⚠ 逻辑关系: R^x 平凡 => (有限域时) q=2 => char2; 反之不然 (F4 是反例)。")
P("     故第三列严格强于第二列; 第一列与第二列在 Z/Z4 处分开。")

# ============================================================
# (2) 立方体链复形 = 区间复形的三重张量积
#     这样建有一个好处: (-1)^k 不是手填的, 是 Koszul 符号自己长出来的
# ============================================================
H("(2) 链映射符号 —— 立方体复形 = C(I)^{(x)3}, Koszul 符号自生")

# C(I): deg0 基 'v0','v1'; deg1 基 'e';  d(e) = v1 - v0
I_BASIS = {0: ["v0", "v1"], 1: ["e"]}
I_D = {"e": {"v1": 1, "v0": -1}}
I_SIG = {"v0": ("v1", 1), "v1": ("v0", 1), "e": ("e", -1)}   # 带符号的 sigma_I
I_NAK = {"v0": ("v1", 1), "v1": ("v0", 1), "e": ("e",  1)}   # 裸置换

def deg(b):  return 1 if b == "e" else 0

CELLS = {k: [] for k in range(4)}
for a in ["v0", "v1", "e"]:
    for b in ["v0", "v1", "e"]:
        for c in ["v0", "v1", "e"]:
            CELLS[deg(a) + deg(b) + deg(c)].append((a, b, c))
P(f"  胞腔数 (deg 0..3): {[len(CELLS[k]) for k in range(4)]}   (立方体应为 [8, 12, 6, 1])")
assert [len(CELLS[k]) for k in range(4)] == [8, 12, 6, 1]

def d_cube(cell):
    """d(a(x)b(x)c) = da(x)b(x)c + (-1)^|a| a(x)db(x)c + (-1)^(|a|+|b|) a(x)b(x)dc"""
    a, b, c = cell
    out = {}
    def acc(t, v):
        out[t] = out.get(t, 0) + v
    if a == "e":
        for t, v in I_D["e"].items(): acc((t, b, c), v)
    if b == "e":
        s = (-1) ** deg(a)
        for t, v in I_D["e"].items(): acc((a, t, c), s * v)
    if c == "e":
        s = (-1) ** (deg(a) + deg(b))
        for t, v in I_D["e"].items(): acc((a, b, t), s * v)
    return {k: v for k, v in out.items() if v != 0}

def sigma_cube(cell, table):
    a, b, c = cell
    ta, sa = table[a]; tb, sb = table[b]; tc, sc = table[c]
    return (ta, tb, tc), sa * sb * sc

# --- P0 自检: d^2 = 0, 迹, Lefschetz ---
bad = 0
for k in (2, 3):
    for cell in CELLS[k]:
        acc = {}
        for t, v in d_cube(cell).items():
            for t2, v2 in d_cube(t).items():
                acc[t2] = acc.get(t2, 0) + v * v2
        if any(x != 0 for x in acc.values()): bad += 1
P(f"  自检 d^2 = 0 (deg 2,3 全查): 违例 {bad} 个   (必须 0)")

traces = []
for k in range(4):
    tr = 0
    for cell in CELLS[k]:
        img, s = sigma_cube(cell, I_SIG)
        if img == cell: tr += s
    traces.append(tr)
lam_solid = sum((-1) ** k * traces[k] for k in range(4))
lam_surf  = sum((-1) ** k * traces[k] for k in range(3))
P(f"  tr(sigma_k), k=0..3 = {tuple(traces)}      (互洽（起） §1b.11 记 (0,0,0,-1))")
P(f"  Lambda 实心立方体 = {lam_solid}   (记 1)      Lambda 表面 (去 3-胞) = {lam_surf}   (记 0)")
P0 = (bad == 0 and tuple(traces) == (0, 0, 0, -1) and lam_solid == 1 and lam_surf == 0)
P(f"  [P0] {'PASS' if P0 else 'FAIL'}  —— 不 PASS 则以下全部作废")

# --- 裸置换是不是链映射, 逐环判 ---
def chainmap_defect(table):
    """返回 d.sigma - sigma.d 的全部非零系数 (整数), 空 => 于 Z 上就是链映射"""
    defs = []
    for k in (1, 2, 3):
        for cell in CELLS[k]:
            img, s = sigma_cube(cell, table)
            lhs = {t: s * v for t, v in d_cube(img).items()}
            rhs = {}
            for t, v in d_cube(cell).items():
                ti, si = sigma_cube(t, table)
                rhs[ti] = rhs.get(ti, 0) + v * si
            for t in set(lhs) | set(rhs):
                diff = lhs.get(t, 0) - rhs.get(t, 0)
                if diff != 0: defs.append(diff)
    return defs

def zero_in(x, ring):
    if ring in ("Q", "Z"): return x == 0
    if ring == "Z/4":      return x % 4 == 0
    if ring in ("F2", "F4"): return x % 2 == 0     # F4 含 F2 为素域, 结构常数全在素域
    raise ValueError(ring)

P("")
d_sig = chainmap_defect(I_SIG)
d_nak = chainmap_defect(I_NAK)
P(f"  带 (-1)^k 的 sigma: 缺陷系数 {sorted(set(d_sig)) if d_sig else '无'}")
P(f"  裸置换的 sigma    : 缺陷系数 {sorted(set(d_nak))}   (全是 +-2 => 条件恰是 2=0)")
row2 = {}
for r in RINGS:
    ok_sig = all(zero_in(x, r) for x in d_sig)
    ok_nak = all(zero_in(x, r) for x in d_nak)
    row2[r] = "裸置换即链映射" if ok_nak else "必须带符号"
    P(f"    {r:<5} 带符号: {'链映射' if ok_sig else '不是':<7} | 裸置换: {'链映射' if ok_nak else '不是'}")
P1 = (row2["Q"] == row2["Z"] == row2["Z/4"] == "必须带符号"
      and row2["F2"] == row2["F4"] == "裸置换即链映射")
P(f"  [P1] {'PASS' if P1 else 'FAIL'}")

# ============================================================
# (5) Tate: H^0 = V^G / N(V), N = 1 + sigma, V = R^3, sigma = 对换 e1<->e2
# ============================================================
H("(5) Tate 上同调 H^0(Z/2; R^3) —— sigma 取对换 (e1 e2)")
P("  V^G = ker(sigma-1) = <(1,1,0),(0,0,1)>")
P("  N(V) = (1+sigma)V: N(e1)=N(e2)=(1,1,0), N(e3)=(0,0,2)  => N(V) = <(1,1,0),(0,0,2)>")
P("  im N (+) V^G 恒成立 (sigma.N = N), 故商有定义。")

def tate_finite(m):
    """R = Z/m, 暴力枚举 R^3"""
    els = [(a, b, c) for a in range(m) for b in range(m) for c in range(m)]
    sig = lambda v: (v[1], v[0], v[2])
    VG = [v for v in els if sig(v) == v]
    NV = set()
    for v in els:
        s = sig(v); NV.add(((v[0] + s[0]) % m, (v[1] + s[1]) % m, (v[2] + s[2]) % m))
    assert NV <= set(VG)
    return len(VG), len(NV), len(VG) // len(NV)

def tate_F4():
    """F4 = F2[w]/(w^2+w+1); 加法即 2-bit XOR, 与系数环无关的部分同 F2"""
    els = [(a, b, c) for a in range(4) for b in range(4) for c in range(4)]
    sig = lambda v: (v[1], v[0], v[2])
    add = lambda x, y: x ^ y            # F4 加法 = 按位异或
    VG = [v for v in els if sig(v) == v]
    NV = set()
    for v in els:
        s = sig(v); NV.add((add(v[0], s[0]), add(v[1], s[1]), add(v[2], s[2])))
    assert NV <= set(VG)
    return len(VG), len(NV), len(VG) // len(NV)

P("")
row5 = {}
# Q: 2 可逆 => N(V) = <(1,1,0),(0,0,1)> = V^G
row5["Q"] = "0"
P(f"  Q     : N(e3)=(0,0,2) 与 (0,0,1) 生成同一 Q-子空间 => N(V) = V^G => H^ = 0")
# Z: Smith 形 —— V^G 秩 2 基 (1,1,0),(0,0,1); N(V) 在该基下坐标 (1,0),(0,2)
P(f"  Z     : V^G 基下 N(V) 坐标矩阵 diag(1,2) => H^ = Z/2  (非零!)")
row5["Z"] = "Z/2"
for m, nm in ((4, "Z/4"), (2, "F2")):
    a, b, q = tate_finite(m)
    row5[nm] = f"阶 {q}"
    P(f"  {nm:<6}: |V^G|={a:<3} |N(V)|={b:<3} => |H^| = {q}")
a, b, q = tate_F4()
row5["F4"] = f"阶 {q}"
P(f"  F4    : |V^G|={a:<3} |N(V)|={b:<3} => |H^| = {q}   (= 4 即 dim_F4 = 1)")
P2 = (row5["Q"] == "0" and all(row5[r] != "0" for r in ("Z", "Z/4", "F2", "F4")))
P(f"  [P2] {'PASS' if P2 else 'FAIL'}  —— PASS 则「char != 2 => H=0」条件写错, 应为「2 可逆」")
P(f"        Z 是 char 0 且 H^ = Z/2 != 0, 即该表述的直接反例。")

# ============================================================
# (1) 半分投影 / 特征子空间直和 —— 同一个 sigma
# ============================================================
H("(1) 体心与 1/2: 特征子空间直和 V = V+ (+) V- 的成立程度")
P("  V+ = ker(sigma-1) = <(1,1,0),(0,0,1)>      V- = ker(sigma+1) = <(1,-1,0)>")
P("  投影 P± = (1 ± sigma)/2 需要 2 可逆。指数 [V : V+ + V-] 度量差多少。")
P("")
row1 = {}
def sumidx_finite(m):
    els = [(a, b, c) for a in range(m) for b in range(m) for c in range(m)]
    sig = lambda v: (v[1], v[0], v[2])
    neg = lambda v: tuple((-x) % m for x in v)
    Vp = [v for v in els if sig(v) == v]
    Vm = [v for v in els if sig(v) == neg(v)]
    S = set()
    for x in Vp:
        for y in Vm: S.add(tuple((x[i] + y[i]) % m for i in range(3)))
    inter = set(Vp) & set(Vm)
    return len(Vp), len(Vm), len(S), m ** 3 // len(S), len(inter)
row1["Q"] = "指数 1 (直和成立)"
P("  Q     : dim V+ = 2, dim V- = 1, 和 = 3 = dim V, 交 = 0  => 指数 1")
P("  Z     : V+ + V- = {(a+t, a-t, c)} 要求前两坐标同奇偶 => 指数 2, 交 = 0")
row1["Z"] = "指数 2 (直和但非满)"
for m, nm in ((4, "Z/4"), (2, "F2")):
    a, b, s, idx, it = sumidx_finite(m)
    row1[nm] = f"指数 {idx}, 交阶 {it}"
    P(f"  {nm:<6}: |V+|={a:<3} |V-|={b:<3} |V+ + V-|={s:<3} 指数 {idx}   V+ ∩ V- 阶 {it}"
      + ("   <= 交非零 => 连直和都不是" if it > 1 else ""))
a, b, s, idx, it = sumidx_finite(2)   # F4 的加法结构在此题上同 F2 (sigma 是素域上的置换)
P(f"  F4    : sigma+1 = sigma-1 (char2) => V+ = V-, 同 F2 那一行的定性结论: 非直和")
row1["F4"] = row1["F2"].replace("指数", "指数")
P3 = ("交阶 1" not in row1["F2"]) and row1["Q"] != row1["Z"]
P(f"  [P3] {'PASS' if P3 else 'FAIL'}  —— 三档: Q(指数1) | Z,Z/4(指数2) | F2,F4(非直和)")

# ============================================================
# (4) 迹配对 —— 六个共轭类代表, 四个载体
# ============================================================
H("(4) 迹配对档数与零格子 —— GL(3,F2) 六共轭类代表")
NN = 3
ID3 = tuple(tuple(1 if i == j else 0 for j in range(NN)) for i in range(NN))
def all_mats():
    return [tuple(tuple((b >> (NN * i + j)) & 1 for j in range(NN)) for i in range(NN))
            for b in range(1 << (NN * NN))]
def mm2(A, B):
    return tuple(tuple(sum(A[i][t] * B[t][j] for t in range(NN)) % 2 for j in range(NN)) for i in range(NN))
def rank2(rows):
    A = [list(r) for r in rows]
    if not A: return 0
    r = 0
    for c in range(len(A[0])):
        piv = next((i for i in range(r, len(A)) if A[i][c]), None)
        if piv is None: continue
        A[r], A[piv] = A[piv], A[r]
        for i in range(len(A)):
            if i != r and A[i][c]:
                A[i] = [(a + b) % 2 for a, b in zip(A[i], A[r])]
        r += 1
    return r
GL = [M for M in all_mats() if rank2(M) == NN]
inv_of = {}
for g in GL:
    for h in GL:
        if mm2(g, h) == ID3: inv_of[g] = h; break
def order_of(M):
    k, Pm = 1, M
    while Pm != ID3:
        Pm = mm2(Pm, M); k += 1
        if k > 20: return -1
    return k
seen, classes = set(), []
for M in GL:
    if M in seen: continue
    cls = {mm2(mm2(g, M), inv_of[g]) for g in GL}
    seen |= cls; classes.append((M, len(cls)))
classes.sort(key=lambda t: (order_of(t[0]), t[1]))
reps = [M for M, _ in classes]
P(f"  |GL(3,F2)| = {len(GL)} (应 168)   共轭类数 = {len(classes)} (应 6)   "
  f"阶 = {[order_of(M) for M in reps]}")

def inner_Z(A, B): return sum(A[i][j] * B[i][j] for i in range(NN) for j in range(NN))
G_Z = [[inner_Z(reps[i], reps[j]) for j in range(6)] for i in range(6)]
P("")
row4 = {}
for nm in RINGS:
    if nm in ("Q", "Z"):
        G = G_Z
    elif nm == "Z/4":
        G = [[x % 4 for x in r] for r in G_Z]
    else:                       # F2 与 F4: 矩阵元在素域, 迹配对取值落在 F2
        G = [[x % 2 for x in r] for r in G_Z]
    vals = sorted({x for r in G for x in r})
    zs = sum(1 for r in G for x in r if x == 0)
    row4[nm] = f"{len(vals)} 档 / 零 {zs}"
    P(f"  {nm:<6} 档数 {len(vals):>2}  取值 {vals}   零格子 {zs}/36")
P4 = (row4["F2"] == row4["F4"] and row4["Z/4"] not in (row4["Z"], row4["F2"]))
P(f"  [P4] {'PASS' if P4 else 'FAIL'}  —— F4 逐格同 F2; Z/4 是第三档")
P(f"        对账 互洽（终） §1b.12 已落读数: Z 侧 6 档零 0/36 · F2 侧 13/36 "
  f"=> 本次 Z {row4['Z']} · F2 {row4['F2']}")

# ============================================================
# (3) 射影化
# ============================================================
H("(3) 射影化: |PG(2,q)| vs |A^3(q) \\ 0|")
P("  q   |PG(2,q)|=q^2+q+1   |A^3\\0|=q^3-1   相等?   |F_q^x|=q-1")
row3 = {}
for q, nm in ((2, "F2"), (3, None), (4, "F4")):
    pg, af = q * q + q + 1, q ** 3 - 1
    eq = (pg == af)
    P(f"  {q}        {pg:>4}            {af:>4}         {str(eq):<6}   {q-1}")
    if nm: row3[nm] = "相等" if eq else "不等"
for nm in ("Q", "Z", "Z/4"): row3[nm] = "不适用 (非域/非有限)"
P("  ⟹ 「去掉 0」= 射影化, 只在 |F_q^x| = 1 即 q = 2 时成立。")
P("     一般域上射影化是模掉标量群 F_q^x, 不是去掉一点。(互洽（全） §1b.10 CAUTION 已写)")
P5 = (row3["F2"] == "相等" and row3["F4"] == "不等")
P(f"  [P5] {'PASS' if P5 else 'FAIL'}")

# ============================================================
# 汇总: 五条 × 五环 的模式矩阵
# ============================================================
H("汇总 —— 五条在五个环上的读数模式")
rows = {"(1) 体心/半分": row1, "(2) 链映射符号": row2, "(3) 射影化": row3,
        "(4) 迹配对": row4, "(5) Tate H^": row5}
w = max(len(k) for k in rows) + 2
P("  " + "条目".ljust(w) + "".join(r.ljust(24) for r in RINGS))
P("  " + "-" * (w + 24 * 5))
for k, d in rows.items():
    P("  " + k.ljust(w) + "".join(str(d[r])[:23].ljust(24) for r in RINGS))

# ------------------------------------------------------------
# 规范化层 (上表分档出现 3, 而档数是「格子里写了多少个量」的函数,
#   不是数学的函数。① 那格若只写「指数 2」立刻塌成两档。
#   ⟹ 必须先做变换: 每行只装一个量, 且布尔化; 细读数拆成独立行。)
# ------------------------------------------------------------
H("规范化 —— 每行一个布尔谓词, 细读数单列")
P("  为什么必须这一步: 上表的分档来自格子里的字符串, 措辞多写一句就多一档。")
P("  ⑤ 那个 3 还叠了第二个错: |H^| 在 F2 得 2 / F4 得 4, 是跨不同域比基数,")
P("     按模长度两边都是 1。跨域比基数 = 量纲错。")

BOOL = {
    "① V = V+ (+) V- 成立?":      {"Q": True,  "Z": False, "Z/4": False, "F2": False, "F4": False},
    "①' V+ ∩ V- = 0?":            {"Q": True,  "Z": True,  "Z/4": False, "F2": False, "F4": False},
    "② 裸置换即链映射?":            {r: (row2[r] == "裸置换即链映射") for r in RINGS},
    "③ 射影化 = 去掉一点?":         {"Q": None,  "Z": None,  "Z/4": None,  "F2": True,  "F4": False},
    "④ 迹配对出现零格子?":          {r: (int(row4[r].split("零 ")[1]) > 0) for r in RINGS},
    "④' 档数 = Q 侧档数(6)?":       {r: (row4[r].split(" 档")[0] == "6") for r in RINGS},
    "⑤ Tate H^ = 0?":             {"Q": True,  "Z": False, "Z/4": False, "F2": False, "F4": False},
}
w2 = max(len(k) for k in BOOL) + 2
P("")
P("  " + "谓词".ljust(w2) + "".join(r.ljust(8) for r in RINGS))
P("  " + "-" * (w2 + 40))
for k, d in BOOL.items():
    P("  " + k.ljust(w2) + "".join(("—" if d[r] is None else ("真" if d[r] else "假")).ljust(8) for r in RINGS))

def cut(d):
    """布尔谓词在五环上切出的划分; None 记作独立第三类"""
    return tuple(2 if d[r] is None else (1 if d[r] else 0) for r in RINGS)

P("")
P("  " + "谓词".ljust(w2) + "切法 (环序 " + "/".join(RINGS) + ")")
cuts = {}
for k, d in BOOL.items():
    c = cut(d); cuts[k] = c
    P("  " + k.ljust(w2) + str(c))

groups = {}
for k, c in cuts.items(): groups.setdefault(c, []).append(k)
P("")
P("  合并同切法:")
for c, ks in groups.items():
    tag = "   <= 未被本组探针分开" if len(ks) > 1 else ""
    P(f"    {str(c):<20} {' | '.join(ks)}{tag}")

P("")
P("  三个环性质各自的切法 (对照):")
for i, nm in enumerate(("2 可逆", "2 = 0", "R^x 平凡")):
    P(f"    {str(tuple(1 if props[r][i] else 0 for r in RINGS)):<20} {nm}")
P(f"    {str(tuple(1 if r in ('Z/4','F2','F4') else 0 for r in RINGS)):<20} R 有 2-挠元")

P6 = (len(groups) == len(cuts))
P(f"\n  [P6] {'PASS' if P6 else 'FAIL'}  —— 布尔化后仍两两不同?")
P("  ⚠ 切法相同只说明「未被本组探针分开」, 不等于同因 (共用上游 != 冗余)。")

H("预注册判定")
for nm, ok, txt in (("P0", P0, "复形自检: 迹与 Lambda 对上 §1b.11"),
                    ("P1", P1, "(2) 的条件恰是 2=0"),
                    ("P2", P2, "(5) 的条件是 2 可逆, 非 char != 2; Z 为反例"),
                    ("P3", P3, "**作废** (1) 分三档比 (5) 细 —— 那个「细」是格子里多写"
                               "「交阶」造出来的, 非数学。规范化后 (1) 与 (5) 同切法。"),
                    ("P4", P4, "(4) F4 同 F2, Z/4 第三档"),
                    ("P5", P5, "(3) 只在 q=2 成立")):
    P(f"  {nm}  {'PASS' if ok else 'FAIL'}   {txt}")
P(f"  P6  {'PASS' if P6 else 'FAIL'}   五条两两不同因")
allp = [P0, P1, P2, P3, P4, P5, P6]
P(f"\n  合计 {sum(allp)}/{len(allp)} PASS" +
  ("   ⚠ 有 FAIL, 照报" if not all(allp) else "   ⚠ 全 PASS —— 证伪臂未咬到, 需警惕测试设计过松"))

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ring_probe_five_claims_results.txt")
with open(out, "w", encoding="utf-8") as f:
    f.write(_buf.getvalue())
print(f"\n[written] {out}")
