# -*- coding: utf-8 -*-
"""
what_the_body_layer_consumes.py

问题：E^2 -> E^3 的消耗账。3-胞层消耗多少，单位是什么，
      以及那笔消耗与「收进第 8 个点」（1D 容量 15 -> 21，增益 6 位）是不是同一笔。

辖域
  - 系数：F2（Betti 与秩）; 幺模性判定另取 Z（Smith 标准型）。
  - 载体：7 点 Fano 侧（单纯）· 8 点全单纯 · Z^3/2Z^3 立方（非单纯，CW）· 6 点控制臂。
  - 本脚本只测「载体已固定时的读数」。不回答「某一般对象等于多少 S^0」——分解不唯一。

读数单位（承 `谱序列 §3` 的桶账，勿换单位引用）
  - 桶容量(k)     := dim ker d_k          —— k 层能接住多少
  - 倒进去(k+1)   := rank d_{k+1}         —— (k+1) 层实际倒下来多少
  - 窟窿 b_k      := 桶容量(k) - 倒进去(k+1)
  - 滞留(k+1)     := dim ker d_{k+1}      —— 倒不下去、留在 (k+1) 层的

预注册闸（每一道都要机器去找一个它还不知道的东西；空闸不计）
  G1 [搜索] 35 个四面体的 d_3 像张成 ker d_2 的几维？须逐个求秩，事先不知。
  G2 [搜索] 杀光 b_2 最少要几个 3-胞？在随机序上跑秩-贪心 200 次取最小，
            并与线性代数下界比较（下界不等于可达性，可达性要搜）。
  G3 [搜索] 8 个握手 T^2 中，有几个容得下一个「四张面全在面集里」的四面体？
            搜索空间 8 x 35。`S0串联 §1b.35` 自称 0/8，本闸独立重跑。
  G4 [控制臂] 6 点全单纯复形上同一套读数器必须给出不同的数。
             若给同一组数，读数器对输入无反应，全部读数作废。
  G5 [换算搜索] 「收进第 8 个点」的增益住 1D 桶，3-胞消耗住 2D 桶。
             搜索一个常数 c 使 (2D 消耗) = c * (1D 增益) 在 >=2 个载体上同时成立。
             找不到 ⟹ 两笔账不可换算，「是不是同一笔」判否。
  G6 [搜索] `W2 §4.5(5)` 表中 C' 行自述 (b0,b1,b2)=(1,0,14) 且 chi=15。
            在 V in {7,8} x 可用面数 x T=14 的 f-向量空间里搜一个满足 chi=15 的组合，
            报出它是否落在该文档所述的构造范围内。
  G7 [证伪臂] 预期至少一条断言会失败。FAIL 照报，不模糊。
"""

import itertools
import random
import numpy as np
from sympy import Matrix
from sympy.matrices.normalforms import smith_normal_form

random.seed(20260901)


# ---------- F2 线性代数 ----------

def f2_rank(rows):
    """rows: list[int] 位掩码。返回 F2 秩。"""
    basis = []
    r = 0
    for v in rows:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
            basis.sort(reverse=True)
            r += 1
    return r


def f2_rank_matrix(mat, ncols):
    """mat: list[list[int]] 0/1 行向量。"""
    rows = []
    for row in mat:
        m = 0
        for j, x in enumerate(row):
            if x % 2:
                m |= (1 << j)
        rows.append(m)
    return f2_rank(rows)


# ---------- 单纯复形 ----------

class Simplicial:
    def __init__(self, name, cells):
        """cells[k] = 有序列表，每项为顶点 frozenset。cells[0] 是顶点。"""
        self.name = name
        self.cells = cells
        self.index = [{c: i for i, c in enumerate(lst)} for lst in cells]

    def boundary(self, k):
        """d_k : C_k -> C_{k-1}，返回 numpy 0/1 矩阵 (len(C_{k-1}) x len(C_k))。"""
        if k <= 0 or k >= len(self.cells):
            return np.zeros((0, 0), dtype=np.int8)
        rows = len(self.cells[k - 1])
        cols = len(self.cells[k])
        M = np.zeros((rows, cols), dtype=np.int8)
        for j, c in enumerate(self.cells[k]):
            for v in c:
                face = c - {v}
                i = self.index[k - 1].get(face)
                if i is not None:
                    M[i, j] = 1
        return M


def ledger(cx, top):
    """返回逐层读数：f 向量、rank d_k、dim ker d_k、Betti。全部 F2。"""
    f = [len(cx.cells[k]) if k < len(cx.cells) else 0 for k in range(top + 1)]
    rank = [0] * (top + 2)
    for k in range(1, top + 1):
        M = cx.boundary(k)
        if M.size == 0:
            rank[k] = 0
        else:
            rank[k] = f2_rank_matrix(M.T.tolist(), M.shape[0])
    ker = [f[k] - rank[k] for k in range(top + 1)]
    betti = [ker[k] - rank[k + 1] for k in range(top + 1)]
    return dict(f=f, rank=rank, ker=ker, betti=betti)


# ---------- 载体 ----------

PTS7 = [1, 2, 3, 4, 5, 6, 7]
FANO_LINES = [frozenset(t) for t in itertools.combinations(PTS7, 3)
              if t[0] ^ t[1] ^ t[2] == 0]
ALL_TRI7 = [frozenset(t) for t in itertools.combinations(PTS7, 3)]
ALL_TET7 = [frozenset(t) for t in itertools.combinations(PTS7, 4)]
AFFINE_PLANES = [frozenset(t) for t in itertools.combinations(PTS7, 4)
                 if t[0] ^ t[1] ^ t[2] ^ t[3] == 0]

V7 = [frozenset([p]) for p in PTS7]
E7 = [frozenset(t) for t in itertools.combinations(PTS7, 2)]


def sts7_all():
    """7 点上全部 Steiner 三元系（30 个），每个 7 条线。"""
    out = []
    tris = ALL_TRI7
    n = len(tris)
    # 每条边恰被覆盖一次
    def rec(chosen, covered):
        if len(chosen) == 7:
            out.append(list(chosen))
            return
        # 取尚未覆盖的最小边
        target = None
        for e in E7:
            if e not in covered:
                target = e
                break
        if target is None:
            return
        for t in tris:
            if target <= t:
                edges = [frozenset(p) for p in itertools.combinations(sorted(t), 2)]
                if any(e in covered for e in edges):
                    continue
                chosen.append(t)
                for e in edges:
                    covered.add(e)
                rec(chosen, covered)
                chosen.pop()
                for e in edges:
                    covered.discard(e)
    rec([], set())
    return out


# ---------- 立方 3-环面 Z^3/2Z^3（非单纯，CW） ----------

class Cubical:
    """cell = (base in F2^3, frozenset of directions)。"""
    def __init__(self):
        self.name = "Z^3/2Z^3 立方 3-环面"
        self.cells = []
        for k in range(4):
            lst = []
            for v in range(8):
                for S in itertools.combinations(range(3), k):
                    lst.append((v, frozenset(S)))
            self.cells.append(lst)
        self.index = [{c: i for i, c in enumerate(lst)} for lst in self.cells]

    def boundary(self, k):
        if k <= 0 or k >= len(self.cells):
            return np.zeros((0, 0), dtype=np.int8)
        rows, cols = len(self.cells[k - 1]), len(self.cells[k])
        M = np.zeros((rows, cols), dtype=np.int8)
        for j, (v, S) in enumerate(self.cells[k]):
            for i_dir in S:
                T = S - {i_dir}
                for w in (v, v ^ (1 << i_dir)):
                    i = self.index[k - 1][(w, T)]
                    M[i, j] ^= 1          # F2：同一面出现两次即抵消
        return M


# ---------- 组装 ----------

def build(name, tris, tets=None, pts=None, edges=None):
    pts = pts if pts is not None else V7
    edges = edges if edges is not None else E7
    cells = [pts, edges, list(tris)]
    if tets is not None:
        cells.append(list(tets))
    return Simplicial(name, cells)


def report(cx, top, note=""):
    L = ledger(cx, top)
    print(f"\n--- {cx.name} {note}")
    print(f"    f 向量        : {L['f']}")
    print(f"    rank d_k      : {[L['rank'][k] for k in range(1, top + 1)]}  (k=1..{top})")
    print(f"    dim ker d_k   : {L['ker']}")
    print(f"    Betti (F2)    : {L['betti']}")
    for k in range(0, top):
        cap = L['ker'][k]
        poured = L['rank'][k + 1]
        print(f"    桶{k}: 容量 {cap:3d} | {k+1} 层倒进 {poured:3d} "
              f"| 窟窿 b{k} = {cap - poured:3d} | 滞留 ker d_{k+1} = {L['ker'][k+1]:3d}")
    return L


print("=" * 78)
print("E^2 -> E^3 消耗账")
print("=" * 78)

print(f"\n[基线] Fano 线 {len(FANO_LINES)} 条 · 仿射平面 {len(AFFINE_PLANES)} 个 "
      f"· 候选三角 {len(ALL_TRI7)} · 候选四面体 {len(ALL_TET7)}")

STS = sts7_all()
print(f"[基线] STS(7) 枚举得 {len(STS)} 个（应为 30）")

# 找一个握手解：Fano 的互补 STS（无公共块）
FANO_SET = set(FANO_LINES)
handshakes = [s for s in STS if not (set(s) & FANO_SET)]
print(f"[基线] 与标准 Fano 无公共块的 STS：{len(handshakes)} 个（应为 8）")

# --- 各载体 ---
L_fano = report(build("单 Fano 复形 (7,21,7)", FANO_LINES), 2)
HS0 = FANO_LINES + handshakes[0]
L_hs = report(build("握手 T^2 (7,21,14)", HS0), 2)
L_35 = report(build("全 35 面复形 (7,21,35)", ALL_TRI7), 2)
L_35_aff = report(build("全 35 面 + 7 仿射平面作 3-胞", ALL_TRI7, AFFINE_PLANES), 3)
L_35_all = report(build("全 35 面 + 全 35 四面体", ALL_TRI7, ALL_TET7), 3)

PTS8 = list(range(8))
V8 = [frozenset([p]) for p in PTS8]
E8 = [frozenset(t) for t in itertools.combinations(PTS8, 2)]
TRI8 = [frozenset(t) for t in itertools.combinations(PTS8, 3)]
TET8 = [frozenset(t) for t in itertools.combinations(PTS8, 4)]
L_k8 = report(build("8 点全单纯 (8,28,56,70)", TRI8, TET8, pts=V8, edges=E8), 3)

cub = Cubical()
L_cub = report(cub, 3)

# G4 控制臂
PTS6 = list(range(6))
V6 = [frozenset([p]) for p in PTS6]
E6 = [frozenset(t) for t in itertools.combinations(PTS6, 2)]
TRI6 = [frozenset(t) for t in itertools.combinations(PTS6, 3)]
TET6 = [frozenset(t) for t in itertools.combinations(PTS6, 4)]
L_k6 = report(build("[控制臂] 6 点全单纯", TRI6, TET6, pts=V6, edges=E6), 3)

print("\n" + "=" * 78)
print("闸")
print("=" * 78)

results = []

# ---- G1：35 个四面体的 d_3 像张成 ker d_2 的几维（搜索：逐个求秩）----
cx35 = build("full35", ALL_TRI7, ALL_TET7)
d3 = cx35.boundary(3)
span = f2_rank_matrix(d3.T.tolist(), d3.shape[0])
cap2 = L_35['ker'][2]
G1 = (span == cap2)
results.append(("G1 35 个四面体的像张成 ker d_2 全部",
                f"span={span} / 容量={cap2}", G1))
print(f"G1 [搜索] 3-胞层像的维数 = {span}，2D 桶容量 = {cap2} "
      f"⟹ {'张满' if G1 else '张不满，差 %d' % (cap2 - span)}")

# ---- G2：杀光 b_2 最少要几个 3-胞（随机序秩-贪心 x200）----
def greedy_min(dmat, target_rank):
    cols = list(range(dmat.shape[1]))
    best = None
    for _ in range(200):
        random.shuffle(cols)
        basis = []
        used = 0
        r = 0
        for j in cols:
            v = 0
            for i in range(dmat.shape[0]):
                if dmat[i, j] % 2:
                    v |= (1 << i)
            w = v
            for b in basis:
                w = min(w, w ^ b)
            if w:
                basis.append(w)
                basis.sort(reverse=True)
                r += 1
                used += 1
            if r == target_rank:
                break
        if r == target_rank and (best is None or used < best):
            best = used
    return best

m2 = greedy_min(d3, span)
G2 = (m2 == span)
results.append(("G2 最少 3-胞数 = 像的维数（无冗余可省）",
                f"搜到 {m2}，像维数 {span}", G2))
print(f"G2 [搜索] 200 个随机序上，杀到满秩最少用 {m2} 个 3-胞；像维数 {span}")

# ---- G3：8 个握手 T^2 中容得下几个「四面全在面集」的四面体 ----
g3_counts = []
for hs in handshakes:
    faceset = set(FANO_LINES) | set(hs)
    cnt = 0
    for tet in ALL_TET7:
        faces = [tet - {v} for v in tet]
        if all(f in faceset for f in faces):
            cnt += 1
    g3_counts.append(cnt)
G3 = (sum(g3_counts) == 0)
results.append(("G3 握手闭曲面装不下整个 3-胞的边界",
                f"逐个计数 {g3_counts}", G3))
print(f"G3 [搜索] 8 个握手上「四张面全在面集」的四面体数：{g3_counts} "
      f"⟹ 总计 {sum(g3_counts)}")

# ---- G6 前置：C' 的 chi 搜索 ----
print("\nG6 [搜索] 在 V∈{7,8} 的 f-向量空间里搜 chi=15 且 T=14 的组合：")
g6_hits = []
for V, Emax, Fmax in [(7, 21, 35), (8, 28, 56)]:
    for E in range(V - 1, Emax + 1):
        for F in range(0, Fmax + 1):
            if V - E + F - 14 == 15:
                g6_hits.append((V, E, F, 14))
doc_range = [h for h in g6_hits if (h[0], h[1]) in [(7, 21), (8, 28)]]
for h in doc_range[:12]:
    print(f"      (V,E,F,T) = {h}")
print(f"      命中 {len(g6_hits)} 组；其中 (V,E)=(7,21) 的有 "
      f"{len([h for h in g6_hits if h[:2] == (7, 21)])} 组，"
      f"(V,E)=(8,28) 的有 {len([h for h in g6_hits if h[:2] == (8, 28)])} 组")
G6 = (len([h for h in g6_hits if h[:2] == (7, 21)]) == 0)
results.append(("G6 chi=15 & T=14 在 7 点 21 边上无解（须换载体）",
                f"7 点侧 {len([h for h in g6_hits if h[:2] == (7,21)])} 组", G6))

# ---- G2b：7 个仿射平面作 3-胞时的 Z-幺模性（W2 自称 14x14 幺模）----
cx_aff = build("aff", ALL_TRI7, AFFINE_PLANES)
d3a = cx_aff.boundary(3).astype(int)
# 取列空间的 Z-SNF
M = Matrix(d3a.tolist())
snf = smith_normal_form(M)
diag = [snf[i, i] for i in range(min(snf.shape)) if snf[i, i] != 0]
G2b = all(abs(x) == 1 for x in diag)
results.append(("G2b 7 个仿射平面的 d_3 在 Z 上 SNF 全 1",
                f"对角 {diag}", G2b))
print(f"\nG2b [Z 侧] 7 个仿射平面 d_3 的 SNF 非零对角：{diag}")

d3all = cx35.boundary(3).astype(int)
snf_all = smith_normal_form(Matrix(d3all.tolist()))
diag_all = [snf_all[i, i] for i in range(min(snf_all.shape)) if snf_all[i, i] != 0]
print(f"      全 35 四面体 d_3 的 SNF 非零对角：全 1 = "
      f"{all(abs(x) == 1 for x in diag_all)}，秩 {len(diag_all)}")

# ---- G4 控制臂 ----
same = (L_k6['betti'] == L_35_all['betti'] and L_k6['ker'] == L_35_all['ker'])
G4 = not same
results.append(("G4 控制臂：6 点读数与 7 点不同（读数器对输入有反应）",
                f"6点 Betti={L_k6['betti']} vs 7点 Betti={L_35_all['betti']}", G4))
print(f"\nG4 [控制臂] 6 点 Betti {L_k6['betti']} vs 7 点全填 Betti {L_35_all['betti']}")

# ---- G5 换算搜索：1D 增益 vs 2D 消耗 ----
# 1D 侧：7 点 -> 8 点，容量 15 -> 21，增益 6（复现 §8.5）
cap1_7 = f2_rank_matrix(build("x", []).boundary(1).T.tolist(), 7)
cap1_7 = 21 - cap1_7
cx8_1 = Simplicial("x8", [V8, E8, []])
cap1_8 = 28 - f2_rank_matrix(cx8_1.boundary(1).T.tolist(), 8)
gain_1d = cap1_8 - cap1_7
print(f"\nG5 [换算搜索] 1D 桶：7 点容量 {cap1_7} -> 8 点容量 {cap1_8}，增益 {gain_1d}")

# 2D 侧消耗：各载体上 rank d_3
cons = {
    "全35面+7仿射平面": L_35_aff['rank'][3],
    "全35面+全35四面体": L_35_all['rank'][3],
    "8 点全单纯": L_k8['rank'][3],
    "立方 3-环面": L_cub['rank'][3],
}
print("      2D 桶消耗 rank d_3：")
for k, v in cons.items():
    print(f"        {k:22s} {v}")
ratios = {k: (v / gain_1d if gain_1d else None) for k, v in cons.items()}
distinct = set(round(r, 6) for r in ratios.values())
G5 = (len(distinct) > 1)
results.append(("G5 无单一常数 c 使 2D 消耗 = c x 1D 增益（两笔账不可换算）",
                f"比值集合 {sorted(distinct)}", G5))
print(f"      比值 (2D消耗 / 1D增益={gain_1d})："
      f"{ {k: round(r,3) for k, r in ratios.items()} }")
print(f"      不同比值 {len(distinct)} 个 ⟹ "
      f"{'无单一换算常数' if G5 else '存在单一换算常数'}")

print("\n" + "=" * 78)
print("闸读数")
print("=" * 78)
npass = 0
for name, detail, ok in results:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}\n         {detail}")
    npass += ok
print(f"\n  {npass}/{len(results)} PASS")
print("\n注：本脚本的闸有真搜索的是 G1/G2/G3/G5/G6（机器须去找它不知道的数）；"
      "\n    G2b/G4 是对照，不单独承重。")


print("\n" + "=" * 78)
print("追加：闭曲面上开一个 3-胞的价签（子集扩张，非系统外购） · 以及 `W2 §4.5(5)` 的 b2=14 复现搜索")
print("=" * 78)

# ---- G8 [搜索] 握手闭曲面上，一个四面体最多有几张面已在面集里；
#      差额即「要开一个 3-胞，须把面子集从 14 张扩到几张」。
#      ⚠ 那些面本就在 35 张候选全集内，不是系统外的新元素：
#      「外于这个子集」与「外于系统」是两读，混用即 `谱序列 §9` 撤销的那步滑动。
buy = []
for hs in handshakes:
    faceset = set(FANO_LINES) | set(hs)
    best = max(sum(1 for v in tet if (tet - {v}) in faceset) for tet in ALL_TET7)
    buy.append(4 - best)
G8 = (len(set(buy)) == 1 and buy[0] > 0)
print(f"G8 [搜索] 8 个握手上，开一个 3-胞须从全集补进子集的面数：{buy}")
print(f"          ⟹ rank d_3 在闭曲面载体上恒为 0：2D 桶容量 "
      f"{ledger(build('t', HS0), 2)['ker'][2]}，可倒入 0")

# ---- G9 [搜索] 子集扩张之后闭合还成立吗：每条边恰两张面
def edge_mult(faceset):
    m = {}
    for f in faceset:
        for e in itertools.combinations(sorted(f), 2):
            m[frozenset(e)] = m.get(frozenset(e), 0) + 1
    return m

hs0_faces = set(FANO_LINES) | set(handshakes[0])
base_mult = edge_mult(hs0_faces)
print(f"G9 [搜索] 握手面集的边重数分布：{sorted(set(base_mult.values()))}（闭合 ⟺ 恒为 2）")
broken = []
for tet in ALL_TET7:
    need = [tet - {v} for v in tet if (tet - {v}) not in hs0_faces]
    newset = hs0_faces | set(need)
    mm = edge_mult(newset)
    over = sum(1 for v in mm.values() if v != 2)
    broken.append(over)
G9 = (min(broken) > 0)
print(f"          补进任一四面体所缺的面后，重数 != 2 的边数最小值 = {min(broken)}"
      f"（0 表示仍闭合）")

# ---- G10 [搜索] b2 = 14 的复现：扫自然面集
print("\nG10 [搜索] 7 点 21 边上，各自然面集的 b2：")
NONFANO = [t for t in ALL_TRI7 if t not in FANO_SET]
cands = {
    "7 条 Fano 线": FANO_LINES,
    "14 张握手面": HS0,
    "28 张非 Fano": NONFANO,
    "35 张全部": ALL_TRI7,
}
b2_seen = {}
for nm, fs in cands.items():
    L = ledger(build(nm, fs), 2)
    b2_seen[nm] = L['ker'][2]
    print(f"      {nm:14s} F={len(fs):3d}  rank d_2={L['rank'][2]:3d}  "
          f"b2 = ker d_2 = {L['ker'][2]:3d}")
# 反解：b2=14 需要多少张面
print(f"      反解：面集张满圈空间时 b2 = F - 15 ⟹ b2=14 须 F = 29 张，"
      f"非上表任一自然面集")
G10 = (14 not in b2_seen.values())
print(f"      ⟹ b2=14 在四个自然面集上{'零命中' if G10 else '有命中'}")

# ---- G11 [搜索] 8 点侧是否给出 14
print("\nG11 [搜索] 8 点 28 边上，加原点作锥后的读数：")
cone_faces = list(ALL_TRI7)
ORIGIN = 0
for e in E7:
    cone_faces.append(frozenset(set(e) | {ORIGIN}))
cone_tets = [frozenset(set(t) | {ORIGIN}) for t in ALL_TRI7] + list(ALL_TET7)
Lc = report(build("全35面 + 以原点作锥", cone_faces, cone_tets,
                  pts=V8, edges=E8[:]), 3)
G11 = (Lc['betti'][1] == 0 and Lc['betti'][2] == 0)

print("\n" + "=" * 78)
print("追加闸读数")
print("=" * 78)
extra = [
    ("G8 闭曲面上开 3-胞须扩张面子集（价签 > 0，故 rank d_3 = 0）", f"须补进的面数 {buy}", G8),
    ("G9 子集扩张后闭合被破坏（无免费开腔）", f"最小破坏边数 {min(broken)}", G9),
    ("G10 `W2 §4.5(5)` 的 b2=14 在 7 点四个自然面集上未复现",
     f"实测 b2 = {list(b2_seen.values())}", G10),
    ("G11 原点作锥后 b1=b2=0（`W2` 末行方向可复现）",
     f"Betti {Lc['betti']}", G11),
]
for name, detail, ok in extra:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}\n         {detail}")
print(f"\n  {sum(o for _,_,o in extra)}/{len(extra)} PASS")
