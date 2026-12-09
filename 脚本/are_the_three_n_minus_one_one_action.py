"""
are_the_three_n_minus_one_one_action.py

算什么：W³ 刚性摆法 T 面集（88 面，𝔽₂）上登记的三处「N − 1」是不是同一个群作用。
  ①  四轴全和。两个候选对象（同一个名字「ℤ⁴ 核 ＝ 四轴全和」下）：
       ①a ℤ⁴ → ℤ³，e_i ↦ t_i（Σtᵢ ＝ 0，核 ℤ·𝟙；`W³` ⑧ 行）；G 以带符号置换 (π, ε) 作用于 ℤ⁴。
       ①b 𝔽₂⁴ → Z/B，e_i ↦ p_i（第 i 个 S⁰ 两端胞闭链之和；`how_do_four_s0_glue_the_full_sum.py` G1）。
  ②  同号类 C₊：4 个环面 → 12 张穿原点面上的限制，秩 3，核 ＝ 四环面全和。
  ③  跨类：8 条 3＋1 号胞平面闭链 → Z/B，秩 7，核 ＝ 8 条全和。
读：每处的 (作用群, 被作用集合, 轨道数, 点稳定子阶与共轭类) · 集合间 G-等变映射的个数（穷举：传递集上
    等变映射由一点之像决定，逐个候选像验 24 个元）· 线性层面：①b 是否 ＝ ③ ∘ 转移 · ② 在全 G 下的核 ·
    ③ 在 G⁺ 下的核 · 各置换模的 1 维子模个数（「传递 ⟹ 全和线」这条标准事实的逐处读数）·
    ②|G⁺ 与 ①b|G⁺ 的像作为模是否同构（显式构造同构并逐元验）。
辖域：典范标号、正规基、𝔽₂（①a 用 ℤ）；面集与 G 的构造取自同目录 `how_do_the_two_splittings_of_29_cross.py` /
      `does_the_carry_refuse_a_symmetric_complement.py`；G ＝ O_h 中保 88 面的 24 元；全量。
      「①a 与 `边界层析` 𝟙 轴是否一物」不在本脚本证据面内。
秩：两条独立实现（手写位掩码 rank_bitmask ＋ galois.GF(2) 矩阵秩），每次求秩都比对。
预注册（运行前写）：
  P1 8 条胞闭链（Y₈）与 8 份拷贝（X₈）作为 G-集同构；恰 2 个等变双射（|N_G(C₃)/C₃| ＝ 2），
     「少数号拷贝」映射是其中之一。FAIL 格：稳定子阶不等／不共轭／等变双射个数 ≠ 2／少数号映射不等变。
  P2 从 4 轴（X₄，稳定子阶 6）到 Y₈ 或 X₈ 的 G-等变映射个数 ＝ 0；Y₈ → X₄ 恰 1 个。FAIL 格：个数不符。
  P3 ① b ＝ ③ ∘ 转移：p_i ＝ 该轴两条胞闭链之和（逐向量相等），且由 ③ 的核反推 ①b 的核 ＝ {0, 𝟙₄}。FAIL 格：任一不等。
  P4 ② 在全 G 下（8 个环面 → 12 张穿原点面）核维数 ＝ 2 ＝ span(𝟙₊, 𝟙₋)，不是 1。FAIL 格：核维数 ≠ 2。
  P5 ③ 在 G⁺ 下（Y₈ 分两个 4 点轨道）：两条轨道全和线各自不在核内，核仍 ＝ 𝟙₈。FAIL 格：某轨道全和在核内。
  P6 ①a：G 在核 ℤ𝟙 上作用为 ε（g𝟙 ＝ ε(g)𝟙，24/24），ε 在 G 上非平凡（12 个 −）；①a 模 2 后秩 ＝ 1（不是 3）。
     FAIL 格：任一元不符／模 2 秩 ≠ 1。
  P7 每个传递置换模恰 1 个 1 维子模（全和线）：𝔽₂[X₈] 于 G · 𝔽₂[X₄] 于 G · 𝔽₂[X₈⁺] 于 G⁺ · 𝔽₂[X₈] 于 G⁺ 有 3 个
     （两轨道各一 ＋ 和）。FAIL 格：个数不符。
"""
import io
import itertools
import contextlib
from collections import Counter
from functools import reduce

import numpy as np
import galois

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/how_do_the_two_splittings_of_29_cross.py"
OUT = BASE + "/are_the_three_n_minus_one_one_action_results.txt"
_LOG = []
GF2 = galois.GF(2)


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


src = io.open(SRC, encoding="utf-8").read()
src = src[:src.index("io.open(OUT")]          # 不改写源脚本的结果文件
g = {"__name__": "reuse"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, SRC, "exec"), g)
ALL, gi, zall, zp, zm = g["ALL"], g["gi"], g["zall"], g["zp"], g["zm"]
cells31, cell_plane, AXES_OF, HSMASK = g["cells31"], g["cell_plane"], g["AXES_OF"], g["HSMASK"]
zvecs, rank_bm, LOC, plus, minus, in_span0 = g["zvecs"], g["rank_bitmask"], g["LOC"], g["plus"], g["minus"], g["in_span"]
NF = len(ALL)
RANK_CALLS = [0, 0]


def rank(vs, nbits=None):
    vs = list(vs)
    r1 = rank_bm(vs) if vs else 0
    nb = nbits or max([v.bit_length() for v in vs] + [1])
    if vs:
        M = GF2(np.array([[(v >> j) & 1 for j in range(nb)] for v in vs], dtype=int))
        r2 = int(np.linalg.matrix_rank(M))
    else:
        r2 = 0
    RANK_CALLS[0] += 1
    RANK_CALLS[1] += r1 == r2
    assert r1 == r2, ("两条秩实现不一致", r1, r2)
    return r1


def in_span(v, vs):
    return rank(list(vs) + [v]) == rank(vs)


B = zp + zm
rB = rank(B)
assert rank(zall) == 29 and rB == 22

# ---------- G：O_h 中保 88 面者，带 (π, ε) ----------
faceset = set(ALL)
AX = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
G = []   # 每元：dict(mv=坐标映射, fp=面置换, pi=轴置换, eps)
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        mv = lambda p, perm=perm, signs=signs: tuple(signs[i] * p[perm[i]] for i in range(3))
        img = [frozenset(mv(p) for p in f) for f in ALL]
        if set(img) != faceset:
            continue
        pi, eps = [], set()
        for t in AX:
            u = mv(t)
            j = next(j for j, s in enumerate(AX) if s == u or tuple(-x for x in s) == u)
            pi.append(j)
            eps.add(1 if u == AX[j] else -1)
        assert len(eps) == 1
        G.append(dict(mv=mv, fp=[gi[f] for f in img], pi=tuple(pi), eps=eps.pop(), key=(perm, signs)))
assert len(G) == 24
NG = len(G)


def act_vec(e, v):
    out, i = 0, 0
    while v:
        if v & 1:
            out |= 1 << e["fp"][i]
        v >>= 1
        i += 1
    return out


def compose_key(a, b):
    """返回 a∘b 在 G 中的下标（按坐标映射在三个基向量上的作用比对）。"""
    pts = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    im = [a["mv"](b["mv"](p)) for p in pts]
    return next(k for k, c in enumerate(G) if [c["mv"](p) for p in pts] == im)


MUL = [[compose_key(a, b) for b in G] for a in G]
ID = next(k for k, e in enumerate(G) if e["key"] == ((0, 1, 2), (1, 1, 1)))
INV = [next(j for j in range(NG) if MUL[i][j] == ID) for i in range(NG)]
GP = [k for k in range(NG) if G[k]["eps"] == 1]
log(f"G 阶 {NG} · ε＝＋ 子群 G⁺ 阶 {len(GP)} · sgn π 全为 ＋ {all(Counter(itertools.combinations(e['pi'],2)) is not None and sum(1 for a,b in itertools.combinations(range(4),2) if e['pi'][a]>e['pi'][b])%2==0 for e in G)}")
# (π, ε) 是否单射（G ≅ A₄ × C₂ 的读数）
log(f"(π, ε) 单射 {len({(e['pi'], e['eps']) for e in G}) == NG} · 像中 π 的个数 {len({e['pi'] for e in G})}（A₄ ＝ 12）")
ordc = Counter()
for k in range(NG):
    x, n = k, 1
    while x != ID:
        x, n = MUL[x][k], n + 1
    ordc[n] += 1
log(f"G 元素阶分布 {dict(sorted(ordc.items()))}（A₄×C₂：1:1, 2:7, 3:8, 6:8）")

# ---------- 四个 G-集 ----------
# X8：8 份拷贝（顶点集）；X4：4 轴；Y8：8 个 3＋1 号胞（以胞闭链向量为点）；X2：两个同号类
copy_pts = [frozenset(LOC[b]) for b in range(8)]
cidx = {s: b for b, s in enumerate(copy_pts)}
ACT_X8 = [[cidx[frozenset(e["mv"](p) for p in copy_pts[b])] for b in range(8)] for e in G]
ACT_X4 = [list(e["pi"]) for e in G]
yidx = {v: i for i, v in enumerate(cell_plane)}
ACT_Y8 = [[yidx[act_vec(e, v)] for v in cell_plane] for e in G]
cls = [0 if AXES_OF[b][1] > 0 else 1 for b in range(8)]
ACT_X2 = [[0, 1] if e["eps"] == 1 else [1, 0] for e in G]
# 轴映射 X8 → X4 的等变性（检核 G 在拷贝上的作用与 (π, ε) 一致）
ok_ax = all(AXES_OF[ACT_X8[k][b]] == (G[k]["pi"][AXES_OF[b][0]], G[k]["eps"] * AXES_OF[b][1]) for k in range(NG) for b in range(8))
log(f"拷贝作用与 (π, ε) 一致（b 在轴 i 的 ± 端 ↦ πi 轴的 ε·± 端）{ok_ax} 192/192" if ok_ax else "拷贝作用与 (π, ε) 不一致")

# 胞闭链的作用 ＝ 胞（拷贝四元组）的作用？
cellset = [frozenset(S) for S in cells31]
ok_cell = all(frozenset(ACT_X8[k][b] for b in cellset[i]) == cellset[ACT_Y8[k][i]] for k in range(NG) for i in range(8))
log(f"胞闭链上的作用 ＝ 胞（4 份拷贝之集）上的作用 {ok_cell}")


def orbits(act, pts, grp):
    seen, out = set(), []
    for x in pts:
        if x in seen:
            continue
        o = {act[k][x] for k in grp}
        seen |= o
        out.append(sorted(o))
    return out


def stab(act, x, grp):
    return frozenset(k for k in grp if act[k][x] == x)


def conj(H, k):
    return frozenset(MUL[MUL[k][h]][INV[k]] for h in H)


def same_class(H1, H2, grp):
    return any(conj(H1, k) == H2 for k in grp)


SETS = {"X8 拷贝": (ACT_X8, 8), "Y8 胞闭链": (ACT_Y8, 8), "X4 轴": (ACT_X4, 4), "X2 同号类": (ACT_X2, 2)}
log("\n== G-集读数 ==")
STAB0 = {}
for grp_name, grp in (("G", list(range(NG))), ("G⁺", GP)):
    for name, (act, n) in SETS.items():
        ob = orbits(act, range(n), grp)
        H = stab(act, ob[0][0], grp)
        oh = Counter()
        for h in H:
            x, m = h, 1
            while x != ID:
                x, m = MUL[x][h], m + 1
            oh[m] += 1
        has_mI = any(G[h]["key"] == ((0, 1, 2), (-1, -1, -1)) for h in H)
        STAB0[(grp_name, name)] = H
        log(f"  {grp_name} 作用于 {name}：轨道 {len(ob)} 个，长 {[len(o) for o in ob]} · 点稳定子阶 {len(H)} · 元素阶 {dict(sorted(oh.items()))} · 含 −I {has_mI}")
H_X8, H_Y8, H_X4 = STAB0[("G", "X8 拷贝")], STAB0[("G", "Y8 胞闭链")], STAB0[("G", "X4 轴")]
log(f"  Stab_G(X8 点) 与 Stab_G(Y8 点) 共轭 {same_class(H_X8, H_Y8, range(NG))} · Stab_G(X8) ⊂ 某个 Stab_G(X4) 的共轭 {any(H_X8 <= conj(H_X4, k) for k in range(NG))}"
    f" · Stab_G(X4) ⊂ 某个 Stab_G(X8) 的共轭 {any(H_X4 <= conj(H_X8, k) for k in range(NG))}")
# 阶 3 子群在 G 中共轭类数
c3 = {frozenset({ID, k, MUL[k][k]}) for k in range(NG) if ordc and MUL[MUL[k][k]][k] == ID and k != ID}
c3cls = []
for H in c3:
    if not any(same_class(H, K, range(NG)) for K in c3cls):
        c3cls.append(H)
log(f"  G 的阶 3 子群 {len(c3)} 个，共轭类 {len(c3cls)} 个 ⟹ 稳定子阶 3 的传递 G-集只有一种")


def equivariant_maps(actA, nA, actB, nB, grp):
    """传递 A：枚举 a₀ 之像 y，扩成映射并逐元验等变。返回全部等变映射。"""
    a0 = 0
    orbitA = {}
    for k in grp:
        orbitA.setdefault(actA[k][a0], k)
    assert len(orbitA) == nA, "A 非传递"
    out = []
    for y in range(nB):
        f = {a: actB[k][y] for a, k in orbitA.items()}
        if all(f[actA[k][a]] == actB[k][f[a]] for k in grp for a in range(nA)):
            out.append(tuple(f[a] for a in range(nA)))
    return out


log("\n== G-等变映射（穷举，传递源集由一点之像决定）==")
EM = {}
pairs = [("Y8 胞闭链", "X8 拷贝"), ("X8 拷贝", "Y8 胞闭链"), ("Y8 胞闭链", "X4 轴"), ("X8 拷贝", "X4 轴"),
         ("X4 轴", "Y8 胞闭链"), ("X4 轴", "X8 拷贝"), ("Y8 胞闭链", "X2 同号类"), ("X8 拷贝", "X2 同号类")]
for a, b in pairs:
    ms = equivariant_maps(SETS[a][0], SETS[a][1], SETS[b][0], SETS[b][1], range(NG))
    EM[(a, b)] = ms
    nbij = sum(1 for m in ms if len(set(m)) == SETS[a][1] == SETS[b][1])
    log(f"  {a} → {b}：等变映射 {len(ms)} 个（其中双射 {nbij}）")
# 少数号拷贝映射
minority = []
for S in cells31:
    sg = Counter(AXES_OF[b][1] for b in S)
    mnr = min(sg, key=sg.get)
    minority.append(next(b for b in S if AXES_OF[b][1] == mnr))
minority = tuple(minority)
log(f"  少数号拷贝 Y8 → X8 ＝ {minority} · 在等变双射之列 {minority in EM[('Y8 胞闭链', 'X8 拷贝')]}")
anti = tuple(next(c for c in range(8) if AXES_OF[c] == (AXES_OF[b][0], -AXES_OF[b][1])) for b in minority)
log(f"  另一个等变双射 ＝ 少数号拷贝的对径 {anti in EM[('Y8 胞闭链', 'X8 拷贝')]}")
p1 = (same_class(H_X8, H_Y8, range(NG)) and len(H_X8) == len(H_Y8) == 3
      and sum(1 for m in EM[("Y8 胞闭链", "X8 拷贝")] if len(set(m)) == 8) == 2 and minority in EM[("Y8 胞闭链", "X8 拷贝")])
log(f"P1 Y8 ≅ X8（G-集），恰 2 个等变双射，少数号映射在内 : {'PASS' if p1 else 'FAIL'}")
p2 = (len(EM[("X4 轴", "Y8 胞闭链")]) == 0 and len(EM[("X4 轴", "X8 拷贝")]) == 0 and len(EM[("Y8 胞闭链", "X4 轴")]) == 1)
log(f"P2 X4 → Y8／X8 无等变映射，Y8 → X4 恰 1 个 : {'PASS' if p2 else 'FAIL'}")
mnr_axis = tuple(AXES_OF[b][0] for b in minority)
log(f"  Y8 → X4 那一个 ＝ 少数号所在轴 {EM[('Y8 胞闭链', 'X4 轴')] == [mnr_axis]}")

# ---------- 线性层 ----------
log("\n== 线性层 ==")
# ③：𝔽₂[Y8] → Z/B 的核（穷举 255 个非零组合）


def comb(vs, mask):
    v = 0
    for i, x in enumerate(vs):
        if (mask >> i) & 1:
            v ^= x
    return v


ker3 = [m for m in range(1, 256) if in_span(comb(cell_plane, m), B)]
log(f"③ 𝔽₂[Y8] → Z/B 核 ＝ {[bin(m) for m in ker3]} · 像维数 {rank(B + cell_plane) - rB}")
# ①b：p_i
p = []
for i in range(4):
    two = [v for v, ax in zip(cell_plane, mnr_axis) if ax == i]
    assert len(two) == 2
    p.append(two[0] ^ two[1])
ker1b = [m for m in range(1, 16) if in_span(comb(p, m), B)]
# 由 ③ 的核反推：tr(m) ∈ ker3
tr = lambda m: sum(1 << j for j in range(8) if (m >> mnr_axis[j]) & 1)
ker1b_from3 = [m for m in range(1, 16) if tr(m) in ker3]
log(f"①b 𝔽₂[X4] → Z/B 核（直接）{[bin(m) for m in ker1b]} · 由 ③ 核经转移反推 {[bin(m) for m in ker1b_from3]}")
# 与 four_s0 脚本的 p_i 是否同一向量组（那里按签名取对径胞对）
p3 = ker1b == ker1b_from3 == [15]
log(f"P3 ①b ＝ ③ ∘ 转移，核 ＝ {{0, 𝟙₄}} : {'PASS' if p3 else 'FAIL'}")
# ①b 的等变性：g p_i ＝ p_{πi}
ok1b = all(act_vec(G[k], p[i]) == p[G[k]["pi"][i]] for k in range(NG) for i in range(4))
log(f"  g·p_i ＝ p_(πi) 逐向量（96/96）{ok1b} ⟹ ①b 的作用群 ＝ G 经 π 作用（核 ⟨−I⟩）")

# ②：8 个环面
tori = [zvecs([b])[0] for b in range(8)]
okt = all(act_vec(G[k], tori[b]) == tori[ACT_X8[k][b]] for k in range(NG) for b in range(8))
hs_p = reduce(lambda a, b: a | b, [t & HSMASK for b, t in enumerate(tori) if cls[b] == 0])
hs_m = reduce(lambda a, b: a | b, [t & HSMASK for b, t in enumerate(tori) if cls[b] == 1])
log(f"② 环面随拷贝走（g·T_b ＝ T_(gb)，192/192）{okt} · C₊、C₋ 环面所用穿原点面 {bin(hs_p).count('1')}、{bin(hs_m).count('1')} 张，交 {bin(hs_p & hs_m).count('1')}")
res = [t & HSMASK for t in tori]
ker2 = [m for m in range(1, 256) if comb(res, m) == 0]
one_p = sum(1 << b for b in range(8) if cls[b] == 0)
one_m = sum(1 << b for b in range(8) if cls[b] == 1)
log(f"② 全 G：𝔽₂[X8] → 𝔽₂^12 秩 {rank(res, NF)} · 核 {sorted(bin(m) for m in ker2)} · 𝟙₊ {bin(one_p)} · 𝟙₋ {bin(one_m)}")
p4 = sorted(ker2) == sorted([one_p, one_m, one_p ^ one_m])
log(f"P4 ② 在全 G 下核 ＝ span(𝟙₊, 𝟙₋)，维数 2 : {'PASS' if p4 else 'FAIL'}")
resp = [res[b] for b in plus]
log(f"② G⁺、单类 C₊：秩 {rank(resp, NF)} · 核 {[bin(m) for m in range(1, 16) if comb(resp, m) == 0]}")
# ③ 在 G⁺ 下
orbY = orbits(ACT_Y8, range(8), GP)
lines = [sum(1 << j for j in o) for o in orbY]
p5 = all(m not in ker3 for m in lines) and ker3 == [255]
log(f"P5 ③ 在 G⁺ 下：Y8 轨道 {orbY} · 各轨道全和在 ③ 核内 {[m in ker3 for m in lines]} · 核 {[bin(m) for m in ker3]} : {'PASS' if p5 else 'FAIL'}")
log(f"  同一 G⁺-集 X8 ≅ Y8 上：② 的核 ＝ 两轨道线之直和（2 维），③ 的核 ＝ 对角线（1 维）——两个不同的线性映射")

# ①a：ℤ⁴ → ℤ³
log("\n①a ℤ⁴ → ℤ³，e_i ↦ t_i")
T = np.array(AX).T                                # 3×4
log(f"  秩_ℚ {np.linalg.matrix_rank(T)} · T·𝟙 ＝ {T @ np.ones(4, dtype=int)}")
ok_sign = True
for e in G:
    M = np.zeros((4, 4), dtype=int)
    for i in range(4):
        M[e["pi"][i], i] = e["eps"]
    # 等变：mv(t_i) ＝ ε t_{πi}
    ok_sign &= all(tuple(e["mv"](AX[i])) == tuple(e["eps"] * x for x in AX[e["pi"][i]]) for i in range(4))
    ok_sign &= tuple(M @ np.ones(4, dtype=int)) == tuple([e["eps"]] * 4)
neg = sum(1 for e in G if e["eps"] == -1)
r_mod2 = rank([sum((((x % 2) & 1) << r) for r, x in enumerate(t)) for t in AX], 3)
p6 = ok_sign and neg == 12 and r_mod2 == 1
log(f"  g·𝟙 ＝ ε(g)·𝟙（24/24）{ok_sign} · ε ＝ − 的元 {neg} 个 · 模 2 后 t_i 的秩 {r_mod2}")
log(f"P6 ①a 核线上 G 作 ε（非平凡特征），模 2 不再是 N − 1 : {'PASS' if p6 else 'FAIL'}")
log("  ①a 作为 ℤ[X8] 的商：ℤ⁴（带符号）＝ ℤ[X8] / ⟨e_b + e_b̄⟩，核线 ↔ 𝟙₊ − 𝟙₋（模 2 即 𝟙₈，与 ③ 的核线重合）")
# 验：ℤ[X8] → ℤ³，b ↦ 拷贝 b 的方向 d_b ＝ ±t_i；核的秩与 𝟙₊ − 𝟙₋ 是否在核内且不在 ⟨e_b + e_b̄⟩ 内
D = np.array([[AXES_OF[b][1] * AX[AXES_OF[b][0]][r] for b in range(8)] for r in range(3)])
v_pm = np.array([1 if cls[b] == 0 else -1 for b in range(8)])
log(f"  ℤ[X8] → ℤ³ 秩 {np.linalg.matrix_rank(D)} · 𝟙₊ − 𝟙₋ ↦ {D @ v_pm} · 𝟙₊ ↦ {D @ (v_pm > 0).astype(int)}")


# ---------- 子模 ----------
def submodules(n, act, grp):
    """𝔽₂ⁿ 的全部 grp-不变子空间（以有序基张成的向量集表示）。"""
    def span(vs):
        s = {0}
        for v in vs:
            s |= {x ^ v for x in s}
        return frozenset(s)

    def gen(vs):
        cur = set(vs)
        while True:
            new = {sum(1 << act[k][j] for j in range(n) if (v >> j) & 1) for k in grp for v in cur}
            sp = span(list(cur | new))
            if sp == span(list(cur)):
                return sp
            cur = set(sp)
    cyc = {gen([v]) for v in range(1 << n)}
    mods = set(cyc)
    frontier = set(cyc)
    while frontier:
        nxt = set()
        for A in frontier:
            for C in cyc:
                S = span(list(A | C))
                if S not in mods:
                    nxt.add(S)
        mods |= nxt
        frontier = nxt
    return mods


def dimof(S):
    return len(S).bit_length() - 1


log("\n== 置换模的子模格（穷举）==")
p7 = True
for name, n, act, grp, want1 in (("𝔽₂[X8] 于 G", 8, ACT_X8, range(NG), 1), ("𝔽₂[Y8] 于 G", 8, ACT_Y8, range(NG), 1),
                                 ("𝔽₂[X4] 于 G", 4, ACT_X4, range(NG), 1), ("𝔽₂[X8] 于 G⁺", 8, ACT_X8, GP, 3)):
    mods = submodules(n, act, list(grp))
    hd = Counter(dimof(S) for S in mods)
    ones = [S for S in mods if dimof(S) == 1]
    p7 &= len(ones) == want1
    log(f"  {name}：子模 {len(mods)} 个，按维数 {dict(sorted(hd.items()))} · 1 维子模 {[bin(max(S)) for S in ones]}")
# X8⁺ 单轨道（G⁺ 作用于 C₊ 四份）
act_p = [[plus.index(ACT_X8[k][b]) for b in plus] if k in GP else None for k in range(NG)]
mods = submodules(4, act_p, GP)
hd = Counter(dimof(S) for S in mods)
ones = [S for S in mods if dimof(S) == 1]
p7 &= len(ones) == 1
log(f"  𝔽₂[X8⁺] 于 G⁺：子模 {len(mods)} 个，按维数 {dict(sorted(hd.items()))} · 1 维子模 {[bin(max(S)) for S in ones]}")
log(f"P7 1 维子模个数（全和线被传递性逼出）: {'PASS' if p7 else 'FAIL'}")

# ---------- ②|G⁺ 与 ①b|G⁺ 的像：显式同构 ----------
log("\n== 模层：②|G⁺ 的像 vs ①b|G⁺ 的像 ==")
# φ：res(T_b) ↦ p_{axis(b)} mod B，b ∈ C₊。良定 ⟺ 两核相同（都 ＝ 𝟙₄）；等变 ⟺ G⁺ 下两边都随轴走
ax_p = [AXES_OF[b][0] for b in plus]
same_ker = all((comb(resp, m) == 0) == in_span(comb([p[a] for a in ax_p], m), B) for m in range(1, 16))
eq_res = all(act_vec(G[k], resp[j]) == resp[plus.index(ACT_X8[k][plus[j]])] for k in GP for j in range(4))
log(f"  b ∈ C₊ ↦ 轴 是 G⁺-双射 {sorted(ax_p) == [0, 1, 2, 3]} · 两映射同核（15/15 子集逐一比）{same_ker} · ② 的像随拷贝走 {eq_res}")
log(f"  ⟹ 两像 ≅ 𝔽₂[X4]/𝟙₄（G⁺-模同构，经 X8⁺ ≅ X4）{same_ker and eq_res}")
# ②（全 G）像 vs ③ 像：维数
log(f"  全 G：② 像维数 {rank(res, NF)} ＝ 8 − 2 · ③ 像维数 {rank(B + cell_plane) - rB} ＝ 8 − 1 · ①b 像维数 {rank(B + p) - rB} ＝ 4 − 1")
log(f"\n秩两实现比对 {RANK_CALLS[1]}/{RANK_CALLS[0]} 一致")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
