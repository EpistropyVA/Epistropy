"""谱序列冷读（四臂）报出的六处须重算读数，逐项重算。𝔽₂ 系数，整数精确，无浮点。

复形、轨道滤过与 E 页例程取自 `d2_on_the_single_fano_carrier.py` 的定义部分（执行到其首个闸之前，
不重写）；其 G1 已在三个代表上复现正文 §4 的 16/4/10 · 6/0/3 · 4/4/4。

P1 空层（正文 §8.6「判决性对照」· §4 卷首「轨道滤过 7 / 压平 0」）
   单 Fano 载体（7 个线面，每边 1 面）在轨道滤过（点 3 · 边 2 · Fano 面 0 · 非 Fano 面 1）下 s＝1 层为空。
   把空层压掉、层号保序重编（点 2 · 边 1 · 面 0）后重算 E_1..E_5。
   预注册：[1a] 原滤过复现 E_2＝23、rank d_2＝7（对照）
           [1b] 压层后 rank d_2＝0、E_2＝9（＝ 原滤过的 E_3）；面→边那 7 秩落到 d_1
           [1c] 两种滤过 Σ_r rank d_r 相等（同一复形，只换层号）
   证伪臂 [1F]：压层例程施于 f＝7 闭曲面代表（四层皆非空）⟹ 层号不变、rank d_2 仍为 6；例程若误并层 ⟹ FAIL。

P2 全部 120 张闭曲面的 E_2（冷读 B 臂手推，正文 §4 只在 3 个代表上算过、余 117 个靠等变外推）
   预注册：[2a] 120/120 rank d_2 ＝ f − 1 · [2b] E_2 各格 {(0,2): f, (2,1): f+1, (3,0): 1}，(1,2) 格为 0 ·
           [2c] b_2 ＝ 1 · [2d] E_2 总 ＝ 2f＋2
   证伪臂 [2F]：同一式子施于单 Fano（无 2-闭链）⟹ 须 FAIL（实测 rank 7 ≠ f−1 ＝ 6）。

P3「35 个候选三角形中 7 个已与 7 条线相关」（正文 §3 CAUTION · §3.1）
   起始：K₇ 1-骨架 ＋ 7 条线面。候选 35 ＝ 全部三角形（含 7 条线本身）。
   预注册：[3a] ∂t ∈ span{∂ 线面} 的候选恰为 7 条线自身（重放胞），28 个非线三角形 0 个
           [3b] 只放非线三角形（不重放）时，使 b_2 ≥ 1 的最少张数 ＝ 3（一线面 ＋ 三个非线面成四面体边界），
                达成的 3-子集个数 ＝ 28（7 线 × 线外 4 点）
   证伪臂 [3F]：允许重放线面 ⟹ 最少张数 ＝ 1（复现原读数，即探针能看见那个假象）。

P4「ℤ→𝔽₂ 纤维律 纤维＝2^{r²−1}，6＋12＋8＝26」（正文 §3.1）
   26 邻居 ＝ {−1,0,1}³∖0，模 2 落到 𝔽₂³∖0；r² ＝ popcount（W³ §0.1：r² ＝ 位置坐标非零个数）。
   预注册：[4a] 26 邻居的纤维 ＝ 2^{r²}（r²＝1,2,3 各 3,3,1 个元，纤维 2,4,8，合计 26）
           [4b] 按 ± 归并后的 13 个方向，纤维 ＝ 2^{r²−1}（合计 13）
   证伪臂 [4F]：「纤维 2^{r²−1} 且合计 26」须 FAIL（Σ 3·1＋3·2＋1·4 ＝ 13）。

P5「每个非线胞恰参与 (q−1)² 个 b_2 生成元」（正文 §3.1），q ＝ 2、3
   复形 X_q ＝ PG(2,q) 全部点 ＋ 全部点对边 ＋ 全部非线三角形；四面体闭链 ＝ 无三点共线的 4 点之 4 面和。
   预注册：[5a] 每个非线三角形恰在 (q−1)² 个四面体闭链里（计数律，q＝2,3）
           [5b] q＝2：b_2(X_2) ≥ 13（χ＝14），7 个四面体闭链张成 7 维 ⟹ 不生成 H_2
   搜索 [5c]：q＝3 的 b_2(X_3) 与四面体闭链张成维数（不预设）。

P6 ℤ³/2ℤ³ 的容量（正文 §3 表写 20；§2 表同对象写 17）
   2-周期立方胞复形：点 8 · 边 24（每点每方向一条）· 方面 24。
   预注册：[6a] 并查集数连通分支 c ＝ 1（不经 rank ∂_1）⟹ |E|−|V|+c ＝ 17 · [6b] dim ker ∂_1 ＝ 17 ·
           [6c] rank ∂_2 ＝ 14、b_1 ＝ 3
   证伪臂 [6F]：正文 §3 表行「容量 20」须 FAIL。
"""
import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(HERE, "d2_on_the_single_fano_carrier.py"), encoding="utf-8").read()
_cut = _src.index('say("=" * 74)\nsay("RANK d_2')
M = {"__file__": os.path.join(HERE, "d2_on_the_single_fano_carrier.py"), "__name__": "d2_defs"}
exec(compile(_src[:_cut], "d2_defs", "exec"), M)

LOG = []


def say(s=""):
    LOG.append(str(s))
    print(s, flush=True)


VERDICT = {}


def gate(key, ok, text):
    VERDICT[key] = bool(ok)
    say(f"  [{key}] {'PASS' if ok else 'FAIL'} · {text}")


def totals(fc, rs):
    return {r: fc.page_profile(r) for r in rs}


def compress_levels(fc):
    used = sorted(set(fc.level.values()))
    remap = {old: i for i, old in enumerate(used)}
    fc2 = M["Filtered"](fc.cells, fc.bnd, {c: remap[v] for c, v in fc.level.items()}, len(used))
    return fc2, remap


# ───────────────────────────────────────── P1
say("P1 · 单 Fano 载体的空层")
FANO = sorted(M["FANO"])
fc = M["make"](FANO)
T = totals(fc, range(1, 6))
say(f"  原滤过 层号集 {sorted(set(fc.level.values()))} · E_1..E_5 总 " + " ".join(str(T[r][0]) for r in range(1, 6)))
say(f"  E_2 各格 {T[2][1]}")
rk = {r: (T[r][0] - T[r + 1][0]) // 2 for r in range(1, 5)}
gate("1a", T[2][0] == 23 and rk[2] == 7, f"原滤过 E_2＝{T[2][0]} · rank d_2＝{rk[2]}（预注册 23 · 7）")
fc2, remap = compress_levels(fc)
T2 = totals(fc2, range(1, 6))
rk2 = {r: (T2[r][0] - T2[r + 1][0]) // 2 for r in range(1, 5)}
say(f"  压层 映射 {remap} · E_1..E_5 总 " + " ".join(str(T2[r][0]) for r in range(1, 6)))
say(f"  压层 rank d_1..d_4 ＝ {[rk2[r] for r in range(1, 5)]} · 原滤过 rank d_1..d_4 ＝ {[rk[r] for r in range(1, 5)]}")
gate("1b", rk2[2] == 0 and T2[2][0] == 9, f"压层后 rank d_2＝{rk2[2]} · E_2＝{T2[2][0]}（预注册 0 · 9）")
gate("1c", sum(rk.values()) == sum(rk2.values()), f"Σ rank d_r 原 {sum(rk.values())} · 压层 {sum(rk2.values())}")

# 证伪臂 1F：f＝7 闭曲面代表
M["build_surfaces"]({e: 0 for e in M["EDGES"]}, set())
SURF = sorted(set(M["surf"]), key=lambda s: sorted(s))
rep7 = next(s for s in SURF if len(M["FANO"] & set(s)) == 7)
fs = M["make"](sorted(rep7))
fs2, remap7 = compress_levels(fs)
Ts = totals(fs2, (2, 3))
gate("1F", remap7 == {0: 0, 1: 1, 2: 2, 3: 3} and (Ts[2][0] - Ts[3][0]) // 2 == 6,
     f"f＝7 闭曲面压层映射 {remap7} · rank d_2＝{(Ts[2][0] - Ts[3][0]) // 2}（须 恒等 · 6）")
say()

# ───────────────────────────────────────── P2
say(f"P2 · 全部闭曲面（{len(SURF)} 张）")
bad, by_f = [], {}
for s in SURF:
    f = len(M["FANO"] & set(s))
    fcs = M["make"](sorted(s))
    t2, c2 = fcs.page_profile(2)
    t3, _ = fcs.page_profile(3)
    b2 = M["betti"](fcs)[2]
    want = {(0, 2): f, (2, 1): f + 1, (3, 0): 1}
    ok = ((t2 - t3) // 2 == f - 1 and c2 == want and b2 == 1 and t2 == 2 * f + 2)
    by_f[f] = by_f.get(f, 0) + 1
    if not ok:
        bad.append((f, t2, (t2 - t3) // 2, c2, b2))
say(f"  按 f 计数 {dict(sorted(by_f.items()))} · 不合者 {len(bad)}" + (f" · 例 {bad[:3]}" if bad else ""))
gate("2abcd", len(SURF) == 120 and not bad, "120 张皆 rank d_2＝f−1 · E_2 格 {(0,2):f,(2,1):f+1,(3,0):1} · b_2＝1 · E_2＝2f+2")
f1 = len(FANO)
gate("2F", not (rk[2] == f1 - 1), f"单 Fano 上 rank d_2＝{rk[2]} vs f−1＝{f1 - 1}（须不等）")
say()

# ───────────────────────────────────────── P3
say("P3 · 7/35 的来历")
V7, EDGES, ALLT = M["V7"], M["EDGES"], M["ALLT"]
eidx = {e: i for i, e in enumerate(EDGES)}


def bvec(t):
    v = 0
    for e in itertools.combinations(t, 2):
        v ^= 1 << eidx[tuple(sorted(e))]
    return v


line_b = [bvec(t) for t in FANO]
LB, LP = M["rref"](line_b)
dep = [t for t in ALLT if M["reduce_by"](bvec(t), LB, LP) == 0]
nonline = [t for t in ALLT if t not in M["FANO"]]
gate("3a", sorted(dep) == FANO and len(nonline) == 28,
     f"∂ 落在线面张成里的候选 {len(dep)} 个，恰为线面自身 {sorted(dep) == FANO} · 非线 {len([t for t in nonline if t in dep])}/28")


def b2_of(faces):
    return len(faces) - M["dim"]([bvec(t) for t in faces])


def min_steps(cands):
    for k in range(1, 5):
        hits = [c for c in itertools.combinations(cands, k) if b2_of(FANO + list(c)) >= 1]
        if hits:
            return k, len(hits)
    return None, 0


k_nl, n_nl = min_steps(nonline)
gate("3b", (k_nl, n_nl) == (3, 28), f"只放非线三角形：b_2≥1 最少 {k_nl} 张 · 达成子集 {n_nl} 个（预注册 3 · 28）")
k_all, _ = min_steps(list(ALLT))
gate("3F", k_all == 1, f"允许重放线面：最少 {k_all} 张（须 1，即原读数的假象可见）")
say()

# ───────────────────────────────────────── P4
say("P4 · ℤ→𝔽₂ 纤维律")
nbr = [v for v in itertools.product((-1, 0, 1), repeat=3) if any(v)]
fib = {}
for v in nbr:
    key = tuple(x % 2 for x in v)
    fib[key] = fib.get(key, 0) + 1
pc = lambda k: sum(k)
ok4a = all(n == 2 ** pc(k) for k, n in fib.items()) and sum(fib.values()) == 26
dirs = {tuple(v) for v in nbr if v > tuple(-x for x in v)}
fibd = {}
for v in dirs:
    key = tuple(x % 2 for x in v)
    fibd[key] = fibd.get(key, 0) + 1
ok4b = all(n == 2 ** (pc(k) - 1) for k, n in fibd.items()) and sum(fibd.values()) == 13
say(f"  26 邻居纤维（按 popcount）{sorted((pc(k), n) for k, n in fib.items())}")
say(f"  13 方向纤维（按 popcount）{sorted((pc(k), n) for k, n in fibd.items())}")
gate("4a", ok4a, "26 邻居：纤维 ＝ 2^{r²}，合计 26")
gate("4b", ok4b, "±归并 13 方向：纤维 ＝ 2^{r²−1}，合计 13")
claim = sum(2 ** (pc(k) - 1) for k in fib)
gate("4F", claim != 26, f"「纤维 2^(r²−1) 且合计 26」：Σ ＝ {claim}（须 ≠ 26）")
say()

# ───────────────────────────────────────── P5
say("P5 · 非线胞的四面体闭链 vs b_2")


def pg2(q):
    assert q in (2, 3)
    pts = []
    for v in itertools.product(range(q), repeat=3):
        if any(v):
            lead = next(x for x in v if x)
            inv = pow(lead, -1, q)
            w = tuple((x * inv) % q for x in v)
            if w not in pts:
                pts.append(w)
    def col(a, b, c):
        m = [pts[a], pts[b], pts[c]]
        d = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
             + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
        return d % q == 0
    return list(range(len(pts))), col


for q in (2, 3):
    P, col = pg2(q)
    E = list(itertools.combinations(P, 2))
    ei = {e: i for i, e in enumerate(E)}
    NL = [t for t in itertools.combinations(P, 3) if not col(*t)]
    bv = lambda t: sum(1 << ei[e] for e in itertools.combinations(t, 2))
    tets = [s for s in itertools.combinations(P, 4) if not any(col(*t) for t in itertools.combinations(s, 3))]
    per = {t: 0 for t in NL}
    for s in tets:
        for t in itertools.combinations(s, 3):
            per[t] += 1
    nli = {t: i for i, t in enumerate(NL)}
    cyc = [sum(1 << nli[t] for t in itertools.combinations(s, 3)) for s in tets]
    span = M["dim"](cyc)
    b2 = len(NL) - M["dim"]([bv(t) for t in NL])
    chi = len(P) - len(E) + len(NL)
    say(f"  q＝{q}：点 {len(P)} · 边 {len(E)} · 非线三角形 {len(NL)} · χ＝{chi} · b_2＝{b2} · 四面体闭链 {len(tets)} 个、张成 {span} 维 · 每个非线三角形所在四面体数 {sorted(set(per.values()))}")
    gate(f"5a·q{q}", set(per.values()) == {(q - 1) ** 2}, f"计数律 (q−1)²＝{(q - 1) ** 2}")
    if q == 2:
        gate("5b", b2 >= 13 and span == 7 and span < b2, f"b_2＝{b2} ≥ 13 · 张成 {span} ⟹ 四面体闭链不生成 H_2")
    else:
        say(f"  [5c] 搜索：q＝3 b_2＝{b2} · 四面体闭链张成 {span} · 生成 H_2：{span == b2}")
say()

# ───────────────────────────────────────── P6
say("P6 · ℤ³/2ℤ³ 的容量")
VV = list(itertools.product((0, 1), repeat=3))
vi = {v: i for i, v in enumerate(VV)}
add = lambda v, i: tuple(x ^ (1 if j == i else 0) for j, x in enumerate(v))
EE = [(v, i) for v in VV for i in range(3)]
eix = {e: k for k, e in enumerate(EE)}
d1 = [(1 << vi[v]) ^ (1 << vi[add(v, i)]) for v, i in EE]
parent = list(range(8))


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for v, i in EE:
    a, b = find(vi[v]), find(vi[add(v, i)])
    if a != b:
        parent[a] = b
c = len({find(x) for x in range(8)})
SQ = [(v, i, j) for v in VV for i, j in ((0, 1), (0, 2), (1, 2))]
d2 = [(1 << eix[(v, i)]) ^ (1 << eix[(add(v, j), i)]) ^ (1 << eix[(v, j)]) ^ (1 << eix[(add(v, i), j)]) for v, i, j in SQ]
r1, r2 = M["dim"](d1), M["dim"](d2)
cap_uf = len(EE) - len(VV) + c
cap = len(EE) - r1
say(f"  点 {len(VV)} · 边 {len(EE)} · 方面 {len(SQ)} · 并查集 c＝{c} · rank ∂_1＝{r1} · rank ∂_2＝{r2}")
gate("6a", c == 1 and cap_uf == 17, f"|E|−|V|+c ＝ {cap_uf}（预注册 17，c 由并查集）")
gate("6b", cap == 17, f"dim ker ∂_1 ＝ {cap}")
gate("6c", r2 == 14 and cap - r2 == 3, f"rank ∂_2＝{r2} · b_1＝{cap - r2}（预注册 14 · 3）")
gate("6F", cap != 20, "正文 §3 表行「容量 20」须不等于实测")
say()

say("汇总：" + " · ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in VERDICT.items()))
with open(os.path.join(HERE, "do_the_six_contested_spectral_readings_hold_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(LOG) + "\n")
