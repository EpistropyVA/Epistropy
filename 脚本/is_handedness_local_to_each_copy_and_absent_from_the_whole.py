"""is_handedness_local_to_each_copy_and_absent_from_the_whole.py

问句：v679 手征清单 H1–H7 七条说法，逐条写成精确算术可判条件后各自 PASS/FAIL？
      （清单 ＝ .agent/data/closure/v679_pending/chirality_claims.md；「说法在框架里意味着什么」不判。）
算什么：
  H1–H3  W³ 刚性摆法 loc_B(b,x)（构造取自 why_the_rigid_shell_cannot_close_orbit_reading.py 的 def f8mul … 段，
         与 frobenius_is_a_C3_about_each_copys_diagonal.py 同一段 exec；另以逐字搬自
         is_the_receipt_the_shadow_of_an_orthogonal_frame_….py 的元组版 loc 对账）。R_b ＝ 48 个带号置换矩阵中使
         loc_B(b,F(x)) ＝ R_b·loc_B(b,x)（F ＝ Frobenius x↦x²）对 8 个 x 全成立者。转向 s ＝ sign(a·(v×R_b v))（整数混合积）。
         T_h ＝ 保 T 面集（FANO ∪ TWIN 的 14 张面 × 8 份 ＝ 全部 loc 面）的带号置换，与 M.TH（{±1}³⋊A₃）对账。
  H4     T₇ 经 S₇ 全 5040 个换标号生成并去重；定向 ＝ 每面一个循环序、每条有向棱恰被一面使用；轨道数用「完整枚举轨道」（orbit by images）。
  H5–H6  H₁(T₇;ℤ)：15 条基本圈坐标 ＋ 整数行消元（跟踪幺模行变换）取 ℤ² 的商映射 φ；相交形式取
         ω ＝ (Qᵀ)⁻¹，Q_ij ＝ (α_i∪α_j)[T_o]（约定：β(α∩[T]) ＝ (α∪β)[T]；整体符号随约定而定，故判据只用「定号」「翻号」两件不依赖约定的事）。
  H7     载体 ΣI 上 C26 合法劈法（import is_the_legal_ladder_walk_unique_up_to_symmetry.py 的 sigma_branch，它在 import 时不跑 main），
         O_h 48 元逐个判是否互换两条 T_h 轨道；ε ＝ lad.oh_eps；sgnπ ＝ 在 4 条体对角线（±t 同线）上诱导置换的奇偶。
辖域：8 份拷贝 · 48 个带号置换 · S₇（5040）· T₇ 的 42 个自同构 · ΣI 的 2048 个无序劈法。H4 的「全部带标号 K₇ 环面」取 T₇ 的 S₇ 像
      （未独立枚举「7 点上全部满足条件的 14 面复形」；120 ＝ 7!/|Aut| 由 |Aut|＝42 复核）。
      两读分列：H1/H2/H3「标号重量／对径」按 lab（正规基坐标）或按整数 b 的二进制读；H3 对径另按整数 XOR 7。
预注册（运行前写；清单预期逐条抄入）：
  H1 s_b ＝ (−1)^{wt(b)} s_000，8 份 4 正 4 反（按标号重量奇偶分）
  H2 s_{g·b} ＝ det₃(g)·s_b，24×8 ＝ 192/192；det₃ ＝ −1 的 12 个元把两类互换，＋1 的 12 个保类
  H3 对照：固定全局取向（每条体对角线取坐标积 ＋1 的一端为正）下 s′：对径两份 s′ 相同；H1 的交替全来自 a_b 取向
  H4 不带定向 120 个 · S₇ 下 1 条轨道；带定向 240 个 · S₇ 下 2 条轨道（各 120）；A₇ 下各几条照实报
  H5 42 个自同构在 H₁ 上 det 全 ＋1（42/42）· 像阶 6 循环 · 三阶元满足 g²＋g＋1 ＝ 0
  H6 对 g ＝ ×2 的像，⟨v,gv⟩_o 对全部非零 v 同号；换 g⁻¹（×4）或换 −o，符号各翻一次
  H7 O_h 48 元中互换两条轨道者恰为 sgnπ ＝ − 的 24 个（ε ＝ − 而 sgnπ ＝ ＋ 者如 −I 保每条轨道）
FAIL 格：各条预期不成立即 FAIL（见读数）；不为过闸改条件。H5/H6 的「定号」条件 ＝ 对 v∈[−6,6]² 非零全体同号 且 对称部分行列式 >0（定型）。
自查（空闸）：校准行逐条打印；校准不过即停。调用方：主线程读本结果文件；一次性核算，无常驻调用方。
"""
import io
import itertools
import importlib.util
import os
import sys
from collections import Counter
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "is_handedness_local_to_each_copy_and_absent_from_the_whole_results.txt")
LINES = []
RES = []


def emit(s=""):
    print(s, flush=True)
    LINES.append(s)


def row(no, claim, expect, reading, ok):
    st = "PASS" if ok else "FAIL"
    RES.append((no, st))
    emit(f"{st}  {no}  {claim}  预期={expect}  读数={reading}")


def finish():
    emit(f"总计 {sum(1 for _, s in RES if s == 'PASS')} PASS / {sum(1 for _, s in RES if s == 'FAIL')} FAIL（共 {len(RES)} 行）")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(LINES) + "\n")


# ===================================================================== 构造（取自出处）
SRC = os.path.join(HERE, "why_the_rigid_shell_cannot_close_orbit_reading.py")
src = io.open(SRC, encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
loc_B, wt, lab, f8mul, FANO, f8inv = ns["loc_B"], ns["wt"], ns["lab"], ns["f8mul"], ns["FANO"], ns["f8inv"]
TWIN = {frozenset(f8inv(x) for x in L) for L in FANO}
TFACES = sorted(FANO | TWIN, key=sorted)

LOC = [[loc_B(b, x)[1:] for x in range(8)] for b in range(8)]
F = lambda x: f8mul(x, x)

# 逐字搬自 is_the_receipt_….py 的元组版 loc（对账用）
F2 = list(itertools.product((0, 1), repeat=3))
sgn = lambda c: tuple(1 - 2 * ci for ci in c)


def loc_t(b, x):
    if sum(x) != 2:
        return tuple(s * t for s, t in zip(sgn(x), sgn(b)))
    k = x.index(0)
    sigma = tuple(-s for s in sgn(b))
    v = [0, 0, 0]
    v[k] = -sigma[k]
    return tuple(v)


def matvec(M, v):
    return tuple(sum(M[i][j] * v[j] for j in range(3)) for i in range(3))


def matmul(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def det3m(M):
    a, b, c = M[0]; d, e, f = M[1]; g, h, i = M[2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


I3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def order(M):
    X = M
    for k in range(1, 13):
        if X == I3:
            return k
        X = matmul(X, M)
    return None


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def sign(n):
    return (n > 0) - (n < 0)


MATS = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        M = [[0] * 3 for _ in range(3)]
        for col, (p, s) in enumerate(zip(perm, signs)):
            M[p][col] = s
        MATS.append(tuple(tuple(r) for r in M))

R = {}
Rcount = {}
for b in range(8):
    cands = [M for M in MATS if all(matvec(M, LOC[b][x]) == LOC[b][F(x)] for x in range(8))]
    Rcount[b] = len(cands)
    R[b] = cands[0] if cands else None

# T_h：保 T 面集的 48 中的子群；与 M.TH 对账
def face_set_all():
    return {frozenset(loc_B(b, x)[1:] for x in L) for b in range(8) for L in TFACES}


FS = face_set_all()
THm = [M for M in MATS if {frozenset(matvec(M, p) for p in f) for f in FS} == FS]

# ===================================================================== 校准
emit("校准")
CAL = []


def cal(name, ok, detail=""):
    CAL.append(ok)
    emit(f"{'PASS' if ok else 'FAIL'}  CAL  {name}  {detail}")


cal("loc(0,000)＝(1,1,1)", LOC[0][0] == (1, 1, 1) and loc_t((0, 0, 0), (0, 0, 0)) == (1, 1, 1), f"读数 {LOC[0][0]}")
x111 = next(x for x in range(8) if lab[x] == (1, 1, 1))
cal("loc(0,111)＝(−1,−1,−1)", LOC[0][x111] == (-1, -1, -1) and loc_t((0, 0, 0), (1, 1, 1)) == (-1, -1, -1), f"读数 {LOC[0][x111]}（x111 ＝ 整数 {x111}）")
cal("元组版 loc 与 loc_B 全 64 对一致", all(loc_t(lab[b], lab[x]) == LOC[b][x] for b in range(8) for x in range(8)))
cal("每份 R_b 恰一个（48 中）", all(Rcount[b] == 1 for b in range(8)), f"各份候选数 {[Rcount[b] for b in range(8)]}")
rb_ok = all(R[b] is not None and det3m(R[b]) == 1 and order(R[b]) == 3 for b in range(8))
axis_ok = True
AX = {}
for b in range(8):
    M = R[b]
    fx = next(v for v in itertools.product((-1, 0, 1), repeat=3) if v != (0, 0, 0) and matvec(M, v) == v)
    AX[b] = fx
    axis_ok &= cross(fx, LOC[b][0]) == (0, 0, 0) and cross(fx, LOC[b][x111]) == (0, 0, 0)
cal("8 份 R_b 皆 det＋1、阶 3", rb_ok)
cal("8 份 R_b 的轴过 loc(b,000) 与 loc(b,111)", axis_ok, f"轴 {[AX[b] for b in range(8)]}")
neg3 = ((-1, 0, 0), (0, -1, 0), (0, 0, -1))
n_det_neg = sum(1 for M in THm if det3m(M) == -1)
import_ok = True
try:
    sys.path.insert(0, HERE)
    spec = importlib.util.spec_from_file_location("lad", os.path.join(HERE, "is_the_legal_ladder_walk_unique_up_to_symmetry.py"))
    lad = importlib.util.module_from_spec(spec)
    sys.modules["lad"] = lad
    spec.loader.exec_module(lad)
    Mm = lad.M
except Exception as e:  # noqa
    import_ok = False
    emit(f"!! import ladder 失败 {e!r}")
thm_mat = lambda g: tuple(tuple((g[1][i] if g[0][i] == j else 0) for j in range(3)) for i in range(3))
th_equiv = import_ok and set(THm) == {thm_mat(g) for g in Mm.TH}
cal("T_h 恰 24 元且含 −I，det₃＝−1 者 12 个", len(THm) == 24 and neg3 in THm and n_det_neg == 12,
    f"读数 |T_h|={len(THm)} · 含−I {neg3 in THm} · det＝−1 者 {n_det_neg} · 与 M.TH 同一集 {th_equiv}")
if not (all(CAL) and import_ok):
    emit("!! 校准未过 ⟹ 停")
    finish()
    sys.exit(1)

# H7 校准在 H7 节算，先于其余 H 行打印的需要：提前算
X, mT, mO, autS, norS, srecs, spairs = lad.sigma_branch()
legal = [k for k, c in srecs.items() if c["minseam"]]
oT = lad.orbits_on_keys(legal, mT, "ΣI C26 T_h")
oO = lad.orbits_on_keys(legal, mO, "ΣI C26 O_h")
cal("H7 校准：C26 合法 12 · T_h 2 条轨道 · O_h 1 条", len(legal) == 12 and len(oT) == 2 and len(oO) == 1,
    f"读数 合法 {len(legal)} · T_h {len(oT)} 条 {oT} · O_h {len(oO)} 条 {oO}")
if not all(CAL):
    emit("!! 校准未过 ⟹ 停")
    finish()
    sys.exit(1)
emit("")

# ===================================================================== H1
wt_lab = {b: sum(lab[b]) for b in range(8)}
wt_int = {b: bin(b).count("1") for b in range(8)}
POS14 = sorted({p for b in range(8) for p in LOC[b]})
ALL26 = [v for v in itertools.product((-1, 0, 1), repeat=3) if v != (0, 0, 0)]


def turn(Rm, a, vs):
    """返回 (集合 of 号, 用到的 v 数)。v 不在轴上 ＝ v×a ≠ 0。"""
    sg, n = set(), 0
    for v in vs:
        if cross(v, a) == (0, 0, 0):
            continue
        sg.add(sign(dot(a, cross(v, matvec(Rm, v)))))
        n += 1
    return sg, n


aS = {b: tuple(p - q for p, q in zip(LOC[b][x111], LOC[b][0])) for b in range(8)}
s1, s1_unif = {}, True
for b in range(8):
    for vs in (POS14, LOC[b], ALL26):
        sg, n = turn(R[b], aS[b], vs)
        s1_unif &= len(sg) == 1
    sg, n = turn(R[b], aS[b], POS14)
    s1[b] = next(iter(sg))
npos = sum(1 for b in range(8) if s1[b] == 1)
exp_lab = all(s1[b] == (-1) ** wt_lab[b] * s1[0] for b in range(8))
exp_int = all(s1[b] == (-1) ** wt_int[b] * s1[0] for b in range(8))
row("H1", "每份拷贝 Frobenius 转向 s_b ＝ (−1)^{wt(b)}·s_000，4 正 4 反",
    "s_b＝(−1)^wt·s_000 · 4 正 4 反 · v 取任一位置同号",
    f"s_b(按 b 整数 0..7)＝{[s1[b] for b in range(8)]} · 正{npos}反{8 - npos} · v 遍历（14 位置／本份 8 位置／26 非零 {{−1,0,1}}³ 向量）各份同号 {s1_unif} · "
    f"读法 lab 重量 {[wt_lab[b] for b in range(8)]}：吻合 {exp_lab} · 读法整数 popcount {[wt_int[b] for b in range(8)]}：吻合 {exp_int}",
    exp_lab and npos == 4 and s1_unif)
if exp_lab != exp_int:
    emit(f"      （两读分列：lab 重量读法 {'对上' if exp_lab else '没对上'}预期；整数 popcount 读法 {'对上' if exp_int else '没对上'}预期）")

# ===================================================================== H2
copy_of = {LOC[b][0]: b for b in range(8)}
cnt, tot, swap_ok, keep_ok = 0, 0, 0, 0
det_neg_elems = [M for M in THm if det3m(M) == -1]
for M in THm:
    d = det3m(M)
    for b in range(8):
        b2 = copy_of[matvec(M, LOC[b][0])]
        tot += 1
        cnt += s1[b2] == d * s1[b]
# 互换类：det₃＝−1 者是否把 {s=+1} 与 {s=−1} 两类互换（逐元）
cls_ok = 0
for M in THm:
    d = det3m(M)
    perm_sign = [s1[copy_of[matvec(M, LOC[b][0])]] * s1[b] for b in range(8)]
    cls_ok += all(x == d for x in perm_sign)
row("H2", "T_h 的 24 元 g：s_{g·b} ＝ det₃(g)·s_b（24×8）；det₃＝−1 的 12 个互换两类、＋1 的 12 个保类",
    "192/192", f"{cnt}/{tot} · 逐元整类行为与 det₃ 一致 {cls_ok}/24 · det₃＝−1 者 {len(det_neg_elems)} 个",
    cnt == tot == 192 and cls_ok == 24)

# ===================================================================== H3
anti_lab = {}
for b in range(8):
    comp = tuple(1 - c for c in lab[b])
    anti_lab[b] = next(k for k, v in lab.items() if v == comp)
anti_int = {b: b ^ 7 for b in range(8)}
aG = {}
for b in range(8):
    p = LOC[b][0]
    prod_ = p[0] * p[1] * p[2]
    aG[b] = p if prod_ == 1 else tuple(-t for t in p)       # 取坐标积 ＋1 的一端为轴正向
s3 = {}
for b in range(8):
    sg, n = turn(R[b], aG[b], POS14)
    assert len(sg) == 1
    s3[b] = next(iter(sg))
same_lab = [s3[b] == s3[anti_lab[b]] for b in range(8)]
same_int = [s3[b] == s3[anti_int[b]] for b in range(8)]
# H1 的交替来自 a_b 取向：s_b ＝ s′_b · sign(a_b · aG_b)
from_axis = all(s1[b] == s3[b] * sign(dot(aS[b], aG[b])) for b in range(8))
row("H3", "固定全局轴取向（坐标积 ＋1 端为正）重算 s′：对径两份 s′ 相同；H1 的交替全来自 a_b 取向",
    "对径 s′ 相同（8/8）· s_b ＝ s′_b·sgn(a_b·a′_b)",
    f"s′_b＝{[s3[b] for b in range(8)]}（正{sum(1 for b in range(8) if s3[b] == 1)}反{sum(1 for b in range(8) if s3[b] == -1)}）· lab 对径对 b→b̄＝{anti_lab} 同号 {sum(same_lab)}/8 · "
    f"整数 XOR7 对径同号 {sum(same_int)}/8 · s_b＝s′_b·sgn(a·a′) 全 8 份 {from_axis}",
    all(same_lab) and from_axis)
if all(same_lab) != all(same_int):
    emit(f"      （两读分列：lab 对径 {'对上' if all(same_lab) else '没对上'}预期；整数 XOR7 对径 {'对上' if all(same_int) else '没对上'}预期）")

# ===================================================================== H4
D = (0, 1, 3)
faces0 = []
for x in range(7):
    faces0.append(tuple((d + x) % 7 for d in D))
    faces0.append(tuple((-d + x) % 7 for d in D))


def canon_cyc(t):
    k = t.index(min(t))
    return t[k:] + t[:k]


def apply_oriented(p, fs):
    return frozenset(canon_cyc(tuple(p[v] for v in f)) for f in fs)


def unor(fs):
    return frozenset(frozenset(f) for f in fs)


def coherent(fs):
    de = Counter()
    for f in fs:
        for i in range(3):
            de[(f[i], f[(i + 1) % 3])] += 1
    return all(v == 1 for v in de.values()) and all(de[(b_, a_)] == 1 for (a_, b_) in list(de))


def link_single_cycle(fs):
    for v in range(7):
        edges = [tuple(sorted(set(f) - {v})) for f in fs if v in f]
        adj = {}
        for a_, b_ in edges:
            adj.setdefault(a_, []).append(b_)
            adj.setdefault(b_, []).append(a_)
        if len(edges) != 6 or any(len(x) != 2 for x in adj.values()) or len(adj) != 6:
            return False
        seen, st = set(), [next(iter(adj))]
        while st:
            u = st.pop()
            if u in seen:
                continue
            seen.add(u)
            st += adj[u]
        if len(seen) != 6:
            return False
    return True


T7o = frozenset(canon_cyc(f) for f in faces0)
T7r = frozenset(canon_cyc(f[::-1]) for f in faces0)
nedge = Counter(frozenset(p) for f in T7o for p in itertools.combinations(f, 2))
base_ok = len(T7o) == 14 and coherent(T7o) and coherent(T7r) and set(nedge.values()) == {2} and len(nedge) == 21 and link_single_cycle(T7o)
PERMS = list(itertools.permutations(range(7)))
EVEN = [p for p in PERMS if sum(1 for i in range(7) for j in range(i + 1, 7) if p[i] > p[j]) % 2 == 0]
imgs_o = {p: apply_oriented(p, T7o) for p in PERMS}
orb_o = set(imgs_o.values())
orb_r = {apply_oriented(p, T7r) for p in PERMS}
unoriented = {unor(x) for x in orb_o}
all_or = orb_o | orb_r
aut42 = [p for p in PERMS if unor(imgs_o[p]) == unor(T7o)]


def count_orbits(universe, group):
    left, n, sizes = set(universe), 0, []
    while left:
        x = next(iter(left))
        orb = {apply_oriented(p, x) for p in group}
        assert orb <= universe
        left -= orb
        n += 1
        sizes.append(len(orb))
    return n, sizes


n_S, sz_S = count_orbits(all_or, PERMS)
n_A, sz_A = count_orbits(all_or, EVEN)
# 每个无定向复形恰 2 个相容定向（传播）
def count_orientations(unf):
    fl = [tuple(sorted(f)) for f in unf]
    cnt_ = 0
    for first in (fl[0], fl[0][::-1]):
        ori = {0: first}
        st = [0]
        ok = True
        while st and ok:
            i = st.pop()
            f = ori[i]
            for k in range(3):
                dEdge = (f[k], f[(k + 1) % 3])
                for j, g in enumerate(fl):
                    if j == i or not (set(dEdge) <= set(g)):
                        continue
                    third = next(v for v in g if v not in dEdge)
                    need = (dEdge[1], dEdge[0], third)
                    if j in ori:
                        ok &= canon_cyc(ori[j]) == canon_cyc(need)
                    else:
                        ori[j] = need
                        st.append(j)
        cnt_ += ok and len(ori) == 14
    return cnt_


two_each = all(count_orientations(u) == 2 for u in unoriented)
row("H4", "T₇ 经 S₇ 换标号：不带定向 120 个 1 条轨道；带定向 240 个 2 条轨道（各 120）",
    "120 · 1 条 · 240 · 2 条 · 各 120",
    f"T₇ 自检（14 面·相容定向·棱恰两面 21 棱·link 单圈）{base_ok} · |Aut(T₇)|＝{len(aut42)} ⟹ 7!/|Aut|＝{len(PERMS) // max(len(aut42), 1)} · 去重后不带定向 {len(unoriented)} 个 · "
    f"每个恰 2 个相容定向 {two_each} · 带定向 {len(all_or)} 个（o 的像 {len(orb_o)}、−o 的像 {len(orb_r)}、交 {len(orb_o & orb_r)}）· "
    f"S₇ 下带定向轨道数 {n_S} {sz_S}（枚举轨道法）· 不带定向 S₇ 轨道数 1（单一像集）· A₇ 下带定向 {n_A} 条 {sz_A}",
    base_ok and len(aut42) == 42 and len(unoriented) == 120 and two_each and len(all_or) == 240 and n_S == 2 and sz_S == [120, 120])
# A7 下不带定向
n_Au, sz_Au = 0, []
leftu = set(unoriented)
while leftu:
    x = next(iter(leftu))
    orbu = set()
    for p in EVEN:
        orbu.add(frozenset(frozenset(p[v] for v in f) for f in x))
    leftu -= orbu
    n_Au += 1
    sz_Au.append(len(orbu))
emit(f"      （附：不带定向 A₇ 下 {n_Au} 条 {sz_Au}；带定向 A₇ 下 {n_A} 条 {sz_A}）")

# ===================================================================== H5–H6：H₁(T₇;ℤ)
edges = sorted({tuple(sorted(p)) for f in T7o for p in itertools.combinations(f, 2)})
eix = {e: i for i, e in enumerate(edges)}
assert len(edges) == 21


def edge_vec_of_face(f):
    v = [0] * 21
    for i in range(3):
        a_, b_ = f[i], f[(i + 1) % 3]
        if a_ < b_:
            v[eix[(a_, b_)]] += 1
        else:
            v[eix[(b_, a_)]] -= 1
    return v


# 生成树（BFS 自顶点 0）
adjv = {v: [] for v in range(7)}
for (a_, b_) in edges:
    adjv[a_].append(b_)
    adjv[b_].append(a_)
par, order_ = {0: None}, [0]
for u in order_:
    for w in adjv[u]:
        if w not in par:
            par[w] = u
            order_.append(w)
tree = {tuple(sorted((w, par[w]))) for w in par if par[w] is not None}
nontree = [e for e in edges if e not in tree]
assert len(tree) == 6 and len(nontree) == 15


def path_to_root_vec(v):
    vec = [0] * 21
    while par[v] is not None:
        u = par[v]
        # 沿 v→u
        if v < u:
            vec[eix[(v, u)]] += 1
        else:
            vec[eix[(u, v)]] -= 1
        v = u
    return vec


FUND = []
for (a_, b_) in nontree:
    # 圈：a→b 走边，再 b→根→a
    vec = [0] * 21
    vec[eix[(a_, b_)]] += 1
    pb, pa = path_to_root_vec(b_), path_to_root_vec(a_)
    vec = [x + y - z for x, y, z in zip(vec, pb, pa)]
    FUND.append(vec)
ntix = [eix[e] for e in nontree]


def restrict(vec21):
    return [vec21[i] for i in ntix]


# 面边界（相对 o）在 nontree 坐标：15×14 矩阵 Fm
FB = [edge_vec_of_face(f) for f in sorted(T7o)]
for vec in FB:                                     # 边界是圈 ⟹ 由其 nontree 坐标重建后须相等
    z = restrict(vec)
    rec = [sum(z[k] * FUND[k][i] for k in range(15)) for i in range(21)]
    assert rec == vec
Fm = [[FB[j][ntix[i]] for j in range(14)] for i in range(15)]

# 整数行消元，跟踪 Rop、Rinv
n = 15
A_ = [row_[:] for row_ in Fm]
Rop = [[int(i == j) for j in range(n)] for i in range(n)]
Rinv = [[int(i == j) for j in range(n)] for i in range(n)]


def row_sub(i, j, q):         # row_i -= q row_j
    A_[i] = [x - q * y for x, y in zip(A_[i], A_[j])]
    Rop[i] = [x - q * y for x, y in zip(Rop[i], Rop[j])]
    for r in range(n):          # Rinv 右乘 (I + q e_i e_j^T)：column_j += q column_i
        Rinv[r][j] += q * Rinv[r][i]


def row_swap(i, j):
    A_[i], A_[j] = A_[j], A_[i]
    Rop[i], Rop[j] = Rop[j], Rop[i]
    for r in range(n):
        Rinv[r][i], Rinv[r][j] = Rinv[r][j], Rinv[r][i]


rk = 0
for c in range(14):
    while True:
        nz = [i for i in range(rk, n) if A_[i][c] != 0]
        if not nz:
            break
        piv = min(nz, key=lambda i: abs(A_[i][c]))
        row_swap(rk, piv)
        done = True
        for i in range(rk + 1, n):
            if A_[i][c] != 0:
                row_sub(i, rk, A_[i][c] // A_[rk][c])
                if A_[i][c] != 0:
                    done = False
        if done:
            break
    if any(A_[i][c] != 0 for i in range(rk, n)):
        rk += 1
assert all(sum(Rop[i][k] * Rinv[k][j] for k in range(n)) == int(i == j) for i in range(n) for j in range(n))
RF = [[sum(Rop[i][k] * Fm[k][j] for k in range(n)) for j in range(14)] for i in range(n)]
assert all(x == 0 for r_ in RF[13:] for x in r_) and rk == 13
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form
snf = smith_normal_form(sp.Matrix(Fm), domain=sp.ZZ)
divs = sorted(abs(snf[i, i]) for i in range(14) if snf[i, i] != 0)
torsion_free = divs == [1] * 13
PHI = Rop[13:]                       # 2×15
W = [[Rinv[r][13 + i] for r in range(15)] for i in range(2)]      # 两个 ℤ¹⁵ 提升，φ(w_i)＝e_i
assert [[sum(PHI[a][k] * W[b][k] for k in range(15)) for b in range(2)] for a in range(2)] == [[1, 0], [0, 1]]


def cyc_from_z(z):
    return [sum(z[k] * FUND[k][i] for k in range(15)) for i in range(21)]


def act_edge(p, vec21):
    out = [0] * 21
    for i, e in enumerate(edges):
        if vec21[i] == 0:
            continue
        a_, b_ = p[e[0]], p[e[1]]
        if a_ < b_:
            out[eix[(a_, b_)]] += vec21[i]
        else:
            out[eix[(b_, a_)]] -= vec21[i]
    return out


def h1_matrix(p):
    cols = []
    for i in range(2):
        img = act_edge(p, cyc_from_z(W[i]))
        z = restrict(img)
        assert cyc_from_z(z) == img                  # 像仍是圈
        cols.append([sum(PHI[a][k] * z[k] for k in range(15)) for a in range(2)])
    return ((cols[0][0], cols[1][0]), (cols[0][1], cols[1][1]))     # 列为像


def m2mul(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(2)) for j in range(2)) for i in range(2))


def m2det(A):
    return A[0][0] * A[1][1] - A[0][1] * A[1][0]


def m2ord(A):
    I = ((1, 0), (0, 1)); X = A
    for k in range(1, 40):
        if X == I:
            return k
        X = m2mul(X, A)
    return None


AutM = {p: h1_matrix(p) for p in aut42}
dets = Counter(m2det(m) for m in AutM.values())
img = set(AutM.values())
I2 = ((1, 0), (0, 1))
ords = Counter(m2ord(m) for m in img)
cyc6 = len(img) == 6 and any(m2ord(m) == 6 for m in img)
three = [m for m in img if m2ord(m) == 3]
three_ok = len(three) == 2 and all(tuple(tuple(m2mul(m, m)[i][j] + m[i][j] + I2[i][j] for j in range(2)) for i in range(2)) == ((0, 0), (0, 0)) for m in three)
mult = lambda a: tuple((a * x) % 7 for x in range(7))
g2, g4 = AutM[mult(2)], AutM[mult(4)]
translations_trivial = all(AutM[tuple((x + c) % 7 for x in range(7))] == I2 for c in range(7))
all_mult2 = {AutM[tuple((2 * x + c) % 7 for x in range(7))] for c in range(7)}
row("H5", "T₇ 的 42 个自同构作用于 H₁(T₇;ℤ)≅ℤ²：det 全＋1 · 像为 6 阶循环群 · 三阶元满足 g²＋g＋1＝0",
    "42/42 · 像阶 6 · 是",
    f"|Aut|＝{len(aut42)} · Smith 初等因子 {divs}（torsion-free {torsion_free}）· det 分布 {dict(dets)} · 像阶 {len(img)} 各元阶 {dict(ords)} · 含 6 阶元 {cyc6} · "
    f"三阶元 {three} 均满足 g²＋g＋1＝0：{three_ok} · ×2 的像 {g2}（g²＋g＋I＝0：{m2mul(g2, g2)} …）· 平移 x↦x＋c 全部作用平凡 {translations_trivial}",
    len(aut42) == 42 and dets == Counter({1: 42}) and len(img) == 6 and cyc6 and three_ok)

# ---- 相交形式
sorted_faces = sorted(T7o)


def orient_sign(f):
    """f 的循环序相对升序 (a<b<c) 的号：循环序等于 (a,b,c) 循环 ⟹ ＋1，等于 (a,c,b) 循环 ⟹ −1。"""
    s = tuple(sorted(f))
    return 1 if canon_cyc(f) == canon_cyc(s) else -1


def cup_matrix(fs):
    alpha = []
    for i in range(2):
        a = [0] * 21
        for k, ei in enumerate(ntix):
            a[ei] = PHI[i][k]
        alpha.append(a)
    # 余循环检验：α(∂f) ＝ 0
    for a in alpha:
        for f in fs:
            assert sum(x * y for x, y in zip(a, edge_vec_of_face(f))) == 0
    Q = [[0, 0], [0, 0]]
    for f in fs:
        s = tuple(sorted(f))
        e01, e12 = eix[(s[0], s[1])], eix[(s[1], s[2])]
        eps = orient_sign(f)
        for i in range(2):
            for j in range(2):
                Q[i][j] += eps * alpha[i][e01] * alpha[j][e12]
    return Q


Qo = cup_matrix(T7o)
Qr = cup_matrix(T7r)
flip_ok = Qr == [[-x for x in r_] for r_ in Qo]
detQ = Qo[0][0] * Qo[1][1] - Qo[0][1] * Qo[1][0]
anti = Qo[0][0] == 0 and Qo[1][1] == 0 and Qo[0][1] == -Qo[1][0]


def omega_from(Q):
    # ω ＝ (Qᵀ)⁻¹
    QT = [[Q[0][0], Q[1][0]], [Q[0][1], Q[1][1]]]
    d = QT[0][0] * QT[1][1] - QT[0][1] * QT[1][0]
    inv = [[Fraction(QT[1][1], d), Fraction(-QT[0][1], d)], [Fraction(-QT[1][0], d), Fraction(QT[0][0], d)]]
    return inv


Om = omega_from(Qo)
Omr = omega_from(Qr)
emit(f"[H5/H6 辅] Q_o＝{Qo}（antisym {anti}，det＝{detQ}）· Q_{{−o}}＝{Qr} · 整体取反 {flip_ok} · ω_o＝{[[str(x) for x in r_] for r_ in Om]} · 约定 β(α∩[T])＝(α∪β)[T]，ω＝(Qᵀ)⁻¹")
inv_ok = all(
    [[sum(m[k][i] * Om[k][l] * m[l][j] for k in range(2) for l in range(2)) for j in range(2)] for i in range(2)] == Om for m in img)


def qform(Om_, A):
    # v^T ω A v ：ω(v, A v)
    M_ = [[sum(Om_[i][k] * A[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    vals = set()
    for v in itertools.product(range(-6, 7), repeat=2):
        if v == (0, 0):
            continue
        vals.add(sign(sum(v[i] * M_[i][j] * v[j] for i in range(2) for j in range(2))))
    a_, c_ = M_[0][0], M_[1][1]
    b2 = Fraction(M_[0][1] + M_[1][0], 2)
    dsc = a_ * c_ - b2 * b2
    return vals, dsc, a_ + c_


def inv2(A):
    d = m2det(A)
    return ((A[1][1] * d, -A[0][1] * d), (-A[1][0] * d, A[0][0] * d))      # d＝±1 ⟹ 逆


g2i = inv2(g2)
assert m2mul(g2, g2i) == I2
v_g, d_g, _ = qform(Om, g2)
v_gi, d_gi, _ = qform(Om, g2i)
v_r, d_r, _ = qform(Omr, g2)
sg_g = next(iter(v_g)) if len(v_g) == 1 else None
sg_gi = next(iter(v_gi)) if len(v_gi) == 1 else None
sg_r = next(iter(v_r)) if len(v_r) == 1 else None
g4_is_inv = g4 == g2i
ok6 = (len(v_g) == len(v_gi) == len(v_r) == 1 and d_g > 0 and d_gi > 0 and d_r > 0 and sg_gi == -sg_g and sg_r == -sg_g and g4_is_inv and flip_ok and inv_ok)
row("H6", "⟨v,gv⟩_o（g＝×2 的像）对全部非零 v 同号；换 g⁻¹（×4）或换 −o 符号各翻一次",
    "定号 · 两种换法各翻一次 ⟹ 同一位",
    f"⟨v,g v⟩ 号集 {sorted(v_g)}（对称部分行列式 {d_g}）· g⁻¹ 号集 {sorted(v_gi)}（{d_gi}）· −o 号集 {sorted(v_r)}（{d_r}）· 号（约定下）g:{sg_g} g⁻¹:{sg_gi} −o:{sg_r} · "
    f"×4 的像＝g⁻¹ {g4_is_inv} · Q(−o)＝−Q(o) 显式验证 {flip_ok} · ω 在像群下不变 {inv_ok} · 范围 v∈[−6,6]²{{0}}",
    ok6)

# ===================================================================== H7
T4 = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]


def sgnpi(g):
    img_ = []
    for t in T4:
        w = Mm.act3(g, t)
        j = next(k for k, u in enumerate(T4) if w == u or w == tuple(-x for x in u))
        img_.append(j)
    assert sorted(img_) == [0, 1, 2, 3]
    inv_ = sum(1 for i in range(4) for j in range(i + 1, 4) if img_[i] > img_[j])
    return 1 if inv_ % 2 == 0 else -1


def img_key(mp, k):
    A, B = tuple(k)
    return frozenset((frozenset(lad.ssort(mp[v] for v in t) for t in A), frozenset(lad.ssort(mp[v] for v in t) for t in B)))


legalset = set(legal)
orb1 = set()
k0 = legal[0]
for mp in mT:
    orb1.add(img_key(mp, k0))
assert orb1 <= legalset
orb2 = legalset - orb1
swap = []
for gi, g in enumerate(Mm.OH):
    mp = mO[gi]
    im1 = {img_key(mp, k) for k in orb1}
    if im1 == orb1:
        swap.append(False)
    elif im1 == orb2:
        swap.append(True)
    else:
        swap.append(None)
eps_l = [lad.oh_eps(g) for g in Mm.OH]
sp_l = [sgnpi(g) for g in Mm.OH]
det_l = [Mm.det3(g) for g in Mm.OH]
det_consistent = all(det_l[i] == eps_l[i] * sp_l[i] for i in range(48))
swap_set = {i for i in range(48) if swap[i]}
sp_minus = {i for i in range(48) if sp_l[i] == -1}
eps_minus_sp_plus = [i for i in range(48) if eps_l[i] == -1 and sp_l[i] == 1]
negI = next(i for i, g in enumerate(Mm.OH) if g == Mm.NEG)
tab = Counter((eps_l[i], sp_l[i], swap[i]) for i in range(48))
row("H7", "O_h 48 元里互换 ΣI 上 C26 两条 T_h 轨道者恰为 sgnπ＝− 的 24 个；ε＝−、sgnπ＝＋（如 −I）保每条轨道",
    "24 个 ＝ {sgnπ＝−}",
    f"合法 {len(legal)} 个，T_h 轨道大小 {len(orb1)}/{len(orb2)} · 互换者 {len(swap_set)} 个 · sgnπ＝− 者 {len(sp_minus)} 个 · 两集相等 {swap_set == sp_minus} · 无「既非保也非换」{all(s is not None for s in swap)} · "
    f"ε·sgnπ＝det₃ 全 48 {det_consistent} · (ε,sgnπ,互换)→元数 {dict(sorted(tab.items(), key=str))} · −I：ε＝{eps_l[negI]} sgnπ＝{sp_l[negI]} 互换 {swap[negI]} · ε＝−且 sgnπ＝＋ 者 {len(eps_minus_sp_plus)} 个全保 {all(not swap[i] for i in eps_minus_sp_plus)}",
    swap_set == sp_minus and len(sp_minus) == 24 and all(s is not None for s in swap) and all(not swap[i] for i in eps_minus_sp_plus) and det_consistent)

emit("")
finish()
