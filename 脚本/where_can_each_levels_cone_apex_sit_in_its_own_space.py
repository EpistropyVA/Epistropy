# -*- coding: utf-8 -*-
r"""
where_can_each_levels_cone_apex_sit_in_its_own_space.py

算什么（Q1）：框架各级的「整体」K 取它在正文里的刚性坐标，住在 ℝ^d 里；问
  有没有点 v ∈ ℝ^d 使直锥 v∗K 仍是 ℝ^d 中的几何复形（嵌入）；有的话全体这样的 v
  是哪个集合；K 的几何对称群（下称 G_sp，见下）的不动集与这个集合交出什么。
  只算、只报。

判定（精确，无浮点）：
  闸 0：K 自身在该坐标下嵌入（全部胞不退化、两两相对内部不交）。闸 0 FAIL ⟹ 该坐标下
        任何 v 都不行（K 的交叉点 p 在 v∗σ 与 v∗τ 两锥胞的 [v,p] 上重叠），只报违例数。
  锥：v∗K 嵌入 ⟺ 锥胞 v∗σ（σ ∈ K ∪ {∅}）全不退化，且与 K 的胞、彼此之间相对内部不交。
      两胞相对内部相交 ＝ 存在 λ>0、μ>0（全正）、Σλ＝Σμ＝1、Σλp＝Σμq；用基可行解枚举
      精确判（与 `which_W2_new_wholes_fit_in_realization_A.py` 同一论证，本脚本改写为
      任意维 d；对非单形的胞取全部顶点，全正组合即相对内部）。
  全体 v：判定只依赖 V(K) ∪ {v} 的定向拟阵 ⟹ 在「过 K 的 d 个顶点的超平面」所成排列
      的每个面（各维开胞）上为常值。d ＝ 3 用 `which_W2_new_wholes_fit_in_realization_A`
      的 all_face_reps（3/2/1/0 维全部面的代表点）；d ＝ 1、2 本脚本自写。
      按符号向量去重，每面判一次；常值性证伪臂：同一符号向量的第二个代表点复判，须同。
      ⚠ 搜索空间 ＝ 主张空间：主张「有效集 ＝ R」量化全体 v ∈ ℝ^d；排列的面覆盖 ℝ^d、
      且 R 的边界面都在排列里（下各对象写明）⟹ 逐面比对 ＝ 全称比对。
  G_sp：形如 x ↦ c ＋ P(x − c) 的等距（c ＝ 顶点重心；P 取带号置换矩阵，平面对象取
      坐标置换）中保顶点集与胞集者。它是全对称群的子群；c 恒被全对称群固定 ⟹
      Fix(G_sp) ＝ {c} 时全对称群不动点即 c。Fix 为直线时在该直线上做一维排列，逐段判。

对象与坐标（逐字出处见报告 §2）：
  A1 S⁰ ＝ {+1, −1} ⊂ ℝ¹（`互洽矩阵` 0D 行「S⁰ = {+1, −1} 两点空间」）
  A2 Fano 线（三点线）平面实现：e₁, e₃, e₂ 在单纯形一边上，沿该边参数 0, ½, 1 ⊂ ℝ¹
     （W³ `⟦锚:第四坐标即对的总权⟧`「平面 Fano : v ↦ v/wt(v)」）；K 取 3 点 ／ 2 棱路径两种
  A3 同一条线作 3-圈（`互洽矩阵` 1D 行「PG(1,𝔽₂) = 3 点（极小离散 S¹）」）：
     a 立方体实现（W² §4.5c 实现 A：v 本身）{100, 010, 110} 落在 z＝0 平面，取平面坐标 ⊂ ℝ²
     b 平面实现 → 三点共线，闸 0
  A4 平面 Fano 的边界六点圈（单纯形 x＋y＋z＝1 三角 ＋ 三边中点，按 e₁ e₃ e₂ e₆ e₄ e₅ 成环）⊂ ℝ²
  A5 Fano 复形（7 点 · 21 棱 · 7 线三角形）：立方体实现 ⊂ ℝ³ · 平面实现 ⊂ ℝ²，只跑闸 0
  A6 立方体表面 ＝ W¹ 几何层（`W³ ⟦锚:新点锥两集合⟧` 记「W¹ 取几何层 {2,6} 六二面形 …
     8 顶点 · 12 棱 · 6 月牙面」；标号即 {0,1}³ 位置，约定 a）⊂ ℝ³，6 个方面作胞
  A7 SC 闭邻域 N[v₀]（`F₂³射影几何与Clifford-八元数分叉的Fano机制` §6「N[v₀] =
     {v₀ , x₊ , x₋ , y₊ , y₋ , z₊ , z₋}」）：v₀ ＝ 0，邻点 ±x, ±y, ±z（单位 ＝ SC 棱长）；
     K 取星图（v₀ 连 6 邻；SC 邻接限于 N[v₀]，6 邻彼此不邻）与 7 孤点两种
  A8 对照：同 6 个邻点作 ∂β³（S⁰∗S⁰∗S⁰，`W³ §0` 记「∂β³ … 即缺陷八面体」）
  不跑（理由在报告，结论为定理或复用已有读数）：W² 单份 K₁（K₇ 环面）· W³ 的 K。

辖域：上列坐标 · 直锥（锥胞取凸包）· 精确有理。不碰 4D（另两脚本）。

预注册（运行前写；「主线程」＝派遣方猜测，「手推」＝本臂运行前推演；不中照报）：
  P1 A1：有效集 ＝ (−1, 1)，对称点 0 有效。手推 PASS。
  P2 A2：ℝ¹ 内 3 点与 2 棱路径皆无有效 v；对称点 ＝ e₃（中点，被占）。手推 PASS。
  P3 A3a：有效集 ＝ 开三角形内部；|G_sp| ＝ 2（直角等腰，组合 S₃ 不在几何里）；
     Fix ∩ 有效 ＝ 一条开线段（不唯一）。手推 PASS。A3b：闸 0 FAIL。
  P4 A4：有效集 ＝ 开三角形内部；|G_sp| ＝ 6；唯一对称点 ＝ 重心 ＝ e₇ 的平面位置 (⅓,⅓,⅓)，有效。
  P5 A5：两实现闸 0 皆 FAIL。
  P6 A6：有效集 ＝ 开立方体 (0,1)³；对称点唯一 ＝ 体心 (½,½,½)，有效。主线程预期同。
  P7 A7 星图：有效集 ＝ ℝ³ 去三条坐标轴（整条直线）；G_sp ＝ O_h，唯一对称点 ＝ v₀，无效（被占）。
     7 孤点：对称点 v₀ 同样无效。
  P8 A8：有效集 ＝ 开八面体 |x|＋|y|＋|z| < 1；对称点 0 有效。
  FAIL 格：P6 若出现开立方体外的有效面或立方体内的无效面；P7 若 v₀ 有效。
  活性闸（读数器须有反应，否则作废）：K1 引擎自测（手造 8 例相交／不交）· K2 立方体顶点 v＝(0,0,0) 必判无效 ·
     K3 常值性：同符号向量两代表点判定同。
  运行后补（非预注册，首轮 P7「去三轴」FAIL 84 面之后加）：P7′ 比对「ℝ³ 去三张坐标平面」。手推漏的那一格：
     v 落在某坐标平面内时，该平面里两条臂在 0 处横截，过 0 附近的射线先后穿两臂。
"""
import io
import itertools
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction as Fr

import which_W2_new_wholes_fit_in_realization_A as RA

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/where_can_each_levels_cone_apex_sit_in_its_own_space_results.txt"

_LOG = []
SUMMARY = []
GATES = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def gate(name, ok, detail=""):
    GATES.append((name, bool(ok)))
    log(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return ok


def fmt(p):
    return "(" + ",".join(str(x) for x in p) + ")"


# =============================================================================
# 任意维精确引擎
# =============================================================================
def vsub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def rank_of(rows):
    M = [[Fr(x) for x in r] for r in rows]
    rk = 0
    ncol = len(M[0]) if M else 0
    for c in range(ncol):
        piv = None
        for r in range(rk, len(M)):
            if M[r][c] != 0:
                piv = r
                break
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        for r in range(len(M)):
            if r != rk and M[r][c] != 0:
                f = M[r][c] / M[rk][c]
                M[r] = [M[r][j] - f * M[rk][j] for j in range(ncol)]
        rk += 1
    return rk


def is_degenerate(pts):
    """k+1 个点仿射相关 ⟺ 退化（对凸包胞：顶点数 − 1 > 仿射维数，只对单形有意义）。"""
    if len(pts) <= 1:
        return False
    diffs = [vsub(p, pts[0]) for p in pts[1:]]
    return rank_of(diffs) < len(diffs)


def affine_dim(pts):
    if len(pts) <= 1:
        return 0
    return rank_of([vsub(p, pts[0]) for p in pts[1:]])


def solve_square(A, b):
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = None
        for r in range(c, n):
            if M[r][c] != 0:
                piv = r
                break
        if piv is None:
            return None
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c] / pv
                M[r] = [M[r][j] - f * M[c][j] for j in range(n + 1)]
    return [M[i][n] / M[i][i] for i in range(n)]


def relint_intersect(P, Q):
    """relint(conv P) ∩ relint(conv Q) ≠ ∅ ?（任意维；P、Q 为点列）"""
    d = len(P[0])
    for ax in range(d):
        if max(p[ax] for p in P) < min(q[ax] for q in Q):
            return False
        if max(q[ax] for q in Q) < min(p[ax] for p in P):
            return False
    k1, k2 = len(P), len(Q)
    n = k1 + k2
    rows = [[Fr(p[ax]) for p in P] + [Fr(-q[ax]) for q in Q] + [Fr(0)] for ax in range(d)]
    rows.append([Fr(1)] * k1 + [Fr(0)] * k2 + [Fr(1)])
    rows.append([Fr(0)] * k1 + [Fr(1)] * k2 + [Fr(1)])
    M = rows
    R = len(M)
    rk = 0
    for c in range(n):
        piv = None
        for r in range(rk, R):
            if M[r][c] != 0:
                piv = r
                break
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        pv = M[rk][c]
        M[rk] = [x / pv for x in M[rk]]
        for r in range(R):
            if r != rk and M[r][c] != 0:
                f = M[r][c]
                M[r] = [M[r][j] - f * M[rk][j] for j in range(n + 1)]
        rk += 1
    for r in range(rk, R):
        if M[r][n] != 0:
            return False
    A = [M[r][:n] for r in range(rk)]
    b = [M[r][n] for r in range(rk)]
    covered = [False] * n
    for basis in itertools.combinations(range(n), rk):
        sol = solve_square([[A[r][j] for j in basis] for r in range(rk)], b)
        if sol is None:
            continue
        if any(s < 0 for s in sol):
            continue
        for j, s in zip(basis, sol):
            if s > 0:
                covered[j] = True
        if all(covered):
            return True
    return all(covered)


def gate0(coord, cells, simplicial=True, first_only=False):
    """K 自身：胞退化（仅单形）＋ 两两相对内部相交。返回违例清单。"""
    viol = []
    for c in cells:
        pts = [coord[v] for v in c]
        if simplicial and is_degenerate(pts):
            viol.append(("degenerate", c))
            if first_only:
                return viol
    for c1, c2 in itertools.combinations(cells, 2):
        if relint_intersect([coord[v] for v in c1], [coord[v] for v in c2]):
            viol.append(("cross", c1, c2))
            if first_only:
                return viol
    return viol


def cone_violation(v, coord, cells, cone_dim_ok=None):
    """v∗K 是否嵌入（K 已过闸 0）。返回 None（嵌入）或首个违例。
    cone_dim_ok(c)：锥胞 v∗c 不退化的判据；默认 ＝ 仿射维 ＝ dim c ＋ 1。"""
    cone_cells = [()] + list(cells)

    def cpts(c):
        return [v] + [coord[x] for x in c]

    for c in cone_cells:
        base = [coord[x] for x in c]
        if affine_dim(cpts(c)) != (affine_dim(base) + 1 if c else 0):
            return ("degenerate", c)
    for c in cone_cells:
        P = cpts(c)
        for t in cells:
            if relint_intersect(P, [coord[x] for x in t]):
                return ("cone-vs-K", c, t)
    for c1, c2 in itertools.combinations(cone_cells, 2):
        if relint_intersect(cpts(c1), cpts(c2)):
            return ("cone-vs-cone", c1, c2)
    return None


# =============================================================================
# 排列：超平面 ＝ 过 K 的 d 个顶点
# =============================================================================
def hyperplanes_2d(points):
    S = set()
    for a, b in itertools.combinations(points, 2):
        n = (b[1] - a[1], a[0] - b[0])  # 法向
        if n == (0, 0):
            continue
        c = n[0] * a[0] + n[1] * a[1]
        # 归一：整数化
        L = 1
        for x in (n[0], n[1], c):
            L = L * Fr(x).denominator // RA.gcd(L, Fr(x).denominator)
        n2 = [int(Fr(x) * L) for x in (n[0], n[1], c)]
        g = 0
        for x in n2:
            g = RA.gcd(g, abs(x))
        n2 = [x // g for x in n2]
        if n2[0] < 0 or (n2[0] == 0 and n2[1] < 0):
            n2 = [-x for x in n2]
        S.add(tuple(n2))
    return sorted(S)


def face_reps_2d(lines):
    """lines: [(a1,a2,b)]。返回 2/1/0 维全部面的代表点。"""
    reps = [tuple(p) for p in RA.reps_2d(lines)]
    for i, (a1, a2, b) in enumerate(lines):
        # 线上参数化：p0 + t u
        if a2 != 0:
            p0 = (Fr(0), Fr(b) / a2)
        else:
            p0 = (Fr(b) / a1, Fr(0))
        u = (Fr(-a2), Fr(a1))
        hs = []
        for j, (c1, c2, e) in enumerate(lines):
            if j == i:
                continue
            a = c1 * u[0] + c2 * u[1]
            if a == 0:
                continue
            hs.append((a, e - c1 * p0[0] - c2 * p0[1]))
        for t in RA.reps_1d(hs):
            reps.append((p0[0] + t * u[0], p0[1] + t * u[1]))
    for l1, l2 in itertools.combinations(lines, 2):
        det = l1[0] * l2[1] - l1[1] * l2[0]
        if det != 0:
            x = Fr(l1[2] * l2[1] - l2[2] * l1[1]) / det
            y = Fr(l1[0] * l2[2] - l2[0] * l1[2]) / det
            reps.append((x, y))
    return reps


def signvec_2d(lines, p):
    return tuple(((a1 * p[0] + a2 * p[1] - b) > 0) - ((a1 * p[0] + a2 * p[1] - b) < 0) for (a1, a2, b) in lines)


def face_reps_1d(points):
    vals = sorted(set(Fr(p[0]) for p in points))
    reps = [(x,) for x in vals]
    reps += [((vals[i] + vals[i + 1]) / 2,) for i in range(len(vals) - 1)]
    reps += [(vals[0] - 1,), (vals[-1] + 1,)]
    return reps


def signvec_1d(points, p):
    vals = sorted(set(Fr(q[0]) for q in points))
    return tuple((p[0] > x) - (p[0] < x) for x in vals)


def scan_space(name, coord, cells, d, region=None, region_name="", two_reps=True):
    """对全体 v ∈ ℝ^d：排列的每个面判一次。返回 {sv: (valid, rep, viol)}。"""
    pts = [coord[k] for k in sorted(coord)]
    if d == 1:
        reps = face_reps_1d(pts)
        sv_of = lambda p: signvec_1d(pts, p)
        nplanes = len(set(pts))
    elif d == 2:
        lines = hyperplanes_2d(pts)
        reps = face_reps_2d(lines)
        sv_of = lambda p: signvec_2d(lines, p)
        nplanes = len(lines)
    else:
        pls = RA.planes_of([tuple(Fr(x) for x in p) for p in pts])
        reps = RA.all_face_reps(pls)
        sv_of = lambda p: RA.signvec(pls, p)
        nplanes = len(pls)
    byface = defaultdict(list)
    for p in reps:
        byface[sv_of(p)].append(tuple(Fr(x) for x in p))
    res = {}
    const_bad = 0
    const_checked = 0
    for sv, plist in byface.items():
        v0 = plist[0]
        viol = cone_violation(v0, coord, cells)
        res[sv] = (viol is None, v0, viol)
        if two_reps and len(plist) > 1:
            const_checked += 1
            v1 = plist[-1]
            if (cone_violation(v1, coord, cells) is None) != (viol is None):
                const_bad += 1
    nvalid = sum(1 for r in res.values() if r[0])
    log(f"  [{name}] ℝ^{d}：超平面 {nplanes} 张 · 代表点 {len(reps)} · 面（按符号向量）{len(res)} · 有效面 {nvalid}")
    log(f"    常值性证伪臂：有第二代表点的面 {const_checked} 个，判定不一致 {const_bad} 个")
    viol_kinds = Counter(r[2][0] for r in res.values() if not r[0])
    log(f"    无效面首个违例型：{dict(viol_kinds)}")
    if region is not None:
        in_valid_not_region = [r[1] for r in res.values() if r[0] and not region(r[1])]
        in_region_not_valid = [r[1] for r in res.values() if (not r[0]) and region(r[1])]
        log(f"    比对 R ＝ {region_name}：有效而不在 R {len(in_valid_not_region)} · 在 R 而无效 {len(in_region_not_valid)}")
        if in_valid_not_region[:3]:
            log(f"      例（有效而不在 R）：{[fmt(p) for p in in_valid_not_region[:3]]}")
        if in_region_not_valid[:3]:
            log(f"      例（在 R 而无效）：{[fmt(p) for p in in_region_not_valid[:3]]}")
    return res, const_bad, nvalid


# =============================================================================
# 对称：x ↦ c + P(x − c)
# =============================================================================
def signed_perms(d):
    out = []
    for perm in itertools.permutations(range(d)):
        for signs in itertools.product((1, -1), repeat=d):
            M = [[0] * d for _ in range(d)]
            for i in range(d):
                M[i][perm[i]] = signs[i]
            out.append(tuple(tuple(r) for r in M))
    return out


def plain_perms(d):
    out = []
    for perm in itertools.permutations(range(d)):
        M = [[0] * d for _ in range(d)]
        for i in range(d):
            M[i][perm[i]] = 1
        out.append(tuple(tuple(r) for r in M))
    return out


def apply_aff(M, c, x):
    d = len(c)
    y = [x[i] - c[i] for i in range(d)]
    return tuple(c[i] + sum(M[i][j] * y[j] for j in range(d)) for i in range(d))


def sym_group(coord, cells, mats):
    pts = list(coord.values())
    d = len(pts[0])
    c = tuple(sum(Fr(p[i]) for p in pts) / len(pts) for i in range(d))
    inv = {tuple(Fr(x) for x in p): k for k, p in coord.items()}
    cellset = {frozenset(cl) for cl in cells}
    G = []
    for M in mats:
        mp = {}
        ok = True
        for k, p in coord.items():
            q = apply_aff(M, c, tuple(Fr(x) for x in p))
            if q not in inv:
                ok = False
                break
            mp[k] = inv[q]
        if not ok:
            continue
        if all(frozenset(mp[x] for x in cl) in cellset for cl in cellset):
            G.append(M)
    return G, c


def fix_space(G, d):
    rows = []
    for M in G:
        for i in range(d):
            rows.append([M[i][j] - (1 if i == j else 0) for j in range(d)])
    rk = rank_of(rows) if rows else 0
    # 零空间基
    Mx = [[Fr(x) for x in r] for r in rows]
    # 求零空间
    piv_cols = []
    R = Mx
    rk2 = 0
    for col in range(d):
        piv = None
        for r in range(rk2, len(R)):
            if R[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        R[rk2], R[piv] = R[piv], R[rk2]
        pv = R[rk2][col]
        R[rk2] = [x / pv for x in R[rk2]]
        for r in range(len(R)):
            if r != rk2 and R[r][col] != 0:
                f = R[r][col]
                R[r] = [R[r][j] - f * R[rk2][j] for j in range(d)]
        piv_cols.append(col)
        rk2 += 1
    free = [j for j in range(d) if j not in piv_cols]
    basis = []
    for fcol in free:
        v = [Fr(0)] * d
        v[fcol] = Fr(1)
        for i, pc in enumerate(piv_cols):
            v[pc] = -R[i][fcol]
        basis.append(tuple(v))
    return d - rk, basis


def scan_line(coord, cells, c, u, d):
    """直线 c + t u 上的一维排列：临界 t ＝ 与过 d 个顶点的超平面之交。返回 [(段代表 t, 有效?)]。"""
    pts = [tuple(Fr(x) for x in p) for p in coord.values()]
    crit = set()
    for S in itertools.combinations(pts, d):
        # 超平面过 S：法向 n 使 n·(s - s0) = 0
        rows = [vsub(s, S[0]) for s in S[1:]]
        if rank_of(rows) < d - 1:
            continue
        # 法向：解 rows n = 0（零空间一维）
        _, nb = fix_space_rows(rows, d)
        if len(nb) != 1:
            continue
        n = nb[0]
        a = sum(n[i] * u[i] for i in range(d))
        if a == 0:
            continue
        b = sum(n[i] * (S[0][i] - c[i]) for i in range(d))
        crit.add(b / a)
    ts = sorted(crit)
    reps = list(ts)
    reps += [(ts[i] + ts[i + 1]) / 2 for i in range(len(ts) - 1)]
    if ts:
        reps += [ts[0] - 1, ts[-1] + 1]
    else:
        reps += [Fr(0)]
    reps.sort()
    out = []
    for t in reps:
        v = tuple(c[i] + t * u[i] for i in range(d))
        out.append((t, cone_violation(v, coord, cells) is None))
    return out


def fix_space_rows(rows, d):
    R = [[Fr(x) for x in r] for r in rows]
    piv_cols = []
    rk2 = 0
    for col in range(d):
        piv = None
        for r in range(rk2, len(R)):
            if R[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        R[rk2], R[piv] = R[piv], R[rk2]
        pv = R[rk2][col]
        R[rk2] = [x / pv for x in R[rk2]]
        for r in range(len(R)):
            if r != rk2 and R[r][col] != 0:
                f = R[r][col]
                R[r] = [R[r][j] - f * R[rk2][j] for j in range(d)]
        piv_cols.append(col)
        rk2 += 1
    free = [j for j in range(d) if j not in piv_cols]
    basis = []
    for fcol in free:
        v = [Fr(0)] * d
        v[fcol] = Fr(1)
        for i, pc in enumerate(piv_cols):
            v[pc] = -R[i][fcol]
        basis.append(tuple(v))
    return len(free), basis


def report_symmetry(name, coord, cells, mats, d):
    G, c = sym_group(coord, cells, mats)
    k, basis = fix_space(G, d)
    log(f"  [{name}] G_sp 阶 {len(G)} · 顶点重心 c ＝ {fmt(c)} · Fix(G_sp) 维数 {k}")
    if k == 0:
        viol = cone_violation(c, coord, cells)
        occ = c in {tuple(Fr(x) for x in p) for p in coord.values()}
        log(f"    唯一对称点 c：被 K 顶点占用 {occ} · v＝c 时锥嵌入 {viol is None}" + ("" if viol is None else f"（首个违例 {viol[0]}）"))
        return len(G), c, k, (viol is None), occ, None
    if k == 1:
        segs = scan_line(coord, cells, c, basis[0], d)
        good = [t for t, ok in segs if ok]
        log(f"    Fix 为直线 c ＋ t·{fmt(basis[0])}；一维排列代表 {len(segs)} 个 · 有效 t：{[str(t) for t in good][:12]}")
        log(f"    逐段：{' '.join(('✓' if ok else '·') + str(t) for t, ok in segs)}")
        return len(G), c, k, None, None, segs
    log(f"    Fix 维数 {k}（不在一维内细判）")
    return len(G), c, k, None, None, None


# =============================================================================
# 主程序
# =============================================================================
def main():
    T0 = time.time()
    log("=" * 78)
    log("where_can_each_levels_cone_apex_sit_in_its_own_space.py")
    log("=" * 78)

    # ---------------- K1 引擎自测
    log("\n[K1] 引擎自测（手造）")
    F = lambda *a: tuple(Fr(x) for x in a)
    tests = [
        ("两条交叉线段（ℝ²）", [F(0, 0), F(2, 2)], [F(0, 2), F(2, 0)], True),
        ("两条平行线段", [F(0, 0), F(2, 0)], [F(0, 1), F(2, 1)], False),
        ("共端点线段", [F(0, 0), F(1, 0)], [F(1, 0), F(2, 1)], False),
        ("点在线段内部", [F(1, 1)], [F(0, 0), F(2, 2)], True),
        ("点在线段端点", [F(0, 0)], [F(0, 0), F(2, 2)], False),
        ("三角形穿线段（ℝ³）", [F(0, 0, 0), F(2, 0, 0), F(0, 2, 0)], [F(Fr(1, 2), Fr(1, 2), -1), F(Fr(1, 2), Fr(1, 2), 1)], True),
        ("三角形与旁边线段", [F(0, 0, 0), F(2, 0, 0), F(0, 2, 0)], [F(3, 3, -1), F(3, 3, 1)], False),
        ("ℝ⁴ 两三角形交于一点", [F(0, 0, 0, 0), F(2, 0, 0, 0), F(0, 2, 0, 0)],
         [F(Fr(1, 2), Fr(1, 2), -1, 0), F(Fr(1, 2), Fr(1, 2), 1, 1), F(Fr(1, 2), Fr(1, 2), 1, -1)], True),
    ]
    for nm, P, Q, exp in tests:
        gate(f"K1 {nm}", relint_intersect(P, Q) == exp)

    # ================= A1 S⁰ ⊂ ℝ¹
    log("\n[A1] S⁰ ＝ {+1, −1} ⊂ ℝ¹")
    coord = {"+": F(1), "-": F(-1)}
    cells = [("+",), ("-",)]
    g0 = gate0(coord, cells)
    log(f"  闸 0 违例 {len(g0)}")
    res, cb, nv = scan_space("A1", coord, cells, 1, region=lambda p: -1 < p[0] < 1, region_name="(−1,1)")
    gs = report_symmetry("A1", coord, cells, [((1,),), ((-1,),)], 1)
    ok = cb == 0 and nv == 1 and gs[3] is True
    SUMMARY.append(("P1", "A1 S⁰⊂ℝ¹", "有效集 (−1,1)，对称点 0 有效",
                    f"有效面 {nv}（＝(−1,1)，与 R 比对 0/0）· 对称点 0 有效 {gs[3]}", "PASS" if ok else "FAIL"))

    # ================= A2 Fano 线平面实现 ⊂ ℝ¹（沿边参数）
    log("\n[A2] Fano 线 {e₁, e₃, e₂} 平面实现，沿单纯形边参数 e₁↦0, e₃↦½, e₂↦1 ⊂ ℝ¹")
    coord = {"e1": F(0), "e3": F(Fr(1, 2)), "e2": F(1)}
    pts_cells = [("e1",), ("e3",), ("e2",)]
    path_cells = pts_cells + [("e1", "e3"), ("e3", "e2")]
    out = {}
    for nm, cl in (("3 孤点", pts_cells), ("2 棱路径", path_cells)):
        g0 = gate0(coord, cl)
        log(f"  K ＝ {nm}：闸 0 违例 {len(g0)}")
        res, cb, nv = scan_space(f"A2 {nm}", coord, cl, 1)
        out[nm] = nv
    gs = report_symmetry("A2 2 棱路径", coord, path_cells, [((1,),), ((-1,),)], 1)
    ok = out["3 孤点"] == 0 and out["2 棱路径"] == 0 and gs[4] is True
    SUMMARY.append(("P2", "A2 Fano 线平面实现 ⊂ℝ¹", "无有效 v；对称点 ＝ e₃ 被占",
                    f"有效面 3 孤点 {out['3 孤点']} · 路径 {out['2 棱路径']} · 对称点 {fmt(gs[1])} 被占 {gs[4]}",
                    "PASS" if ok else "FAIL"))

    # ================= A3 3-圈
    log("\n[A3a] Fano 线 3-圈，立方体实现 {e₁＝100, e₂＝010, e₃＝110}，z＝0 平面坐标 (x,y) ⊂ ℝ²")
    coord = {"e1": F(1, 0), "e2": F(0, 1), "e3": F(1, 1)}
    cells = [("e1",), ("e2",), ("e3",), ("e1", "e2"), ("e2", "e3"), ("e1", "e3")]
    log(f"  闸 0 违例 {len(gate0(coord, cells))}")

    def bary_in(p):
        # 开三角形 (1,0),(0,1),(1,1)：x<1? 内部 ⟺ x<1, y<1, x+y>1
        return p[0] < 1 and p[1] < 1 and p[0] + p[1] > 1

    res, cb, nv = scan_space("A3a", coord, cells, 2, region=bary_in, region_name="开三角形")
    gsA = report_symmetry("A3a", coord, cells, signed_perms(2), 2)
    a3a_cmp = sum(1 for r in res.values() if r[0] != bary_in(r[1]))
    log("\n[A3b] 同一条线作 3-圈，平面实现（共线）")
    coordb = {"e1": F(0), "e3": F(Fr(1, 2)), "e2": F(1)}
    g0b = gate0(coordb, [("e1",), ("e2",), ("e3",), ("e1", "e3"), ("e3", "e2"), ("e1", "e2")])
    log(f"  闸 0 违例 {len(g0b)}：{g0b}")
    segs = gsA[5] or []
    good = [t for t, ok_ in segs if ok_]
    ok = (a3a_cmp == 0 and cb == 0 and gsA[0] == 2 and gsA[2] == 1 and len(good) >= 1 and len(g0b) > 0)
    SUMMARY.append(("P3", "A3 Fano 线作 3-圈", "a: 有效 ＝ 开三角形，|G_sp|＝2，Fix∩有效 为开线段（不唯一）；b: 闸 0 FAIL",
                    f"a: 与开三角形逐面不符 {a3a_cmp} · |G_sp| {gsA[0]} · Fix 维 {gsA[2]} · Fix 上有效段代表 {len(good)} 个；b: 闸 0 违例 {len(g0b)}",
                    "PASS" if ok else "FAIL"))

    # ================= A4 平面 Fano 边界六点圈
    log("\n[A4] 平面 Fano 边界六点圈（单纯形 x＋y＋z＝1；取 (x,y) 作平面坐标，仿射不变量不受影响）")
    H = Fr(1, 2)
    flat3 = {"e1": (1, 0, 0), "e3": (H, H, 0), "e2": (0, 1, 0), "e6": (0, H, H), "e4": (0, 0, 1), "e5": (H, 0, H)}
    coord = {k: (Fr(v[0]), Fr(v[1])) for k, v in flat3.items()}
    ring = ["e1", "e3", "e2", "e6", "e4", "e5"]
    cells = [(k,) for k in ring] + [(ring[i], ring[(i + 1) % 6]) for i in range(6)]
    log(f"  闸 0 违例 {len(gate0(coord, cells))}")

    def tri_in(p):
        return p[0] > 0 and p[1] > 0 and p[0] + p[1] < 1

    res, cb, nv = scan_space("A4", coord, cells, 2, region=tri_in, region_name="开三角形 x,y>0, x+y<1")
    a4_cmp = sum(1 for r in res.values() if r[0] != tri_in(r[1]))
    # 对称：3 坐标置换作用于 (x,y,z)，投到 (x,y)
    G = []
    c3 = (Fr(1, 3),) * 3
    inv = {tuple(Fr(x) for x in v): k for k, v in flat3.items()}
    for M in plain_perms(3):
        mp = {}
        for k, v in flat3.items():
            q = tuple(sum(M[i][j] * Fr(v[j]) for j in range(3)) for i in range(3))
            mp[k] = inv.get(q)
        if None in mp.values():
            continue
        if all(frozenset(mp[x] for x in cl) in {frozenset(c) for c in cells} for cl in cells):
            G.append(M)
    # 不动点：(x,y,z) 满足 Mx＝x 且 x+y+z＝1
    rows = []
    for M in G:
        for i in range(3):
            rows.append([M[i][j] - (1 if i == j else 0) for j in range(3)])
    k, basis = fix_space_rows(rows, 3)
    log(f"  G（坐标置换、保圈）阶 {len(G)} · 线性不动空间维 {k} 基 {[fmt(b) for b in basis]} ⟹ 平面内不动点 (⅓,⅓,⅓)")
    cen = (Fr(1, 3), Fr(1, 3))
    vc = cone_violation(cen, coord, cells)
    log(f"  v ＝ (⅓,⅓,⅓)（＝ e₇ 平面位置，`⟦锚:第四坐标即对的总权⟧`「e₇ 在单纯形面心」）：锥嵌入 {vc is None}")
    ok = a4_cmp == 0 and cb == 0 and len(G) == 6 and k == 1 and vc is None
    SUMMARY.append(("P4", "A4 平面 Fano 边界六点圈", "有效 ＝ 开三角形；|G|＝6；唯一对称点 ＝ e₇ 平面位置，有效",
                    f"与开三角形逐面不符 {a4_cmp} · |G| {len(G)} · 对称点 (⅓,⅓,⅓) 有效 {vc is None}",
                    "PASS" if ok else "FAIL"))

    # ================= A5 Fano 复形闸 0
    log("\n[A5] Fano 复形（7 点 · 21 棱 · 7 线三角形）闸 0")
    lab = {"e1": (1, 0, 0), "e2": (0, 1, 0), "e3": (1, 1, 0), "e4": (0, 0, 1), "e5": (1, 0, 1), "e6": (0, 1, 1), "e7": (1, 1, 1)}
    lines = []
    keys = list(lab)
    for a, b, c in itertools.combinations(keys, 3):
        if all((lab[a][i] ^ lab[b][i] ^ lab[c][i]) == 0 for i in range(3)):
            lines.append((a, b, c))
    fcells = [(k,) for k in keys] + list(itertools.combinations(keys, 2)) + lines
    log(f"  Fano 线 {len(lines)} 条：{lines}")
    cube = {k: tuple(Fr(x) for x in v) for k, v in lab.items()}
    g0c = gate0(cube, fcells)
    kinds = Counter(v[0] for v in g0c)
    log(f"  立方体实现（v 本身）：闸 0 违例 {len(g0c)} {dict(kinds)}")
    cross_center = [v for v in g0c if v[0] == "cross" and len(v[1]) == 2 and len(v[2]) == 2]
    log(f"    其中棱×棱 {len(cross_center)}：{[(v[1], v[2]) for v in cross_center]}")
    flat = {k: tuple(Fr(x) / sum(v) for x in v) for k, v in lab.items()}
    flat2 = {k: (v[0], v[1]) for k, v in flat.items()}
    g0f = gate0(flat2, fcells)
    kinds_f = Counter(v[0] for v in g0f)
    log(f"  平面实现（v/wt(v)）：闸 0 违例 {len(g0f)} {dict(kinds_f)}；退化三角形 {[v[1] for v in g0f if v[0]=='degenerate']}")
    ok = len(g0c) > 0 and len(g0f) > 0
    SUMMARY.append(("P5", "A5 Fano 复形", "两实现闸 0 皆 FAIL",
                    f"立方体实现违例 {len(g0c)}（棱×棱 {len(cross_center)}）· 平面实现违例 {len(g0f)}（退化三角形 {kinds_f.get('degenerate',0)}）",
                    "PASS" if ok else "FAIL"))

    # ================= A6 立方体表面 W¹
    log("\n[A6] 立方体表面 ＝ W¹ 几何层，{0,1}³（约定 a），6 个方面作胞")
    V = {format(i, "03b"): tuple(Fr(int(ch)) for ch in format(i, "03b")) for i in range(8)}
    edges = [(a, b) for a, b in itertools.combinations(sorted(V), 2) if sum(x != y for x, y in zip(a, b)) == 1]
    faces = []
    for ax in range(3):
        for val in "01":
            faces.append(tuple(sorted(k for k in V if k[ax] == val)))
    cells = [(k,) for k in sorted(V)] + edges + faces
    log(f"  胞：顶点 8 · 棱 {len(edges)} · 方面 {len(faces)}")
    log(f"  闸 0 违例 {len(gate0(V, cells, simplicial=False))}")
    gate("K2 立方体顶点 v＝(0,0,0) 判无效", cone_violation((Fr(0),) * 3, V, cells) is not None)
    gate("K2′ 面心 v＝(½,½,0) 判无效（在方面所在平面）", cone_violation((H, H, Fr(0)), V, cells) is not None)

    def open_cube(p):
        return all(0 < x < 1 for x in p)

    res, cb, nv = scan_space("A6", V, cells, 3, region=open_cube, region_name="开立方体 (0,1)³")
    a6_cmp = sum(1 for r in res.values() if r[0] != open_cube(r[1]))
    gate("K3 常值性（A6）", cb == 0)
    gs = report_symmetry("A6", V, cells, signed_perms(3), 3)
    ok = a6_cmp == 0 and gs[0] == 48 and gs[2] == 0 and gs[3] is True
    SUMMARY.append(("P6", "A6 立方体表面 W¹ ⊂ℝ³", "有效 ＝ 开立方体；唯一对称点 ＝ 体心，有效",
                    f"有效面 {nv} · 与开立方体逐面不符 {a6_cmp} · |G_sp| {gs[0]} · Fix 维 {gs[2]} · 体心 {fmt(gs[1])} 有效 {gs[3]}",
                    "PASS" if ok else "FAIL"))

    # ================= A7 SC 闭邻域
    log("\n[A7] SC 闭邻域 N[v₀]：v₀＝0，±x, ±y, ±z")
    N = {"v0": (Fr(0),) * 3}
    for ax, nm in enumerate("xyz"):
        for s, sg in ((1, "+"), (-1, "-")):
            p = [Fr(0)] * 3
            p[ax] = Fr(s)
            N[nm + sg] = tuple(p)
    nb = [k for k in N if k != "v0"]
    star = [(k,) for k in N] + [("v0", k) for k in nb]
    pts7 = [(k,) for k in N]

    def off_axes(p):
        return sum(1 for x in p if x != 0) >= 2

    def off_planes(p):
        return all(x != 0 for x in p)

    out7 = {}
    posthoc = None
    for nm, cl, reg, rn in (("星图", star, off_axes, "ℝ³ 去三条坐标轴"), ("7 孤点", pts7, None, "")):
        log(f"  K ＝ {nm}：闸 0 违例 {len(gate0(N, cl))}")
        res, cb, nv = scan_space(f"A7 {nm}", N, cl, 3, region=reg, region_name=rn)
        cmpn = sum(1 for r in res.values() if reg is not None and r[0] != reg(r[1]))
        if nm == "星图":
            # 看过首轮读数后加（预注册 P7 的「去三轴」FAIL 之后）：比对「去三张坐标平面」
            ph_a = sum(1 for r in res.values() if r[0] and not off_planes(r[1]))
            ph_b = sum(1 for r in res.values() if (not r[0]) and off_planes(r[1]))
            posthoc = (ph_a, ph_b)
            log(f"    〔看过读数后加〕比对 R′ ＝ ℝ³ 去三张坐标平面：有效而不在 R′ {ph_a} · 在 R′ 而无效 {ph_b}")
        gs7 = report_symmetry(f"A7 {nm}", N, cl, signed_perms(3), 3)
        out7[nm] = (nv, cmpn, gs7, cb)
    s_ = out7["星图"]
    p_ = out7["7 孤点"]
    ok = s_[1] == 0 and s_[2][0] == 48 and s_[2][3] is False and s_[2][4] is True and p_[2][3] is False
    SUMMARY.append(("P7", "A7 SC 闭邻域 ⊂ℝ³", "星图：有效 ＝ ℝ³ 去三轴；唯一对称点 v₀ 被占、无效；7 孤点同",
                    f"星图：有效面 {s_[0]} · 与「去三轴」逐面不符 {s_[1]} · |G_sp| {s_[2][0]} · v₀ 被占 {s_[2][4]} 有效 {s_[2][3]}；7 孤点：有效面 {p_[0]} · v₀ 有效 {p_[2][3]}",
                    "PASS" if ok else "FAIL"))
    SUMMARY.append(("P7′〔后加〕", "A7 星图有效集重比", "（看过 P7 读数后加，非预注册）有效 ＝ ℝ³ 去三张坐标平面",
                    f"有效而不在 R′ {posthoc[0]} · 在 R′ 而无效 {posthoc[1]}",
                    "符合" if posthoc == (0, 0) else "不符"))

    # ================= A8 ∂β³
    log("\n[A8] 对照：同 6 邻点作 ∂β³ ＝ S⁰∗S⁰∗S⁰")
    O6 = {k: N[k] for k in nb}
    oct_edges = [(a, b) for a, b in itertools.combinations(nb, 2) if a[0] != b[0]]
    oct_faces = [(a, b, c) for a in ("x+", "x-") for b in ("y+", "y-") for c in ("z+", "z-")]
    cells = [(k,) for k in nb] + oct_edges + oct_faces
    log(f"  胞：6 · {len(oct_edges)} · {len(oct_faces)} · 闸 0 违例 {len(gate0(O6, cells))}")

    def open_oct(p):
        return abs(p[0]) + abs(p[1]) + abs(p[2]) < 1

    res, cb, nv = scan_space("A8", O6, cells, 3, region=open_oct, region_name="开八面体")
    a8_cmp = sum(1 for r in res.values() if r[0] != open_oct(r[1]))
    gs = report_symmetry("A8", O6, cells, signed_perms(3), 3)
    ok = a8_cmp == 0 and gs[3] is True
    SUMMARY.append(("P8", "A8 ∂β³（同 6 邻点）", "有效 ＝ 开八面体；对称点 0 有效",
                    f"有效面 {nv} · 与开八面体逐面不符 {a8_cmp} · 对称点 {fmt(gs[1])} 有效 {gs[3]}",
                    "PASS" if ok else "FAIL"))

    log(f"\n用时 {time.time() - T0:.1f}s")
    write_results()


def write_results():
    lines = ["# where_can_each_levels_cone_apex_sit_in_its_own_space_results.txt", "",
             "## §1 预注册格读数（首节）", "",
             "| 格 | 对象 | 预期 | 读数 | PASS／FAIL |", "|---|---|---|---|---|"]
    for s in SUMMARY:
        lines.append("| " + " | ".join(s) + " |")
    npass = sum(1 for _, ok in GATES if ok)
    lines += ["", f"闸（引擎自测 K1 ＋ 活性 K2 ＋ 常值 K3）：{npass}/{len(GATES)} PASS",
              "辖域：各对象正文刚性坐标 · 直锥 · ℝ^d 全体 v（超平面排列逐面，精确有理）",
              "", "## §2 全部输出", ""]
    lines += _LOG
    io.open(OUT_PATH, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
