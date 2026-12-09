# -*- coding: utf-8 -*-
r"""
which_W2_new_wholes_fit_in_realization_A.py

算什么：W^2 单份复形 K1（7 顶点 K7 环面：7 条 Fano 线 + 7 个孪生三元组，14 面、
21 棱）的 168 个签名成员 (A,B)，在 W^2 "实现 A" 坐标（立方体顶点 {0,1}^3，
F2^3 位向量直接当 R^3 坐标，标号 i -> E7[i]）下，加新点 O 作
L = K1 ∪ O*K1[A] ∪ O*K1[B]，判 L 在 R^3 能否几何实在化：
  每个新锥胞 O*σ（σ 取遍 K1[A]、K1[B] 的单形，含 O 自身这个 0-胞）不退化，
  且其相对内部与 K1 的任一胞、与其它新锥胞都不相交（只交公共面）。
两个版本：
  严格版   = 上述条件 且 K1 自身在该坐标下嵌入（闸 0 通过）
  忽略版   = 只查涉及新锥胞的胞对（K1 自身胞对的违例不计）

辖域：只算、只报读数。读数的解释、对框架文档的改动不在本脚本范围内。

计算路径（为什么不是逐点撒样）：
  判定"两单形相对内部相交"与"单形退化"只依赖点构形 V(K1) ∪ {O} 的定向拟阵
  （chirotope）：relint(S)∩relint(T)≠∅ ⟺ 存在仿射相关 c（Σ c_v v = 0, Σ c_v = 0）
  使 c 在 S\T 上 >0、T\S 上 <0、S∩T 上任意、其余为 0 —— 这是定向拟阵"向量"
  的符号条件，由 chirotope 决定；退化是秩条件，同样由 chirotope 决定。
  K1 顶点之间的 chirotope 固定，含 O 的项 = sign det(O-a, b-a, c-a)，
  即 O 相对"过 K1 三顶点的平面"的哪一侧/在其上。
  ⟹ 实在化判定在"过 K1 顶点三元组的全部平面"所成平面排列的每个面（0/1/2/3 维
     开胞）上为常值。取每个面一个代表点，逐一判定 = 对全体 O ∈ R^3 的完整回答
     （不是抽样下界）。本脚本枚举全部面（Euler 关系 f0-f1+f2-f3 = -1 作完整性闸），
     并用第二套代表点（换切片方向）复算 3-胞读数，作"常值性"证伪臂。

精确性：坐标全为整数/Fraction；相交判定 = 基可行解枚举（与
which_new_wholes_fit_in_three_space.py 头部同一论证：P={x>=0: Ax=b} 有界，
存在全正可行点 ⟺ 每个坐标都有某个顶点在该坐标上 >0），纯 Fraction 消元，无浮点。

复用：K1 构造 + 168 签名对 + Aut(K1) 轨道 —— 与 which_W2_new_wholes_fit_in_
three_space.py 同一 exec 切片路径（which_two_sets_does_the_new_point_cone.py 的
utils 段 + Complex 2 段；is_the_front_end_unique_on_all_fourteen.py 的"# 5. 件2"段）。
阳性对照 Császár 坐标取自 which_W2_new_wholes_fit_in_three_space.py 所抄的
Wikimedia 坐标（A..G），但不用其面表作输入：对 7 点上 K1 的全部 120 个不同标号
逐一判嵌入，面表只作事后比对。
"""
import io
import itertools
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction as Fr
from math import gcd
from multiprocessing import Pool

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/which_W2_new_wholes_fit_in_realization_A_results.txt"
SRC_TWO_SETS = BASE + "/which_two_sets_does_the_new_point_cone.py"
SRC_FRONT_END = BASE + "/is_the_front_end_unique_on_all_fourteen.py"

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


def note_unjudged(tag, reason):
    log(f"  [unjudged {tag}] {reason}")


# =============================================================================
# 几何引擎（精确）
# =============================================================================
def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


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
    """k+1 个点仿射相关 ⟺ 退化。"""
    if len(pts) <= 1:
        return False
    diffs = [sub(p, pts[0]) for p in pts[1:]]
    return rank_of(diffs) < len(diffs)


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
    """P,Q: 顶点坐标元组的列表（单形）。relint(P)∩relint(Q)≠∅ ?"""
    # 闭包围盒预筛（必要条件）
    for ax in range(3):
        if max(p[ax] for p in P) < min(q[ax] for q in Q):
            return False
        if max(q[ax] for q in Q) < min(p[ax] for p in P):
            return False
    k1, k2 = len(P), len(Q)
    n = k1 + k2
    rows = []
    rhs = []
    for ax in range(3):
        rows.append([Fr(p[ax]) for p in P] + [Fr(-q[ax]) for q in Q])
        rhs.append(Fr(0))
    rows.append([Fr(1)] * k1 + [Fr(0)] * k2)
    rhs.append(Fr(1))
    rows.append([Fr(0)] * k1 + [Fr(1)] * k2)
    rhs.append(Fr(1))
    # RREF 于增广矩阵，查相容并取独立行
    M = [rows[i] + [rhs[i]] for i in range(5)]
    rk = 0
    for c in range(n):
        piv = None
        for r in range(rk, 5):
            if M[r][c] != 0:
                piv = r
                break
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        pv = M[rk][c]
        M[rk] = [x / pv for x in M[rk]]
        for r in range(5):
            if r != rk and M[r][c] != 0:
                f = M[r][c]
                M[r] = [M[r][j] - f * M[rk][j] for j in range(n + 1)]
        rk += 1
    for r in range(rk, 5):
        if M[r][n] != 0:
            return False  # 不相容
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


# =============================================================================
# 复形与锥胞
# =============================================================================
def k_cells(V, E, F):
    """K1 的全部胞（顶点集 frozenset）：7 顶点 + 21 棱 + 14 面 = 42。"""
    return [frozenset([v]) for v in V] + [frozenset(e) for e in E] + [frozenset(f) for f in F]


def gate0(coord, cells):
    """K1 自身全部胞对的相对内部相交 + 退化。返回 (违例对清单, 退化胞清单)。"""
    viol = []
    degen = [c for c in cells if is_degenerate([coord[v] for v in sorted(c)])]
    for c1, c2 in itertools.combinations(cells, 2):
        if relint_intersect([coord[v] for v in sorted(c1)], [coord[v] for v in sorted(c2)]):
            viol.append((tuple(sorted(c1)), tuple(sorted(c2))))
    return viol, degen


def gate0_first(coord, cells):
    """只要第一对违例（快速判嵌入与否）。"""
    for c in cells:
        if is_degenerate([coord[v] for v in sorted(c)]):
            return ("degenerate", tuple(sorted(c)))
    for c1, c2 in itertools.combinations(cells, 2):
        if relint_intersect([coord[v] for v in sorted(c1)], [coord[v] for v in sorted(c2)]):
            return (tuple(sorted(c1)), tuple(sorted(c2)))
    return None


class OEvaluator:
    """固定 O 与坐标，惰性缓存胞对判定。锥胞以 K1 胞（或空集=O 自身）为键。"""

    def __init__(self, coord, kcells, O):
        self.coord = coord
        self.kcells = kcells
        self.O = O
        self.cache = {}
        self.deg = {}

    def cone_pts(self, s):
        return [self.O] + [self.coord[v] for v in sorted(s)]

    def cone_degenerate(self, s):
        if s not in self.deg:
            self.deg[s] = is_degenerate(self.cone_pts(s))
        return self.deg[s]

    def cone_vs_k(self, s, t):
        key = ("k", s, t)
        if key not in self.cache:
            self.cache[key] = relint_intersect(self.cone_pts(s), [self.coord[v] for v in sorted(t)])
        return self.cache[key]

    def cone_vs_cone(self, s, t):
        key = ("c",) + tuple(sorted([tuple(sorted(s)), tuple(sorted(t))]))
        if key not in self.cache:
            self.cache[key] = relint_intersect(self.cone_pts(s), self.cone_pts(t))
        return self.cache[key]

    def needed(self, A, B):
        out = [frozenset()]
        for c in self.kcells:
            if c <= A or c <= B:
                out.append(c)
        return out

    def check(self, A, B, collect=False):
        """返回 (ok, 违例清单)。collect=False 时首个违例即返回。"""
        viols = []
        need = self.needed(A, B)
        for s in need:
            if self.cone_degenerate(s):
                viols.append(("degenerate", tuple(sorted(s))))
                if not collect:
                    return False, viols
        for s in need:
            for t in self.kcells:
                if self.cone_vs_k(s, t):
                    viols.append(("cone-vs-K1", tuple(sorted(s)), tuple(sorted(t))))
                    if not collect:
                        return False, viols
        for s, t in itertools.combinations(need, 2):
            if self.cone_vs_cone(s, t):
                viols.append(("cone-vs-cone", tuple(sorted(s)), tuple(sorted(t))))
                if not collect:
                    return False, viols
        return (len(viols) == 0), viols


# worker 全局
_W = {}


def _winit(coord, kcells, members):
    _W["coord"] = coord
    _W["kcells"] = kcells
    _W["members"] = members


def _weval(O):
    ev = OEvaluator(_W["coord"], _W["kcells"], O)
    mask = 0
    for i, (A, B) in enumerate(_W["members"]):
        ok, _ = ev.check(A, B)
        if ok:
            mask |= (1 << i)
    return O, mask


# =============================================================================
# 平面排列：全部面的代表点
# =============================================================================
def prim_plane(n, d):
    g = 0
    for x in list(n) + [d]:
        g = gcd(g, int(x))
    n = tuple(int(x) // g for x in n)
    d = int(d) // g
    for x in n:
        if x != 0:
            if x < 0:
                n = tuple(-y for y in n)
                d = -d
            break
    return n, d


def planes_of(points):
    S = set()
    for a, b, c in itertools.combinations(points, 3):
        n = cross(sub(b, a), sub(c, a))
        if n == (0, 0, 0):
            continue
        S.add(prim_plane(n, dot(n, a)))
    return sorted(S)


def reps_1d(hs):
    """hs: [(a, b)] 表示 a t = b，a≠0。返回 1 维排列全部开区间的代表 t。"""
    vals = sorted(set(Fr(b) / Fr(a) for a, b in hs))
    if not vals:
        return [Fr(0)]
    out = [vals[0] - 1, vals[-1] + 1]
    out += [(vals[i] + vals[i + 1]) / 2 for i in range(len(vals) - 1)]
    return out


def reps_2d(ls):
    """ls: [(a1,a2,b)] 表示 a1 x + a2 y = b。返回全部 2 维开胞代表 (x,y)。"""
    crit = set()
    for (a1, a2, b) in ls:
        if a1 == 0:
            crit.add(Fr(b) / Fr(a2))
    for (p, q) in itertools.combinations(ls, 2):
        det = p[0] * q[1] - p[1] * q[0]
        if det != 0:
            y = Fr(p[0] * q[2] - q[0] * p[2]) / det
            crit.add(y)
    ys = reps_1d([(1, c) for c in crit])
    out = []
    for y0 in ys:
        hs = [(a1, b - a2 * y0) for (a1, a2, b) in ls if a1 != 0]
        for x in reps_1d(hs):
            out.append((x, y0))
    return out


def solve3(rows, rhs):
    return solve_square([[Fr(x) for x in r] for r in rows], [Fr(x) for x in rhs])


def reps_3d(pls):
    """pls: [(n, d)]。返回全部 3 维开胞代表点。切片方向 = 第 3 坐标。"""
    crit = set()
    for (n, d) in pls:
        if n[0] == 0 and n[1] == 0:
            crit.add(Fr(d) / Fr(n[2]))
    for (p, q) in itertools.combinations(pls, 2):
        dvec = cross(p[0], q[0])
        if dvec == (0, 0, 0):
            continue
        if dvec[2] == 0:
            pt = solve3([p[0], q[0], dvec], [p[1], q[1], 0])
            crit.add(pt[2])
    for (p, q, r) in itertools.combinations(pls, 3):
        pt = solve3([p[0], q[0], r[0]], [p[1], q[1], r[1]])
        if pt is not None:
            crit.add(pt[2])
    zs = reps_1d([(1, c) for c in crit])
    out = []
    for z0 in zs:
        ls = [(n[0], n[1], d - n[2] * z0) for (n, d) in pls if not (n[0] == 0 and n[1] == 0)]
        for (x, y) in reps_2d(ls):
            out.append((x, y, z0))
    return out


def permute_planes(pls, perm):
    """坐标置换 x'_i = x_perm[i]：平面 n·x = d 变为 n'·x' = d，n'_i = n_perm[i]。"""
    return [(tuple(n[perm[i]] for i in range(3)), d) for (n, d) in pls]


def all_face_reps(pls):
    reps = []
    # 3-胞
    reps += reps_3d(pls)
    # 2-胞：每个平面内的诱导直线排列
    for (n, d) in pls:
        nn = dot(n, n)
        p0 = tuple(Fr(d) * x / nn for x in n)
        basis = []
        for e in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
            u = cross(n, e)
            if u != (0, 0, 0) and (not basis or cross(basis[0], u) != (0, 0, 0)):
                basis.append(u)
            if len(basis) == 2:
                break
        u, v = basis
        ls = []
        for (m, e) in pls:
            if (m, e) == (n, d):
                continue
            a1, a2 = dot(m, u), dot(m, v)
            if a1 == 0 and a2 == 0:
                continue
            ls.append((a1, a2, e - dot(m, p0)))
        for (s, t) in reps_2d(ls):
            reps.append(tuple(p0[i] + s * u[i] + t * v[i] for i in range(3)))
    # 1-胞：每条交线
    lines = {}
    for (p, q) in itertools.combinations(pls, 2):
        dvec = cross(p[0], q[0])
        if dvec == (0, 0, 0):
            continue
        pt = solve3([p[0], q[0], dvec], [p[1], q[1], 0])
        key = frozenset(i for i, (m, e) in enumerate(pls)
                        if dot(m, pt) == e and dot(m, dvec) == 0)
        lines.setdefault(key, (pt, dvec))
    for key, (pt, dvec) in lines.items():
        hs = []
        for i, (m, e) in enumerate(pls):
            if i in key:
                continue
            a = dot(m, dvec)
            if a == 0:
                continue
            hs.append((a, e - dot(m, pt)))
        for t in reps_1d(hs):
            reps.append(tuple(pt[i] + t * dvec[i] for i in range(3)))
    # 0-胞
    for (p, q, r) in itertools.combinations(pls, 3):
        pt = solve3([p[0], q[0], r[0]], [p[1], q[1], r[1]])
        if pt is not None:
            reps.append(tuple(pt))
    return reps


def sign(x):
    return (x > 0) - (x < 0)


def signvec(pls, O):
    return tuple(sign(dot(n, O) - d) for (n, d) in pls)


def face_dim(pls, sv):
    Z = [pls[i][0] for i, s in enumerate(sv) if s == 0]
    if not Z:
        return 3
    return 3 - rank_of(Z)


# =============================================================================
# 主程序
# =============================================================================
def load_k1():
    _src = io.open(SRC_TWO_SETS, encoding="utf-8").read()
    ub = _src.index("\nimport io\n") + 1
    ue = _src.index("# Complex 1: W^3_8")
    ns = {}
    exec(compile(_src[ub:ue], "which_two_sets_utils", "exec"), ns)
    c2b = _src.index("# Complex 2: W^2_1")
    c2e = _src.index("# Complex 3: W^1")
    ns2 = dict(ns)
    ns2.update(itertools=itertools, log=lambda m="": None, note_unjudged=note_unjudged, time=time)
    exec(compile(_src[c2b:c2e], "which_two_sets_complex2", "exec"), ns2)
    _srcfe = io.open(SRC_FRONT_END, encoding="utf-8").read()
    pb = _srcfe.index("# 5. 件2")
    pe = _srcfe.index("# 6. 写结果文件")
    ns5 = dict(ns2)
    ns5.update(itertools=itertools, Counter=Counter)
    exec(compile(_srcfe[pb:pe], "front_end_part5", "exec"), ns5)
    return ns2, ns5


def fmt(p):
    return "(" + ",".join(str(x) for x in p) + ")"


def main():
    T0 = time.time()
    log("#" * 78)
    log("0 · 复用 K1 + 168 签名对 + Aut(K1) 轨道")
    log("#" * 78)
    ns2, ns5 = load_k1()
    V2, E2, F2f, E7 = ns2["V2"], ns2["E2"], ns2["F2f"], ns2["E7"]
    fano_lines, second_set = ns2["fano_lines"], ns2["second_set"]
    sig168, autK1, orbits = ns5["sig168"], ns5["autK1"], ns5["orbits"]
    orbit_sizes = sorted((len(o) for o in orbits), reverse=True)
    gate_reuse = (len(sig168) == 168 and len(autK1) == 42 and orbit_sizes == [42, 42, 42, 21, 14, 7]
                  and len(V2) == 7 and len(E2) == 21 and len(F2f) == 14)
    log(f"  V={len(V2)} E={len(E2)} F={len(F2f)} · 签名对 {len(sig168)} · |Aut(K1)| {len(autK1)} · 轨道 {orbit_sizes}"
        f" : {'PASS' if gate_reuse else 'FAIL'}")
    if not gate_reuse:
        log("复现闸未过，停止。")
        return
    log(f"  Fano 线 = {fano_lines}")
    log(f"  孪生三元组 = {list(second_set)}")

    def pkey(A, B):
        return tuple(sorted([tuple(sorted(A)), tuple(sorted(B))]))

    orbits_sorted = sorted(orbits, key=lambda o: (-len(o), min(o)))
    orb_of = {}
    for oid, o in enumerate(orbits_sorted, start=1):
        for k in o:
            orb_of[k] = oid
    members = sorted([(frozenset(A), frozenset(B)) for (A, B) in sig168], key=lambda ab: pkey(*ab))
    mkeys = [pkey(A, B) for (A, B) in members]
    morb = [orb_of[k] for k in mkeys]
    orb_size = {oid: len(o) for oid, o in enumerate(orbits_sorted, start=1)}
    for oid in range(1, 7):
        rep = min(k for k in mkeys if orb_of[k] == oid)
        log(f"  轨道{oid}: 大小 {orb_size[oid]} · 代表 A={rep[0]} B={rep[1]}")

    coordA = {v: tuple(E7[v]) for v in V2}
    log("  实现 A 坐标: " + ", ".join(f"e{v}={coordA[v]}" for v in V2))
    kcells = k_cells(V2, E2, F2f)
    assert len(kcells) == 42

    R = {}  # 结论收集

    # ---------------------------------------------------------------------
    log("\n" + "#" * 78)
    log("1 · 引擎自测（手造对照，预注册期望）")
    log("#" * 78)
    tests = [
        ("两线段交叉于内点", [(0, 0, 0), (2, 2, 0)], [(0, 2, 0), (2, 0, 0)], True),
        ("两线段只共端点", [(0, 0, 0), (1, 0, 0)], [(0, 0, 0), (0, 1, 0)], False),
        ("共线重叠线段", [(0, 0, 0), (2, 0, 0)], [(1, 0, 0), (3, 0, 0)], True),
        ("共线首尾相接", [(0, 0, 0), (1, 0, 0)], [(1, 0, 0), (2, 0, 0)], False),
        ("线段穿三角形内部", [(0, 0, -1), (0, 0, 1)], [(-1, -1, 0), (2, -1, 0), (-1, 2, 0)], True),
        ("线段端点落三角形内部", [(0, 0, 0), (0, 0, 1)], [(-1, -1, 0), (2, -1, 0), (-1, 2, 0)], False),
        ("线段穿三角形的棱（只交棱）", [(1, 1, -1), (1, 1, 1)], [(0, 0, 0), (2, 2, 0), (2, 0, 0)], False),
        ("共棱共面异侧三角形", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 0, 0), (1, 0, 0), (0, -1, 0)], False),
        ("共棱共面同侧三角形", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 0, 0), (1, 0, 0), (1, 1, 0)], True),
        ("点在线段内部", [(1, 1, 1)], [(0, 0, 0), (2, 2, 2)], True),
        ("点为线段端点", [(0, 0, 0)], [(0, 0, 0), (2, 2, 2)], False),
        ("三角形穿四面体", [(-1, 1, 1), (5, 1, 1), (1, 5, 1)], [(0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4)], True),
        ("四面体共面相邻", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
         [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, -1)], False),
        ("手算例：e1e6 × e2e5（体对角线交于体心）", [(1, 0, 0), (0, 1, 1)], [(0, 1, 0), (1, 0, 1)], True),
    ]
    t_ok = 0
    for name, P, Q, exp in tests:
        got = relint_intersect(P, Q)
        got2 = relint_intersect(Q, P)
        ok = (got == exp and got2 == exp)
        t_ok += ok
        log(f"  {'PASS' if ok else 'FAIL'} · {name}: 期望 {exp} 得 {got}/{got2}")
    # 锥逻辑的手造对照：K = 一个三角形 + 一个远处三角形
    kc = {1: (0, 0, 0), 2: (2, 0, 0), 3: (0, 2, 0), 4: (0, 0, 4), 5: (2, 0, 4), 6: (0, 2, 4)}
    kcl = k_cells([1, 2, 3, 4, 5, 6], [e for e in itertools.combinations([1, 2, 3], 2)] +
                  [e for e in itertools.combinations([4, 5, 6], 2)], [(1, 2, 3), (4, 5, 6)])
    cone_tests = [
        ("O 在两三角形之间，锥两个三角形", (Fr(1, 3), Fr(1, 3), 2), {1, 2, 3}, {4, 5, 6}, True),
        ("O 与下三角形共面（退化）", (3, 3, 0), {1, 2, 3}, {4, 5, 6}, False),
        ("O 在上三角形之上，锥下三角形必穿上三角形", (Fr(1, 3), Fr(1, 3), 8), {1, 2, 3}, {4}, False),
        ("O 在上三角形之上，只锥上三角形与点1", (Fr(1, 3), Fr(1, 3), 8), {4, 5, 6}, {1}, False),
        ("O 在远侧外部，锥点1与上三角形", (-5, -5, 2), {4, 5, 6}, {1}, True),
    ]
    for name, O, A, B, exp in cone_tests:
        ok_, v = OEvaluator(kc, kcl, O).check(frozenset(A), frozenset(B), collect=True)
        ok = ok_ == exp
        t_ok += ok
        log(f"  {'PASS' if ok else 'FAIL'} · 锥：{name}: 期望 {exp} 得 {ok_}" + (f" 首违例 {v[0]}" if v else ""))
    n_tests = len(tests) + len(cone_tests)
    R["selftest"] = (t_ok, n_tests)
    log(f"  自测 {t_ok}/{n_tests}")
    if t_ok != n_tests:
        log("自测未全过，停止。")
        return

    # ---------------------------------------------------------------------
    log("\n" + "#" * 78)
    log("2 · 闸 0：K1 在实现 A 下自身是否嵌入（42 胞两两，861 对）")
    log("#" * 78)
    viol0, degen0 = gate0(coordA, kcells)
    R["gate0"] = (viol0, degen0)
    log(f"  退化胞 {len(degen0)} 个: {degen0}")
    log(f"  违例对 {len(viol0)} 对:")
    for c1, c2 in viol0:
        log(f"    {c1} × {c2}")
    kinds = Counter((len(a) - 1, len(b) - 1) for a, b in viol0)
    log(f"  按 (维,维) 计: {dict(kinds)}")
    hand = [((1, 6), (2, 5)), ((1, 6), (3, 4)), ((2, 5), (3, 4))]
    hand_ok = all((a, b) in viol0 or (b, a) in viol0 for a, b in hand)
    R["hand_gate0"] = hand_ok
    log(f"  手算例（3 条体对角棱两两相交）全在违例清单内: {'PASS' if hand_ok else 'FAIL'}")
    gate0_pass = (len(viol0) == 0 and len(degen0) == 0)

    # ---------------------------------------------------------------------
    log("\n" + "#" * 78)
    log("3 · 阳性对照：Császár 坐标上 K1 的 120 个不同标号逐一判嵌入；证伪臂：挪一个顶点；实现 A 同样 120 标号")
    log("#" * 78)
    CSZ = {'A': (0, 0, 6), 'B': (6, -6, -6), 'C': (-6, -6, -5), 'D': (-2, -3, 0),
           'E': (2, 3, 0), 'F': (6, 6, -5), 'G': (-6, 6, -6)}
    CSZ_IDX = {0: 'G', 1: 'C', 2: 'D', 3: 'E', 4: 'F', 5: 'B', 6: 'A'}
    CSZ_FACES_IDX = [(0, 2, 3), (2, 3, 5), (1, 2, 4), (1, 3, 4), (1, 2, 6), (3, 4, 6), (2, 4, 5),
                     (0, 1, 3), (0, 2, 6), (3, 5, 6), (0, 4, 6), (1, 5, 6), (0, 4, 5), (0, 1, 5)]
    wiki_faces = set(frozenset(CSZ_IDX[i] for i in f) for f in CSZ_FACES_IDX)
    labs = sorted(CSZ)
    tri_sets = {}
    for perm in itertools.permutations(labs):
        mp = dict(zip(V2, perm))  # K1 标号 -> Császár 顶点名
        fs = frozenset(frozenset(mp[v] for v in f) for f in F2f)
        tri_sets.setdefault(fs, mp)
    log(f"  K1 在 7 个命名点上的不同标号（不同 14 面集）数 = {len(tri_sets)} (期望 5040/42 = 120)")

    def emb_count(coord_by_name, tri_sets):
        good = []
        for fs, mp in tri_sets.items():
            coord = {v: coord_by_name[mp[v]] for v in V2}
            if gate0_first(coord, kcells) is None:
                good.append(fs)
        return good

    t0 = time.time()
    good_csz = emb_count(CSZ, tri_sets)
    wiki_match = any(fs == wiki_faces for fs in good_csz)
    log(f"  Császár 坐标：120 个标号中嵌入者 {len(good_csz)} 个 · 其中含 Wikimedia 面表: {wiki_match}"
        f" · 用时 {time.time() - t0:.1f}s")
    R["csz"] = (len(good_csz), wiki_match, len(tri_sets))
    # 证伪臂：把 Császár 顶点 A 挪到 7 点形心（Wikimedia 面表下必须出现违例）
    cen = tuple(sum(Fr(CSZ[k][i]) for k in labs) / 7 for i in range(3))
    CSZ_bad = dict(CSZ)
    CSZ_bad['A'] = cen
    wiki_mp = None
    for fs, mp in tri_sets.items():
        if fs == wiki_faces:
            wiki_mp = mp
    if wiki_mp is not None:
        coord_bad = {v: CSZ_bad[wiki_mp[v]] for v in V2}
        vb, db = gate0(coord_bad, kcells)
        R["csz_falsify"] = (len(vb), len(db))
        log(f"  证伪臂（顶点 A 挪到形心 {fmt(cen)}，Wikimedia 面表）：违例对 {len(vb)} · 退化 {len(db)}"
            f" : {'PASS(报出违例)' if (vb or db) else 'FAIL(未报违例)'}")
    else:
        R["csz_falsify"] = None
        log("  证伪臂：Wikimedia 面表不在 120 标号中（不是 K1 同构）⟹ 无法执行")
    cube_names = {chr(ord('a') + v - 1): coordA[v] for v in V2}
    tri_cube = {}
    for perm in itertools.permutations(sorted(cube_names)):
        mp = dict(zip(V2, perm))
        fs = frozenset(frozenset(mp[v] for v in f) for f in F2f)
        tri_cube.setdefault(fs, mp)
    good_cube = emb_count(cube_names, tri_cube)
    R["cube120"] = (len(good_cube), len(tri_cube))
    log(f"  实现 A 的 7 个立方体顶点：120 个标号中嵌入者 {len(good_cube)} 个（K7 的 21 棱在任何标号下都含 3 条体对角线）")

    # ---------------------------------------------------------------------
    log("\n" + "#" * 78)
    log("4 · 指定 O 位置：168 逐个判（严格版 / 忽略 K1 自身违例版），按 6 轨道分组")
    log("#" * 78)
    positions = [
        ("P1 (000) 角 = 原点", (0, 0, 0)),
        ("P2 一般位置（立方体内）", (Fr(1, 7), Fr(2, 11), Fr(3, 13))),
        ("P3 体心（三条体对角棱的交点）", (Fr(1, 2), Fr(1, 2), Fr(1, 2))),
        ("P4 一般位置（立方体外，(000) 角的外侧卦限）", (Fr(-1, 7), Fr(-2, 11), Fr(-3, 13))),
        ("P5 一般位置（远处）", (Fr(-5, 1), Fr(-7, 3), Fr(-11, 2))),
    ]
    R["positions"] = []
    for name, O in positions:
        ev = OEvaluator(coordA, kcells, O)
        oks = []
        reason_ct = Counter()
        detail = []
        for i, (A, B) in enumerate(members):
            ok, v = ev.check(A, B, collect=True)
            oks.append(ok)
            kinds_v = frozenset(x[0] for x in v)
            reason_ct[kinds_v] += 1
            detail.append(v)
        per_orb = {oid: (sum(1 for i in range(168) if oks[i] and morb[i] == oid), orb_size[oid]) for oid in range(1, 7)}
        n_ok = sum(oks)
        n_strict = n_ok if gate0_pass else 0
        R["positions"].append((name, O, n_strict, n_ok, per_orb))
        log(f"\n  {name} O={fmt(O)}")
        log(f"    严格版 {n_strict}/168 · 忽略 K1 自身违例 {n_ok}/168")
        log("    忽略版按轨道: " + " · ".join(f"轨{oid} {a}/{b}" for oid, (a, b) in per_orb.items()))
        log("    违例类型组合（成员数）: " + "; ".join(
            f"{'+'.join(sorted(k)) if k else '无'}={c}" for k, c in sorted(reason_ct.items(), key=lambda x: -x[1])))
        # 最常见的具体阻挡（按出现成员数）
        blk = Counter()
        for v in detail:
            for x in set(v):
                blk[x] += 1
        log("    出现最多的 8 条具体违例（成员数）:")
        for x, c in blk.most_common(8):
            log(f"      {c:3d} · {x}")
        if name.startswith("P1"):
            # 手算例：O=(0,0,0) 时 O–e7 过体心，与三条体对角棱相交
            hand2 = all(ev.cone_vs_k(frozenset([7]), frozenset(e)) for e in [(1, 6), (2, 5), (3, 4)])
            R["hand_P1"] = hand2
            has7 = [i for i, (A, B) in enumerate(members) if 7 in A or 7 in B]
            all7_fail = all(not oks[i] for i in has7)
            R["P1_has7"] = (len(has7), all7_fail)
            log(f"    手算例 O–e7 与 e1e6/e2e5/e3e4 相对内部相交: {'PASS' if hand2 else 'FAIL'}")
            log(f"    含 7 的成员 {len(has7)} 个，全部判不可实在化: {all7_fail}")
            # 哪些 K1 面的平面过原点
            thr = [tuple(sorted(f)) for f in F2f if is_degenerate([O] + [coordA[v] for v in sorted(f)])]
            R["P1_planar_faces"] = thr
            log(f"    平面过原点的 K1 面（锥之即退化）: {thr}")

    # ---------------------------------------------------------------------
    log("\n" + "#" * 78)
    log("5 · 全体 O ∈ R^3：平面排列全部面的代表点（完整回答，非抽样）")
    log("#" * 78)
    pts = [coordA[v] for v in V2]
    pls = planes_of(pts)
    log(f"  过 K1 顶点三元组的不同平面数 = {len(pls)}")
    for n, d in pls:
        on = [v for v in V2 if dot(n, coordA[v]) == d]
        log(f"    {n}·x = {d}  含顶点 {on}")
    t0 = time.time()
    reps = all_face_reps(pls)
    faces = {}
    for p in reps:
        sv = signvec(pls, p)
        faces.setdefault(sv, p)
    fdim = Counter()
    face_dim_of = {}
    for sv in faces:
        dd = face_dim(pls, sv)
        face_dim_of[sv] = dd
        fdim[dd] += 1
    euler = fdim[0] - fdim[1] + fdim[2] - fdim[3]
    R["arr"] = (len(pls), dict(fdim), euler)
    log(f"  代表点 {len(reps)} 个 → 不同符号向量（面）{len(faces)} 个 · 用时 {time.time() - t0:.1f}s")
    log(f"  面数按维: f0={fdim[0]} f1={fdim[1]} f2={fdim[2]} f3={fdim[3]} · Euler f0-f1+f2-f3 = {euler}"
        f" (期望 -1) : {'PASS' if euler == -1 else 'FAIL'}")
    # 第二套 3-胞代表（切片方向换成第 1 坐标）
    perm = (1, 2, 0)  # x'_0=x_1, x'_1=x_2, x'_2=x_0 ⟹ 切 x'_2 = x_0
    reps3b_p = reps_3d(permute_planes(pls, perm))
    inv = {perm[i]: i for i in range(3)}
    reps3b = [tuple(p[inv[j]] for j in range(3)) for p in reps3b_p]
    faces3b = {}
    for p in reps3b:
        sv = signvec(pls, p)
        if face_dim_of.get(sv) == 3 or face_dim(pls, sv) == 3:
            faces3b.setdefault(sv, p)
    same_set = set(faces3b) == set(sv for sv in faces if face_dim_of[sv] == 3)
    R["arr_b"] = (len(faces3b), same_set)
    log(f"  第二套 3-胞代表（切 x）：{len(faces3b)} 个 3-胞，与第一套 3-胞符号向量集合相同: {same_set}")

    # 并行判定
    jobs = list(faces.values())
    alt = [faces3b[sv] for sv in faces3b if faces3b[sv] != faces.get(sv)]
    t0 = time.time()
    with Pool(12, initializer=_winit, initargs=(coordA, kcells, members)) as pool:
        res = pool.map(_weval, jobs + alt, chunksize=4)
    mask_of_pt = {O: m for O, m in res}
    log(f"  判定 {len(jobs)} + {len(alt)} 个代表点，用时 {time.time() - t0:.1f}s")
    # 常值性证伪臂
    mism = 0
    ncmp = 0
    for sv, p in faces3b.items():
        if sv in faces and p != faces[sv]:
            ncmp += 1
            if mask_of_pt[p] != mask_of_pt[faces[sv]]:
                mism += 1
    R["const_arm"] = (ncmp, mism)
    log(f"  常值性臂：同一 3-胞两代表点读数比对 {ncmp} 对，不一致 {mism} : {'PASS' if mism == 0 else 'FAIL'}")

    # 汇总
    exist_any = 0
    exist_3 = 0
    cnt_by_dim = defaultdict(lambda: Counter())
    best = []
    for sv, p in faces.items():
        m = mask_of_pt[p]
        dd = face_dim_of[sv]
        exist_any |= m
        if dd == 3:
            exist_3 |= m
        for i in range(168):
            if m >> i & 1:
                cnt_by_dim[i][dd] += 1
        best.append((bin(m).count("1"), dd, p))
    best.sort(key=lambda x: (-x[0], -x[1]))
    n_any = bin(exist_any).count("1")
    n_3 = bin(exist_3).count("1")
    lower_only = [i for i in range(168) if (exist_any >> i & 1) and not (exist_3 >> i & 1)]
    per_orb_any = {oid: (sum(1 for i in range(168) if exist_any >> i & 1 and morb[i] == oid), orb_size[oid]) for oid in range(1, 7)}
    R["exist"] = (n_any, n_3, len(lower_only), per_orb_any)
    log(f"\n  「存在 O 使之实在化」（忽略 K1 自身违例）: {n_any}/168 · 其中在某个 3-胞（开集）成立: {n_3}"
        f" · 只在低维面成立: {len(lower_only)}")
    log("  按轨道: " + " · ".join(f"轨{oid} {a}/{b}" for oid, (a, b) in per_orb_any.items()))
    log(f"  严格版（要求闸 0）: {'同上' if gate0_pass else '0/168（闸 0 不过，与 O 无关）'}")
    faces_realizing_any = sum(1 for sv, p in faces.items() if mask_of_pt[p])
    R["faces_any"] = faces_realizing_any
    log(f"  至少实在化 1 个成员的面数 = {faces_realizing_any} / {len(faces)}")
    log("  实在化成员数最多的 10 个面（成员数, 面维数, 代表点）:")
    for c, dd, p in best[:10]:
        log(f"    {c:3d} · dim{dd} · {fmt(p)}")
    if n_any:
        log("  可实在化成员清单（A | B · 轨道 · 实在化它的面数 按维 0/1/2/3）:")
        for i in range(168):
            if exist_any >> i & 1:
                c = cnt_by_dim[i]
                log(f"    {mkeys[i][0]} | {mkeys[i][1]} · 轨{morb[i]} · {c[0]}/{c[1]}/{c[2]}/{c[3]}")
    R["members_list"] = [(mkeys[i], morb[i], dict(cnt_by_dim[i])) for i in range(168) if exist_any >> i & 1]
    # 指定位置与排列的一致性：指定位置的读数必须等于其所在面的读数
    cons_bad = 0
    for name, O, n_strict, n_ok, per_orb in R["positions"]:
        sv = signvec(pls, O)
        m_face = mask_of_pt[faces[sv]]
        if bin(m_face).count("1") != n_ok:
            cons_bad += 1
        log(f"  指定位置 {name.split()[0]} 所在面维数 {face_dim_of[sv]}，面代表读数 {bin(m_face).count('1')} vs 直算 {n_ok}")
    R["pos_face_cons"] = cons_bad

    # 流水线阳性对照：同一排列、同一判定器，对全部 966 个不相交非空 (A,B) 求「存在 O」。
    # FAIL 格 = 966 中 0 个（流水线结构上产不出阳性，则 168 的 0 不可信）。
    pairs_all = [(frozenset(A), frozenset(B)) for (A, B) in ns5["pairs_2"]]
    mkey_set = set(mkeys)
    t0 = time.time()
    with Pool(12, initializer=_winit, initargs=(coordA, kcells, pairs_all)) as pool:
        res2 = pool.map(_weval, jobs, chunksize=4)
    ex_all = 0
    ex3_all = 0
    for O, m in res2:
        ex_all |= m
        if face_dim_of[signvec(pls, O)] == 3:
            ex3_all |= m
    by_size = Counter()
    by_size_tot = Counter()
    for i, (A, B) in enumerate(pairs_all):
        key = (min(len(A), len(B)), max(len(A), len(B)))
        by_size_tot[key] += 1
        if ex_all >> i & 1:
            by_size[key] += 1
    n_all = bin(ex_all).count("1")
    n3_all = bin(ex3_all).count("1")
    sig_hit = sum(1 for i, (A, B) in enumerate(pairs_all) if ex_all >> i & 1 and pkey(A, B) in mkey_set)
    R["pipe_pos"] = (n_all, n3_all, len(pairs_all), dict(by_size), dict(by_size_tot), sig_hit)
    log(f"\n  流水线阳性对照：全部 {len(pairs_all)} 个不相交对中「存在 O」{n_all} 个（开 3-胞 {n3_all}）"
        f" · 其中属 168 签名集 {sig_hit} · 用时 {time.time() - t0:.1f}s")
    log("  按 (|小|,|大|) 计 可实在化/总数: " + " ".join(
        f"{k}:{by_size.get(k, 0)}/{by_size_tot[k]}" for k in sorted(by_size_tot)))
    usz = Counter(len(A | B) for (A, B) in members)
    R["sig_union_sizes"] = dict(usz)
    log(f"  168 成员的 |A∪B| 分布: {dict(usz)}")
    log(f"\n总用时 {time.time() - T0:.1f}s")

    write_results(R, gate0_pass)


def write_results(R, gate0_pass):
    L = []
    w = L.append
    viol0, degen0 = R["gate0"]
    w("=" * 78)
    w("结论表 · which_W2_new_wholes_fit_in_realization_A.py")
    w("=" * 78)
    w("对象：W^2 单份 K1（V7/E21/F14，K7 环面）· 实现 A：标号 i -> E7[i] ∈ {0,1}^3 当 R^3 坐标 · 168 签名成员")
    w("判定：新锥胞 O*σ（σ ∈ K1[A]∪K1[B]，含 O 本身）不退化，且相对内部不与 K1 任一胞、不与其它新锥胞相交。")
    w("精确 Fraction 算术，无浮点判定。")
    w("")
    w(f"[1] 闸 0（K1 在实现 A 下自身嵌入）: {'PASS' if gate0_pass else 'FAIL'} · 违例对 {len(viol0)} · 退化胞 {len(degen0)}")
    kinds = Counter((len(a) - 1, len(b) - 1) for a, b in viol0)
    w(f"    按 (维,维): {dict(sorted(kinds.items()))}")
    for c1, c2 in viol0:
        w(f"    {c1} × {c2}")
    w("")
    w("[2] 指定 O 位置（严格版 / 忽略 K1 自身违例版；忽略版按 Aut(K1) 轨道 1..6 = 大小 42/42/42/21/14/7）")
    for name, O, n_strict, n_ok, per_orb in R["positions"]:
        w(f"    {name} O={fmt(O)}: 严格 {n_strict}/168 · 忽略 {n_ok}/168 · "
          + " ".join(f"轨{oid}:{a}/{b}" for oid, (a, b) in per_orb.items()))
    if "P1_planar_faces" in R:
        w(f"    P1 附注：平面过原点的 K1 面 {R['P1_planar_faces']}；含顶点 7 的成员 {R['P1_has7'][0]} 个，"
          f"全部不可实在化 = {R['P1_has7'][1]}")
    w("")
    npl, fdim, euler = R["arr"]
    n_any, n_3, n_low, per_orb_any = R["exist"]
    w("[3] 全体 O ∈ R^3（比逐位置更强：判定只依赖 V(K1)∪{O} 的 chirotope，故在过 K1 顶点三元组的")
    w(f"    {npl} 张平面所成排列的每个面上为常值；逐面取代表点 = 对全部 O 的完整回答）")
    w(f"    排列面数 f0/f1/f2/f3 = {fdim.get(0, 0)}/{fdim.get(1, 0)}/{fdim.get(2, 0)}/{fdim.get(3, 0)}")
    w(f"    「存在 O 使 L 实在化」严格版: {'见忽略版' if gate0_pass else '0/168（闸 0 不过，与 O 无关）'}")
    w(f"    「存在 O 使 L 实在化」忽略 K1 自身违例: {n_any}/168 · 其中在开 3-胞成立 {n_3} · 只在低维面成立 {n_low}")
    w("    按轨道: " + " ".join(f"轨{oid}:{a}/{b}" for oid, (a, b) in per_orb_any.items()))
    w(f"    至少实在化 1 个成员的面数 = {R['faces_any']}")
    if R["members_list"]:
        w("    可实在化成员（A | B · 轨道 · 实在化它的面数 按维 0/1/2/3）:")
        for k, o, c in R["members_list"]:
            w(f"      {k[0]} | {k[1]} · 轨{o} · {c.get(0, 0)}/{c.get(1, 0)}/{c.get(2, 0)}/{c.get(3, 0)}")
    w(f"    附：168 成员 |A∪B| 分布 {R['sig_union_sizes']}")
    n_all, n3_all, ntot, bys, byt, sig_hit = R["pipe_pos"]
    w(f"    附：同一排列/判定器下全部 {ntot} 个不相交对「存在 O」= {n_all}（开 3-胞 {n3_all}），属 168 者 {sig_hit}；按 (|小|,|大|):")
    w("      " + " ".join(f"{k}:{bys.get(k, 0)}/{byt[k]}" for k in sorted(byt)))
    w("")
    w("[4] 臂（先写会 FAIL 的那一格，再写读数）")
    w(f"    流水线阳性对照（966 对中至少 1 个存在 O；FAIL 格 = 0 个，流水线产不出阳性）: {n_all} : {'PASS' if n_all >= 1 else 'FAIL'}")
    t_ok, n_t = R["selftest"]
    w(f"    自测（{n_t} 例手造，FAIL 格 = 任一例判反）: {t_ok}/{n_t} {'PASS' if t_ok == n_t else 'FAIL'}")
    w(f"    手算例 A（闸 0 必含 e1e6×e2e5、e1e6×e3e4、e2e5×e3e4；FAIL 格 = 缺任一）: {'PASS' if R['hand_gate0'] else 'FAIL'}")
    w(f"    手算例 B（O=(000) 时锥棱 O–e7 与三条体对角棱相对内部相交；FAIL 格 = 任一未报）: {'PASS' if R.get('hand_P1') else 'FAIL'}")
    ncsz, wm, ntri = R["csz"]
    w(f"    阳性对照（Császár 坐标，K1 的 {ntri} 个标号中至少 1 个嵌入；FAIL 格 = 0 个，判定器会误杀真嵌入）: "
      f"嵌入 {ncsz} 个 · 含 Wikimedia 面表 {wm} : {'PASS' if ncsz >= 1 else 'FAIL'}")
    if R["csz_falsify"] is not None:
        vb, db = R["csz_falsify"]
        w(f"    证伪臂（Császár 顶点 A 挪到形心；FAIL 格 = 报 0 违例，判定器放过真穿插）: 违例 {vb} 退化 {db} : "
          f"{'PASS' if (vb or db) else 'FAIL'}")
    else:
        w("    证伪臂（Császár 顶点扰动）: ⬜ Wikimedia 面表非 K1 同构，未执行")
    nc, ntc = R["cube120"]
    w(f"    实现 A 的 7 点上 K1 全部 {ntc} 个标号的嵌入数（读数，非臂）: {nc}")
    w(f"    排列完整性（Euler f0-f1+f2-f3 = -1；FAIL 格 = 漏面/多面）: {euler} : {'PASS' if euler == -1 else 'FAIL'}")
    nb, same = R["arr_b"]
    w(f"    3-胞第二套代表（换切片方向；FAIL 格 = 3-胞集合不同）: {nb} 个，集合相同 {same} : {'PASS' if same else 'FAIL'}")
    ncmp, mism = R["const_arm"]
    w(f"    常值性（同一 3-胞两代表点 168 位读数逐位相等；FAIL 格 = chirotope 常值论断或判定器错）: "
      f"{ncmp} 对，不一致 {mism} : {'PASS' if mism == 0 else 'FAIL'}")
    w(f"    指定位置 vs 所在面代表读数一致（FAIL 格 = 同面异读）: 不一致 {R['pos_face_cons']} : "
      f"{'PASS' if R['pos_face_cons'] == 0 else 'FAIL'}")
    w("")
    w("=" * 78)
    w("运行日志")
    w("=" * 78)
    with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n" + "\n".join(_LOG) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
