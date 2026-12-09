# -*- coding: utf-8 -*-
r"""
which_W2_new_wholes_fit_in_realization_B.py

算什么：W^2 单份复形 K1（7 顶点 K7 环面，V7/E21/F14）的 168 个签名成员 (A,B)，
在 W^2 "实现 B"（§4.5a「S² 刚性坐标（R=1）」表）坐标下，问「存在 O ∈ R^3 使
L = K1 ∪ O*K1[A] ∪ O*K1[B] 几何实在化」的成员有几个 —— 对全体 O 精确回答。
同一流水线另跑：实现 A（回归闸）、Császár 坐标（K1 的嵌入标号；(1,4) 类对照）。
每个坐标下同时报全部 966 个不相交非空对 (A,B) 的「存在 O」读数（基准率）。

实在化口径（与 which_W3_new_wholes_fit_anywhere_in_three_space.py 相同）：
  弱口径：用到的候选锥胞 O*σ（σ ∈ K1[A]∪K1[B] 的点/棱/面）不退化；相对内部不与
    K1 任一胞相交；用到的候选锥胞两两相对内部不相交。
  全口径 = 弱口径 且 O 这个 0-胞不落在 K1 任一胞的相对内部。
    （实现 A 脚本的「忽略版」= 全口径：它把 O 自身作为空集锥胞查与 K1 的相交。）
  两口径都不计 K1 自身胞对的违例；K1 自身另报闸 0。

辖域：只算、只报读数；不解释，不改框架文档。

公式与路径：
  (0) 坐标精确化。表中坐标含 √2、√6、1/√3。线性映射
        M = [[0, √2, 1], [√6/2, -√2/2, 1], [-√6/2, -√2/2, 1]]
      满足 M^T M = 3I（相似变换），且把表坐标送到
        e7=(1,1,1) e1=(1,-1,-1) e2=(-1,1,-1) e4=(-1,-1,1)
        e3=(0,0,-√3) e5=(0,-√3,0) e6=(-√3,0,0)
      （脚本用 sympy 逐点验证 M·B[v] − 目标 = 0 与 M^T M = 3I）。
      相对内部相交与单形退化在任何仿射双射下不变；O 取遍 R^3 ⟺ M·O 取遍 R^3。
      ⟹ 在变换后坐标上判定与在表坐标上判定逐成员相同。
      变换后坐标属于 Q(√3)³；该构形不能仿射有理化（e3 = (√3/2)(e1+e2) 的重心
      坐标含 √3），故用精确域 Q(√3)：数 = a + b√3，a,b ∈ Q（gmpy2.mpq）；
      符号判定：a,b 同号取其号；异号比较 a² 与 3b²。全程无浮点。
  (1) chirotope 常值性：判定只依赖 V(K1)∪{O} 的定向拟阵；含 O 的项 = O 相对「过
      K1 三顶点的平面」的侧/在其上 ⟹ 判定在这些平面所成排列的每个面上为常值。
  (2) 面枚举（顶点局部法）：法向量张满 R^3 ⟹ 每个面的闭包含排列顶点。在每个顶点 v，
      局部中心排列的面 = {v} ∪ 射线（过 v 的平面两两交线的 ± 方向）∪ 扇形（每张
      过 v 的平面内按角序相邻两射线之和）∪ 3-胞（扇形方向 ± δ·该平面法向）；
      代表点 = v + ε·w（ε 取到不跨越不过 v 的平面）。完整性闸：全空间
      f0 − f1 + f2 − f3 = −1。
  (3) 判定缓存：单个检验（锥胞退化 / 锥胞 × K1 胞 / 锥胞 × 锥胞 / O × K1 胞）只依赖
      U∪{O}（U = 涉及的 K1 顶点）的定向拟阵。把 U 贪心补到仿射满秩得 U'，则该拟阵
      = U'∪{O} 的满秩拟阵之限制，由 O 相对「U' 内非共线三元组所张平面」的符号决定。
      ⟹ 缓存键 = (检验, 胞, 胞, 这些平面上的符号)。证伪臂：抽样面上不用缓存直算、
      并在 3-胞第二代表点上直算，逐位比对。
  精确相交判定 = 基可行解枚举（同 which_W2_new_wholes_fit_in_realization_A.py 的
  relint_intersect，改写为域无关版本）。

复用：K1 构造 + 168 签名对 + 966 对 + Aut(K1) 轨道 —— import 同目录
which_W2_new_wholes_fit_in_realization_A.py 的 load_k1()。Császár 坐标取自该脚本
阳性对照（Wikimedia A..G）；K1 标号在 120 个标号中逐一判嵌入选出。
"""
import functools
import io
import itertools
import sys
import time
from collections import Counter
from multiprocessing import Pool

from gmpy2 import mpq

import which_W2_new_wholes_fit_in_realization_A as RA

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/which_W2_new_wholes_fit_in_realization_B_results.txt"
NPROC = 12

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


# =============================================================================
# Q(√3) 精确域
# =============================================================================
_MQ0 = mpq(0)


class Q3(object):
    """a + b·√3，a,b ∈ Q（mpq）。"""
    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a = mpq(a)
        self.b = mpq(b)

    @staticmethod
    def mk(a, b):
        o = object.__new__(Q3)
        o.a = a
        o.b = b
        return o

    def sign(self):
        a, b = self.a, self.b
        if b == 0:
            return (a > 0) - (a < 0)
        if a == 0:
            return (b > 0) - (b < 0)
        if a > 0 and b > 0:
            return 1
        if a < 0 and b < 0:
            return -1
        t = a * a - 3 * b * b
        s = (t > 0) - (t < 0)
        return s if a > 0 else -s

    def __add__(self, o):
        if type(o) is Q3:
            return Q3.mk(self.a + o.a, self.b + o.b)
        return Q3.mk(self.a + o, self.b)
    __radd__ = __add__

    def __sub__(self, o):
        if type(o) is Q3:
            return Q3.mk(self.a - o.a, self.b - o.b)
        return Q3.mk(self.a - o, self.b)

    def __rsub__(self, o):
        return Q3.mk(o - self.a, -self.b)

    def __neg__(self):
        return Q3.mk(-self.a, -self.b)

    def __mul__(self, o):
        if type(o) is Q3:
            a, b, c, d = self.a, self.b, o.a, o.b
            if b == 0 and d == 0:
                return Q3.mk(a * c, _MQ0)
            return Q3.mk(a * c + 3 * b * d, a * d + b * c)
        return Q3.mk(self.a * o, self.b * o)
    __rmul__ = __mul__

    def __truediv__(self, o):
        if type(o) is not Q3:
            o = Q3(o)
        c, d = o.a, o.b
        if d == 0:
            return Q3.mk(self.a / c, self.b / c)
        den = c * c - 3 * d * d
        a, b = self.a, self.b
        return Q3.mk((a * c - 3 * b * d) / den, (b * c - a * d) / den)

    def __rtruediv__(self, o):
        return Q3(o) / self

    def _cmp(self, o):
        return (self - o).sign()

    def __eq__(self, o):
        if type(o) is Q3:
            return self.a == o.a and self.b == o.b
        return self.b == 0 and self.a == o

    def __ne__(self, o):
        return not self.__eq__(o)

    def __lt__(self, o):
        return self._cmp(o) < 0

    def __le__(self, o):
        return self._cmp(o) <= 0

    def __gt__(self, o):
        return self._cmp(o) > 0

    def __ge__(self, o):
        return self._cmp(o) >= 0

    def __hash__(self):
        return hash((self.a, self.b))

    def __bool__(self):
        return self.a != 0 or self.b != 0

    def __abs__(self):
        return -self if self.sign() < 0 else self

    def __repr__(self):
        if self.b == 0:
            return str(self.a)
        if self.a == 0:
            return f"{self.b}√3"
        return f"({self.a}{'+' if self.b > 0 else ''}{self.b}√3)"


ZERO, ONE, SQ3 = Q3(0), Q3(1), Q3(0, 1)


def qv(p):
    return tuple(x if isinstance(x, (Q3, Q23)) else Q3(x) for x in p)


def sgn(x):
    return x.sign() if isinstance(x, (Q3, Q23)) else ((x > 0) - (x < 0))


class Q23(object):
    """x + y·√2，x,y ∈ Q(√3)（Q3）。只用于表坐标系的独立复核臂。
    符号：x,y 同号取其号；异号比较 x² 与 2y²（在 Q(√3) 内精确判号）。"""
    __slots__ = ("x", "y")

    @staticmethod
    def mk(x, y):
        o = object.__new__(Q23)
        o.x = x
        o.y = y
        return o

    @staticmethod
    def c(o):
        if type(o) is Q23:
            return o
        if type(o) is Q3:
            return Q23.mk(o, ZERO)
        return Q23.mk(Q3(o), ZERO)

    def sign(self):
        sx, sy = self.x.sign(), self.y.sign()
        if sy == 0:
            return sx
        if sx == 0 or sx == sy:
            return sy
        t = (self.x * self.x - 2 * (self.y * self.y)).sign()
        return t if sx > 0 else -t

    def __add__(self, o):
        o = Q23.c(o)
        return Q23.mk(self.x + o.x, self.y + o.y)
    __radd__ = __add__

    def __sub__(self, o):
        o = Q23.c(o)
        return Q23.mk(self.x - o.x, self.y - o.y)

    def __rsub__(self, o):
        return Q23.c(o) - self

    def __neg__(self):
        return Q23.mk(-self.x, -self.y)

    def __mul__(self, o):
        o = Q23.c(o)
        return Q23.mk(self.x * o.x + 2 * (self.y * o.y), self.x * o.y + self.y * o.x)
    __rmul__ = __mul__

    def __truediv__(self, o):
        o = Q23.c(o)
        den = o.x * o.x - 2 * (o.y * o.y)
        num = self * Q23.mk(o.x, -o.y)
        return Q23.mk(num.x / den, num.y / den)

    def __rtruediv__(self, o):
        return Q23.c(o) / self

    def __eq__(self, o):
        o = Q23.c(o)
        return self.x == o.x and self.y == o.y

    def __ne__(self, o):
        return not self.__eq__(o)

    def __lt__(self, o):
        return (self - o).sign() < 0

    def __le__(self, o):
        return (self - o).sign() <= 0

    def __gt__(self, o):
        return (self - o).sign() > 0

    def __ge__(self, o):
        return (self - o).sign() >= 0

    def __hash__(self):
        return hash((self.x, self.y))

    def __abs__(self):
        return -self if self.sign() < 0 else self

    def __repr__(self):
        return f"[{self.x}+({self.y})√2]"


# =============================================================================
# 几何引擎（域无关，精确）
# =============================================================================
def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def smul(t, a):
    return (t * a[0], t * a[1], t * a[2])


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def iszero(v):
    return all(x == 0 for x in v)


def rank_of(rows):
    M = [list(r) for r in rows]
    if not M:
        return 0
    rk = 0
    ncol = len(M[0])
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
    """P,Q: 单形顶点坐标列表。relint(P)∩relint(Q)≠∅ ?（RA.relint_intersect 的域无关版）"""
    for ax in range(3):
        if max(p[ax] for p in P) < min(q[ax] for q in Q):
            return False
        if max(q[ax] for q in Q) < min(p[ax] for p in P):
            return False
    k1, k2 = len(P), len(Q)
    n = k1 + k2
    Z0 = P[0][0] - P[0][0]   # 与输入同域的 0、1（Q3 或 Q23）
    O1 = Z0 + 1
    rows = []
    for ax in range(3):
        rows.append([p[ax] for p in P] + [-q[ax] for q in Q] + [Z0])
    rows.append([O1] * k1 + [Z0] * k2 + [O1])
    rows.append([Z0] * k1 + [O1] * k2 + [O1])
    M = rows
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


# =============================================================================
# 平面排列：顶点局部法枚举全部面
# =============================================================================
def norm_plane(n, d):
    for x in n:
        if x != 0:
            f = x
            break
    return (tuple(y / f for y in n), d / f)


def norm_dir(w):
    for x in w:
        if x != 0:
            f = abs(x)
            break
    return tuple(y / f for y in w)


def planes_of(coord, V):
    """返回 (平面表, 三元组 -> 平面下标)。"""
    idx = {}
    pls = []
    trip = {}
    for t in itertools.combinations(V, 3):
        a, b, c = (coord[v] for v in t)
        n = cross(sub(b, a), sub(c, a))
        if iszero(n):
            continue
        pl = norm_plane(n, dot(n, a))
        if pl not in idx:
            idx[pl] = len(pls)
            pls.append(pl)
        trip[t] = idx[pl]
    return pls, trip


def solve3(rows, rhs):
    return solve_square([list(r) for r in rows], list(rhs))


def face_dim(pls, sv):
    Z = [pls[i][0] for i, s in enumerate(sv) if s == 0]
    return 3 - rank_of(Z) if Z else 3


def enumerate_faces(pls):
    """返回 faces: sv -> rep，second: sv -> 第二代表点（3-胞，异于第一），verts 数。"""
    P = len(pls)
    verts = {}
    for i, j, k in itertools.combinations(range(P), 3):
        pt = solve3([pls[i][0], pls[j][0], pls[k][0]], [pls[i][1], pls[j][1], pls[k][1]])
        if pt is not None:
            verts.setdefault(tuple(pt), None)
    faces = {}
    fromv = {}
    second = {}
    for vi, v in enumerate(verts):
        vals = [dot(n, v) - d for (n, d) in pls]
        base = [sgn(x) for x in vals]
        H = [i for i in range(P) if base[i] == 0]
        cands = [(0, 0, 0)]
        lines_in = {i: set() for i in H}
        for i, j in itertools.combinations(H, 2):
            c = cross(pls[i][0], pls[j][0])
            if iszero(c):
                continue
            dvec = norm_dir(c)
            lines_in[i].add(dvec)
            lines_in[j].add(dvec)
        allrays = set()
        for i in H:
            n = pls[i][0]
            rays = []
            for dvec in lines_in[i]:
                rays.append(dvec)
                rays.append(tuple(-x for x in dvec))
            allrays.update(rays)
            # 平面内角序
            u1 = rays[0]
            u2 = cross(n, u1)

            def key(w):
                x, y = dot(w, u1), dot(w, u2)
                sy, sx = sgn(y), sgn(x)
                half = 0 if (sy > 0 or (sy == 0 and sx > 0)) else 1
                return half, x, y

            def cmp(w1, w2):
                h1, x1, y1 = key(w1)
                h2, x2, y2 = key(w2)
                if h1 != h2:
                    return h1 - h2
                return -sgn(x1 * y2 - y1 * x2)

            rs = sorted(rays, key=functools.cmp_to_key(cmp))
            for a in range(len(rs)):
                f = add(rs[a], rs[(a + 1) % len(rs)])
                cands.append(f)
                # 3-胞：f ± δ n
                dl = ONE
                for j in H:
                    if j == i:
                        continue
                    nn = dot(pls[j][0], n)
                    if nn != 0:
                        t = abs(dot(pls[j][0], f)) / (2 * abs(nn))
                        if t < dl:
                            dl = t
                cands.append(add(f, smul(dl, n)))
                cands.append(sub(f, smul(dl, n)))
        cands.extend(allrays)
        for w in cands:
            sv = list(base)
            for i in H:
                sv[i] = sgn(dot(pls[i][0], w))
            sv = tuple(sv)
            if sv in faces and (sv in second or fromv[sv] == vi or 0 in sv):
                continue
            if iszero(w):
                rep = v
            else:
                eps = ONE
                for j in range(P):
                    if base[j] == 0:
                        continue
                    nw = dot(pls[j][0], w)
                    if nw != 0:
                        t = abs(vals[j]) / (2 * abs(nw))
                        if t < eps:
                            eps = t
                rep = add(v, smul(eps, w))
            if sv not in faces:
                faces[sv] = rep
                fromv[sv] = vi
            elif rep != faces[sv]:
                second[sv] = rep
    return faces, second, len(verts)


def signvec(pls, p):
    return tuple(sgn(dot(n, p) - d) for (n, d) in pls)


# =============================================================================
# 配置：坐标 + 胞 + 对 + 缓存键平面
# =============================================================================
def affine_rank(pts):
    if len(pts) <= 1:
        return 0
    return rank_of([sub(p, pts[0]) for p in pts[1:]])


def make_cfg(coord, V, E, F, pairs, with_planes=True):
    coord = {v: qv(coord[v]) for v in V}
    cells = [(v,) for v in V] + [tuple(sorted(e)) for e in E] + [tuple(sorted(f)) for f in F]
    cidx = {c: i for i, c in enumerate(cells)}
    kpts = [tuple(coord[v] for v in c) for c in cells]
    lab = {v: i for i, v in enumerate(V)}
    cmask = [sum(1 << lab[v] for v in c) for c in cells]
    pdata = []
    for (A, B) in pairs:
        A, B = frozenset(A), frozenset(B)
        need = [i for i, c in enumerate(cells) if set(c) <= A or set(c) <= B]
        pdata.append(need)
    cfg = dict(V=list(V), coord=coord, cells=cells, cidx=cidx, kpts=kpts, cmask=cmask, pdata=pdata)
    if with_planes:
        pls, trip = planes_of(coord, V)
        keyplanes = {}
        for m in range(1 << len(V)):
            U = [V[i] for i in range(len(V)) if m >> i & 1]
            Up = list(U)
            for v in V:
                if affine_rank([coord[x] for x in Up]) >= 3:
                    break
                if v in Up:
                    continue
                if affine_rank([coord[x] for x in Up + [v]]) > affine_rank([coord[x] for x in Up]):
                    Up.append(v)
            Up = sorted(Up)
            ps = sorted(set(trip[t] for t in itertools.combinations(Up, 3) if t in trip))
            keyplanes[m] = tuple(ps)
        cfg.update(pls=pls, keyplanes=keyplanes)
    return cfg


def gate0(cfg):
    kp = cfg["kpts"]
    cells = cfg["cells"]
    degen = [cells[i] for i in range(len(kp)) if is_degenerate(list(kp[i]))]
    viol = [(cells[i], cells[j]) for i, j in itertools.combinations(range(len(kp)), 2)
            if relint_intersect(list(kp[i]), list(kp[j]))]
    return viol, degen


def gate0_first(kp):
    for c in kp:
        if is_degenerate(list(c)):
            return True
    for i, j in itertools.combinations(range(len(kp)), 2):
        if relint_intersect(list(kp[i]), list(kp[j])):
            return True
    return False


def eval_O(O, cfg, sv=None, cache=None):
    """返回 (mask_weak, mask_full) over cfg['pdata']。cache=None ⟹ 直算（不用键）。"""
    kpts, cmask = cfg["kpts"], cfg["cmask"]
    nk = len(kpts)
    use = cache is not None
    if use:
        kp_ = cfg["keyplanes"]

        def K(m):
            return tuple(sv[p] for p in kp_[m])
    local = {}

    def test(tag, i, j, fn, m):
        k = (tag, i, j)
        r = local.get(k)
        if r is not None:
            return r
        if use:
            gk = (tag, i, j, K(m))
            r = cache.get(gk)
            if r is None:
                r = fn()
                cache[gk] = r
        else:
            r = fn()
        local[k] = r
        return r

    def bad(i):
        pts = [O] + list(kpts[i])
        if test("d", i, -1, lambda: is_degenerate(pts), cmask[i]):
            return True
        for j in range(nk):
            if test("k", i, j, lambda: relint_intersect(pts, list(kpts[j])), cmask[i] | cmask[j]):
                return True
        return False

    badc = {}

    def badm(i):
        r = badc.get(i)
        if r is None:
            r = bad(i)
            badc[i] = r
        return r

    def cc(i, j):
        if i > j:
            i, j = j, i
        return test("c", i, j, lambda: relint_intersect([O] + list(kpts[i]), [O] + list(kpts[j])),
                    cmask[i] | cmask[j])

    opt_bad = any(test("o", -1, j, lambda: relint_intersect([O], list(kpts[j])), cmask[j]) for j in range(nk))
    mw = 0
    for idx, need in enumerate(cfg["pdata"]):
        if any(badm(i) for i in need):
            continue
        ok = True
        for a in range(len(need)):
            for b in range(a + 1, len(need)):
                if cc(need[a], need[b]):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            mw |= 1 << idx
    return mw, (0 if opt_bad else mw)


_W = {}


def _winit(cfg):
    _W["cfg"] = cfg
    _W["cache"] = {}


def _wchunk(chunk):
    out = []
    for sv, O in chunk:
        mw, mf = eval_O(O, _W["cfg"], sv=sv, cache=_W["cache"])
        out.append((sv, mw, mf))
    return out


def _wdirect(item):
    sv, O = item
    mw, mf = eval_O(O, _W["cfg"])
    return sv, mw, mf


# =============================================================================
# 一个坐标上的完整流水线
# =============================================================================
def run_config(name, coord, V, E, F, pairs, pair_is_sig, nsample=150):
    T0 = time.time()
    res = {"name": name}
    cfg = make_cfg(coord, V, E, F, pairs)
    viol, degen = gate0(cfg)
    res["gate0"] = (viol, degen, dict(sorted(Counter((len(a) - 1, len(b) - 1) for a, b in viol).items())))
    pls = cfg["pls"]
    res["npl"] = len(pls)
    ess = rank_of([n for n, d in pls]) == 3
    t0 = time.time()
    faces, second, nv = enumerate_faces(pls)
    fdim = {sv: face_dim(pls, sv) for sv in faces}
    c = Counter(fdim.values())
    euler = c[0] - c[1] + c[2] - c[3]
    rep_ok = sum(1 for sv, p in faces.items() if signvec(pls, p) != sv)
    rep2_ok = sum(1 for sv, p in second.items() if signvec(pls, p) != sv)
    n3 = c[3]
    n3b = sum(1 for sv in second if fdim[sv] == 3)
    res["arr"] = (len(pls), ess, nv, dict(c), euler, rep_ok, rep2_ok, n3, n3b)
    log(f"  [{name}] 平面 {len(pls)} · 法向满秩 {ess} · 顶点 {nv} · f0/f1/f2/f3 = {c[0]}/{c[1]}/{c[2]}/{c[3]}"
        f" · Euler {euler} · 代表点不在其面 {rep_ok}+{rep2_ok} · 3-胞有第二代表 {n3b}/{n3} · {time.time() - t0:.1f}s")
    # 并行判定
    items = list(faces.items())
    CH = 60
    chunks = [items[i:i + CH] for i in range(0, len(items), CH)]
    t0 = time.time()
    with Pool(NPROC, initializer=_winit, initargs=(cfg,)) as pool:
        out = []
        for part in pool.imap(_wchunk, chunks):
            out.extend(part)
        mres = {sv: (mw, mf) for sv, mw, mf in out}
        log(f"  [{name}] 缓存判定 {len(items)} 面 · {time.time() - t0:.1f}s")
        # 证伪臂：抽样直算（第一代表）+ 3-胞第二代表直算
        step = max(1, len(items) // nsample)
        samp = items[::step]
        samp2 = [(sv, second[sv]) for sv, _ in items if sv in second]
        # 另加：所有有阳性的面（若有）全直算
        pos = [(sv, p) for sv, p in items if mres[sv][0]]
        posd = [x for x in pos if x not in samp][:400]
        t0 = time.time()
        d1 = pool.map(_wdirect, samp + posd, chunksize=2)
        d2 = pool.map(_wdirect, samp2, chunksize=2)
        log(f"  [{name}] 直算臂 {len(samp) + len(posd)} + 第二代表 {len(samp2)} · {time.time() - t0:.1f}s")
    mis1 = sum(1 for sv, mw, mf in d1 if (mw, mf) != mres[sv])
    mis2 = sum(1 for sv, mw, mf in d2 if (mw, mf) != mres[sv])
    res["arm_direct"] = (len(d1), mis1)
    res["arm_second"] = (len(d2), mis2)
    # 汇总
    NP = len(pairs)
    uw = uf = uw3 = uf3 = 0
    nface_pos = 0
    for sv, (mw, mf) in mres.items():
        uw |= mw
        uf |= mf
        if fdim[sv] == 3:
            uw3 |= mw
            uf3 |= mf
        if mw:
            nface_pos += 1
    res["nface_pos"] = nface_pos
    sig_idx = [i for i in range(NP) if pair_is_sig[i]]
    bit = lambda m, i: (m >> i) & 1
    res["sig"] = dict(weak=sum(bit(uw, i) for i in sig_idx), full=sum(bit(uf, i) for i in sig_idx),
                      weak3=sum(bit(uw3, i) for i in sig_idx), full3=sum(bit(uf3, i) for i in sig_idx),
                      n=len(sig_idx))
    res["sig_list"] = [pairs[i] for i in sig_idx if bit(uw, i)]
    res["sig_list_all"] = pairs
    res["all"] = dict(weak=bin(uw).count("1"), full=bin(uf).count("1"), weak3=bin(uw3).count("1"), n=NP)
    by = {}
    for i, (A, B) in enumerate(pairs):
        k = (min(len(A), len(B)), max(len(A), len(B)))
        s = "sig" if pair_is_sig[i] else "non"
        d = by.setdefault(k, {"sig": [0, 0, 0], "non": [0, 0, 0]})
        d[s][0] += bit(uw, i)
        d[s][1] += bit(uf, i)
        d[s][2] += 1
    res["by"] = dict(sorted(by.items()))
    res["masks"] = (uw, uf)
    res["nface_pos_sig"] = sum(1 for sv, (mw, mf) in mres.items() if any(bit(mw, i) for i in sig_idx))
    # 见证面：每个可实在化签名成员取一个面（优先 3-胞）；对照面：均匀取 20 个
    wit = []
    for i in sig_idx:
        if bit(uw, i):
            cand = [sv for sv in mres if bit(mres[sv][0], i)]
            cand.sort(key=lambda sv: -fdim[sv])
            wit.append((i, cand[0], faces[cand[0]], fdim[cand[0]], len(cand)))
    res["witness"] = wit
    ctrl = items[::max(1, len(items) // 20)][:20]
    res["sel"] = {sv: (faces[sv], mres[sv]) for sv in [w_[1] for w_ in wit] + [c_[0] for c_ in ctrl]}
    res["time"] = time.time() - T0
    log(f"  [{name}] 签名 弱 {res['sig']['weak']}/168 全 {res['sig']['full']}/168 · 966 对 弱 {res['all']['weak']} 全 {res['all']['full']}"
        f" · 直算臂不一致 {mis1}/{len(d1)} · 第二代表不一致 {mis2}/{len(d2)} · 共 {res['time']:.1f}s")
    for k, d in res["by"].items():
        log(f"    {k}: 签名 弱 {d['sig'][0]}/{d['sig'][2]} 全 {d['sig'][1]}/{d['sig'][2]} · "
            f"非签名 弱 {d['non'][0]}/{d['non'][2]} 全 {d['non'][1]}/{d['non'][2]}")
    return res


# =============================================================================
# 自测
# =============================================================================
def selftests():
    ok = 0
    tot = 0
    T = [
        ("两线段交叉于内点", [(0, 0, 0), (2, 2, 0)], [(0, 2, 0), (2, 0, 0)], True),
        ("两线段只共端点", [(0, 0, 0), (1, 0, 0)], [(0, 0, 0), (0, 1, 0)], False),
        ("共线重叠线段", [(0, 0, 0), (2, 0, 0)], [(1, 0, 0), (3, 0, 0)], True),
        ("共线首尾相接", [(0, 0, 0), (1, 0, 0)], [(1, 0, 0), (2, 0, 0)], False),
        ("线段穿三角形内部", [(0, 0, -1), (0, 0, 1)], [(-1, -1, 0), (2, -1, 0), (-1, 2, 0)], True),
        ("线段端点落三角形内部", [(0, 0, 0), (0, 0, 1)], [(-1, -1, 0), (2, -1, 0), (-1, 2, 0)], False),
        ("线段穿三角形的棱", [(1, 1, -1), (1, 1, 1)], [(0, 0, 0), (2, 2, 0), (2, 0, 0)], False),
        ("共棱共面异侧三角形", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 0, 0), (1, 0, 0), (0, -1, 0)], False),
        ("共棱共面同侧三角形", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 0, 0), (1, 0, 0), (1, 1, 0)], True),
        ("点在线段内部", [(1, 1, 1)], [(0, 0, 0), (2, 2, 2)], True),
        ("点为线段端点", [(0, 0, 0)], [(0, 0, 0), (2, 2, 2)], False),
        ("三角形穿四面体", [(-1, 1, 1), (5, 1, 1), (1, 5, 1)], [(0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4)], True),
        ("四面体共面相邻", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, -1)], False),
        ("e1e6 × e2e5（实现 A 体对角线）", [(1, 0, 0), (0, 1, 1)], [(0, 1, 0), (1, 0, 1)], True),
    ]
    s3 = SQ3
    x_in = s3 - mpq(433, 250)     # √3 − 1.732 > 0
    x_out = s3 - mpq(1733, 1000)  # √3 − 1.733 < 0
    T += [
        ("√3：竖线段穿三角形（x = √3−1.732 > 0）", [(x_in, mpq(1, 4), -1), (x_in, mpq(1, 4), 1)],
         [(0, 0, 0), (1, 0, 0), (0, 1, 0)], True),
        ("√3：竖线段擦过三角形外（x = √3−1.733 < 0）", [(x_out, mpq(1, 4), -1), (x_out, mpq(1, 4), 1)],
         [(0, 0, 0), (1, 0, 0), (0, 1, 0)], False),
        ("√3：线段 (0,0,0)-(2,0,0) 与竖线段 x=√3 交", [(0, 0, 0), (2, 0, 0)], [(s3, -1, 0), (s3, 1, 0)], True),
        ("√3：线段 (0,0,0)-(3/2,0,0) 与竖线段 x=√3 不交", [(0, 0, 0), (mpq(3, 2), 0, 0)], [(s3, -1, 0), (s3, 1, 0)], False),
    ]
    lines = []
    for name, P, Q, exp in T:
        P, Q = [qv(p) for p in P], [qv(q) for q in Q]
        g1, g2 = relint_intersect(P, Q), relint_intersect(Q, P)
        good = (g1 == exp and g2 == exp)
        ok += good
        tot += 1
        lines.append(f"  {'PASS' if good else 'FAIL'} · {name}: 期望 {exp} 得 {g1}/{g2}")
    # 符号
    sg = [((mpq(-2), mpq(1)), -1), ((mpq(2), mpq(-1)), 1), ((mpq(-433, 250), mpq(1)), 1),
          ((mpq(1733, 1000), mpq(-1)), 1), ((mpq(433, 250), mpq(-1)), -1), ((mpq(3), mpq(-1)), 1), ((mpq(0), mpq(0)), 0)]
    for (a, b), e in sg:
        g = Q3.mk(a, b).sign()
        good = g == e
        ok += good
        tot += 1
        lines.append(f"  {'PASS' if good else 'FAIL'} · sign({a}+({b})√3): 期望 {e} 得 {g}")
    q = (Q3(2, 1) * Q3(2, -1))
    good = q == 1 and (ONE / Q3(2, 1)) == Q3(2, -1)
    ok += good
    tot += 1
    lines.append(f"  {'PASS' if good else 'FAIL'} · (2+√3)(2−√3)=1 且 1/(2+√3)=2−√3")
    # 锥逻辑（RA 的 5 例；直算模式）
    kc = {1: (0, 0, 0), 2: (2, 0, 0), 3: (0, 2, 0), 4: (0, 0, 4), 5: (2, 0, 4), 6: (0, 2, 4)}
    E = list(itertools.combinations([1, 2, 3], 2)) + list(itertools.combinations([4, 5, 6], 2))
    F = [(1, 2, 3), (4, 5, 6)]
    cone_tests = [
        ("O 在两三角形之间，锥两个三角形", (mpq(1, 3), mpq(1, 3), 2), {1, 2, 3}, {4, 5, 6}, True),
        ("O 与下三角形共面（退化）", (3, 3, 0), {1, 2, 3}, {4, 5, 6}, False),
        ("O 在上三角形之上，锥下三角形必穿上三角形", (mpq(1, 3), mpq(1, 3), 8), {1, 2, 3}, {4}, False),
        ("O 在上三角形之上，只锥上三角形与点1", (mpq(1, 3), mpq(1, 3), 8), {4, 5, 6}, {1}, False),
        ("O 在远侧外部，锥点1与上三角形", (-5, -5, 2), {4, 5, 6}, {1}, True),
    ]
    for name, O, A, B, exp in cone_tests:
        cfg = make_cfg(kc, [1, 2, 3, 4, 5, 6], E, F, [(A, B)], with_planes=False)
        mw, mf = eval_O(qv(O), cfg)
        good = bool(mf & 1) == exp
        ok += good
        tot += 1
        lines.append(f"  {'PASS' if good else 'FAIL'} · 锥：{name}: 期望 {exp} 得 {bool(mf & 1)}")
    return ok, tot, lines


# =============================================================================
# 主程序
# =============================================================================
def coord_B_check():
    """sympy：表坐标 → 变换后坐标的相似映射验证 + 坐标抄对闸（cos）。"""
    import sympy as sp
    s2, s3, s6 = sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)
    Btab = {7: sp.Matrix([0, 0, 1]),
            1: sp.Matrix([0, 2 * s2 / 3, sp.Rational(-1, 3)]),
            2: sp.Matrix([s6 / 3, -s2 / 3, sp.Rational(-1, 3)]),
            4: sp.Matrix([-s6 / 3, -s2 / 3, sp.Rational(-1, 3)]),
            3: sp.Matrix([s2 / 2, s6 / 6, -1 / s3]),
            5: sp.Matrix([-s2 / 2, s6 / 6, -1 / s3]),
            6: sp.Matrix([0, -s6 / 3, -1 / s3])}
    tgt_sp = {7: (1, 1, 1), 1: (1, -1, -1), 2: (-1, 1, -1), 4: (-1, -1, 1),
              3: (0, 0, -s3), 5: (0, -s3, 0), 6: (-s3, 0, 0)}
    M = sp.Matrix([[0, s2, 1], [s6 / 2, -s2 / 2, 1], [-s6 / 2, -s2 / 2, 1]])
    map_ok = all(sp.simplify(M * Btab[v] - sp.Matrix(tgt_sp[v])) == sp.zeros(3, 1) for v in Btab)
    sim_ok = sp.simplify(M.T * M - 3 * sp.eye(3)) == sp.zeros(3, 3)
    cos_odd = {sp.simplify(Btab[a].dot(Btab[b])) for a, b in itertools.combinations([1, 2, 4, 7], 2)}
    cos_even = {sp.simplify(Btab[a].dot(Btab[b])) for a, b in itertools.combinations([3, 5, 6], 2)}
    tgt = {7: (1, 1, 1), 1: (1, -1, -1), 2: (-1, 1, -1), 4: (-1, -1, 1),
           3: (0, 0, -SQ3), 5: (0, -SQ3, 0), 6: (-SQ3, 0, 0)}
    return dict(map_ok=map_ok, sim_ok=sim_ok, cos_odd=cos_odd, cos_even=cos_even), tgt


def main():
    T0 = time.time()
    R = {}
    log("#" * 78)
    log("0 · 复用 K1 + 168 签名对 + 966 对（import RA.load_k1）")
    log("#" * 78)
    ns2, ns5 = RA.load_k1()
    V2, E2, F2f, E7 = ns2["V2"], ns2["E2"], ns2["F2f"], ns2["E7"]
    sig168 = ns5["sig168"]
    pairs_all = [(frozenset(A), frozenset(B)) for (A, B) in ns5["pairs_2"]]

    def pkey(A, B):
        return tuple(sorted([tuple(sorted(A)), tuple(sorted(B))]))
    pairs_all.sort(key=lambda ab: pkey(*ab))
    sigkeys = set(pkey(A, B) for (A, B) in sig168)
    is_sig = [pkey(A, B) in sigkeys for (A, B) in pairs_all]
    V2 = list(V2)
    reuse_ok = (len(V2) == 7 and len(E2) == 21 and len(F2f) == 14 and len(sig168) == 168
                and len(pairs_all) == 966 and sum(is_sig) == 168)
    R["reuse"] = reuse_ok
    log(f"  V={len(V2)} E={len(E2)} F={len(F2f)} · 签名 {len(sig168)} · 对 {len(pairs_all)} · 签名⊂对 {sum(is_sig)} : "
        f"{'PASS' if reuse_ok else 'FAIL'}")
    if not reuse_ok:
        return

    log("\n" + "#" * 78)
    log("1 · 自测")
    log("#" * 78)
    ok, tot, lines = selftests()
    for l in lines:
        log(l)
    R["selftest"] = (ok, tot)
    log(f"  自测 {ok}/{tot}")
    if ok != tot:
        return

    log("\n" + "#" * 78)
    log("2 · 实现 B 坐标：sympy 相似映射验证 + cos 闸")
    log("#" * 78)
    chk, coordB = coord_B_check()
    R["coordB"] = chk
    log(f"  M·B[v] = 目标（7 点）: {chk['map_ok']} · M^T M = 3I: {chk['sim_ok']}")
    log(f"  T_odd 两两 cos = {chk['cos_odd']} · T_even 两两 cos = {chk['cos_even']}")
    log("  变换后坐标: " + ", ".join(f"e{v}={tuple(coordB[v])}" for v in sorted(coordB)))
    if not (chk["map_ok"] and chk["sim_ok"]):
        return

    coordA = {v: tuple(E7[v]) for v in V2}
    # Császár 标号
    log("\n" + "#" * 78)
    log("3 · Császár：120 标号逐一判嵌入，取嵌入者")
    log("#" * 78)
    CSZ = {'A': (0, 0, 6), 'B': (6, -6, -6), 'C': (-6, -6, -5), 'D': (-2, -3, 0),
           'E': (2, 3, 0), 'F': (6, 6, -5), 'G': (-6, 6, -6)}
    tri = {}
    for perm in itertools.permutations(sorted(CSZ)):
        mp = dict(zip(V2, perm))
        fs = frozenset(frozenset(mp[v] for v in f) for f in F2f)
        tri.setdefault(fs, mp)
    good = []
    cellsK = [(v,) for v in V2] + [tuple(sorted(e)) for e in E2] + [tuple(sorted(f)) for f in F2f]
    for fs, mp in tri.items():
        kp = [tuple(qv(CSZ[mp[v]]) for v in c) for c in cellsK]
        if not gate0_first(kp):
            good.append(mp)
    R["csz_lab"] = (len(tri), len(good))
    log(f"  标号 {len(tri)} · 嵌入 {len(good)}" + (f" · 取 {good[0]}" if good else ""))
    coordC = {v: CSZ[good[0][v]] for v in V2} if good else None

    configs = [("回归·实现 A", coordA), ("实现 B", coordB)]
    if coordC:
        configs.append(("Császár", coordC))
    R["runs"] = {}
    for name, coord in configs:
        log("\n" + "#" * 78)
        log(f"4 · {name}")
        log("#" * 78)
        R["runs"][name] = run_config(name, coord, V2, E2, F2f, pairs_all, is_sig)
    log("\n" + "#" * 78)
    log("5 · 独立复核臂：实现 B 的见证面在表坐标系（不经 M）用 Q(√2,√3) 直算")
    log("#" * 78)
    R["table_arm"] = table_arm(R["runs"]["实现 B"], coordB, V2, E2, F2f, pairs_all, is_sig)
    log(f"\n总用时 {time.time() - T0:.1f}s")
    write_results(R)


def table_arm(rB, coordB, V, E, F, pairs, is_sig):
    r2 = Q23.mk(ZERO, ONE)
    r3 = Q23.c(SQ3)
    r6 = r2 * r3
    z, one = Q23.c(0), Q23.c(1)
    th = Q23.c(Q3(mpq(1, 3)))
    tab = {7: (z, z, one),
           1: (z, 2 * r2 * th, -th),
           2: (r6 * th, -r2 * th, -th),
           4: (-r6 * th, -r2 * th, -th),
           3: (r2 / 2, r6 / 6, -one / r3),
           5: (-r2 / 2, r6 / 6, -one / r3),
           6: (z, -r6 * th, -one / r3)}
    M = [[z, r2, one], [r6 / 2, -r2 / 2, one], [-r6 / 2, -r2 / 2, one]]
    map_ok = all(tuple(sum((M[i][j] * tab[v][j] for j in range(3)), z) for i in range(3)) ==
                 tuple(Q23.c(x) for x in coordB[v]) for v in V)

    def to_tab(O):
        O = [Q23.c(x) for x in O]
        return tuple(sum((M[j][i] * O[j] for j in range(3)), z) / 3 for i in range(3))
    cfgT = make_cfg(tab, V, E, F, pairs, with_planes=False)
    sel = rB["sel"]
    items = [(sv, to_tab(O)) for sv, (O, _) in sel.items()]
    t0 = time.time()
    with Pool(NPROC, initializer=_winit, initargs=(cfgT,)) as pool:
        out = pool.map(_wdirect, items, chunksize=1)
    got = {sv: (mw, mf) for sv, mw, mf in out}
    mism = sum(1 for sv in sel if got[sv] != sel[sv][1])
    wit_ok = sum(1 for (i, sv, O, d, nf) in rB["witness"] if (got[sv][0] >> i) & 1 and (got[sv][1] >> i) & 1)
    ntrue = sum(bin(sel[sv][1][0]).count("1") for sv in sel)
    nfalse = len(sel) * len(pairs) - ntrue
    log(f"  M·表坐标 = 变换后坐标（Q(√2,√3) 内，7 点）: {map_ok}")
    log(f"  复核面 {len(sel)}（见证 {len(rB['witness'])} + 对照）· 966 位掩码逐位比对不一致面 {mism}"
        f" · 见证成员在表坐标系仍成立 {wit_ok}/{len(rB['witness'])} · 比对位 真 {ntrue} 假 {nfalse} · {time.time() - t0:.1f}s")
    return dict(map_ok=map_ok, nsel=len(sel), mism=mism, wit_ok=wit_ok, nwit=len(rB["witness"]),
                ntrue=ntrue, nfalse=nfalse)


def write_results(R):
    L = []
    w = L.append
    runs = R["runs"]
    A, B = runs["回归·实现 A"], runs["实现 B"]
    C = runs.get("Császár")
    w("=" * 78)
    w("结论表 · which_W2_new_wholes_fit_in_realization_B.py")
    w("=" * 78)

    def g0(r):
        v, d, k = r["gate0"]
        return f"{'PASS' if not v and not d else 'FAIL'} · 违例对 {len(v)} · 退化 {len(d)} · 按(维,维) {k}"

    def arr(r):
        npl, ess, nv, c, eu, _, _, _, _ = r["arr"]
        return f"{npl} 张平面 · f0/f1/f2/f3 = {c.get(0,0)}/{c.get(1,0)}/{c.get(2,0)}/{c.get(3,0)} · Euler {eu}"

    def s14(r, kind):
        d = r["by"][(1, 4)]
        j = 0 if kind == "weak" else 1
        return f"签名 {d['sig'][j]}/{d['sig'][2]} vs 非签名 {d['non'][j]}/{d['non'][2]}"

    w("| 读数 | 实现 B | 回归·实现 A | Császár |")
    w("|---|---|---|---|")
    cols = [B, A] + ([C] if C else [])

    def row(label, f):
        w(f"| {label} | " + " | ".join(f(r) for r in cols) + (" |" if C else " | ⬜ |"))
    row("「存在 O」168 签名 · 弱口径", lambda r: f"**{r['sig']['weak']}/168**")
    row("「存在 O」168 签名 · 全口径", lambda r: f"**{r['sig']['full']}/168**")
    row("其中开 3-胞成立（弱/全）", lambda r: f"{r['sig']['weak3']}/{r['sig']['full3']}")
    row("966 对基准 · 弱（签名/非签名）", lambda r: f"{r['all']['weak']}/966（{r['sig']['weak']}/168 · {r['all']['weak'] - r['sig']['weak']}/798）")
    row("966 对基准 · 全（签名/非签名）", lambda r: f"{r['all']['full']}/966（{r['sig']['full']}/168 · {r['all']['full'] - r['sig']['full']}/798）")
    row("(1,4) 类 · 全口径", lambda r: s14(r, "full"))
    row("(1,4) 类 · 弱口径", lambda r: s14(r, "weak"))
    row("闸 0：K1 自身嵌入", g0)
    row("排列", arr)
    w("")
    w("辖域：K1 = W^2 单份（V7/E21/F14）；坐标三套各自固定；O 取遍 R^3；成员 = 168 签名集 ⊂ 966 不相交非空对。")
    w("两口径均不计 K1 自身胞对违例（闸 0 另报）。弱 = 锥胞不退化、不穿 K1、锥胞两两不穿；全 = 弱 且 O 不落 K1 胞相对内部。")
    w("实现 B 坐标 = 表坐标经相似 M（M^T M = 3I）送入 Q(√3)^3；判定仿射不变 ⟹ 与表坐标逐成员相同。精确 Q(√3)/Q 算术，无浮点。")
    w("公式：存在集 = ∪_{排列面 F} 可实在化(F)；判定在每个面上常值（chirotope）；面枚举 = 顶点局部法，Euler 作完整性闸。")
    w("")
    w("按 (|小|,|大|) 分类（签名 弱/全/总 · 非签名 弱/全/总）：")
    for r in cols:
        w(f"  [{r['name']}] " + " ".join(
            f"{k}:S{d['sig'][0]}/{d['sig'][1]}/{d['sig'][2]}·N{d['non'][0]}/{d['non'][1]}/{d['non'][2]}"
            for k, d in r["by"].items()))
    for r in cols:
        if r["sig_list"]:
            w(f"  [{r['name']}] 可实在化签名成员（弱口径）{len(r['sig_list'])} 个：" +
              "; ".join(f"{tuple(sorted(a))}|{tuple(sorted(b))}" for a, b in r["sig_list"][:60]))
    if B.get("witness"):
        w(f"  [实现 B] 见证（成员 · 面维 · 实在化它的面数 · 代表点 O，变换后 Q(√3) 坐标）；含阳性签名成员的面总数 {B['nface_pos_sig']}：")
        for (i, sv, O, d, nf) in B["witness"]:
            a, b = B["sig_list_all"][i]
            w(f"    {tuple(sorted(a))}|{tuple(sorted(b))} · dim{d} · {nf} 面 · O=({O[0]}, {O[1]}, {O[2]})")
    w("")
    w("| 臂 | FAIL 格 | 读数 | 判 |")
    w("|---|---|---|---|")
    ok, tot = R["selftest"]
    w(f"| 自测（18 相交 + 7 符号 + 1 域运算 + 5 锥） | 任一判反 | {ok}/{tot} | {'PASS' if ok == tot else 'FAIL'} |")
    ch = R["coordB"]
    w(f"| 坐标相似映射（sympy） | M·B[v]≠目标 或 M^T M≠3I | 映射 {ch['map_ok']} · 相似 {ch['sim_ok']} | {'PASS' if ch['map_ok'] and ch['sim_ok'] else 'FAIL'} |")
    co_ok = ch["cos_odd"] == {-sp_rat(1, 3)} and ch["cos_even"] == {0}
    w(f"| 坐标抄对（T_odd cos=−1/3 · T_even cos=0） | 任一不等 | {ch['cos_odd']} · {ch['cos_even']} | {'PASS' if co_ok else 'FAIL'} |")
    va, da, ka = A["gate0"]
    ga = len(va) == 21 and not da and ka == {(1, 1): 6, (1, 2): 6, (2, 2): 9}
    w(f"| 回归 A 闸 0 | ≠21 对 或 分组≠{{(1,1):6,(1,2):6,(2,2):9}} | {len(va)} · {ka} | {'PASS' if ga else 'FAIL'} |")
    npl, _, _, c, eu, _, _, _, _ = A["arr"]
    ra = npl == 17 and (c.get(0), c.get(1), c.get(2), c.get(3)) == (44, 303, 546, 288)
    w(f"| 回归 A 排列 | ≠17 平面 或 f≠44/303/546/288 | {npl} · {c.get(0)}/{c.get(1)}/{c.get(2)}/{c.get(3)} | {'PASS' if ra else 'FAIL'} |")
    rs = A["sig"]["weak"] == 0 and A["sig"]["full"] == 0
    w(f"| 回归 A 签名 | ≠0/168 | 弱 {A['sig']['weak']} · 全 {A['sig']['full']} | {'PASS' if rs else 'FAIL'} |")
    r412 = A["all"]["full"] == 412 and A["by"][(1, 4)]["sig"][1] == 0 and A["by"][(1, 4)]["non"][1] == 15
    w(f"| 回归 A 966 基准（全口径 = RA 忽略版） | ≠412 或 (1,4)≠0/42·15/63 | {A['all']['full']} · {s14(A, 'full')} | {'PASS' if r412 else 'FAIL'} |")
    if C:
        nt, ng = R["csz_lab"]
        w(f"| Császár 阳性对照（120 标号中嵌入） | 0 个 | {ng}/{nt} | {'PASS' if ng >= 1 else 'FAIL'} |")
    for r in cols:
        npl, ess, nv, c, eu, rb, rb2, n3, n3b = r["arr"]
        w(f"| [{r['name']}] Euler 全空间 | ≠−1 | {eu} | {'PASS' if eu == -1 else 'FAIL'} |")
        w(f"| [{r['name']}] 法向满秩（顶点局部法前提） | 秩<3 | {ess} | {'PASS' if ess else 'FAIL'} |")
        w(f"| [{r['name']}] 代表点落在自己的面 | ≥1 个不在 | {rb}+{rb2} 个不在 | {'PASS' if rb + rb2 == 0 else 'FAIL'} |")
        n1, m1 = r["arm_direct"]
        n2, m2 = r["arm_second"]
        w(f"| [{r['name']}] 缓存键 vs 直算（抽样面 + 全部阳性面，第一代表） | 不一致 ≥1 | {n1} 面 · 不一致 {m1} | {'PASS' if m1 == 0 else 'FAIL'} |")
        w(f"| [{r['name']}] 常值性（3-胞/面第二代表直算 vs 第一代表） | 不一致 ≥1 | {n2} 面 · 不一致 {m2} | {'PASS' if m2 == 0 else 'FAIL'} |")
        w(f"| [{r['name']}] 流水线阳性（966 对中存在 O） | 0 个 | 弱 {r['all']['weak']} · 全 {r['all']['full']} | {'PASS' if r['all']['weak'] else 'FAIL'} |")
    ta = R["table_arm"]
    t_ok = ta["map_ok"] and ta["mism"] == 0 and ta["wit_ok"] == ta["nwit"]
    w(f"| 独立复核：实现 B 见证面+对照面在表坐标系（不经 M，Q(√2,√3)）直算 | 任一位不一致 或 见证失效 | "
      f"{ta['nsel']} 面 · 映射 {ta['map_ok']} · 不一致 {ta['mism']} · 见证 {ta['wit_ok']}/{ta['nwit']} · 比对位 真 {ta['ntrue']} 假 {ta['nfalse']} | "
      f"{'PASS' if t_ok else 'FAIL'} |")
    w("")
    w("=" * 78)
    w("运行日志")
    w("=" * 78)
    with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n" + "\n".join(_LOG) + "\n")
    print("\n".join(L))


def sp_rat(a, b):
    import sympy as sp
    return sp.Rational(a, b)


if __name__ == "__main__":
    main()
