"""S1 independent recomputation, C1-C9 (written before opening the audited scripts).
Exact arithmetic with sympy throughout."""
import itertools
import sympy as sp
from sympy import Rational as R, sqrt, Matrix, eye, zeros, I, cos, sin, symbols, simplify, expand

OUT = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s); OUT.append(s)

B = Matrix([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 2

def acos_sq_series(delta, t, order):
    """omega^2 = arccos(1-delta)^2 = 2*sum_{n>=1} (2 delta)^n /(n^2 C(2n,n)), truncated in t."""
    res = 0
    dn = 1
    for n in range(1, order + 1):
        dn = sp.series(sp.expand(dn * delta), t, 0, order + 1).removeO()
        res += 2 * (2 ** n) * dn / (n ** 2 * sp.binomial(2 * n, n))
    return sp.expand(sp.series(sp.expand(res), t, 0, order + 1).removeO())

def tser(expr, t, order):
    return sp.expand(sp.series(expr, t, 0, order + 1).removeO())

# ---------------- C1 ----------------
log("== C1 ==")
steps8 = []
for i in range(4):
    for sg in (1, -1):
        v = [0] * 4; v[i] = sg; steps8.append(tuple(v))
proj8 = {tuple(B * Matrix(v)) for v in steps8}
cube = {tuple(R(a, 2) for a in s) for s in itertools.product((1, -1), repeat=3)}
log("8 steps projected == cube 8 vertices (+-1/2)^3:", proj8 == cube, "count", len(proj8))
steps80 = [s for s in itertools.product((-1, 0, 1), repeat=4) if any(s)]
proj80 = {tuple(B * Matrix(s)) for s in steps80}
log("80 steps -> distinct projected points:", len(proj80))
# rhombic dodecahedron RD = {|xi|+|xj|<=2}; its 14 vertices
rd_ok = all(abs(p[i]) + abs(p[j]) <= 2 for p in proj80 for i, j in ((0, 1), (0, 2), (1, 2)))
V14 = set()
for i in range(3):
    for sg in (2, -2):
        v = [0, 0, 0]; v[i] = sg; V14.add(tuple(sp.Integer(a) for a in v))
for s in itertools.product((1, -1), repeat=3):
    V14.add(tuple(sp.Integer(a) for a in s))
log("all projected points inside RD{|xi|+|xj|<=2}:", rd_ok, "; 14 RD vertices all present:", V14 <= proj80)
# extreme-point test by exact LP-free argument: a point of the set is a hull vertex iff some linear functional
# is uniquely maximised there; RD vertices are; any point not in V14 lies in RD = conv(V14) so is not a vertex.
uniq = True
for v in V14:
    vals = [sum(a * b for a, b in zip(v, p)) for p in proj80]
    m = max(vals)
    if vals.count(m) != 1 or m != sum(a * a for a in v):
        uniq = False
log("each of 14 is uniquely maximal for its own functional:", uniq)
from collections import Counter
log("len^2 histogram of the 14:", dict(Counter(sum(a * a for a in v) for v in V14)))
try:
    import numpy as np
    from scipy.spatial import ConvexHull
    pts = np.array([[float(a) for a in p] for p in sorted(proj80)])
    hull = ConvexHull(pts)
    log("scipy ConvexHull vertex count (cross-check):", len(hull.vertices))
except Exception as e:
    log("scipy cross-check failed:", e)
for name, d in (("100", (1, 0, 0)), ("110", (1, 1, 0)), ("111", (1, 1, 1))):
    nrm = sqrt(sum(a * a for a in d))
    h = max(sum(a * b for a, b in zip(d, p)) for p in proj80) / nrm
    log(f"support h({name}) =", sp.nsimplify(h))

# ---------------- C2 ----------------
log("== C2 ==")
n1, n2, n3, n4 = symbols("n1:5", real=True)
n = Matrix([n1, n2, n3, n4])
P = eye(4) - n * n.T
S = zeros(4, 4)
for v in steps8:
    pv = P * Matrix(v)
    S += pv * pv.T
diff = (S - 2 * P).applyfunc(lambda e: sp.expand(e))
# impose |n|^2=1 : reduce by n4^2 -> 1-n1^2-n2^2-n3^2
diff = diff.applyfunc(lambda e: sp.expand(e.subs(n4 ** 2, 1 - n1 ** 2 - n2 ** 2 - n3 ** 2)))
diff = diff.applyfunc(lambda e: sp.expand(sp.expand(e).subs(n4 ** 2, 1 - n1 ** 2 - n2 ** 2 - n3 ** 2)))
log("sum v v^T - 2(I-nn^T) == 0 on |n|=1 (4x4, symbolic):", diff == zeros(4, 4))
# in an orthonormal 3-frame of n-perp this is 2*I3: check for n = 1/2 with B, and a random rational n
log("B-frame (n=1/2): sum (Bv)(Bv)^T =", (sum(((B * Matrix(v)) * (B * Matrix(v)).T for v in steps8), zeros(3, 3))).tolist())

# ---------------- C3 ----------------
log("== C3 ==")
q = symbols("q")
m2 = 2 * q; m4 = 2 * q
k4 = sp.expand(m4 - 3 * m2 ** 2)
log("kappa4 =", k4, " roots:", sp.solve(k4, q))
qq = R(1, 6)
w = {0: 1 - 2 * qq, 1: qq, -1: qq}
cls = {}
for s in itertools.product((-1, 0, 1), repeat=3):
    wt = w[s[0]] * w[s[1]] * w[s[2]]
    cls.setdefault(sum(abs(a) for a in s), set()).add(wt)
log("per-step weights by class (#nonzero coords -> weight):", cls)
def mom(f):
    return sum(w[s[0]] * w[s[1]] * w[s[2]] * f(*s) for s in itertools.product((-1, 0, 1), repeat=3))
x4 = mom(lambda x, y, z: x ** 4); x2y2 = mom(lambda x, y, z: x * x * y * y)
x6 = mom(lambda x, y, z: x ** 6); x4y2 = mom(lambda x, y, z: x ** 4 * y * y); x2y2z2 = mom(lambda x, y, z: (x * y * z) ** 2)
log("<x4>, <x2y2>:", x4, x2y2, " <x4>==3<x2y2>:", x4 == 3 * x2y2)
log("<x6>,<x4y2>,<x2y2z2>:", x6, x4y2, x2y2z2, " isotropic needs 15:3:1 ->", x6 == 5 * x4y2 and x4y2 == 3 * x2y2z2)

# ---------------- C4 ----------------
log("== C4 ==")
H24a = steps8
H24b = [tuple(R(a, 2) for a in s) for s in itertools.product((1, -1), repeat=4)]
pa = [tuple(B * Matrix(v)) for v in H24a]
pb = [tuple(B * Matrix(v)) for v in H24b]
cnt = Counter(pa + pb)
byclass = Counter()
for p, c in cnt.items():
    byclass[(sum(a * a for a in p), c)] += 1
log("multiset: (len^2, multiplicity) -> #distinct vectors:", dict(byclass))
log("  from +-a_i:", dict(Counter(sum(a * a for a in p) for p in pa)), " from 16:", dict(Counter(sum(a * a for a in p) for p in pb)))
def mom_set(pts, f):
    return sum(f(*p) for p in pts) / len(pts)
allp = pa + pb
log("equal weight <x4>, 3<x2y2>:", mom_set(allp, lambda x, y, z: x ** 4), 3 * mom_set(allp, lambda x, y, z: x * x * y * y))
ax = sum(sum(a * a for a in p) ** 2 for p in allp if sum(a * a for a in p) == 1)
bd = sum(sum(a * a for a in p) ** 2 for p in allp if sum(a * a for a in p) == R(3, 4))
log("mult x len^4: axis", ax, "diag", bd, " ratio", ax / (ax + bd), ":", bd / (ax + bd))
for nm, pts in (("+-a_i only", pa), ("16 only", pb)):
    a4 = mom_set(pts, lambda x, y, z: x ** 4); a22 = mom_set(pts, lambda x, y, z: x * x * y * y)
    log(f"  {nm}: <x4>={a4}, 3<x2y2>={3*a22}, isotropic4={a4 == 3*a22}")
# check all three axes/pairs symmetric
log("  all-axis symmetric check:", len({mom_set(allp, lambda x, y, z: x ** 4), mom_set(allp, lambda x, y, z: y ** 4), mom_set(allp, lambda x, y, z: z ** 4)}) == 1,
    len({mom_set(allp, lambda x, y, z: x * x * y * y), mom_set(allp, lambda x, y, z: y * y * z * z), mom_set(allp, lambda x, y, z: x * x * z * z)}) == 1)

# ---------------- C5 ----------------
log("== C5 ==")
t = symbols("t", positive=True)
dirs = {"100": Matrix([1, 0, 0]), "110": Matrix([1, 1, 0]) / sqrt(2), "111": Matrix([1, 1, 1]) / sqrt(3)}
def lam(pts, kvec):
    return sum(cos(sum(a * b for a, b in zip(kvec, p))) for p in pts) / len(pts)
for nm, d in dirs.items():
    kv = t * d
    l = lam(allp, kv)
    delta = tser(1 - l, t, 8)
    w2 = acos_sq_series(delta, t, 8)
    log(f"H24 proj, dir {nm}: omega^2 =", sp.nsimplify(w2), "+O(t^9)")
axis6 = [p for p in pb if sum(a * a for a in p) == 1]
assert len(axis6) == 6
for nm, d in dirs.items():
    kv = t * d
    delta = tser(1 - lam(axis6, kv), t, 6)
    w2 = acos_sq_series(delta, t, 6)
    log(f"axis-6 only, dir {nm}: omega^2 =", sp.nsimplify(w2), "+O(t^7)")
# variant: H24 projected set without the 2 zero vectors (22 steps) -- for definition sensitivity
nz = [p for p in allp if any(p)]
for nm, d in dirs.items():
    delta = tser(1 - lam(nz, t * d), t, 6)
    log(f"  [variant: 22 nonzero steps] dir {nm}: omega^2 =", sp.nsimplify(acos_sq_series(delta, t, 6)))

# ---------------- C6 ----------------
log("== C6 ==")
sx_, sy_, sz_ = Matrix([[0, 1], [1, 0]]), Matrix([[0, -I], [I, 0]]), Matrix([[1, 0], [0, -1]])
sig = [sx_, sy_, sz_]
cx, cy, cz, s_x, s_y, s_z = symbols("cx cy cz sx sy sz", real=True)
C = [cx, cy, cz]; Sn = [s_x, s_y, s_z]
def red(e):
    e = sp.expand(e)
    for c_, s_ in zip(C, Sn):
        e = sp.expand(e.subs(c_ ** 2, 1 - s_ ** 2))
    return e
def un(eps):
    e0, e1, e2, e3 = eps
    u = cx * cy * cz + e0 * s_x * s_y * s_z
    nn = (s_x * cy * cz + e1 * cx * s_y * s_z, cx * s_y * cz + e2 * s_x * cy * s_z, cx * cy * s_z + e3 * s_x * s_y * cz)
    return u, nn
good = []
for eps in itertools.product((1, -1), repeat=4):
    u, nn = un(eps)
    if red(u ** 2 + sum(a ** 2 for a in nn) - 1) == 0:
        good.append(eps)
log("sign patterns (e0,e1,e2,e3) with u^2+|n|^2==1:", len(good), good)
def W(a, c_, s_):
    return c_ * eye(2) - I * sig[a] * s_
order_map = {}
for perm in itertools.permutations(range(3)):
    M = eye(2)
    for a in perm:
        M = M * W(a, C[a], Sn[a])
    M = M.applyfunc(sp.expand)
    u = sp.expand(M.trace() / 2)
    nn = tuple(sp.expand(I * (sig[j] * M).trace() / 2) for j in range(3))
    hit = [eps for eps in itertools.product((1, -1), repeat=4)
           if sp.expand(un(eps)[0] - u) == 0 and all(sp.expand(a - b) == 0 for a, b in zip(un(eps)[1], nn))]
    par = sp.combinatorics.Permutation(list(perm)).signature()
    order_map[perm] = (hit, par)
    log(f"  order {''.join('xyz'[a] for a in perm)} (parity {par:+d}) -> pattern {hit}")
hits = {h[0][0] for h in order_map.values() if len(h[0]) == 1}
log("6 orders give 6 distinct patterns == the 6 unitary patterns:", hits == set(good), len(hits))
for e0 in (1, -1):
    th = t / (2 * sqrt(3))
    u = cos(th) ** 3 + e0 * sin(th) ** 3
    delta = tser(1 - u, t, 6)
    w2 = acos_sq_series(delta, t, 6)
    log(f"  (111), e0={e0:+d}: omega^2 =", sp.nsimplify(tser(w2, t, 5)))
log("  (e0=-1 <-> even orders, e0=+1 <-> odd orders, see map above)")

# ---------------- C7 ----------------
log("== C7 ==")
kx, ky, kz = symbols("kx ky kz", real=True)
def Wk(a, kk):
    return cos(kk / 2) * eye(2) - I * sig[a] * sin(kk / 2)
def beat(perm, kv):
    M = eye(2)
    for a in perm:
        M = M * Wk(a, kv[a])
    return M
for nm, d in dirs.items():
    kv = list(t * d)
    U2 = beat((0, 1, 2), kv) * beat((2, 1, 0), kv)
    cosPhi = sp.simplify(U2.trace() / 2)
    delta = tser(1 - cosPhi, t, 8)
    Phi2 = acos_sq_series(delta, t, 8)
    w2 = sp.expand(Phi2 / 4)
    log(f"palindrome xyz.zyx dir {nm}: per-beat omega^2 =", sp.nsimplify(tser(w2, t, 6)), " imag-part of trace:", sp.simplify(sp.im(cosPhi)))

# ---------------- C8 ----------------
log("== C8 ==")
dvec = [Matrix([1, 1, 1]) / 2, Matrix([1, -1, -1]) / 2, Matrix([-1, 1, -1]) / 2, Matrix([-1, -1, 1]) / 2]
dhat = [d / sqrt(R(3, 4)) for d in dvec]
def dsig(v):
    return v[0] * sx_ + v[1] * sy_ + v[2] * sz_
def Wd(i, kv):
    th = (kv.dot(dvec[i])) / 2
    return cos(th) * eye(2) - I * dsig(dhat[i]) * sin(th)
kvs = Matrix([kx, ky, kz])
U = eye(2)
for i in range(4):
    U = U * Wd(i, kvs)
UU = (U * U.H).applyfunc(lambda e: sp.simplify(e))
log("unitary (order 1234, symbolic):", UU == eye(2))
dirs8 = dict(dirs); dirs8["312"] = Matrix([3, 1, 2]) / sqrt(14)
def w2_series(perm, d, order=4):
    kv = t * d
    M = eye(2)
    for i in perm:
        Wi = Wd(i, kv).applyfunc(lambda e: tser(e, t, order + 1))
        M = (M * Wi).applyfunc(lambda e: tser(e, t, order + 1))
    delta = tser(1 - M.trace() / 2, t, order + 1)
    return sp.expand(acos_sq_series(delta, t, order))
for nm, d in dirs8.items():
    w2 = w2_series((0, 1, 2, 3), d)
    log(f"order 1234 dir {nm}: omega^2 =", sp.nsimplify(w2))
classes = {}
lead = set()
for perm in itertools.permutations(range(4)):
    c111 = sp.nsimplify(w2_series(perm, dirs8["111"], 3).coeff(t, 3))
    c312 = sp.nsimplify(w2_series(perm, dirs8["312"], 3).coeff(t, 3))
    lead.add(sp.nsimplify(w2_series(perm, dirs8["312"], 3).coeff(t, 2)))
    classes.setdefault((c111, c312), []).append(perm)
log("leading k^2 coefficient over 24 orders (dir 312):", lead)
log("k^3-classes by (c3(111), c3(312)): #classes =", len(classes), " sizes =", sorted((len(v) for v in classes.values()), reverse=True))
for key, v in classes.items():
    log("   ", key, len(v), ["".join(str(i + 1) for i in p) for p in v])
c111only = Counter()
for key, v in classes.items():
    c111only[key[0]] += len(v)
log("  by (111) alone:", dict(c111only))
# displacement expansion
def disp_weights(perm):
    acc = {}
    for eps in itertools.product((1, -1), repeat=4):
        M = eye(2)
        r = zeros(3, 1)
        for i in perm:
            M = M * (eye(2) - eps[i] * dsig(dhat[i])) / 2
            r += eps[i] * dvec[i] / 2
        key = tuple(r)
        acc[key] = acc.get(key, zeros(2, 2)) + M
    out = Counter()
    for key, M in acc.items():
        l2 = sum(a * a for a in key)
        fn = sp.nsimplify(sp.simplify(sum(abs(e) ** 2 for e in M)))
        out[l2] += fn
    return out
ws = set()
for perm in itertools.permutations(range(4)):
    o = disp_weights(perm)
    tot = sum(o.values())
    ws.add(tuple(sorted((k_, sp.nsimplify(sp.simplify(v / tot))) for k_, v in o.items())))
log("displacement-class Frobenius^2 shares (len^2 -> share), over all 24 orders:", ws)

# ---------------- C9 ----------------
log("== C9 ==")
n_, m_ = symbols("n m", real=True)
uu, a1, a2, a3 = symbols("u a1 a2 a3", real=True)
A = uu * eye(2) - I * (a1 * sx_ + a2 * sy_ + a3 * sz_)
D = Matrix(sp.BlockMatrix([[n_ * A, I * m_ * eye(2)], [I * m_ * eye(2), n_ * A.H]]))
DD = (D * D.H).applyfunc(sp.expand)
DD = DD.applyfunc(lambda e: sp.expand(e.subs(uu ** 2, 1 - a1 ** 2 - a2 ** 2 - a3 ** 2)))
log("D D^dag (with A unitary) =", sp.factor(DD[0, 0]), "* I ?", DD == (n_ ** 2 + m_ ** 2) * eye(4))
lam_ = symbols("lam")
cp = sp.expand((D - lam_ * eye(4)).det())
cp = sp.expand(cp.subs(a3 ** 2, 1 - uu ** 2 - a1 ** 2 - a2 ** 2))
target = sp.expand((lam_ ** 2 - 2 * n_ * uu * lam_ + (n_ ** 2 + m_ ** 2)) ** 2)
log("charpoly(D) == (lam^2 - 2 n u lam + n^2+m^2)^2 :", sp.expand(cp - target) == 0, "| residual free symbols:", sp.expand(cp - target).free_symbols)
log("  => with n^2+m^2=1: eigenvalues e^{+-i phi} (x2 each), cos phi = n*u; k=0: u=1, cos phi = n, sin phi = +-m -> phi = arcsin m (n>0 branch)")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
