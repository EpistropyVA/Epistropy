"""which_subdivision_rules_embed_the_shared_interface_pair

算什么（当年 recompute_v562.py 首行，逐字）：
  Independent recomputation of claims C1-C8 (v562). Does not import/read original scripts.
  本脚本 main 只调其中 C7_C8()：C7(a) 16 个 (体心,面心1..3) 符号构型 × 细分规则（stellar 家族 192 规则表、all 家族 218750 规则表）
  是否嵌入共用界面对；C7(b) 512 构型；以及 C8 群验算。C1–C6 函数体随文件保留但 main 不调用。

辖域：C7_C8() 内固定的 Z/7 三角形集 T（14 三角形）、封锁边与 16 个符号构型；stellar 家族 ＝ 逐边 stellar 细分（任意局部顺序），
  all 家族 ＝ 细分多边形的所有三角剖分。结论只在这两个家族与该 T 内成立。

  复原自原始运行记录（recompute_v562.py 经补丁：_ext.txt 段插入 C7(b) 行之后，再加 FOUND／规则计数）。
  对照：补丁后的重放输出（自 C7(b) 行起 44 行）与原输出逐行一致（diff 空）；加规则计数后两条 `fixed subdivision rules` 行与原输出一致。
  合成偏差：单文件即原 recompute_v562.py 补丁后的状态；main 改为只调 C7_C8()，结果文件名改为 <本文件>_results.txt；末尾加 assert 段。

预注册（＝当年输出值，逐条）：
  原输出（自 C7(b) 行起，44 行；含 192 规则表 16 行、218750 表 16 行、C7(b) 行）：
    C7(b) embedded for SOME diag: 0/512 ; for ALL diag: 0/512
    C7(a) family=stellar (stellar = edge-by-edge stellar subdivision, any local order; all = every triangulation of the subdivided polygon):
        (1, 1, 1, 1) : 0/192
        (1, 1, 1, -1) : 4/192
        (1, 1, -1, 1) : 4/192
        (1, 1, -1, -1) : 16/192
        (1, -1, 1, 1) : 4/192
        (1, -1, 1, -1) : 16/192
        (1, -1, -1, 1) : 16/192
        (1, -1, -1, -1) : 48/192
        (-1, 1, 1, 1) : 48/192
        (-1, 1, 1, -1) : 16/192
        (-1, 1, -1, 1) : 16/192
        (-1, 1, -1, -1) : 4/192
        (-1, -1, 1, 1) : 16/192
        (-1, -1, 1, -1) : 4/192
        (-1, -1, -1, 1) : 4/192
        (-1, -1, -1, -1) : 0/192
    C7(a) family=stellar: SOME 14/16 [(1, 1, 1, -1), (1, 1, -1, 1), (1, 1, -1, -1), (1, -1, 1, 1), (1, -1, 1, -1), (1, -1, -1, 1), (1, -1, -1, -1), (-1, 1, 1, 1), (-1, 1, 1, -1), (-1, 1, -1, 1), (-1, 1, -1, -1), (-1, -1, 1, 1), (-1, -1, 1, -1), (-1, -1, -1, 1)] ; ALL 0/16 []
    C7(a) family=all (stellar = edge-by-edge stellar subdivision, any local order; all = every triangulation of the subdivided polygon):
        (1, 1, 1, 1) : 110/218750
        (1, 1, 1, -1) : 440/218750
        (1, 1, -1, 1) : 440/218750
        (1, 1, -1, -1) : 1037/218750
        (1, -1, 1, 1) : 440/218750
        (1, -1, 1, -1) : 1037/218750
        (1, -1, -1, 1) : 1037/218750
        (1, -1, -1, -1) : 2006/218750
        (-1, 1, 1, 1) : 2006/218750
        (-1, 1, 1, -1) : 1037/218750
        (-1, 1, -1, 1) : 1037/218750
        (-1, 1, -1, -1) : 440/218750
        (-1, -1, 1, 1) : 1037/218750
        (-1, -1, 1, -1) : 440/218750
        (-1, -1, -1, 1) : 440/218750
        (-1, -1, -1, -1) : 110/218750
    C7(a) family=all: SOME 16/16 [(1, 1, 1, 1), (1, 1, 1, -1), (1, 1, -1, 1), (1, 1, -1, -1), (1, -1, 1, 1), (1, -1, 1, -1), (1, -1, -1, 1), (1, -1, -1, -1), (-1, 1, 1, 1), (-1, 1, 1, -1), (-1, 1, -1, 1), (-1, 1, -1, -1), (-1, -1, 1, 1), (-1, -1, 1, -1), (-1, -1, -1, 1), (-1, -1, -1, -1)] ; ALL 0/16 []
    C7 global stellar orders induce 384 distinct local-order patterns
    C7(a) global stellar order: per config (#induced local patterns embedded / #patterns): [((1, 1, 1, 1), 0, 384), ((1, 1, 1, -1), 8, 384), ((1, 1, -1, 1), 8, 384), ((1, 1, -1, -1), 32, 384), ((1, -1, 1, 1), 8, 384), ((1, -1, 1, -1), 32, 384), ((1, -1, -1, 1), 32, 384), ((1, -1, -1, -1), 96, 384), ((-1, 1, 1, 1), 96, 384), ((-1, 1, 1, -1), 32, 384), ((-1, 1, -1, 1), 32, 384), ((-1, 1, -1, -1), 8, 384), ((-1, -1, 1, 1), 32, 384), ((-1, -1, 1, -1), 8, 384), ((-1, -1, -1, 1), 8, 384), ((-1, -1, -1, -1), 0, 384)]
    C7(a) global stellar: SOME 14/16 [(1, 1, 1, -1), (1, 1, -1, 1), (1, 1, -1, -1), (1, -1, 1, 1), (1, -1, 1, -1), (1, -1, -1, 1), (1, -1, -1, -1), (-1, 1, 1, 1), (-1, 1, 1, -1), (-1, 1, -1, 1), (-1, 1, -1, -1), (-1, -1, 1, 1), (-1, -1, 1, -1), (-1, -1, -1, 1)] ; ALL 0/16
    == C8 ==
    C8 calib: m(beta^1)=beta^6 (expect 6), phi(beta^3)=beta^6 (expect 6), s(beta^6)=beta^0 (expect 0)
    C8 group order = 42
    C8 all elements preserve T: True ; sign distribution: +1:42 -1:0
  补丁后新增两行：
    C7(a) family=stellar: fixed subdivision rules (combos) by #configs embedded: {2: 12, 4: 24, 8: 12} ; rules giving EXACTLY the claimed 2 configs: 12 ; rules where claimed 2 subset of passing: 48
    C7(a) family=all: fixed subdivision rules (combos) by #configs embedded: {2: 2041, 4: 1624, 6: 54, 8: 264, 10: 8} ; rules giving EXACTLY the claimed 2 configs: 659 ; rules where claimed 2 subset of passing: 2006
"""
# Independent recomputation of claims C1-C8 (v562). Does not import/read original scripts.
import sys, itertools, cmath, math
from fractions import Fraction as Fr
from math import gcd
import sympy

OUT = []
def P(*a):
    s = " ".join(str(x) for x in a)
    print(s); OUT.append(s)

# ---------------------------------------------------------------- C1
def c1_law(dom, n, f, g, e):
    Pc = sum(1 for x in dom for y in dom if f(x) == g(y))
    kf = sum(1 for x in dom if f(x) == e)
    kg = sum(1 for y in dom if g(y) == e)
    imf = {f(x) for x in dom}; img = {g(y) for y in dom}
    return Pc, kf * kg * len(imf & img)

def C1():
    P("== C1 ==")
    # calibration: n=4,a=b=2 ADD: 2x=2y -> x-y in {0,2}: 8 pairs; ker 2*2, im {0,2} -> 8
    Pc, rhs = c1_law(range(4), 4, lambda x: 2*x % 4, lambda y: 2*y % 4, 0)
    P("calib ADD n=4 a=b=2: |P|=%d rhs=%d (hand: 8,8)" % (Pc, rhs))
    # calib MUL n=3 a=b=2 all residues: x^2 in {0,1,1}; pairs equal: (0,0)+(1|2 x 1|2)=1+4=5; rhs: fib(1)=2*2*|{0,1}|=8 -> fail
    Pc, rhs = c1_law(range(3), 3, lambda x: x*x % 3, lambda y: y*y % 3, 1)
    P("calib MUL n=3 a=b=2: |P|=%d rhs=%d (hand: 5,8 -> fail)" % (Pc, rhs))
    res = {}
    for mode in ("ADD", "MUL", "UNIT"):
        ok = tot = 0
        for n in range(2, 31):
            for a in range(1, 7):
                for b in range(1, 7):
                    if mode == "ADD":
                        dom = range(n); f = lambda x, a=a: a*x % n; g = lambda y, b=b: b*y % n; e = 0
                    elif mode == "MUL":
                        dom = range(n); f = lambda x, a=a: pow(x, a, n); g = lambda y, b=b: pow(y, b, n); e = 1 % n
                    else:
                        dom = [x for x in range(n) if gcd(x, n) == 1]
                        f = lambda x, a=a: pow(x, a, n); g = lambda y, b=b: pow(y, b, n); e = 1 % n
                    Pc, rhs = c1_law(dom, n, f, g, e)
                    tot += 1; ok += (Pc == rhs)
        res[mode] = (ok, tot)
        P("C1 %s: law holds %d/%d" % (mode, ok, tot))
    return res

# ---------------------------------------------------------------- C2
def squarefree(n):
    return all(n % (p*p) for p in range(2, int(n**0.5) + 1))

def loc_size(n, s):
    # S = {s^k : k>=0}
    S = []; x = 1 % n
    while x not in S:
        S.append(x); x = x * s % n
    Z = {r for r in range(n) if any(u * r % n == 0 for u in S)}  # literal: exists u in S, u*r=0
    reps = []
    for r in range(n):
        for t in S:
            for (r2, t2) in reps:
                if (r * t2 - r2 * t) % n in Z:
                    break
            else:
                reps.append((r, t))
    return len(reps), S, Z

def idem(n, s):
    # unique idempotent among s^k, k>=1
    seen = []; x = s % n
    while x not in seen:
        seen.append(x); x = x * s % n
    ids = [y for y in seen if y * y % n == y]
    assert len(ids) == 1, (n, s, ids)
    return ids[0]

def C2():
    P("== C2 ==")
    sz, S, Z = loc_size(6, 2); P("calib (Z/6)[1/2] size=%d (hand: Z/3 -> 3)" % sz)
    sz, S, Z = loc_size(8, 2); P("calib (Z/8)[1/2] size=%d (hand: 0 ring -> 1)" % sz)
    sz, S, Z = loc_size(12, 2); P("calib (Z/12)[1/2] size=%d (hand: Z/3 -> 3)" % sz)
    tot = okK = okE = okKe = 0
    failann_sf = failann_nsf = 0; inst_sf = inst_nsf = 0
    for n in range(2, 61):
        sf = squarefree(n)
        for s in range(n):
            tot += 1
            sz, S, K = loc_size(n, s)
            okK += (sz * len(K) == n)
            e = idem(n, s)
            eR = {e * r % n for r in range(n)}
            okE += (sz == len(eR))
            oneme = {(1 - e) * r % n for r in range(n)}
            okKe += (K == oneme)
            ann = [r for r in range(n) if s * r % n == 0]
            fail = (sz * len(ann) != n)
            if sf: inst_sf += 1; failann_sf += fail
            else: inst_nsf += 1; failann_nsf += fail
    P("C2 instances=%d |S^-1R|=|R|/|K|: %d ; |S^-1R|=|eR|: %d ; K=(1-e)R: %d" % (tot, okK, okE, okKe))
    P("C2 ann(s) replacement FAIL: squarefree %d (of %d inst) ; non-squarefree %d (of %d inst)" % (failann_sf, inst_sf, failann_nsf, inst_nsf))
    z8 = loc_size(8, 2)[0]
    P("C2 (Z/8)[1/2] size = %d" % z8)
    return tot, okK, okE, okKe, failann_sf, failann_nsf, z8

# ---------------------------------------------------------------- C3
def mmul(A, B, d):
    # matrices as tuple of row bitmasks; bit j of row i = entry (i,j)
    R = []
    for i in range(d):
        r = 0
        for j in range(d):
            if (A[i] >> j) & 1: r ^= B[j]
        R.append(r)
    return tuple(R)

def mvec(A, v, d):
    return sum(((bin(A[i] & v).count("1") & 1) << i) for i in range(d))

def rank2(rows):
    rows = list(rows); r = 0
    for bit in range(8):
        piv = None
        for i in range(r, len(rows)):
            if (rows[i] >> bit) & 1: piv = i; break
        if piv is None: continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and (rows[i] >> bit) & 1: rows[i] ^= rows[r]
        r += 1
    return r

def GL(d):
    return [M for M in itertools.product(range(1 << d), repeat=d) if rank2(M) == d]

def C3():
    P("== C3 ==")
    d = 3; I3 = tuple(1 << i for i in range(d))
    G3 = GL(3); P("|GL(3,2)|=%d (hand: 168)" % len(G3))
    inv = [M for M in G3 if M != I3 and mmul(M, M, 3) == I3]
    P("involutions in GL(3,2): %d" % len(inv))
    def N(M): return tuple(M[i] ^ (1 << i) for i in range(len(M)))
    vecs = range(1, 8)
    def im(Nm, d): return frozenset(mvec(Nm, v, d) for v in range(1 << d)) - {0}
    def ker(Nm, d): return frozenset(v for v in range(1, 1 << d) if mvec(Nm, v, d) == 0)
    flags = set()
    for M in inv:
        Nm = N(M); flags.add((im(Nm, 3), ker(Nm, 3)))
    allflags = set()
    for p in vecs:
        for nrm in vecs:
            if bin(p & nrm).count("1") % 2 == 0:
                line = frozenset(v for v in vecs if bin(v & nrm).count("1") % 2 == 0)
                allflags.add((frozenset([p]), line))
    P("calib: #flags (point in line) of PG(2,2)=%d (hand 21)" % len(allflags))
    bij = (flags == allflags and len(flags) == len(inv))
    P("C3a (imN,kerN) bijection onto 21 flags: %s (distinct images %d)" % (bij, len(flags)))
    pairs = [(A, B) for A in inv for B in inv if A != B and mmul(A, B, 3) == mmul(B, A, 3)]
    P("C3b commuting ordered distinct pairs: %d" % len(pairs))
    klein = set()
    for A, B in pairs:
        klein.add(frozenset([A, B, mmul(A, B, 3)]))
    P("C3b Klein four groups: %d" % len(klein))
    def normal(kerset):
        c = [nv for nv in vecs if all(bin(nv & v).count("1") % 2 == 0 for v in kerset)]
        assert len(c) == 1; return c[0]
    t1 = t2 = oth = 0
    for K in klein:
        Ns = [N(M) for M in K]
        ims = [im(x, 3) for x in Ns]; kers = [ker(x, 3) for x in Ns]
        imv = [next(iter(s)) for s in ims]
        nrm = [normal(k) for k in kers]
        if len(set(imv)) == 3 and imv[0] ^ imv[1] ^ imv[2] == 0 and len(set(kers)) == 1: t1 += 1
        elif len(set(imv)) == 1 and len(set(nrm)) == 3 and nrm[0] ^ nrm[1] ^ nrm[2] == 0: t2 += 1
        else: oth += 1
    P("C3b types: (im distinct xor0, ker same)=%d ; (im same, ker-normals distinct xor0)=%d ; other=%d" % (t1, t2, oth))
    # GL(4,2)
    I4 = tuple(1 << i for i in range(4))
    G4 = GL(4); P("|GL(4,2)|=%d (hand 20160)" % len(G4))
    inv4 = [M for M in G4 if M != I4 and mmul(M, M, 4) == I4]
    byr = {}
    for M in inv4:
        r = rank2(N(M)); byr[r] = byr.get(r, 0) + 1
    P("C3c involutions GL(4,2) by rank N: %s (total %d)" % (dict(sorted(byr.items())), len(inv4)))
    r1 = [M for M in inv4 if rank2(N(M)) == 1]
    r1set = set(r1)
    comm = {A: set(B for B in r1 if B != A and mmul(A, B, 4) == mmul(B, A, 4)) for A in r1}
    subs = set()
    for A in r1:
        for B in comm[A]:
            AB = mmul(A, B, 4)
            if AB not in r1set: continue
            for C in comm[A] & comm[B]:
                if C in (AB,): continue
                grp = {I4}
                for x in (A, B, C):
                    grp |= {mmul(g, x, 4) for g in grp}
                if len(grp) == 8 and all(g == I4 or g in r1set for g in grp):
                    subs.add(frozenset(grp))
    ck = ci = both = 0
    for H in subs:
        Ns = [N(M) for M in H if M != I4]
        ks = {ker(x, 4) for x in Ns}; ims = {im(x, 4) for x in Ns}
        if len(ks) == 1 and len(ims) == 1: both += 1
        elif len(ks) == 1: ck += 1
        elif len(ims) == 1: ci += 1
    P("C3c F2^3 subgroups with all 7 nonid rank N=1: %d ; common ker %d ; common im %d ; both %d ; neither %d" % (len(subs), ck, ci, both, len(subs) - ck - ci - both))
    return dict(inv=len(inv), bij=bij, pairs=len(pairs), klein=len(klein), t1=t1, t2=t2, byr=byr, subs=len(subs), ck=ck, ci=ci)

# ---------------------------------------------------------------- Z[zeta7]
class Z7:
    __slots__ = ("c",)
    def __init__(self, c):
        c = list(c); m = c[6]
        self.c = tuple(x - m for x in c)  # canonical: coefficient of zeta^6 = 0
    @staticmethod
    def z(k, coef=1):
        c = [0] * 7; c[k % 7] = coef; return Z7(c)
    def __add__(s, o): return Z7([a + b for a, b in zip(s.c, o.c)])
    def __sub__(s, o): return Z7([a - b for a, b in zip(s.c, o.c)])
    def __neg__(s): return Z7([-a for a in s.c])
    def __mul__(s, o):
        if isinstance(o, int): return Z7([a * o for a in s.c])
        r = [0] * 7
        for i, a in enumerate(s.c):
            if a:
                for j, b in enumerate(o.c):
                    if b: r[(i + j) % 7] += a * b
        return Z7(r)
    def conj(s):
        r = [0] * 7
        for i, a in enumerate(s.c): r[(-i) % 7] += a
        return Z7(r)
    def iszero(s): return all(x == 0 for x in s.c)
    def __eq__(s, o): return (s - o).iszero()
    def num(s):
        w = cmath.exp(2j * math.pi / 7)
        return sum(a * w ** i for i, a in enumerate(s.c))
ONE = Z7.z(0); ZERO = Z7([0] * 7)

def det_Z7(M):
    n = len(M); tot = ZERO
    for perm in itertools.permutations(range(n)):
        inv = sum(1 for i in range(n) for j in range(i + 1, n) if perm[i] > perm[j])
        t = ONE
        for i in range(n):
            t = t * M[i][perm[i]]
            if t.iszero(): break
        if t.iszero(): continue
        tot = tot + (t if inv % 2 == 0 else -t)
    return tot

# ---------------------------------------------------------------- C4
TA = [tuple(sorted(((i) % 7, (i + 1) % 7, (i + 3) % 7))) for i in range(7)]
TB = [tuple(sorted(((i) % 7, (i + 2) % 7, (i + 3) % 7))) for i in range(7)]
TT = TA + TB

def C4():
    P("== C4 ==")
    # exact sign of det[1,cos t,sin t,cos 2t,sin 2t] = -det[1,z,z^-1,z^2,z^-2]/4
    def row(k): return [ONE, Z7.z(k), Z7.z(-k), Z7.z(2 * k), Z7.z(-2 * k)]
    pts = [(math.cos(2*math.pi*k/7), math.sin(2*math.pi*k/7), math.cos(4*math.pi*k/7), math.sin(4*math.pi*k/7)) for k in range(7)]
    facets = []; minabs = 1e9; zero_dets = 0
    for F in itertools.combinations(range(7), 4):
        signs = []
        for j in range(7):
            if j in F: continue
            D = det_Z7([row(k) for k in F] + [row(j)])
            if D.iszero(): zero_dets += 1; signs.append(0); continue
            val = -D.num() / 4
            assert abs(val.imag) < 1e-9
            # float cross-check
            import numpy as np
            Mf = np.array([[1.0] + list(pts[k]) for k in list(F) + [j]])
            df = np.linalg.det(Mf)
            assert abs(df - val.real) < 1e-9, (df, val)
            minabs = min(minabs, abs(val.real))
            signs.append(1 if val.real > 0 else -1)
        if all(x == signs[0] for x in signs) and signs[0] != 0:
            facets.append(F)
    P("C4 exact zero dets among 5-point dets: %d ; min |det| = %.4g" % (zero_dets, minabs))
    gale = set()
    for i in range(7):
        for j in range(7):
            S = {i, (i+1) % 7, j, (j+1) % 7}
            if len(S) == 4: gale.add(tuple(sorted(S)))
    P("C4 facets: %d ; equal Gale-evenness cyclic {i,i+1,j,j+1} list (hand, 14): %s" % (len(facets), set(facets) == gale))
    faces2 = {tuple(sorted(t)) for F in facets for t in itertools.combinations(F, 3)}
    inT = sum(1 for t in TT if t in faces2)
    P("C4 #2-faces=%d ; T triangles that are boundary 2-faces: %d/14 ; |T distinct|=%d" % (len(faces2), inT, len(set(TT))))
    def d2(k, l): return (Z7.z(k) - Z7.z(l)) * (Z7.z(-k) - Z7.z(-l)) + (Z7.z(2*k) - Z7.z(2*l)) * (Z7.z(-2*k) - Z7.z(-2*l))
    vals = []
    bydiff = {}
    for k, l in itertools.combinations(range(7), 2):
        v = d2(k, l)
        dd = min((k - l) % 7, (l - k) % 7)
        bydiff.setdefault(dd, []).append(v)
        # float check
        fl = sum((pts[k][i] - pts[l][i]) ** 2 for i in range(4))
        assert abs(fl - v.num().real) < 1e-9
        if not any(v == w for w in vals): vals.append(v)
    consistent = all(all(v == L[0] for v in L) for L in bydiff.values())
    distinct_classes = len(vals) == 3 and all(not (bydiff[a][0] == bydiff[b][0]) for a in (1, 2, 3) for b in (1, 2, 3) if a < b)
    P("C4 #distinct d^2 values=%d ; constant on cyclic diff classes: %s ; 3 classes separated: %s ; values(float) %s" %
      (len(vals), consistent, distinct_classes, {k: round(L[0].num().real, 6) for k, L in sorted(bydiff.items())}))
    iso = []
    for a in range(1, 7):
        for b in range(7):
            mp = lambda x: (a * x + b) % 7
            if all(d2(k, l) == d2(mp(k), mp(l)) for k, l in itertools.combinations(range(7), 2)):
                iso.append((a, b))
    P("C4 affine isometries: %d ; a-values %s" % (len(iso), sorted({a for a, b in iso})))
    return inT, len(iso), sorted({a for a, b in iso}), len(vals), consistent

# ---------------------------------------------------------------- fundamental class
def fund_class(tris):
    edges = sorted({e for t in tris for e in itertools.combinations(t, 2)})
    eidx = {e: i for i, e in enumerate(edges)}
    M = sympy.zeros(len(edges), len(tris))
    for j, (a, b, c) in enumerate(tris):
        M[eidx[(b, c)], j] += 1; M[eidx[(a, c)], j] -= 1; M[eidx[(a, b)], j] += 1
    ns = M.nullspace()
    assert len(ns) == 1, len(ns)
    v = ns[0]; v = v / max(abs(x) for x in v)
    eps = [int(x) for x in v]
    assert all(abs(x) == 1 for x in eps)
    return eps, len(edges)

GAUSS = Z7([0, 1, 1, -1, 1, -1, -1])  # sum (k/7) zeta^k = i sqrt7

def C5():
    P("== C5 ==")
    tris = sorted(set(TT))
    eps, ne = fund_class(tris)
    P("T: V=7 E=%d F=%d chi=%d ; fundamental class dim 1, coeffs +-1" % (ne, len(tris), 7 - ne + len(tris)))
    P("calib: Gauss sum numeric = %s (expect i*sqrt7 = %.6fi)" % (GAUSS.num(), math.sqrt(7)))
    res = {}
    for S in [(1, 2, 4), (1, 2, 3), (1, 2)]:
        def zk(k): return [Z7.z(f * k) for f in S]
        valsA = []; valsB = []
        for t, e in zip(tris, eps):
            a, b, c = t
            u = [x - y for x, y in zip(zk(b), zk(a))]; v = [x - y for x, y in zip(zk(c), zk(a))]
            W = ZERO
            for uf, vf in zip(u, v):
                W = W + uf.conj() * vf - uf * vf.conj()
            # area = W/(4i); W = q*GAUSS => area = q sqrt7/4
            q = None
            for qq in [Fr(x, 1) for x in range(-20, 21)]:
                if qq.denominator == 1 and (W - GAUSS * int(qq)).iszero(): q = qq
            assert q is not None
            area_q = Fr(int(q) * e, 4)  # oriented area / sqrt7
            # float check
            wv = cmath.exp(2j * math.pi / 7)
            zf = lambda k: [wv ** (f * k) for f in S]
            om = sum(((zf(b)[i] - zf(a)[i]).conjugate() * (zf(c)[i] - zf(a)[i])).imag for i in range(len(S)))
            assert abs(e * om / 2 - float(area_q) * math.sqrt(7)) < 1e-9
            (valsA if t in TA else valsB).append(area_q)
        res[S] = (set(valsA), set(valsB))
        P("C5 S=%s: oriented area/sqrt7 on A faces %s ; on B faces %s" % (S, sorted(set(valsA)), sorted(set(valsB))))
    return res

# ---------------------------------------------------------------- C6
CUBE = [p for p in itertools.product((0, 1), repeat=3) if p != (0, 0, 0)]
def mid(p, q): return tuple(Fr(a + b, 2) for a, b in zip(p, q))

def C6():
    P("== C6 ==")
    segs = list(itertools.combinations(CUBE, 2))
    cnt = {}
    for p, q in segs: cnt.setdefault(mid(p, q), []).append((p, q))
    h = Fr(1, 2)
    body = (h, h, h)
    face1 = [c for c in cnt if sorted(c) == [h, h, 1]]
    face0 = [c for c in cnt if sorted(c) == [0, h, h]]
    # edge midpoints: one coordinate 1/2, others integer
    edges_all = [tuple(x) for x in itertools.product((0, h, 1), repeat=3) if list(x).count(h) == 1]
    corner000 = [e for e in edges_all if sorted(e) == [0, 0, h]]
    P("C6 #segments=%d ; body centre passes=%d" % (len(segs), len(cnt.get(body, []))))
    P("C6 face centres w/o 000 (coord=1): %s" % [len(cnt.get(c, [])) for c in face1])
    P("C6 face centres with 000 (coord=0): %s" % [len(cnt.get(c, [])) for c in face0])
    em = [len(cnt.get(e, [])) for e in edges_all if e not in corner000]
    P("C6 edge midpoints not at 000: n=%d passes=%s ; at 000: %s" % (len(em), sorted(set(em)), [len(cnt.get(e, [])) for e in corner000]))
    P("C6 total passes check = %d" % sum(len(v) for v in cnt.values()))
    coll = {c for c, v in cnt.items() if len(v) >= 2}
    blocked = [s for c in coll for s in cnt[c]]
    P("C6 collision centres=%d ; blocked segments=%d" % (len(coll), len(blocked)))
    choices = []
    for x, y in blocked:
        ws = [w for w in CUBE if w not in (x, y) and mid(x, w) not in coll and mid(w, y) not in coll]
        choices.append(ws)
    P("C6 #detour w per blocked segment: %s" % [len(c) for c in choices])
    good = 0; total = 0
    for pick in itertools.product(*choices):
        total += 1
        used = []
        for (x, y), w in zip(blocked, pick):
            used += [mid(x, w), mid(w, y)]
        if len(set(used)) == 18: good += 1
    # max distinct for info
    best = 0
    for pick in itertools.product(*choices):
        used = []
        for (x, y), w in zip(blocked, pick): used += [mid(x, w), mid(w, y)]
        best = max(best, len(set(used)))
    P("C6 selections with all 18 midpoints distinct: %d/%d ; max distinct=%d" % (good, total, best))
    return coll, blocked, cnt, [len(c) for c in choices], good, total

# ---------------------------------------------------------------- C7 / C8
def F8():
    # polynomials over F2 as bit ints, mod t^3+t^2+1 (0b1101)
    def mul(a, b):
        r = 0
        while b:
            if b & 1: r ^= a
            b >>= 1; a <<= 1
            if a & 8: a ^= 0b1101
        return r
    beta = 0b010
    pw = [1]
    for k in range(1, 7): pw.append(mul(pw[-1], beta))
    assert mul(pw[6], beta) == 1
    nb = [pw[1], pw[2], pw[4]]
    coords = {}
    for k in range(7):
        sol = [c for c in itertools.product((0, 1), repeat=3)
               if (c[0] * nb[0]) ^ (c[1] * nb[1]) ^ (c[2] * nb[2]) == pw[k]]
        assert len(sol) == 1; coords[k] = sol[0]
    return coords

def C7_C8():
    P("== C7 ==")
    coords = F8()
    given = {1: (1,0,0), 2: (0,1,0), 4: (0,0,1), 5: (0,1,1), 3: (1,0,1), 6: (1,1,0), 0: (1,1,1)}
    P("C7 normal-basis coords computed == given table: %s" % (coords == given))
    lab = list(range(7))
    Fset = [t for t in itertools.combinations(lab, 3)
            if all((coords[t[0]][i] ^ coords[t[1]][i] ^ coords[t[2]][i]) == 0 for i in range(3))]
    invF = [tuple(sorted((-k) % 7 for k in t)) for t in Fset]
    # reading 2: G as group of multiplications by beta^-k acting on F
    mulF = {tuple(sorted((k + j) % 7 for k in t)) for t in Fset for j in range(7)}
    P("C7 |F|=%d ; F == B-type {i,i+2,i+3}: %s ; inv(F) == A-type: %s ; reading 'multiply by beta^-k' gives only %d triangles (=F)" %
      (len(Fset), set(Fset) == set(TB), set(invF) == set(TA), len(mulF)))
    T = sorted(set(Fset) | set(invF))
    assert set(T) == set(TT)
    h = Fr(1, 2)
    def pt3(k): return coords[k]
    segcnt = {}
    for a, b in itertools.combinations(lab, 2):
        segcnt.setdefault(mid(pt3(a), pt3(b)), []).append((a, b))
    coll = sorted(c for c, v in segcnt.items() if len(v) >= 2)
    body = (h, h, h)
    blocked = {e: m for m, v in segcnt.items() if len(v) >= 2 for e in v}
    nb_per_tri = [sum(1 for e in itertools.combinations(t, 2) if e in blocked) for t in T]
    P("C7 collision centres %d ; blocked edges %d ; blocked edges per triangle: %s" % (len(coll), len(blocked), nb_per_tri))

    def P4(k): return tuple(Fr(x) for x in coords[k]) + (Fr(0),)

    # ----- exact LP via BFS enumeration
    def solve(A, b, cols):
        # unique solution of A[:,cols] x = b, else None
        m = len(A); r = len(cols)
        M = [[A[i][c] for c in cols] + [b[i]] for i in range(m)]
        piv_row = 0; pivcols = []
        for c in range(r):
            p = None
            for i in range(piv_row, m):
                if M[i][c] != 0: p = i; break
            if p is None: return None
            M[piv_row], M[p] = M[p], M[piv_row]
            pv = M[piv_row][c]
            M[piv_row] = [x / pv for x in M[piv_row]]
            for i in range(m):
                if i != piv_row and M[i][c] != 0:
                    f = M[i][c]; M[i] = [x - f * y for x, y in zip(M[i], M[piv_row])]
            piv_row += 1
        for i in range(piv_row, m):
            if M[i][r] != 0: return None
        return [M[i][r] for i in range(r)]

    def rank(A):
        M = [row[:] for row in A]; r = 0; m = len(M); n = len(M[0])
        for c in range(n):
            p = None
            for i in range(r, m):
                if M[i][c] != 0: p = i; break
            if p is None: continue
            M[r], M[p] = M[p], M[r]
            for i in range(m):
                if i != r and M[i][c] != 0:
                    f = M[i][c] / M[r][c]; M[i] = [x - f * y for x, y in zip(M[i], M[r])]
            r += 1
        return r

    cache = {}
    def proper(t1, t2):
        key = (t1, t2)
        if key in cache: return cache[key]
        L1 = [l for l, _ in t1]; L2 = [l for l, _ in t2]
        C = set(L1) & set(L2)
        A = [[t1[j][1][i] for j in range(3)] + [-t2[j][1][i] for j in range(3)] for i in range(4)]
        A.append([Fr(1)] * 3 + [Fr(0)] * 3); A.append([Fr(0)] * 3 + [Fr(1)] * 3)
        b = [Fr(0)] * 4 + [Fr(1), Fr(1)]
        obj = [0 if L1[j] in C else 1 for j in range(3)] + [0 if L2[j] in C else 1 for j in range(3)]
        r = rank([row + [bb] for row, bb in zip(A, b)])
        feas = False; bad = False
        for cols in itertools.combinations(range(6), r):
            x = solve(A, b, list(cols))
            if x is None or any(v < 0 for v in x): continue
            feas = True
            if sum(obj[c] * v for c, v in zip(cols, x)) > 0: bad = True; break
        ok = (not bad) if C else (not feas)
        cache[key] = ok
        return ok

    def nondeg(t):
        p = [v for _, v in t]
        rows = [[p[1][i] - p[0][i] for i in range(4)], [p[2][i] - p[0][i] for i in range(4)]]
        return rank(rows) == 2

    # calibration of the checker
    o = lambda: (Fr(0),) * 4
    e1 = (Fr(1), Fr(0), Fr(0), Fr(0)); e2 = (Fr(0), Fr(1), Fr(0), Fr(0))
    tA = (("o", o()), ("a", e1), ("b", e2))
    tB = (("p", (Fr(1, 4), Fr(1, 4), Fr(-1), Fr(0))), ("q", (Fr(1, 4), Fr(1, 4), Fr(1), Fr(0))), ("r", (Fr(5), Fr(5), Fr(0), Fr(1))))
    tC = (("p", (Fr(1, 4), Fr(1, 4), Fr(-1), Fr(1))), ("q", (Fr(1, 4), Fr(1, 4), Fr(1), Fr(1))), ("r", (Fr(5), Fr(5), Fr(0), Fr(1))))
    tD = (("o", o()), ("a", e1), ("c", (Fr(1, 2), Fr(-1), Fr(0), Fr(0))))
    tE = (("o", o()), ("a", e1), ("c", (Fr(1, 2), Fr(1), Fr(0), Fr(0))))
    P("calib LP: piercing triangle -> improper: %s (expect False) ; lifted copy -> %s (expect True) ; coplanar opposite across shared edge -> %s (expect True) ; coplanar overlapping -> %s (expect False)" %
      (proper(tA, tB), proper(tA, tC), proper(tA, tD), proper(tA, tE)))

    def build(newpt_of_edge, diag):
        # newpt_of_edge: edge -> (label, coord4) ; diag: dict tri-> 0/1 for two-blocked triangles
        out = []
        for t in T:
            P_ = {k: (k, P4(k)) for k in t}
            bl = [e for e in itertools.combinations(t, 2) if e in blocked]
            if not bl:
                out.append(tuple(P_[k] for k in t)); continue
            if len(bl) == 1:
                (x, y) = bl[0]; z = [k for k in t if k not in bl[0]][0]; m = newpt_of_edge[bl[0]]
                out += [(P_[x], m, P_[z]), (m, P_[y], P_[z])]
            elif len(bl) == 2:
                x = (set(bl[0]) & set(bl[1])).pop()
                y = [k for k in bl[0] if k != x][0]; z = [k for k in bl[1] if k != x][0]
                m1 = newpt_of_edge[bl[0]]; m2 = newpt_of_edge[bl[1]]
                out.append((P_[x], m1, m2))
                if diag[t] == 0: out += [(m1, P_[y], P_[z]), (m1, P_[z], m2)]
                else: out += [(m1, P_[y], m2), (m2, P_[y], P_[z])]
            else:
                x, y, z = t
                mxy = newpt_of_edge[(x, y)]; myz = newpt_of_edge[(y, z)]; mxz = newpt_of_edge[(x, z)]
                out += [(P_[x], mxy, mxz), (mxy, P_[y], myz), (mxz, myz, P_[z]), (mxy, myz, mxz)]
        return out

    def embedded(tris):
        if not all(nondeg(t) for t in tris): return False
        for i in range(len(tris)):
            for j in range(i + 1, len(tris)):
                if not proper(tris[i], tris[j]): return False
        return True

    two = [t for t, nb in zip(T, nb_per_tri) if nb == 2]
    diags = [dict(zip(two, d)) for d in itertools.product((0, 1), repeat=len(two))]
    P("C7 triangles with 2 blocked edges: %d -> %d diagonal choices enumerated" % (len(two), len(diags)))
    # baseline: unlifted original T in R^3 (sanity)
    base = [tuple((k, P4(k)) for k in t) for t in T]
    P("C7 sanity: original 14 triangles in x4=0 embedded? %s" % embedded(base))

    # (a)
    faces = [c for c in coll if c != body]
    res_a = {}
    for sg in itertools.product((1, -1), repeat=4):
        sgn = {body: sg[0]}
        for c, s in zip(faces, sg[1:]): sgn[c] = s
        npe = {e: (("C", m, sgn[m]), m + (Fr(sgn[m], 2),)) for e, m in blocked.items()}
        oks = [embedded(build(npe, d)) for d in diags]
        res_a[sg] = (sum(oks), len(oks))
    any_a = [sg for sg, (k, n) in res_a.items() if k > 0]
    all_a = [sg for sg, (k, n) in res_a.items() if k == n]
    P("C7(a) face-centre order: %s" % faces)
    P("C7(a) configs (body,f1,f2,f3) -> #diag choices embedded / total:")
    for sg, (k, n) in sorted(res_a.items()): P("    %s : %d/%d" % (sg, k, n))
    P("C7(a) embedded for SOME diag: %d/16 %s ; for ALL diag: %d/16 %s" % (len(any_a), any_a, len(all_a), all_a))
    # (b)
    bl_edges = sorted(blocked)
    cnt_b_any = 0; cnt_b_all = 0
    for sg in itertools.product((1, -1), repeat=9):
        npe = {e: (("E", e, s), blocked[e] + (Fr(s, 2),)) for e, s in zip(bl_edges, sg)}
        oks = [embedded(build(npe, d)) for d in diags]
        cnt_b_any += any(oks); cnt_b_all += all(oks)
    P("C7(b) embedded for SOME diag: %d/512 ; for ALL diag: %d/512" % (cnt_b_any, cnt_b_all))

    # ---- C7 extended: subdivision readings for triangles with >=2 blocked edges
    def polygon(t, npe):
        x, y, z = t; poly = []
        for a, b in ((x, y), (y, z), (z, x)):
            poly.append((a, P4(a)))
            e = tuple(sorted((a, b)))
            if e in blocked: poly.append(npe[e])
        return poly
    def triangulations(poly):
        n = len(poly)
        if n == 3: return [[tuple(poly)]]
        res = []
        # edge (poly[0], poly[-1]) belongs to triangle (poly[0], poly[k], poly[-1])
        for k in range(1, n - 1):
            L = poly[0:k + 1]; R = poly[k:]
            tl = triangulations(L) if len(L) >= 3 else [[]]
            tr = triangulations(R) if len(R) >= 3 else [[]]
            for a in tl:
                for b in tr:
                    res.append(a + b + [(poly[0], poly[k], poly[-1])])
        return res
    def stellar(t, npe, order):
        tris = [tuple((k, P4(k)) for k in t)]
        for e in order:
            m = npe[e]; new = []
            for tr in tris:
                labs = [v[0] for v in tr]
                if e[0] in labs and e[1] in labs:
                    i0 = labs.index(e[0]); i1 = labs.index(e[1])
                    a = list(tr); a[i1] = m; b = list(tr); b[i0] = m
                    new += [tuple(a), tuple(b)]
                else: new.append(tr)
            tris = new
        return tris
    def canon(tris): return frozenset(frozenset(v[0] for v in tr) for tr in tris)
    def options(t, npe):
        bl = [e for e in itertools.combinations(t, 2) if e in blocked]
        allt = triangulations(polygon(t, npe))
        st = {}
        for order in itertools.permutations(bl):
            s = stellar(t, npe, order); st[canon(s)] = s
        return bl, allt, list(st.values())
    def count_family(npe, fam):
        fixed = []; var = []
        for t in T:
            bl, allt, st = options(t, npe)
            if len(bl) <= 1: fixed += st[0]
            else: var.append(allt if fam == "all" else st)
        if not embedded(fixed): return 0, None
        var2 = [[o for o in opts if embedded(o) and all(proper(a, b) for a in o for b in fixed)] for opts in var]
        tot = 1
        for opts in var: tot *= len(opts)
        var2 = [[(j, o) for j, o in enumerate(opts) if embedded(o) and all(proper(a, b) for a in o for b in fixed)] for opts in var]
        found = []
        def rec(i, chosen, idx):
            if i == len(var2): found.append(tuple(idx)); return
            for j, o in var2[i]:
                if all(proper(a, b) for c in chosen for a in o for b in c):
                    rec(i + 1, chosen + [o], idx + [j])
        rec(0, [], [])
        FOUND[fam][SG[0]] = set(found)
        return len(found), tot
    FOUND = {"stellar": {}, "all": {}}; SG = [None]
    for fam in ("stellar", "all"):
        P("C7(a) family=%s (stellar = edge-by-edge stellar subdivision, any local order; all = every triangulation of the subdivided polygon):" % fam)
        good_any = []; good_all = []
        for sg in itertools.product((1, -1), repeat=4):
            sgn = {body: sg[0]}
            for c, s in zip(faces, sg[1:]): sgn[c] = s
            npe = {e: (("C", m, sgn[m]), m + (Fr(sgn[m], 2),)) for e, m in blocked.items()}
            SG[0] = sg
            cnt, tot = count_family(npe, fam)
            P("    %s : %s/%s" % (sg, cnt, tot))
            if cnt: good_any.append(sg)
            if tot and cnt == tot: good_all.append(sg)
        claimed = {(1, -1, -1, -1), (-1, 1, 1, 1)}
        combos = {}
        for sg_, st_ in FOUND[fam].items():
            for c in st_: combos.setdefault(c, set()).add(sg_)
        hist = {}
        for c, ss in combos.items(): hist[len(ss)] = hist.get(len(ss), 0) + 1
        exact = sum(1 for ss in combos.values() if ss == claimed)
        P("C7(a) family=%s: fixed subdivision rules (combos) by #configs embedded: %s ; rules giving EXACTLY the claimed 2 configs: %d ; rules where claimed 2 subset of passing: %d" %
          (fam, dict(sorted(hist.items())), exact, sum(1 for ss in combos.values() if claimed <= ss)))
        P("C7(a) family=%s: SOME %d/16 %s ; ALL %d/16 %s" % (fam, len(good_any), good_any, len(good_all), good_all))
    # global stellar order (one order on the 9 blocked edges, applied everywhere)
    multi = [t for t in T if sum(1 for e in itertools.combinations(t, 2) if e in blocked) >= 2]
    patterns = set()
    for order in itertools.permutations(sorted(blocked)):
        pos = {e: i for i, e in enumerate(order)}
        patterns.add(tuple(tuple(sorted([e for e in itertools.combinations(t, 2) if e in blocked], key=pos.get)) for t in multi))
    P("C7 global stellar orders induce %d distinct local-order patterns" % len(patterns))
    def count_global(npe):
        ok = 0
        for pat in patterns:
            tris = []
            for t in T:
                if t in multi: tris += stellar(t, npe, pat[multi.index(t)])
                else: tris += stellar(t, npe, [e for e in itertools.combinations(t, 2) if e in blocked])
            ok += embedded(tris)
        return ok, len(patterns)
    ga = []
    for sg in itertools.product((1, -1), repeat=4):
        sgn = {body: sg[0]}
        for c, s in zip(faces, sg[1:]): sgn[c] = s
        npe = {e: (("C", m, sgn[m]), m + (Fr(sgn[m], 2),)) for e, m in blocked.items()}
        k, n = count_global(npe)
        ga.append((sg, k, n))
    P("C7(a) global stellar order: per config (#induced local patterns embedded / #patterns): %s" % [(sg, k, n) for sg, k, n in ga])
    P("C7(a) global stellar: SOME %d/16 %s ; ALL %d/16" % (sum(1 for _, k, n in ga if k), [sg for sg, k, n in ga if k], sum(1 for _, k, n in ga if k == n)))


    # ---- C8
    P("== C8 ==")
    eps, _ = fund_class(T)
    coef = dict(zip(T, eps))
    gens = {"m": tuple((-k) % 7 for k in range(7)), "phi": tuple((2 * k) % 7 for k in range(7)), "s": tuple((k + 1) % 7 for k in range(7))}
    # check these are the field maps on F8^* (exponent labels)
    P("C8 calib: m(beta^1)=beta^%d (expect 6), phi(beta^3)=beta^%d (expect 6), s(beta^6)=beta^%d (expect 0)" % (gens["m"][1], gens["phi"][3], gens["s"][6]))
    idp = tuple(range(7))
    grp = {idp}; frontier = [idp]
    comp = lambda p, q: tuple(p[q[i]] for i in range(7))
    while frontier:
        nf = []
        for g in frontier:
            for h_ in gens.values():
                x = comp(h_, g)
                if x not in grp: grp.add(x); nf.append(x)
        frontier = nf
    P("C8 group order = %d" % len(grp))
    signs = []; preserves = True
    for g in grp:
        ratios = set()
        for t in T:
            im_ = [g[k] for k in t]
            st = tuple(sorted(im_))
            if st not in coef: preserves = False; break
            perm = [st.index(x) for x in im_]
            par = sum(1 for i in range(3) for j in range(i + 1, 3) if perm[i] > perm[j]) % 2
            ratios.add(coef[t] * (-1) ** par * coef[st])
        if not preserves: break
        assert len(ratios) == 1
        signs.append(ratios.pop())
    P("C8 all elements preserve T: %s ; sign distribution: +1:%d -1:%d" % (preserves, signs.count(1), signs.count(-1)))
    # calibration: a single transposition-like reflection k->-k as a map of the Z/7 polygon
    return res_a, any_a, all_a, cnt_b_any, cnt_b_all, len(grp), signs

PRE57 = ['C7(b) embedded for SOME diag: 0/512 ; for ALL diag: 0/512', 'C7(a) family=stellar (stellar = edge-by-edge stellar subdivision, any local order; all = every triangulation of the subdivided polygon):', '    (1, 1, 1, 1) : 0/192', '    (1, 1, 1, -1) : 4/192', '    (1, 1, -1, 1) : 4/192', '    (1, 1, -1, -1) : 16/192', '    (1, -1, 1, 1) : 4/192', '    (1, -1, 1, -1) : 16/192', '    (1, -1, -1, 1) : 16/192', '    (1, -1, -1, -1) : 48/192', '    (-1, 1, 1, 1) : 48/192', '    (-1, 1, 1, -1) : 16/192', '    (-1, 1, -1, 1) : 16/192', '    (-1, 1, -1, -1) : 4/192', '    (-1, -1, 1, 1) : 16/192', '    (-1, -1, 1, -1) : 4/192', '    (-1, -1, -1, 1) : 4/192', '    (-1, -1, -1, -1) : 0/192', 'C7(a) family=stellar: SOME 14/16 [(1, 1, 1, -1), (1, 1, -1, 1), (1, 1, -1, -1), (1, -1, 1, 1), (1, -1, 1, -1), (1, -1, -1, 1), (1, -1, -1, -1), (-1, 1, 1, 1), (-1, 1, 1, -1), (-1, 1, -1, 1), (-1, 1, -1, -1), (-1, -1, 1, 1), (-1, -1, 1, -1), (-1, -1, -1, 1)] ; ALL 0/16 []', 'C7(a) family=all (stellar = edge-by-edge stellar subdivision, any local order; all = every triangulation of the subdivided polygon):', '    (1, 1, 1, 1) : 110/218750', '    (1, 1, 1, -1) : 440/218750', '    (1, 1, -1, 1) : 440/218750', '    (1, 1, -1, -1) : 1037/218750', '    (1, -1, 1, 1) : 440/218750', '    (1, -1, 1, -1) : 1037/218750', '    (1, -1, -1, 1) : 1037/218750', '    (1, -1, -1, -1) : 2006/218750', '    (-1, 1, 1, 1) : 2006/218750', '    (-1, 1, 1, -1) : 1037/218750', '    (-1, 1, -1, 1) : 1037/218750', '    (-1, 1, -1, -1) : 440/218750', '    (-1, -1, 1, 1) : 1037/218750', '    (-1, -1, 1, -1) : 440/218750', '    (-1, -1, -1, 1) : 440/218750', '    (-1, -1, -1, -1) : 110/218750', 'C7(a) family=all: SOME 16/16 [(1, 1, 1, 1), (1, 1, 1, -1), (1, 1, -1, 1), (1, 1, -1, -1), (1, -1, 1, 1), (1, -1, 1, -1), (1, -1, -1, 1), (1, -1, -1, -1), (-1, 1, 1, 1), (-1, 1, 1, -1), (-1, 1, -1, 1), (-1, 1, -1, -1), (-1, -1, 1, 1), (-1, -1, 1, -1), (-1, -1, -1, 1), (-1, -1, -1, -1)] ; ALL 0/16 []', 'C7 global stellar orders induce 384 distinct local-order patterns', 'C7(a) global stellar order: per config (#induced local patterns embedded / #patterns): [((1, 1, 1, 1), 0, 384), ((1, 1, 1, -1), 8, 384), ((1, 1, -1, 1), 8, 384), ((1, 1, -1, -1), 32, 384), ((1, -1, 1, 1), 8, 384), ((1, -1, 1, -1), 32, 384), ((1, -1, -1, 1), 32, 384), ((1, -1, -1, -1), 96, 384), ((-1, 1, 1, 1), 96, 384), ((-1, 1, 1, -1), 32, 384), ((-1, 1, -1, 1), 32, 384), ((-1, 1, -1, -1), 8, 384), ((-1, -1, 1, 1), 32, 384), ((-1, -1, 1, -1), 8, 384), ((-1, -1, -1, 1), 8, 384), ((-1, -1, -1, -1), 0, 384)]', 'C7(a) global stellar: SOME 14/16 [(1, 1, 1, -1), (1, 1, -1, 1), (1, 1, -1, -1), (1, -1, 1, 1), (1, -1, 1, -1), (1, -1, -1, 1), (1, -1, -1, -1), (-1, 1, 1, 1), (-1, 1, 1, -1), (-1, 1, -1, 1), (-1, 1, -1, -1), (-1, -1, 1, 1), (-1, -1, 1, -1), (-1, -1, -1, 1)] ; ALL 0/16', '== C8 ==', 'C8 calib: m(beta^1)=beta^6 (expect 6), phi(beta^3)=beta^6 (expect 6), s(beta^6)=beta^0 (expect 0)', 'C8 group order = 42', 'C8 all elements preserve T: True ; sign distribution: +1:42 -1:0']
PRE64 = ['C7(a) family=stellar: fixed subdivision rules (combos) by #configs embedded: {2: 12, 4: 24, 8: 12} ; rules giving EXACTLY the claimed 2 configs: 12 ; rules where claimed 2 subset of passing: 48', 'C7(a) family=all: fixed subdivision rules (combos) by #configs embedded: {2: 2041, 4: 1624, 6: 54, 8: 264, 10: 8} ; rules giving EXACTLY the claimed 2 configs: 659 ; rules where claimed 2 subset of passing: 2006']

if __name__ == "__main__":
    C7_C8()
    with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")
    lines = [x.rstrip() for l in OUT for x in l.split("\n") if x.strip()]
    fails = [w[:90] for w in PRE57 + PRE64 if w not in lines]
    k = lines.index(PRE57[0]) if PRE57[0] in lines else 0
    seq = [x for x in lines[k:] if "fixed subdivision rules" not in x]
    if seq != PRE57: fails.append("sequence from C7(b) != line57 baseline")
    if fails:
        print("ASSERT FAIL", fails); raise SystemExit("FAIL: pre-registered values not reproduced")
    print("ASSERT PASS: %d + %d pre-registered lines reproduced" % (len(PRE57), len(PRE64)))
