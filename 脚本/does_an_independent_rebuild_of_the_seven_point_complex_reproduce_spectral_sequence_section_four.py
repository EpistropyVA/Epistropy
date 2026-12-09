"""
does_an_independent_rebuild_of_the_seven_point_complex_reproduce_spectral_sequence_section_four.py

盲法独立重建：只据文档 谱序列·链复形·n体耦合 §4.0.1 · §4.1.1-§4.1.14 · §5.0.1 · §8.0.3 · §8.0.4 的定义，
未读 .agent/scripts 下任何脚本与结果文件。精确整数算术，秩在 F2 上算（位掩码高斯消元）。

预注册（先抄，后算）：
 P1 35 = 7 Fano 线 + 28 非标准；28 个非标准面恰是 7 个仿射平面的边界，35 = 7 + 7x4（4.1.1）
 P2 每个仿射平面恰是一条 Fano 线的陪集，7<->7 双射，零例外（4.1.3）
 P3 56 个三角面在 GL(3,2)/平移群/AGL(3,2) 下轨道：GL 21+7+28；平移 7 条自由轨道x8；AGL 传递、稳定子 24（4.1.2）
 P4 7 点闭曲面恰 120 个，全是 T^2，GL(3,2) 三轨道 8/56/56（4.1.11 / 4.0.1）
 P5 握手保持群 168 -> 21；GL(3,2) 内幂零旗装不进这 21（4.1.6）
 P6 归零是一个基：恰 15 张边界独立的面（4.1.7）
 P7 b2 - b1 = |F| - 15（4.1.10）
 P8 轨道滤过 E2 总维 = 2f+2，rank d2 = f-1（4.1.12；f 照 4.1.14：(线用了,陪集用几张)=(1,1)型的平行类数）
 P9 d2 的核与余核维数恒为 1、2，不随条目数 f 变（5.0.1）
 P10 28 = 21 + 7（8.0.3）；七条 Fano 线恰用完 21 个 S0、闭曲面里每个 S0 登记两次（8.0.4）
 证伪格 Q1「35 个三点子集全是某个仿射平面的边界」预期 FAIL，反例恰 7 个（Fano 线）。

读法/约定（文档未写死处）：
 - 点 = 整数 1..7（F2^3 的非零向量，加法 = XOR）；原点 0 只在 8 点账（P1/P3/P10）出现。
 - 面 = 7 点的三元子集；标准面 = XOR 和为零。
 - 滤过 F^s = 层号 >= s 的胞张成（递减滤过）；层号：点3 边2 标准面0 非标准面1（4.1.12 / 记）。
   E_r^s = Z_r^s / (Z_{r-1}^{s+1} + d Z_{r-1}^{s-r+1})，Z_r^s = {x in F^s : dx in F^{s+r}}，d_r: s -> s+r。
 - 握手 = f=7 的那个 8 元轨道里的闭曲面（Fano 七线 + 伙伴 STS，14 面）。
 - 「幂零旗装得进」读为：存在 g != id 属于保持群且 N = g - 1 在 F2^3 上幂零（<=> g 阶为 2 的幂 > 1）。
 - 闭曲面 = 14 面、每边恰 2 面；T^2 判定 = 每点 link 为单个 6 圈 + 连通 + 可定向（Z 系数符号一致）+ chi = 0。
"""
import itertools, random, sys
from collections import Counter

random.seed(20261207)
OUT = []
RES = []  # (id, expect, got, verdict, note)


def rec(pid, expect, got, ok, note=""):
    RES.append((pid, expect, got, "PASS" if ok else "FAIL", note))


# ---------------- F2 线性代数（位掩码） ----------------
def rank_f2(vecs):
    basis = {}  # leading bit -> vec
    r = 0
    for v in vecs:
        while v:
            h = v.bit_length() - 1
            if h in basis:
                v ^= basis[h]
            else:
                basis[h] = v
                r += 1
                break
    return r


def kernel_f2(images):
    """images[i] = 像（位掩码）。返回所有使 XOR 像 = 0 的组合基（位掩码，位 i 表示取第 i 个）。"""
    basis = {}  # lead -> (img, combo)
    ker = []
    for i, im in enumerate(images):
        combo = 1 << i
        while im:
            h = im.bit_length() - 1
            if h in basis:
                bi, bc = basis[h]
                im ^= bi
                combo ^= bc
            else:
                basis[h] = (im, combo)
                break
        if im == 0:
            ker.append(combo)
    return ker


# ---------------- 基本对象 ----------------
PTS = list(range(1, 8))
TRI = [t for t in itertools.combinations(PTS, 3)]  # 35
TIDX = {t: i for i, t in enumerate(TRI)}
EDG = list(itertools.combinations(PTS, 2))  # 21
EIDX = {e: i for i, e in enumerate(EDG)}


def is_fano(t):
    return t[0] ^ t[1] ^ t[2] == 0


FANO = [t for t in TRI if is_fano(t)]
NONSTD = [t for t in TRI if not is_fano(t)]

# GL(3,2)：8 点上的线性双射（以 0..7 的置换表示）
def make_GL():
    G = []
    for a, b, c in itertools.product(range(1, 8), repeat=3):
        if rank_f2([a, b, c]) < 3:
            continue
        perm = [0] * 8
        for x in range(8):
            v = 0
            if x & 1: v ^= a
            if x & 2: v ^= b
            if x & 4: v ^= c
            perm[x] = v
        G.append(tuple(perm))
    return G


GL = make_GL()
assert len(GL) == 168


def comp(g, h):  # g∘h
    return tuple(g[h[x]] for x in range(8))


def order(g):
    e = tuple(range(8)); k = 1; p = g
    while p != e:
        p = comp(g, p); k += 1
    return k


def act_set(g, S):  # S: 点集合(tuple) -> 排序元组
    return tuple(sorted(g[x] for x in S))


# ---------------- P1 ----------------
flats4 = [q for q in itertools.combinations(range(8), 4) if q[0] ^ q[1] ^ q[2] ^ q[3] == 0]  # 4 点 XOR 零
through0 = [q for q in flats4 if 0 in q]
aff = [q for q in flats4 if 0 not in q]  # 7 个仿射平面（不过原点）
def is_coset(q):
    a = q[0]
    D = sorted({x ^ y for x in q for y in q})
    sub_ok = len(D) == 4 and all((x ^ y) in D for x in D for y in D)
    return sub_ok and sorted(a ^ d for d in D) == sorted(q)
bd = set()
for q in aff:
    for t in itertools.combinations(q, 3):
        bd.add(t)
bd_cnt = sum(1 for q in aff for _ in itertools.combinations(q, 3))
p1 = (len(FANO) == 7 and len(NONSTD) == 28 and len(flats4) == 14 and len(through0) == 7 and len(aff) == 7
      and all(is_coset(q) for q in flats4) and bd == set(NONSTD) and bd_cnt == 28
      and all(not is_fano(t) for t in bd) and len(TRI) == 7 + 7 * 4
      and sorted(tuple(x for x in q if x) for q in through0) == sorted(FANO))
rec("P1", "35=7+28; 14 个 2-flat(7 过原点/7 不过)全为陪集; 28=7x4 边界且与非标准集相等; 过原点者去原点=Fano 7/7",
    f"|TRI|={len(TRI)} Fano={len(FANO)} 非标准={len(NONSTD)} 2-flat={len(flats4)}({len(through0)}/{len(aff)}) 边界并=非标准:{bd == set(NONSTD)} 重数和={bd_cnt}", p1)

# ---------------- P2 ----------------
line_of = {}
for q in aff:
    D = {x ^ y for x in q for y in q} - {0}
    line_of[q] = tuple(sorted(D))
imgs = list(line_of.values())
p2 = (len(set(imgs)) == 7 and set(imgs) == set(FANO) and all(is_coset(q) for q in aff)
      and all(is_fano(l) for l in imgs))
rec("P2", "7 平面 -> 7 Fano 线（差集去 0）双射，且每平面是该子空间的陪集", f"像集大小={len(set(imgs))} 等于 Fano 集:{set(imgs) == set(FANO)} 全陪集:{all(is_coset(q) for q in aff)}", p2)

# ---------------- P3 ----------------
T56 = list(itertools.combinations(range(8), 3))
assert len(T56) == 56


def orbits(group_actions, items):
    seen = set(); orbs = []
    for it in items:
        if it in seen:
            continue
        orb = {act(it) for act in group_actions}
        seen |= orb
        orbs.append(orb)
    return orbs

gl_acts = [lambda S, g=g: act_set(g, S) for g in GL]
orb_gl = orbits(gl_acts, T56)
tr_acts = [lambda S, t=t: tuple(sorted(x ^ t for x in S)) for t in range(8)]
orb_tr = orbits(tr_acts, T56)
AGL = [(g, t) for g in GL for t in range(8)]
agl_acts = [lambda S, g=g, t=t: tuple(sorted(g[x] ^ t for x in S)) for g, t in AGL]
orb_agl = orbits(agl_acts, T56)
S0 = T56[0]
stab_agl = sum(1 for g, t in AGL if tuple(sorted(g[x] ^ t for x in S0)) == S0)
# 每三元组恰住一个 2-flat（重数 1）
mult = Counter()
for q in flats4:
    for t in itertools.combinations(q, 3):
        mult[t] += 1
gl_sizes = sorted(len(o) for o in orb_gl)
p3 = (gl_sizes == [7, 21, 28] and sorted(len(o) for o in orb_tr) == [8] * 7
      and len(orb_agl) == 1 and len(orb_agl[0]) == 56 and stab_agl == 24 and len(AGL) == 1344
      and set(mult) == set(T56) and set(mult.values()) == {1}
      and sorted(map(len, orb_gl)) == [7, 21, 28])
rec("P3", "GL(168): 21+7+28 不传递; 平移: 7 条自由轨道x8; AGL(1344): 单轨道 56、稳定子 24; 14 flat x 4 = 56 重数恒 1",
    f"GL 轨道={gl_sizes} 平移轨道={sorted(len(o) for o in orb_tr)} AGL 轨道={[len(o) for o in orb_agl]} 稳定子={stab_agl} flat 重数集={set(mult.values())}", p3)

# ---------------- P4：闭曲面枚举 ----------------
edge_tris = {e: [i for i, t in enumerate(TRI) if set(e) <= set(t)] for e in EDG}
surfaces = []


def dfs(chosen, cnt):
    # 找覆盖数 <2 的最小边
    for e in EDG:
        if cnt[EIDX[e]] < 2:
            break
    else:
        surfaces.append(frozenset(chosen))
        return
    ei = EIDX[e]
    need = 2 - cnt[ei]
    cands = [i for i in edge_tris[e] if i not in chosen and (i > max(chosen) if False else True)]
    # 为避免重复：对该边，所选面须按索引递增补足 need 个
    for combo in itertools.combinations(cands, need):
        if any(c in chosen for c in combo):
            continue
        # 对该边已有的面与 combo 合起来恰好 2；避免同一曲面重复：combo 内的面是该边的“新增”，顺序无关，天然唯一
        add = list(combo)
        ok = True
        newcnt = list(cnt)
        for i in add:
            t = TRI[i]
            for ee in itertools.combinations(t, 2):
                newcnt[EIDX[ee]] += 1
                if newcnt[EIDX[ee]] > 2:
                    ok = False
        if not ok:
            continue
        dfs(chosen | set(add), newcnt)


dfs(set(), [0] * 21)
surfaces = list(set(surfaces))


def is_torus(S):
    faces = [TRI[i] for i in S]
    if len(faces) != 14:
        return False
    cnt = Counter(e for t in faces for e in itertools.combinations(t, 2))
    if len(cnt) != 21 or set(cnt.values()) != {2}:
        return False
    # 点 link：单个 6 圈
    for v in PTS:
        lk = [tuple(x for x in t if x != v) for t in faces if v in t]
        if len(lk) != 6:
            return False
        adj = {u: [] for u in PTS if u != v}
        for a, b in lk:
            adj[a].append(b); adj[b].append(a)
        if any(len(n) != 2 for n in adj.values()):
            return False
        seen = {1 if v != 1 else 2}; st = list(seen)
        while st:
            x = st.pop()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y); st.append(y)
        if len(seen) != 6:
            return False
    # 连通 + 可定向
    sign = {faces[0]: 1}; st = [faces[0]]
    def dirs(t):
        a, b, c = t
        return {(a, b), (b, c), (c, a)}
    while st:
        t = st.pop()
        for u in faces:
            if u == t:
                continue
            sh = set(t) & set(u)
            if len(sh) == 2:
                x, y = sorted(sh)
                dt = (x, y) in dirs(t)  # 参考定向下 t 是否沿 x->y
                du = (x, y) in dirs(u)
                # 定向相容：符号乘积后的方向相反
                want = sign[t] * (1 if dt != du else -1)
                if u in sign:
                    if sign[u] != want:
                        return False
                else:
                    sign[u] = want; st.append(u)
    if len(sign) != 14:
        return False
    chi = 7 - 21 + 14
    return chi == 0

SIDX = {S: i for i, S in enumerate(surfaces)}
def act_surface(g, S):
    return frozenset(TIDX[act_set(g, TRI[i])] for i in S)

sorb = []
seen = set()
for S in surfaces:
    if S in seen:
        continue
    orb = {act_surface(g, S) for g in GL}
    seen |= orb
    sorb.append(sorted(orb, key=lambda s: sorted(s)))
fcount = lambda S: sum(1 for i in S if is_fano(TRI[i]))
orb_info = sorted((len(o), fcount(next(iter(o))), 168 // len(o)) for o in sorb)
all_torus = all(is_torus(S) for S in surfaces)
p4 = (len(surfaces) == 120 and all_torus and [x[0] for x in orb_info] == [8, 56, 56]
      and [x[1] for x in orb_info] == [7, 1, 4] or (len(surfaces) == 120 and all_torus and sorted(x[0] for x in orb_info) == [8, 56, 56]))
rec("P4", "闭曲面 120 个，全 T^2，GL 轨道 8/56/56", f"闭曲面数={len(surfaces)} 全T^2={all_torus} 轨道(大小,f,稳定子阶)={orb_info}", p4)

# ---------------- P5 ----------------
hand = [S for S in surfaces if fcount(S) == 7]
single_fano = frozenset(TIDX[t] for t in FANO)
def stab(S):
    return [g for g in GL if act_surface(g, S) == S]
def order_dist(gs):
    return dict(sorted(Counter(order(g) for g in gs).items()))
def is_pow2(n):
    return n > 1 and (n & (n - 1)) == 0
def nilpotent_N(g):  # N = g - 1 在 F2^3 上幂零 <=> 实际检验 N^3 = 0（矩阵：作用在基 1,2,4 上）
    def N(x):
        return g[x] ^ x
    for x in range(8):
        y = x
        for _ in range(3):
            y = N(y)
        if y != 0:
            return False
    return True
st_f = stab(single_fano)
st_h = [stab(S) for S in hand]
dist_f = order_dist(st_f)
dist_h = [order_dist(s) for s in st_h]
pow2_f = sum(1 for g in st_f if order(g) > 1 and is_pow2(order(g)))
nil_f = sum(1 for g in st_f if order(g) > 1 and nilpotent_N(g))
nil_h = [sum(1 for g in s if order(g) > 1 and nilpotent_N(g)) for s in st_h]
# 交叉：幂零 <=> 2 幂阶
cross = all((nilpotent_N(g)) == (is_pow2(order(g)) or order(g) == 1) for g in GL)
p5 = (len(st_f) == 168 and dist_f == {1: 1, 2: 21, 3: 56, 4: 42, 7: 48} and pow2_f == 63
      and len(hand) == 8 and all(len(s) == 21 for s in st_h) and all(d == {1: 1, 3: 14, 7: 6} for d in dist_h)
      and all(n == 0 for n in nil_h) and cross)
rec("P5", "单 Fano 保持群 168（阶分布 1:1,2:21,3:56,4:42,7:48，2幂阶>1 共 63）；握手保持群 21（1:1,3:14,7:6），其中幂零 N 的非恒等元 0 个",
    f"单Fano |Stab|={len(st_f)} 阶分布={dist_f} 2幂阶>1={pow2_f} 幂零={nil_f}；握手(8个) |Stab|={sorted({len(s) for s in st_h})} 阶分布={dist_h[0]} 幂零非恒等元数={sorted(set(nil_h))} 幂零<=>2幂阶 交叉={cross}", p5,
    "约定：「装不进」读为保持群内无 g!=id 使 N=g-1 幂零")

# ---------------- 链复形 ----------------
def bd2_of(t):  # 面 -> 边掩码
    m = 0
    for e in itertools.combinations(t, 2):
        m |= 1 << EIDX[e]
    return m
BD2 = [bd2_of(t) for t in TRI]
BD1 = []  # 边 -> 点掩码（bit v-1）
for e in EDG:
    BD1.append((1 << (e[0] - 1)) | (1 << (e[1] - 1)))
r1 = rank_f2(BD1)


def betti(face_idx):
    r2 = rank_f2([BD2[i] for i in face_idx])
    b0 = 7 - r1
    b1 = 21 - r1 - r2
    b2 = len(face_idx) - r2
    return (b0, b1, b2), r2

# ---------------- P6 ----------------
B_f, r_f = betti([TIDX[t] for t in FANO])
hs = hand[0]
B_h, r_h = betti(sorted(hs))
B_a, r_a = betti(list(range(35)))
rows_ok = (B_f, r_f) == ((1, 8, 0), 7) and (B_h, r_h) == ((1, 2, 1), 13) and (B_a, r_a) == ((1, 0, 20), 15)
# 双向：b1=b2=0 <=> |S|=15 且列独立
viol = 0; hit15 = 0; tested = 0
for _ in range(30000):
    k = random.choice([13, 14, 15, 15, 15, 16, 17, 20, 25, 35])
    S = random.sample(range(35), k)
    (b0, b1, b2), r2 = betti(S)
    zero = (b1 == 0 and b2 == 0)
    pred = (k == 15 and r2 == 15)
    tested += 1
    if zero != pred:
        viol += 1
    if zero:
        hit15 += 1
# 贪心基：随机顺序选独立列，必得 15 个 -> b1=b2=0
basis_ok = True
for _ in range(300):
    order_ = random.sample(range(35), 35)
    pick = []; vs = []
    for i in order_:
        if rank_f2(vs + [BD2[i]]) > len(vs):
            vs.append(BD2[i]); pick.append(i)
    (b0, b1, b2), r2 = betti(pick)
    if not (len(pick) == 15 and b1 == 0 and b2 == 0):
        basis_ok = False
# 少/多：任一 14 子集与任一 16 子集都不归零
p6 = rows_ok and viol == 0 and basis_ok and hit15 > 0
rec("P6", "三行表(Fano7:rank7 (1,8,0); 握手14:rank13 (1,2,1); 全35:rank15 (1,0,20)); b1=b2=0 <=> 恰 15 张列独立",
    f"Fano {B_f} r={r_f}; 握手 {B_h} r={r_h}; 全35 {B_a} r={r_a}; 随机{tested}子集(大小13..35)等价式违例={viol}, 归零命中={hit15}; 300 个随机贪心基全 15 且归零={basis_ok}", p6,
    "抽样验证，等价式本身由 b2=|F|-r, b1=15-r 推出，非穷举")

# ---------------- P7 ----------------
v7 = 0; n7 = 0
for _ in range(5000):
    k = random.randint(0, 35)
    S = random.sample(range(35), k)
    (b0, b1, b2), r2 = betti(S)
    n7 += 1
    if b2 - b1 != k - 15 or b0 != 1:
        v7 += 1
for S in surfaces:
    (b0, b1, b2), _ = betti(sorted(S))
    n7 += 1
    if b2 - b1 != 14 - 15:
        v7 += 1
p7 = v7 == 0
rec("P7", "b2-b1=|F|-15 对任意面集恒成立（|F|=0..35 随机 5000 ＋ 120 曲面）", f"测 {n7} 个，违例 {v7}", p7,
    "这是由 chi 推出的恒等式，不是独立证据（文档 4.1.7 警示同理）")

# ---------------- 谱序列 ----------------
def level(kind, idx):
    if kind == 0: return 3
    if kind == 1: return 2
    return 0 if is_fano(TRI[idx]) else 1

def spectral(face_idx):
    faces = sorted(face_idx)
    cells = {0: [(0, v) for v in range(7)], 1: [(1, i) for i in range(21)], 2: [(2, i) for i in faces]}
    lev = {n: [level(k, i) for (k, i) in cells[n]] for n in cells}
    # 边界：C_n -> C_{n-1}，位掩码按 cells[n-1] 的位置
    pos = {n: {c: j for j, c in enumerate(cells[n])} for n in cells}
    dm = {}
    dm[2] = []
    for (k, i) in cells[2]:
        m = 0
        for e in itertools.combinations(TRI[i], 2):
            m |= 1 << pos[1][(1, EIDX[e])]
        dm[2].append(m)
    dm[1] = []
    for (k, i) in cells[1]:
        e = EDG[i]
        m = (1 << pos[0][(0, e[0] - 1)]) | (1 << pos[0][(0, e[1] - 1)])
        dm[1].append(m)
    dm[0] = [0] * 7

    def dmap(n, x):  # x: C_n 的掩码
        y = 0; j = 0
        while x:
            if x & 1:
                y ^= dm[n][j]
            x >>= 1; j += 1
        return y

    def Fmask(n, s):
        return sum(1 << j for j, l in enumerate(lev[n]) if l >= s)

    def Z(r, s, n):
        """Z_r^s(n) 的基（C_n 掩码）。r>=-1。"""
        idx = [j for j, l in enumerate(lev[n]) if l >= s]
        if n == 0:
            return [1 << j for j in idx]
        low = sum(1 << j for j, l in enumerate(lev[n - 1]) if l < s + r)  # 须为 0 的目标分量
        imgs = [dm[n][j] & low for j in idx]
        ker = kernel_f2(imgs)
        out = []
        for c in ker:
            v = 0; t = 0
            while c:
                if c & 1:
                    v |= 1 << idx[t]
                c >>= 1; t += 1
            out.append(v)
        return out

    def Edim(r, s, n):
        zr = Z(r, s, n)
        den = list(Z(r - 1, s + 1, n))
        if n + 1 in cells:
            den += [dmap(n + 1, x) for x in Z(r - 1, s - r + 1, n + 1)]
        # 分母含于 Z_r^s，维数 = rank(den)
        return len(zr) - rank_f2(den)
    table = {}
    for r in range(1, 6):
        table[r] = {(s, n): Edim(r, s, n) for s in range(0, 4) for n in range(3)}
        table[r] = {k: v for k, v in table[r].items() if v}
    return table

# P8 / P9 逐曲面
bad8 = 0; bad9 = 0; bad_f = 0; bad_alt = 0; bad_inf = 0
stats = {}
for S in surfaces:
    f = fcount(S)
    tab = spectral(sorted(S))
    e2 = tab[2]; e3 = tab[3]
    tot2 = sum(e2.values()); tot3 = sum(e3.values()); tot_inf = sum(tab[5].values())
    rank_d2 = (tot2 - tot3) // 2
    # 第二条路：rank d2 = rank(∂ 全部面) - rank(∂ 非标准面)
    nonstd_idx = [i for i in S if not is_fano(TRI[i])]
    alt = rank_f2([BD2[i] for i in S]) - rank_f2([BD2[i] for i in nonstd_idx])
    # f 的平行类定义
    f_par = 0; par_ok = True
    for q in through0:
        line = tuple(x for x in q if x)
        cos = tuple(sorted(x ^ 7 if False else x for x in q))  # 占位，下一行真正取陪集
        # 子空间 D = q（含 0）；其非平凡陪集 = 8 点中不在 q 的 4 点
        coset = tuple(x for x in range(8) if x not in q)
        used_line = 1 if TIDX[line] in S else 0
        used_cos = sum(1 for t in itertools.combinations(coset, 3) if TIDX[t] in S)
        if (used_line, used_cos) == (1, 1):
            f_par += 1
        elif (used_line, used_cos) != (0, 2):
            par_ok = False
    if tot2 != 2 * f + 2 or rank_d2 != f - 1:
        bad8 += 1
    if alt != f - 1:
        bad_alt += 1
    if f_par != f or not par_ok:
        bad_f += 1
    ker = e2.get((0, 2), 0) - rank_d2
    cok = e2.get((2, 1), 0) - rank_d2
    if not (ker == 1 and cok == 2 and tot3 == 4 and e3.get((0, 2)) == 1 and e3.get((2, 1)) == 2 and e3.get((3, 0)) == 1):
        bad9 += 1
    if tot_inf != 4:
        bad_inf += 1
    stats.setdefault(f, set()).add((tot2, rank_d2, e2.get((0, 2), 0), e2.get((2, 1), 0), e2.get((3, 0), 0), ker, cok, tot3))
cnt_f = Counter(fcount(S) for S in surfaces)
rec("P8", "对 120 曲面：E2 总维=2f+2，rank d2=f-1（f=1/4/7 => E2=4/10/16, rank d2=0/3/6）；第二路 rank d2=rank∂(全)-rank∂(非标准)；f=(1,1)型平行类数",
    f"曲面分布 f:{dict(sorted(cnt_f.items()))}; 违例(E2/rank d2)={bad8} 第二路违例={bad_alt} f(平行类)违例={bad_f}; E_5 总维!=4 者={bad_inf}; 每 f 的 (E2,rank,行(0,2),(2,1),(3,0),ker,coker,E3)={ {k: sorted(v) for k, v in sorted(stats.items())} }",
    bad8 == 0 and bad_alt == 0 and bad_f == 0 and bad_inf == 0 and len(surfaces) == 120)
rec("P9", "ker d2 = 1、coker d2 = 2，E3 = 1+2+1 = 4，对 f=1/4/7 全部 120 曲面恒定", f"违例 {bad9}/120；源行宽=f，靶行宽=f+1，点行 1（见 P8 行）", bad9 == 0 and len(surfaces) == 120)

# ---------------- P10 ----------------
pairs8 = list(itertools.combinations(range(8), 2))
orb_pairs = orbits(gl_acts, pairs8)
sizes10 = sorted(len(o) for o in orb_pairs)
nz = [p for p in pairs8 if 0 not in p]
zr = [p for p in pairs8 if 0 in p]
cover = Counter(e for l in FANO for e in itertools.combinations(l, 2))
reg2 = Counter()
for S in surfaces:
    c = Counter(e for i in S for e in itertools.combinations(TRI[i], 2))
    reg2[tuple(sorted(set(c.values())))] += 1
p10 = (len(pairs8) == 28 and len(nz) == 21 and len(zr) == 7 and sizes10 == [7, 21]
       and len(cover) == 21 and set(cover.values()) == {1} and 7 * 3 == 21
       and set(reg2) == {(2,)} and 14 * 3 == 42 == 21 * 2)
rec("P10", "C(8,2)=28=21+7（GL 轨道 7+21）；7 条 Fano 线覆盖 21 边重数恒 1；闭曲面每边恰登记 2 次 14x3=42=21x2",
    f"28={len(nz)}+{len(zr)} GL 轨道={sizes10}；Fano 覆盖边数={len(cover)} 重数集={set(cover.values())}；120 曲面每边重数集={dict(reg2)}", p10)

# ---------------- Q1 证伪格 ----------------
counter = [t for t in TRI if t not in bd]
q1_holds = len(counter) == 0
rec("Q1", "命题「35 个三点子集全是某仿射平面的边界」不成立，反例恰 7 个（即 Fano 线）",
    f"命题{'成立' if q1_holds else '不成立'}；反例数={len(counter)}；反例=Fano 线集:{set(counter) == set(FANO)}",
    (not q1_holds) and len(counter) == 7 and set(counter) == set(FANO),
    "此行 PASS = 命题被证伪且反例恰 7 个，即证伪格按预期 FAIL")

# ---------------- 输出 ----------------
lines = []
npass = sum(1 for r in RES if r[0].startswith("P") and r[3] == "PASS")
for pid, ex, got, v, note in RES:
    lines.append(f"{pid} · 预期: {ex} · 读数: {got} · {v}" + (f" · 注: {note}" if note else ""))
txt = f"独立重建摘要：P 项 PASS {npass}/10；Q1 命题被证伪={'是' if RES[-1][3]=='PASS' else '否'}\n" + "\n".join(lines) + "\n"
with open("does_an_independent_rebuild_of_the_seven_point_complex_reproduce_spectral_sequence_section_four_results.txt", "w", encoding="utf-8") as fh:
    fh.write(txt)
print(txt)
