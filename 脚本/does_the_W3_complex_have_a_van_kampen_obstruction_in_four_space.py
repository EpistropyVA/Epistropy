# -*- coding: utf-8 -*-
"""
does_the_W3_complex_have_a_van_kampen_obstruction_in_four_space.py

算什么：W^3_8 复形 K（V=14,E=72,F=88；build_W3() 逐字取自
is_every_vertex_link_of_the_W3_complex_planar.py，后者从
why_the_rigid_shell_cannot_close_orbit_reading.py exec 片段）在 R^4 中的
van Kampen 障碍，mod 2 与 Z 两级；障碍非零时给一个包含极小的见证子复形。

标准构造：
  1. 一般位置线性映射 f: K -> R^4（顶点放矩曲线 t -> (t,t^2,t^3,t^4)，t 取互异整数），
     对每个顶点不交的三角形无序对 {s,t}，整数精确解 4x4 方程求 f(s)∩f(t)：
     交点数 mod 2，及带号交数 sign det[s1-s0, s2-s0, t1-t0, t2-t0]（三角形按顶点序定向）。
     一般位置核验：det=0 或交点落在边界（任一重心坐标 =0 或和 =1）⟹ 换 t 重来。
     n=2 为偶：s·t = t·s 且交换因子的定向号 (-1)^{2·2}=+1 ⟹ 余链住在无序对上，系数平凡。
  2. 初等上边界（手指移动）：对每个 (棱 e, 三角形 s)，e∩s=∅，把 s 的一小片推过 e 的
     链接 2-球（R^4 中棱的余维 3 ⟹ 链接球 S^2），它与每个 t ⊃ e（t∩s=∅）的交数变化
     [t:e]（关联数，∂(v0v1v2)=(v1v2)-(v0v2)+(v0v1)）。生成元 = δ(e×s)。张成记 B。
     ⚠ 派遣指令写的是 (顶点 v, 棱 e) 对：v×e 是删积里的 1-胞腔，其上边界是 2-余链，
     与 4-余链 φ_f 不同维；本脚本用 (棱, 三角形) = 3-胞腔，其 δ 才是 4-余链。
  3. φ_f ∈ B（𝔽_2）？∈ ⟹ mod 2 障碍 0；∉ ⟹ K 不嵌入 R^4。
  4. Z 级：φ_f 是否在 B_Z 的 Q-张成（rank 比较）与 Z-张成（HNF 比较）内。
     mod 2 障碍非零 ⟹ Z 障碍非零（约化映射）。Z 障碍 0 在 R^4 不推出可嵌入（FKT），本文件不下此判。
  5. 障碍非零：按固定顺序单遍贪心删三角形，保持 mod 2 障碍非零 ⟹ 包含极小见证；
     与三种 van Kampen–Flores 型（Δ^6 的 2-骨架 · [3]*[3]*[3]=K_{3,3,3} · K_5*[3]）做
     顶点-三角形关联图同构比对；另在 K 中直接枚举这三型子复形。

辖域：只判 K 在 R^4 的 van Kampen 障碍与极小见证；不涉及锥、S^4 中的对偶、框架读法。

闸（先过闸再算 K）：
  阴性  Δ^6 的 2-骨架 ⟹ mod 2 障碍须非零（van Kampen–Flores）。
  阳性  K_7 环面（A={i,i+1,i+3}, B={i,i+2,i+3}）⟹ 障碍须为零（ℝ^3 中 Császár 嵌入）。
        ⚠ 实测 codimB=0（B 满）⟹ 该闸为空闸；Δ^5 的 2-骨架同样 codimB=0。
  阳性 3 β^5 边界的 2-骨架（10 顶点 80 三角形，⊂S^4 去一点 ⟹ 嵌入 R^4）：须为零且 codimB>0（非空闸）。
  退化：t=0..n-1 在 Δ^6/K 上各触发一次 det=0（如 (0,4,5)|(1,2,6)：两平面方向空间相交），
        按规则换 t 重来，读数里 retries 记次数。
  手算格 矩曲线 t=0..5：(0,1,2)∩(3,4,5) 与 (0,2,4)∩(1,3,5)，全 10 种 3|3 分割对账交错规则。
  独立臂 第二个一般位置映射（随机整点）g：φ_f − φ_g ∈ B（mod 2 与 Z）须成立（类与 f 无关）。
  证伪臂 φ_f 随机翻一位后重判，报「翻位后仍 ∈ B」的比例；≈1 ⟹ B 近乎满、判定无区分力。
"""
import io, itertools, random, time
from collections import Counter
import networkx as nx
import flint

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/does_the_W3_complex_have_a_van_kampen_obstruction_in_four_space_results.txt"
LOG = []
def log(s=""):
    print(s); LOG.append(str(s))

# ---- 逐字复用 build_W3() ----
def build_W3():
    src = io.open(BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py", encoding="utf-8").read()
    MARK = "print(" + chr(34) + chr(92) + "n[G1]"
    ns = {"itertools": itertools, "Counter": Counter}
    exec(compile(src[src.index("def f8mul("):src.index(MARK)], "loc_src", "exec"), ns)
    loc_B, T = ns["loc_B"], ns["T"]
    fc = Counter()
    for b in range(8):
        for Lface in T:
            fc[frozenset(loc_B(b, x)[1:] for x in Lface)] += 1
    F = sorted(fc, key=lambda f: sorted(f))
    E = sorted({frozenset(p) for f in F for p in itertools.combinations(sorted(f), 2)}, key=sorted)
    V = sorted({v for f in F for v in f})
    assert len(V) == 14 and len(E) == 72 and len(F) == 88
    return V, E, F

# ---- 精确几何 ----
def det4(M):
    # 整数 4x4 行列式（Laplace 沿首行，整数精确）
    def det3(A):
        return (A[0][0]*(A[1][1]*A[2][2]-A[1][2]*A[2][1])
                - A[0][1]*(A[1][0]*A[2][2]-A[1][2]*A[2][0])
                + A[0][2]*(A[1][0]*A[2][1]-A[1][1]*A[2][0]))
    s = 0
    for j in range(4):
        minor = [[M[i][k] for k in range(4) if k != j] for i in range(1, 4)]
        s += (-1)**j * M[0][j] * det3(minor)
    return s

class Degenerate(Exception):
    pass

def tri_intersection(P, Q):
    """P,Q: 三个 R^4 整点（按顶点序）。返回 (交点数 0/1, 带号交数)。退化抛 Degenerate。"""
    p0, p1, p2 = P; q0, q1, q2 = Q
    cols = [[p1[i]-p0[i] for i in range(4)], [p2[i]-p0[i] for i in range(4)],
            [q1[i]-q0[i] for i in range(4)], [q2[i]-q0[i] for i in range(4)]]
    D = det4([[cols[j][i] for j in range(4)] for i in range(4)])
    if D == 0:
        raise Degenerate("det=0")
    # p0 + a u1 + b u2 = q0 + c w1 + d w2  ⟹ [u1 u2 -w1 -w2] x = q0-p0
    Mc = [cols[0], cols[1], [-x for x in cols[2]], [-x for x in cols[3]]]
    rhs = [q0[i]-p0[i] for i in range(4)]
    Dm = det4([[Mc[j][i] for j in range(4)] for i in range(4)])  # = D（两列取负）
    xs = []
    for k in range(4):
        cc = [rhs if j == k else Mc[j] for j in range(4)]
        xs.append(det4([[cc[j][i] for j in range(4)] for i in range(4)]))
    # 重心坐标 = xs/Dm；统一乘 sign(Dm) 使分母为正
    sg = 1 if Dm > 0 else -1
    a, b, c, d = [sg*x for x in xs]; Dn = abs(Dm)
    vals = [a, b, Dn-a-b, c, d, Dn-c-d]
    if any(v == 0 for v in vals):
        raise Degenerate("boundary hit")
    if all(v > 0 for v in vals):
        return 1, (1 if D > 0 else -1)
    return 0, 0

def moment(t):
    return (t, t*t, t**3, t**4)

# ---- 复形数据 ----
def setup(F):
    F = [tuple(sorted(f)) for f in F]
    verts = sorted({v for f in F for v in f})
    idx = {v: i for i, v in enumerate(verts)}
    Fi = sorted(tuple(sorted(idx[v] for v in f)) for f in F)
    pairs = [(i, j) for i in range(len(Fi)) for j in range(i+1, len(Fi)) if not set(Fi[i]) & set(Fi[j])]
    return verts, Fi, pairs

def phi_of_map(Fi, pairs, pos):
    m2, mz = [], []
    for i, j in pairs:
        n, s = tri_intersection([pos[v] for v in Fi[i]], [pos[v] for v in Fi[j]])
        m2.append(n); mz.append(s)
    return m2, mz

def generic_map(Fi, pairs, nv, kind, seed=0):
    rng = random.Random(seed)
    for attempt in range(200):
        if kind == "moment":
            ts = list(range(nv)) if attempt == 0 else rng.sample(range(-3*nv, 3*nv), nv)
            pos = [moment(t) for t in ts]; desc = f"moment t={ts}"
        else:
            pos = [tuple(rng.randint(-10**6, 10**6) for _ in range(4)) for _ in range(nv)]
            desc = f"random int seed={seed} attempt={attempt}"
        try:
            m2, mz = phi_of_map(Fi, pairs, pos)
            return m2, mz, desc, attempt
        except Degenerate:
            continue
    raise RuntimeError("no generic map found")

def generators(Fi, pairs):
    pid = {p: k for k, p in enumerate(pairs)}
    edges = sorted({(f[a], f[b]) for f in Fi for a, b in ((0, 1), (0, 2), (1, 2))})
    tri_of_edge = {e: [] for e in edges}
    for ti, f in enumerate(Fi):
        v0, v1, v2 = f
        for e, sgn in (((v1, v2), 1), ((v0, v2), -1), ((v0, v1), 1)):
            tri_of_edge[e].append((ti, sgn))
    gens = []
    for e in edges:
        for si, s in enumerate(Fi):
            if set(e) & set(s):
                continue
            g = {}
            for ti, sgn in tri_of_edge[e]:
                if set(Fi[ti]) & set(s):
                    continue
                g[pid[(min(ti, si), max(ti, si))]] = sgn
            if g:
                gens.append(g)
    return gens

# ---- GF(2) ----
class GF2Span:
    def __init__(self, rows):
        self.piv = {}
        for r in rows:
            self.add(r)
    def reduce(self, x):
        while x:
            h = x.bit_length() - 1
            if h in self.piv:
                x ^= self.piv[h]
            else:
                return x
        return 0
    def add(self, x):
        x = self.reduce(x)
        if x:
            self.piv[x.bit_length()-1] = x
    def rank(self):
        return len(self.piv)

def bits(vec):
    x = 0
    for k, v in enumerate(vec):
        if v % 2:
            x |= 1 << k
    return x

def zspan_test(gens, targets, n):
    """Z-格成员判定：稀疏整数消元（只用 ±1 主元，格分解 L = Z·r ⊕ L'，精确）
    消到无单位元后，余块交 flint HNF。返回 (Q-秩, [(∈Q张成, ∈Z张成)], 信息)。"""
    rows = [dict(g) for g in gens]
    tg = [{k: v for k, v in enumerate(t) if v} for t in targets]
    col_rows = {}
    for ri, r in enumerate(rows):
        for c in r:
            col_rows.setdefault(c, set()).add(ri)
    alive = set(range(len(rows)))
    npiv = 0
    while True:
        best = None
        for ri in alive:
            r = rows[ri]
            for c, v in r.items():
                if v in (1, -1):
                    cost = (len(r) - 1) * (len(col_rows[c]) - 1)
                    if best is None or cost < best[0]:
                        best = (cost, ri, c)
            if best is not None and best[0] == 0:
                break
        if best is None:
            break
        _, ri, c = best
        r = rows[ri]; pv = r[c]
        alive.discard(ri)
        for c2 in r:
            col_rows[c2].discard(ri)
        for oj in list(col_rows[c]):
            o = rows[oj]; m = o[c] * pv  # pv=±1 ⟹ pv^{-1}=pv
            for c2, v in r.items():
                nv = o.get(c2, 0) - m * v
                if nv:
                    if c2 not in o:
                        col_rows[c2].add(oj)
                    o[c2] = nv
                else:
                    if c2 in o:
                        del o[c2]; col_rows[c2].discard(oj)
        for t in tg:
            if c in t:
                m = t[c] * pv
                for c2, v in r.items():
                    nv = t.get(c2, 0) - m * v
                    if nv: t[c2] = nv
                    else: t.pop(c2, None)
        npiv += 1
    rem = [rows[ri] for ri in sorted(alive) if rows[ri]]
    cols = sorted({c for r in rem for c in r} | {c for t in tg for c in t})
    cix = {c: i for i, c in enumerate(cols)}
    def dense(r):
        x = [0] * len(cols)
        for c, v in r.items(): x[cix[c]] = v
        return x
    info = {"unit_pivots": npiv, "rem_rows": len(rem), "rem_cols": len(cols),
            "rem_maxabs": max([abs(v) for r in rem for v in r.values()] or [0])}
    if not cols:
        return npiv, [(True, True) for _ in tg], info
    R = flint.fmpz_mat([dense(r) for r in rem]) if rem else None
    rR = R.rank() if rem else 0
    def nz(H):
        return [row for row in H.tolist() if any(x != 0 for x in row)]
    HR = nz(R.hnf()) if rem else []
    flags = []
    for t in tg:
        if not t:
            flags.append((True, True)); continue
        Rt = flint.fmpz_mat(([dense(r) for r in rem]) + [dense(t)])
        inQ = (Rt.rank() == rR)
        inZ = inQ and (nz(Rt.hnf()) == HR)
        flags.append((inQ, inZ))
    return npiv + rR, flags, info

def mod2_obstruction(F, want_z=False, want_arms=False, rng_seed=1):
    verts, Fi, pairs = setup(F)
    res = {"V": len(verts), "F": len(Fi), "pairs": len(pairs)}
    if not pairs:
        res.update(o2=0, rankB=0); return res
    m2, mz, desc, att = generic_map(Fi, pairs, len(verts), "moment")
    res["map"] = desc; res["retries"] = att
    gens = generators(Fi, pairs)
    res["ngens"] = len(gens)
    S = GF2Span(bits([g.get(k, 0) for k in range(len(pairs))]) for g in gens)
    res["rankB"] = S.rank()
    res["codimB"] = len(pairs) - S.rank()
    phi = bits(m2)
    res["o2"] = 0 if S.reduce(phi) == 0 else 1
    res["phi_weight"] = sum(m2)
    if want_arms:
        g2, gz, gdesc, gatt = generic_map(Fi, pairs, len(verts), "random", seed=7)
        res["gmap"] = gdesc
        res["arm_fg_mod2"] = (S.reduce(phi ^ bits(g2)) == 0)
        res["o2_g"] = 0 if S.reduce(bits(g2)) == 0 else 1
        rng = random.Random(rng_seed)
        ks = list(range(len(pairs)))
        if len(ks) > 400:
            ks = rng.sample(ks, 400)
        inB = sum(1 for k in ks if S.reduce(phi ^ (1 << k)) == 0)
        res["flip"] = (inB, len(ks))
        res["_mz_g"] = gz
    if want_z:
        tg = [mz]
        if want_arms:
            tg.append([a-b for a, b in zip(mz, res["_mz_g"])])
        rq, flags, info = zspan_test(gens, tg, len(pairs))
        res["rankBQ"] = rq
        res["oQ"] = 0 if flags[0][0] else 1
        res["oZ"] = 0 if flags[0][1] else 1
        res["elim"] = info
        if want_arms:
            res["arm_fg_Z"] = flags[1][1]
    res.pop("_mz_g", None)
    return res

def fmt(r):
    return "  " + " · ".join(f"{k}={v}" for k, v in r.items())

# ================= 闸 =================
log("=== 手算格：矩曲线 t=0..5，两不交三角形 ===")
log("推导：6 点 p_i=(t_i,...,t_i^4) 在 R^4 的仿射相关 Σλ_i p_i=0, Σλ_i=0 的解空间是 1 维")
log("  （5x6 Vandermonde 秩 5）。差商恒等式 Σ_i q(t_i)/Π_{j≠i}(t_i−t_j)=0 对 deg q≤4 成立")
log("  ⟹ λ_i ∝ 1/Π_{j≠i}(t_i−t_j)，其号 = (−1)^{#{j>i}} = (−1)^{5−i}：严格交错，且全非零。")
log("  conv(A)∩conv(B)≠∅（A,B 不交、各 3 点）⟺ 存在仿射相关其正部 ⊆A、负部 ⊆B；")
log("  相关唯一 ⟹ 只有 {偶位}|{奇位} = {0,2,4}|{1,3,5} 相交，交点唯一且在两三角形内部。")
log("  ⟹ 手推：(0,1,2)∩(3,4,5) 交数 = 0；(0,2,4)∩(1,3,5) 交数 = 1。")
pos6 = [moment(t) for t in range(6)]
ok_all = True
for A in itertools.combinations(range(6), 3):
    if 0 not in A:
        continue
    B = tuple(sorted(set(range(6)) - set(A)))
    n, s = tri_intersection([pos6[v] for v in A], [pos6[v] for v in B])
    pred = 1 if A in ((0, 2, 4), (1, 3, 5)) else 0
    ok_all &= (n == pred)
    if A in ((0, 1, 2), (0, 2, 4)):
        log(f"  代码：{A}∩{B} 交数={n} 带号={s} · 手推={pred} · {'PASS' if n == pred else 'FAIL'}")
log(f"  全 10 种 3|3 分割与交错规则对账：{'PASS' if ok_all else 'FAIL'}")
log("  附注：因此矩曲线上 φ_f 是纯组合的——{s,t} 取 1 ⟺ 两三角形顶点在 t-序中交错。")

log("")
log("=== 阴性闸：Δ^6 的 2-骨架 ⟹ 须非零 ===")
D6 = [frozenset(c) for c in itertools.combinations(range(7), 3)]
r = mod2_obstruction(D6, want_z=True, want_arms=True)
log(fmt(r)); gate_neg = (r["o2"] == 1)
log(f"  阴性闸 {'PASS' if gate_neg else 'FAIL'}")
log("  读法：φ∉B 且 codimB=1 ⟹ φ+e_k∈B ⟺ e_k∉B，flip 比例在此处不是区分力读数。")
log("  Z：oQ=0·oZ=1 ⟹ Z 类为挠（与 H^4(RP^4;Z)=Z/2 相符：Δ^6_(2) 的删积 ≃ S^4）。")

log("")
log("=== 阳性闸：K_7 环面 ⟹ 须为零 ===")
TF = [frozenset({i, (i+1) % 7, (i+3) % 7}) for i in range(7)] + [frozenset({i, (i+2) % 7, (i+3) % 7}) for i in range(7)]
r = mod2_obstruction(TF, want_z=True, want_arms=True)
log(fmt(r)); gate_pos = (r["o2"] == 0 and r.get("oZ") == 0)
log(f"  阳性闸 {'PASS' if gate_pos else 'FAIL'}"
    + ("  ⚠ codimB=0：B 已满，任何余链都 ∈ B，此闸无区分力（空闸）" if r["codimB"] == 0 else ""))

log("")
log("=== 阳性闸 2：Δ^5 的 2-骨架（⊂ ∂Δ^5 ≅ S^4，去一个 4-面内点 ⟹ 嵌入 R^4）⟹ 须为零 ===")
D5 = [frozenset(c) for c in itertools.combinations(range(6), 3)]
r = mod2_obstruction(D5, want_z=True, want_arms=True)
log(fmt(r)); gp2 = (r["o2"] == 0 and r.get("oZ") == 0)
log(f"  阳性闸 2 {'PASS' if gp2 else 'FAIL'}"
    + ("  ⚠ codimB=0：空闸" if r["codimB"] == 0 else f"  （codimB={r['codimB']}，phi_weight={r['phi_weight']}：非空闸）"))
gate_pos &= gp2

log("")
log("=== 阳性闸 3：β^5（5 维正轴体）边界的 2-骨架（⊂ S^4 去一点 ⟹ 嵌入 R^4）⟹ 须为零且非空闸 ===")
X5 = [frozenset(c) for c in itertools.combinations(range(10), 3)
      if len({v % 5 for v in c}) == 3]  # 顶点 i 与 i+5 对径
r = mod2_obstruction(X5, want_z=True, want_arms=True)
log(fmt(r)); gp3 = (r["o2"] == 0 and r.get("oZ") == 0 and r["codimB"] > 0)
log(f"  阳性闸 3 {'PASS' if gp3 else 'FAIL'}  （codimB={r['codimB']}，phi_weight={r['phi_weight']}，"
    f"翻位仍∈B {r['flip'][0]}/{r['flip'][1]}）")
gate_pos &= gp3

log("")
log("=== 附加闸：[3]*[3]*[3] 与 K_5*[3]（van Kampen–Flores 族）⟹ 须非零 ===")
J333 = [frozenset({a, b, c}) for a in range(3) for b in range(3, 6) for c in range(6, 9)]
K5J3 = [frozenset({a, b, c}) for a, b in itertools.combinations(range(5), 2) for c in range(5, 8)]
for nm, FF in (("[3]*[3]*[3]", J333), ("K_5*[3]", K5J3)):
    r = mod2_obstruction(FF)
    log(f"  {nm}: V={r['V']} F={r['F']} o2={r['o2']} · {'PASS' if r['o2'] == 1 else 'FAIL'}")
    gate_neg &= (r["o2"] == 1)

assert gate_neg and gate_pos and ok_all, "闸未过，停止"

# ================= K =================
log("")
log("=== W^3_8 复形 K ===")
V, E, F = build_W3()
t0 = time.time()
rK = mod2_obstruction(F, want_z=True, want_arms=True)
log(fmt(rK))
log(f"  用时 {time.time()-t0:.1f}s")
fl = rK["flip"]
log(f"  证伪臂：φ_f 翻一位后仍 ∈ B 的比例 {fl[0]}/{fl[1]}（dim B={rK['rankB']} / 对数={rK['pairs']} / codim={rK['codimB']}）")
log("    读法：φ_f∈B 时，φ_f+e_k∈B ⟺ e_k∈B；比例 ≈1 ⟹ B 近乎满、判定无区分力。")
log(f"  mod 2 障碍：{'非零 ⟹ K 不嵌入 R^4' if rK['o2'] else '0'}")
log(f"  Z 障碍：{'非零' if rK['oZ'] else '0（R^4 中不推出可嵌入，FKT）'}"
    + ("" if rK["oQ"] == 0 else "（且不在 Q-张成内：无穷阶）"))

# ---- 见证 ----
verts_all = sorted({v for f in F for v in f})
vidx = {v: i for i, v in enumerate(verts_all)}
def inc_graph(FF):
    G = nx.Graph()
    for k, f in enumerate(FF):
        for v in f:
            G.add_edge(("f", k), ("v", v))
    for n in G.nodes:
        G.nodes[n]["t"] = n[0]
    return G
MODELS = {"Δ^6 的 2-骨架": D6, "[3]*[3]*[3]=K_{3,3,3}": J333, "K_5*[3]": K5J3}
nm_ = nx.algorithms.isomorphism.categorical_node_match("t", None)

if rK["o2"] == 1:
    log("")
    log("=== 包含极小见证（单遍贪心，固定顺序：F 的排序序）===")
    cur = list(F)
    for f in list(F):
        trial = [g for g in cur if g != f]
        if mod2_obstruction(trial)["o2"] == 1:
            cur = trial
    W = cur
    Wv = sorted({v for f in W for v in f})
    log(f"  见证：顶点 {len(Wv)} · 三角形 {len(W)}")
    log(f"  顶点（K 中编号 = sorted(V) 下标）：{[vidx[v] for v in Wv]}")
    log(f"  三角形：{sorted(sorted(vidx[v] for v in f) for f in W)}")
    minimal = all(mod2_obstruction([g for g in W if g != f])["o2"] == 0 for f in W)
    log(f"  包含极小核验（任删一个三角形障碍归零）：{'PASS' if minimal else 'FAIL'}")
    ed = Counter()
    for f in W:
        for p in itertools.combinations(sorted(f), 2):
            ed[frozenset(p)] += 1
    log(f"  见证棱度数分布 {dict(sorted(Counter(ed.values()).items()))}")
    GW = inc_graph(W)
    hit = [nm for nm, M in MODELS.items() if nx.is_isomorphic(GW, inc_graph(M), node_match=nm_)]
    log(f"  同构比对：{hit if hit else '未认出（非 Δ^6_(2) / K_{3,3,3} / K_5*[3]）'}")

# ---- 直接在 K 中枚举三型 ----
log("")
log("=== K 中直接枚举 van Kampen–Flores 三型子复形 ===")
Fs = {frozenset(vidx[v] for v in f) for f in F}
n = len(verts_all)
# Δ^6_(2)：7 点全 35 三角形
cnt_d6 = sum(1 for S in itertools.combinations(range(n), 7)
             if all(frozenset(c) in Fs for c in itertools.combinations(S, 3)))
log(f"  Δ^6_(2) 个数：{cnt_d6}")
# [3]*[3]*[3]：三个两两不交三元组 A,B,C，27 个 abc 全在 F
triples = list(itertools.combinations(range(n), 3))
cnt_j = 0; ex_j = None
for A, B, C in itertools.combinations(triples, 3):
    if set(A) & set(B) or set(A) & set(C) or set(B) & set(C):
        continue
    if all(frozenset({a, b, c}) in Fs for a in A for b in B for c in C):
        cnt_j += 1; ex_j = ex_j or (A, B, C)
log(f"  [3]*[3]*[3] 个数（无序三元组划分）：{cnt_j}" + (f" · 例 {ex_j}" if ex_j else ""))
# K_5*[3]：5 点集 P、3 点集 Q 不交，所有 {p,p',q} 在 F
cnt_k = 0; ex_k = None
for P in itertools.combinations(range(n), 5):
    rest = [q for q in range(n) if q not in P]
    good = [q for q in rest if all(frozenset({a, b, q}) in Fs for a, b in itertools.combinations(P, 2))]
    for Q in itertools.combinations(good, 3):
        cnt_k += 1; ex_k = ex_k or (P, Q)
log(f"  K_5*[3] 个数：{cnt_k}" + (f" · 例 {ex_k}" if ex_k else ""))

io.open(OUT, "w", encoding="utf-8").write(io.open(__file__, encoding="utf-8").read().split('"""')[1].strip() + "\n\n=== 读数 ===\n" + "\n".join(LOG) + "\n")
