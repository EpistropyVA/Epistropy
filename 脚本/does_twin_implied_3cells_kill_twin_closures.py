"""
does_twin_implied_3cells_kill_twin_closures.py

算什么：W³ §1.6 ⟦锚:三种几何命运⟧ ② 表的两个面集——FANO（32 面，Z₂ 1 维）与 T（88 面 = FANO + 乘法孪生，Z₂ 29 维
        = 17 维平面闭链 ⊕ 12 维经原点）——各补上一族 3-胞后的 𝔽₂ 同调 H₂ = Z₂ / B₂。
        候选 3-胞族：
          C1  T₊、T₋ 两个实心四面体；边界取「落在该四面体表面上的面所支撑的闭链」，并单列 4 张大面是否各为 T 中的一张面。
          C2  星形八面体 8 个角尖：角尖(v) = conv(v, s₁e₁, s₂e₂, s₃e₃)，边界 = 3 张 {v, 同号轴, 同号轴} + 1 张八面体面。
          C2' 同 C2，但先把 C2 所缺的面作为新 2-胞补进复形（Z₂ 随之改变，单独报）。
          C3  17 维平面闭链子空间里全部「射线奇偶 = 1（包住原点）」的闭链各宣布为边界。
          C4  复形自身的全部非退化 3-单形：14 个位置中任 4 点、体积 ≠ 0、4 张面全在面集中（面集自己「暗示」的全部实心四面体）。
        每个候选报：dim B₂ · dim H₂ · 八面体闭链类是否为零 · B₂ 在 12 张穿原点面坐标上的限制秩（「经原点 12 维被触及几维」）。
证伪臂：FANO 面集重跑同一流程；边界需要面集外的面的 3-胞判为不可加并报出缺面。
辖域：只算 𝔽₂ 同调读数，精确整数坐标；构造逐字复用 why_the_rigid_shell_cannot_close_orbit_reading.py（正规基标号）。
      「是否为虚关系」的解释不在本脚本辖域内。
秩两臂：手写位掩码消元 · galois.GF2 矩阵秩，逐格比对。
"""
import io
import itertools
from collections import Counter
from fractions import Fraction as Fr

import galois
import numpy as np

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/does_twin_implied_3cells_kill_twin_closures_results.txt"
_LOG = []

PREREG = """预注册（运行前写定）：
  T 面集（Z₂ = 29）：
    C1  ∂T₊、∂T₋ 各为一条非零闭链且线性无关 ⟹ dim H₂ = 27；八面体存活；经原点触及 0。
    C2  所需 {v,同号轴,同号轴} 24 张面不在 T 中 ⟹ 不可加，H₂ 仍 29。
    C2' 补 24 张面后 Z₂ 增 8 维（每角尖一条新闭链），8 个角尖恰杀掉这 8 维并连带杀掉八面体？预测：H₂ = 29，八面体存活。
    C3  包住原点的闭链张成整个 17 维平面子空间 ⟹ dim H₂ = 12；八面体死；经原点触及 0。
    C4  面集自身的非退化 3-单形只有 T₊、T₋ ⟹ 与 C1 同，H₂ = 27。
    候选读数「H₂ 29 → 1，仅剩八面体」：预测在 C1/C2/C3/C4 全部不成立。
  FANO 面集（Z₂ = 1，即八面体）：
    C1、C2 不可加（边界需面集外的面）；C3 杀掉八面体 ⟹ H₂ = 0（与「H₂ 应恒为 1」相反，预测该格 FAIL）；C4 无 3-单形 ⟹ H₂ = 1。
"""


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


src = io.open(SRC, encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
loc_B, T_LINES, FANO_LINES = ns["loc_B"], ns["T"], ns["FANO_S"]


def build_faces(lines):
    fc = Counter()
    for b in range(8):
        for L in lines:
            fc[frozenset(loc_B(b, x)[1:] for x in L)] += 1
    return sorted(fc, key=lambda f: sorted(f))


# ── 几何 ──
def sub(a, b):
    return tuple(a[i] - b[i] for i in range(3))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def degenerate(f):
    p, q, r = sorted(f)
    return cross(sub(q, p), sub(r, p)) == (0, 0, 0)


def origin_in(f):
    p, q, r = sorted(f)
    if degenerate(f):
        return any(cross(a, b) == (0, 0, 0) and dot(a, b) < 0 for a, b in itertools.combinations(f, 2))
    n = cross(sub(q, p), sub(r, p))
    if dot(n, p) != 0:
        return False
    s = [dot(cross(sub(b, a), sub((0, 0, 0), a)), n) for a, b in ((p, q), (q, r), (r, p))]
    return all(x >= 0 for x in s) or all(x <= 0 for x in s)


PLANES = list(itertools.product((1, -1), repeat=3))


def on_planes(f):
    return any(all(dot(s, v) == 1 for v in f) for s in PLANES)


def ray_hit(f, d):
    if degenerate(f):
        return 0
    p, q, r = [tuple(Fr(c) for c in v) for v in sorted(f)]
    n = cross(sub(q, p), sub(r, p))
    den = dot(n, d)
    if den == 0:
        return 0
    t = dot(n, p) / den
    if t <= 0:
        return 0
    x = tuple(t * c for c in d)

    def area(a, b, c):
        return dot(cross(sub(b, a), sub(c, a)), n)
    A = area(p, q, r)
    ls = (area(x, q, r) / A, area(p, x, r) / A, area(p, q, x) / A)
    if any(l == 0 for l in ls):
        raise ValueError("擦边")
    return 1 if all(l > 0 for l in ls) else 0


D = (Fr(1), Fr(1, 3), Fr(1, 7))


def vol6(a, b, c, d):
    return dot(sub(b, a), cross(sub(c, a), sub(d, a)))


# ── 𝔽₂ 线代：臂 A 位掩码 ──
def kernel(cols):
    basis, ker = {}, []
    for j, m in enumerate(cols):
        fm = 1 << j
        while m:
            h = m.bit_length() - 1
            if h in basis:
                bm, bf = basis[h]
                m ^= bm
                fm ^= bf
            else:
                basis[h] = (m, fm)
                break
        if m == 0:
            ker.append(fm)
    return ker


def rank_bits(vecs):
    basis = {}
    r = 0
    for m in vecs:
        while m:
            h = m.bit_length() - 1
            if h in basis:
                m ^= basis[h]
            else:
                basis[h] = m
                r += 1
                break
    return r


# ── 臂 B galois ──
GF2 = galois.GF(2)


def rank_galois(vecs, n):
    if not vecs:
        return 0
    M = GF2(np.array([[(v >> j) & 1 for j in range(n)] for v in vecs], dtype=np.int64))
    return int(np.linalg.matrix_rank(M))


def rank2(vecs, n, tag, checks):
    a = rank_bits(vecs)
    b = rank_galois(vecs, n)
    checks.append((tag, a, b))
    return a


# ── 主流程 ──
AXES = [p for s in (1, -1) for p in ((s, 0, 0), (0, s, 0), (0, 0, s))]
CORNERS = list(itertools.product((1, -1), repeat=3))
TPLUS = [c for c in CORNERS if c[0] * c[1] * c[2] == 1]
TMINUS = [c for c in CORNERS if c[0] * c[1] * c[2] == -1]


def tetra_surface_faces(tet, F):
    """落在 conv(tet) 表面（4 张面平面之一，且在四面体内）上的面。"""
    out = []
    for f in F:
        for tri in itertools.combinations(tet, 3):
            other = [v for v in tet if v not in tri][0]
            n = cross(sub(tri[1], tri[0]), sub(tri[2], tri[0]))
            if all(dot(n, sub(v, tri[0])) == 0 for v in f):
                # 面在该平面上；再核三点都在该三角形内（重心坐标非负）
                ok = True
                for v in f:
                    A = dot(cross(sub(tri[1], tri[0]), sub(tri[2], tri[0])), n)
                    l = [dot(cross(sub(tri[(i + 1) % 3], v), sub(tri[(i + 2) % 3], v)), n) for i in range(3)]
                    if not all(Fr(x, A) >= 0 for x in l):
                        ok = False
                if ok:
                    out.append(f)
                    break
    return out


def analyse(name, F, checks):
    log("-" * 78)
    log(f"面集 {name}：{len(F)} 张面")
    V = sorted({v for f in F for v in f})
    E = sorted({frozenset(p) for f in F for p in itertools.combinations(sorted(f), 2)}, key=sorted)

    def run(Fset, cells3, tag):
        """Fset: 面列表；cells3: {名: 面集合(frozenset 列表)}。返回读数字典。"""
        fi = {f: j for j, f in enumerate(Fset)}
        Ed = sorted({frozenset(p) for f in Fset for p in itertools.combinations(sorted(f), 2)}, key=sorted)
        ei = {e: i for i, e in enumerate(Ed)}
        cols = []
        for f in Fset:
            m = 0
            for p in itertools.combinations(sorted(f), 2):
                m |= 1 << ei[frozenset(p)]
            cols.append(m)
        Z = kernel(cols)
        zdim = len(Z)
        zdim_g = len(Fset) - rank_galois(cols, len(Ed))
        checks.append((f"{tag} dim Z₂", zdim, zdim_g))
        B = []
        for cname, faces in cells3.items():
            m = 0
            for f in faces:
                m ^= 1 << fi[f]
            # ∂₂∂₃ = 0 核验
            e = 0
            for j in range(len(Fset)):
                if m >> j & 1:
                    e ^= cols[j]
            assert e == 0, f"{tag} {cname} 边界不是闭链"
            B.append(m)
        bdim = rank2(B, len(Fset), f"{tag} dim B₂", checks)
        oct_m = 0
        for j, f in enumerate(Fset):
            if all(dot(v, v) == 1 for v in f):
                oct_m |= 1 << j
        oct_dead = rank_bits(B + [oct_m]) == bdim
        oct_dead_g = rank_galois(B + [oct_m], len(Fset)) == rank_galois(B, len(Fset))
        checks.append((f"{tag} 八面体∈B₂", int(oct_dead), int(oct_dead_g)))
        org_idx = [j for j, f in enumerate(Fset) if origin_in(f)]
        proj = []
        for m in B:
            p = 0
            for k, j in enumerate(org_idx):
                if m >> j & 1:
                    p |= 1 << k
            proj.append(p)
        touched = rank2(proj, len(org_idx), f"{tag} 经原点触及", checks)
        return dict(Z=zdim, B=bdim, H=zdim - bdim, oct_alive=not oct_dead, touched=touched, n_org=len(org_idx))

    Fset = set(F)
    res = {}
    base = run(F, {}, f"{name}/无3胞")
    log(f"  无 3-胞：dim Z₂ = {base['Z']} · 穿原点面 {base['n_org']} 张")
    res["base"] = base

    # C1
    c1 = {}
    missing1 = []
    for tname, tet in (("T₊", TPLUS), ("T₋", TMINUS)):
        big = [frozenset(t) for t in itertools.combinations(tet, 3)]
        inF = [b in Fset for b in big]
        surf = tetra_surface_faces(tet, F)
        Es = sorted({frozenset(p) for f in surf for p in itertools.combinations(sorted(f), 2)}, key=sorted)
        ei = {e: i for i, e in enumerate(Es)}
        cols = [sum(1 << ei[frozenset(p)] for p in itertools.combinations(sorted(f), 2)) for f in surf]
        Zs = kernel(cols)
        log(f"  C1 {tname}：4 张大面在面集中 {sum(inF)}/4 · 表面上的面 {len(surf)} 张"
            f"（退化 {sum(degenerate(f) for f in surf)}）· 表面支撑的闭链空间维数 {len(Zs)}")
        if all(inF):
            c1[tname] = big
        else:
            missing1 += [sorted(b) for b, i in zip(big, inF) if not i]
    if missing1:
        log(f"  C1 不可加：缺 {len(missing1)} 张大面 {missing1}")
        res["C1"] = None
    else:
        res["C1"] = run(F, c1, f"{name}/C1")

    # C2
    c2, missing2 = {}, []
    for v in CORNERS:
        ax = [tuple(v[i] if k == i else 0 for k in range(3)) for i in range(3)]
        bd = [frozenset((v, ax[i], ax[j])) for i, j in ((0, 1), (0, 2), (1, 2))] + [frozenset(ax)]
        c2[v] = bd
        missing2 += [b for b in bd if b not in Fset]
    missing2 = sorted(set(missing2), key=sorted)
    log(f"  C2 角尖：所需面 32 张（互异 {len({b for bd in c2.values() for b in bd})}）中缺 {len(missing2)} 张；"
        f"缺面类型 {Counter('1角2轴' if sum(dot(x, x) == 3 for x in b) == 1 else '3轴' for b in missing2)}")
    if missing2:
        res["C2"] = None
        F2 = sorted(Fset | set(missing2), key=lambda f: sorted(f))
        newE = {frozenset(p) for f in missing2 for p in itertools.combinations(sorted(f), 2)} - set(E)
        log(f"  C2' 补面后：{len(F2)} 张面 · 新增棱 {len(newE)} 条")
        res["C2'"] = run(F2, c2, f"{name}/C2'")
        res["C2'_base"] = run(F2, {}, f"{name}/C2'无3胞")
    else:
        res["C2"] = run(F, c2, f"{name}/C2")

    # C3
    fi = {f: j for j, f in enumerate(F)}
    on_idx = [j for j, f in enumerate(F) if on_planes(f)]
    ecols = []
    ei = {e: i for i, e in enumerate(E)}
    for f in F:
        ecols.append(sum(1 << ei[frozenset(p)] for p in itertools.combinations(sorted(f), 2)))
    Zon = kernel([ecols[j] for j in on_idx])
    Zon_full = []
    for fm in Zon:
        g = 0
        for k, j in enumerate(on_idx):
            if fm >> k & 1:
                g |= 1 << j
        Zon_full.append(g)
    hit = [ray_hit(f, D) for f in F]
    par = lambda m: sum(hit[j] for j in range(len(F)) if m >> j & 1) % 2
    # 包原点闭链 = Zon 中奇偶 1 的陪集；其张成 = 取一条奇的 z0，{z0} ∪ {z0 + z : z 为偶} ——
    # 等价地：若 Zon 中有奇闭链，张成 = 全 Zon。此处直接构造这组生成元并算秩，不靠该论证。
    odd = [z for z in Zon_full if par(z)]
    gens = []
    if odd:
        z0 = odd[0]
        gens = [z0] + [(z ^ z0) if not par(z) else z for z in Zon_full]
        assert all(par(g) for g in gens)
    log(f"  C3：平面闭链子空间维数 {len(Zon)} · 生成元中包原点者 {len(gens)}（全为射线奇偶 1）")
    c3 = {}
    for k, g in enumerate(gens):
        c3[f"z{k}"] = [F[j] for j in range(len(F)) if g >> j & 1]
    res["C3"] = run(F, c3, f"{name}/C3")

    # C4
    c4 = {}
    for q in itertools.combinations(V, 4):
        if vol6(*q) == 0:
            continue
        tris = [frozenset(t) for t in itertools.combinations(q, 3)]
        if all(t in Fset for t in tris):
            c4[q] = tris
    log(f"  C4：非退化且 4 面全在面集中的 3-单形 {len(c4)} 个：{[sorted(q) for q in c4]}")
    # 附：只要求 4 点、4 面全在面集中（不论体积）
    deg4 = sum(1 for q in itertools.combinations(V, 4) if vol6(*q) == 0
               and all(frozenset(t) in Fset for t in itertools.combinations(q, 3)))
    log(f"      （体积 0 而 4 面全在面集中的 4 点组：{deg4} 个，不计入 C4）")
    res["C4"] = run(F, c4, f"{name}/C4") if c4 else dict(base, B=0)
    return res


checks = []
log("=" * 78)
log("does_twin_implied_3cells_kill_twin_closures")
log("=" * 78)
for line in PREREG.splitlines():
    log(line)

FT = build_faces(T_LINES)
FF = build_faces(FANO_LINES)
rT = analyse("T", FT, checks)
rF = analyse("FANO", FF, checks)

log("-" * 78)
log("复现闸：")
g1 = rT["base"]["Z"] == 29 and rF["base"]["Z"] == 1 and len(FT) == 88 and len(FF) == 32 and rT["base"]["n_org"] == 12
log(f"  T 88 面 Z₂=29 · FANO 32 面 Z₂=1 · 穿原点面 12  {'PASS' if g1 else 'FAIL'}")
bad = [c for c in checks if c[1] != c[2]]
log(f"秩两臂（位掩码 vs galois）：{len(checks)} 格，不一致 {len(bad)} 格  {'PASS' if not bad else 'FAIL ' + str(bad)}")

log("-" * 78)
log("读数表：面集 | 候选 | dim Z₂ | dim B₂ | dim H₂ | 八面体存活 | 经原点触及/穿原点面数")
for nm, r in (("T", rT), ("FANO", rF)):
    for k in ("base", "C1", "C2", "C2'_base", "C2'", "C3", "C4"):
        if k not in r:
            continue
        x = r[k]
        if x is None:
            log(f"  {nm} | {k} | 不可加（边界需面集外的面）")
        else:
            log(f"  {nm} | {k} | {x['Z']} | {x['B']} | {x['H']} | {x['oct_alive']} | {x['touched']}/{x['n_org']}")

log("-" * 78)
log("预注册判定：")


def judge(tag, cond):
    log(f"  {tag}  {'PASS' if cond else 'FAIL'}")


judge("T/C1  H₂=27 · 八面体存活 · 触及 0", rT["C1"] is not None and rT["C1"]["H"] == 27 and rT["C1"]["oct_alive"] and rT["C1"]["touched"] == 0)
judge("T/C2  不可加", rT["C2"] is None)
judge("T/C2' H₂=29 · 八面体存活", "C2'" in rT and rT["C2'"]["H"] == 29 and rT["C2'"]["oct_alive"])
judge("T/C3  H₂=12 · 八面体死 · 触及 0", rT["C3"]["H"] == 12 and not rT["C3"]["oct_alive"] and rT["C3"]["touched"] == 0)
judge("T/C4  H₂=27", rT["C4"]["H"] == 27)
judge("候选读数「H₂→1 且仅剩八面体」在 T 的任一候选成立？（预测：否）",
      not any(r is not None and r["H"] == 1 and r["oct_alive"] for k, r in rT.items() if k in ("C1", "C2", "C2'", "C3", "C4")))
judge("FANO/C1 不可加", rF["C1"] is None)
judge("FANO/C2 不可加", rF["C2"] is None)
judge("FANO/C3 H₂=0（与「应恒为 1」相反）", rF["C3"]["H"] == 0)
judge("FANO/C4 H₂=1", rF["C4"]["H"] == 1)
judge("证伪臂原命题「FANO 上 H₂ 恒为 1，与所加 3-胞无关」",
      all(r is None or r["H"] == 1 for k, r in rF.items() if k in ("C1", "C2", "C3", "C4")))

with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
