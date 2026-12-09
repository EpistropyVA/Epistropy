"""
how_do_the_two_splittings_of_29_cross.py

算什么：W³ 刚性摆法 T 面集（88 面，𝔽₂）闭链空间 29 维的两种分法如何交叉。
        分法甲（`W³ §1.6` ②）：29 ＝ 17（不含穿原点面的闭链，「星形八面体碎片」）⊕ 12（在 12 张穿原点面上的限制，满射）。
        分法乙（`同名登记 ⟦锚:体心一轴两点⟧`）：按 16-胞体的胞，Z₂(C₊) ⊕ Z₂(C₋) ＝ 11 ＋ 11，余 7 由 3＋1 号胞带入。
        对每个拷贝子集 S 读：dim Z₂(S) · 穿原点限制的秩 · 平面部分维数（限制的核）。
        另读：缺陷八面体闭链 O（FANO 面集唯一的非零闭链）属于哪一块；每个 3＋1 号胞的平面部分的支集面型。
辖域：典范标号、正规基；面集取自 `does_the_handshake_live_in_no_single_copy.py`；组合边界；全量。
复现闸：全体 (29, 12, 17)。
预注册（运行前写）：
  Q1 两个同号类各为 (11, 6, 5)，其和为 (22, 12, 10) ⟹ 跨类 7 维全在平面部分（17 ＝ 5 ＋ 5 ＋ 7，12 ＝ 6 ＋ 6 ＋ 0）。
     FAIL 格：和的穿原点秩 < 12 或平面维数 ≠ 10。
  Q2 八面体 O ∉ Z₂(C₊) ＋ Z₂(C₋)。FAIL 格：O 在其中。
  Q3 每个 3＋1 号胞的平面部分恰 1 维（8/8）。FAIL 格：任一 ≠ 1。
  Q4（读数）3＋1 号胞平面闭链的支集面型；a ＝ 3 的四个六元组的 (dim, 秩, 平面)；O 是否在某个六元组的 Z₂ 内。
"""
import io
import itertools
import contextlib
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/does_the_handshake_live_in_no_single_copy.py"
OUT = BASE + "/how_do_the_two_splittings_of_29_cross_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


src = io.open(SRC, encoding="utf-8").read()
g = {}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src[:src.index("for k in range(2, 9):")], SRC, "exec"), g)
FACES_OF, cycles, rank_bitmask, HS, LOC = g["FACES_OF"], g["cycles"], g["rank_bitmask"], g["HS"], g["LOC"]
lab, FANO = g["ns"]["lab"], g["ns"]["FANO"]
ALL = sorted(g["ALL"], key=sorted)
gi = {f: i for i, f in enumerate(ALL)}
HSMASK = sum(1 << gi[f] for f in HS)
par = lambda b: sum(lab[b]) % 2
AXES_OF = {}
AX = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
ZERO = next(x for x in range(8) if lab[x] == (0, 0, 0))
for b in range(8):
    d = g["ns"]["loc_B"](b, ZERO)[1:]
    for i, t in enumerate(AX):
        if d == t or tuple(-x for x in d) == t:
            AXES_OF[b] = (i, 1 if d == t else -1)


def zvecs(S):
    fs, K = cycles(set().union(*(FACES_OF[b] for b in S)))
    out = []
    for row in K:
        v = 0
        for j, bit in enumerate(row):
            if bit:
                v |= 1 << gi[fs[j]]
        out.append(v)
    return out


def triple(vs):
    d = rank_bitmask(list(vs))
    r = rank_bitmask([v & HSMASK for v in vs])
    return d, r, d - r


def plane_basis(vs):
    """span(vs) 中穿原点限制为零的子空间的一组基（带标签消元）。"""
    piv, out = {}, []
    for v in vs:
        r, tag = v & HSMASK, v
        while r:
            h = r.bit_length() - 1
            if h in piv:
                pr, pt = piv[h]
                r ^= pr
                tag ^= pt
            else:
                piv[h] = (r, tag)
                break
        if not r and tag:
            out.append(tag)
    # 去相关
    basis, indep = {}, []
    for v in out:
        w = v
        while w:
            h = w.bit_length() - 1
            if h in basis:
                w ^= basis[h]
            else:
                basis[h] = w
                indep.append(v)
                break
    return indep


def in_span(v, vs):
    return rank_bitmask(list(vs) + [v]) == rank_bitmask(list(vs))


plus = tuple(b for b in range(8) if AXES_OF[b][1] > 0)
minus = tuple(b for b in range(8) if AXES_OF[b][1] < 0)
zall, zp, zm = zvecs(range(8)), zvecs(plus), zvecs(minus)
full = triple(zall)
log(f"复现闸 全体 (dim, 穿原点秩, 平面) ＝ {full} {'PASS' if full == (29, 12, 17) else 'FAIL'}")
tp, tm, ts = triple(zp), triple(zm), triple(zp + zm)
log(f"\nQ1 C₊ {tp} · C₋ {tm} · 和 {ts} : {'PASS' if tp == tm == (11, 6, 5) and ts == (22, 12, 10) else 'FAIL'}")
log(f"   ⟹ 17 ＝ {tp[2]} ＋ {tm[2]} ＋ {full[2] - ts[2]} · 12 ＝ {tp[1]} ＋ {tm[1]} ＋ {full[1] - ts[1]}")

fano_faces = set()
for b in range(8):
    for L in FANO:
        fano_faces.add(frozenset(LOC[b][x] for x in L))
fs, K = cycles(fano_faces)
assert K.shape[0] == 1, K.shape
O = sum(1 << gi[fs[j]] for j, bit in enumerate(K[0]) if bit)
log(f"\n八面体 O：支集 {bin(O).count('1')} 面 · 穿原点面 {bin(O & HSMASK).count('1')} 张")
q2 = not in_span(O, zp + zm)
log(f"Q2 O ∉ Z₂(C₊) ＋ Z₂(C₋) : {'PASS' if q2 else 'FAIL'}")


def ftype(f):
    nd = sum(1 for p in f if all(p))
    return (nd, 3 - nd, "FANO" if f in fano_faces else "孪生")


def atype(S):
    ax = Counter(AXES_OF[b][0] for b in S)
    return sum(1 for v in ax.values() if v == 2)


cells31 = [S for S in itertools.combinations(range(8), 4)
           if atype(S) == 0 and sorted(Counter(AXES_OF[b][1] for b in S).values()) == [1, 3]]
dims, hist = [], Counter()
cell_plane = []
for S in cells31:
    pb = plane_basis(zvecs(S))
    dims.append(len(pb))
    if len(pb) == 1:
        v = pb[0]
        cell_plane.append(v)
        sup = [ALL[i] for i in range(len(ALL)) if (v >> i) & 1]
        verts = {p for f in sup for p in f}
        hist[(len(sup), len(verts), tuple(sorted(Counter(ftype(f) for f in sup).items())))] += 1
log(f"\nQ3 3＋1 号胞平面部分维数 {dict(Counter(dims))}（{len(cells31)} 个胞）: {'PASS' if dims == [1] * 8 else 'FAIL'}")
log("Q4 3＋1 号胞平面闭链的支集（面数, 顶点数, 面型 (角点数, 轴点数, 族) 计数）：")
for key, n in hist.items():
    log(f"   ×{n}: 面 {key[0]} · 顶点 {key[1]} · {key[2]}")
log(f"   8 条胞平面闭链的秩 ＝ {rank_bitmask(cell_plane)} · 与 Z₂(C₊)＋Z₂(C₋) 合起来的秩 ＝ {rank_bitmask(zp + zm + cell_plane)}")
log(f"   O 在 span(8 条胞平面闭链) 内 {in_span(O, cell_plane)} · O 在 span(C₊, C₋, 8 条) 内 {in_span(O, zp + zm + cell_plane)}")
pp, pm = plane_basis(zp), plane_basis(zm)
for name, pb, cls in (("C₊", pp, plus), ("C₋", pm, minus)):
    h = Counter()
    for v in pb:
        sup = [ALL[i] for i in range(len(ALL)) if (v >> i) & 1]
        h[tuple(sorted(Counter(ftype(f) for f in sup).items()))] += 1
    tet = {frozenset(c) for c in itertools.combinations(
        sorted({p for b in cls for f in FACES_OF[b] for p in f if all(p)}), 3)}
    sph = sum(1 << gi[f] for f in tet if f in gi)
    log(f"   {name} 平面部分 5 维：四面体球面（{bin(sph).count('1')} 张大面）在其中 {in_span(sph, pb)} · 基的面型 {dict(h)}")

log("\n跨类 7 ＝ 8 − 1：8 条胞平面闭链模 Z₂(C₊)＋Z₂(C₋) 的唯一关系")
base = zp + zm
maj = [1 if sum(AXES_OF[b][1] for b in S) > 0 else -1 for S in cells31]
rels = []
for mask in range(1, 256):
    v = 0
    for i in range(8):
        if (mask >> i) & 1:
            v ^= cell_plane[i]
    if in_span(v, base):
        rels.append(mask)
for mask in rels:
    idx = [i for i in range(8) if (mask >> i) & 1]
    log(f"   关系：取 {len(idx)} 条 · 多数号分布 {dict(Counter(maj[i] for i in idx))}")
allsum = 0
for v in cell_plane:
    allsum ^= v
log(f"   关系个数 {len(rels)} · 8 条全和 ＋ O 是否落在两类之和内 {in_span(allsum ^ O, base)} · 多数为 ＋ 的 4 条之和 ＋ O {in_span(O ^ __import__('functools').reduce(lambda a, b: a ^ b, [cell_plane[i] for i in range(8) if maj[i] > 0]), base)}")

log("\n同号类的 7：11 减去 4 个环面之后，经原点与平面各占几维")
for name, cls, zc in (("C₊", plus, zp), ("C₋", minus, zm)):
    tori = [zvecs([b])[0] for b in cls]
    rt = rank_bitmask([t & HSMASK for t in tori])
    pl = plane_basis(zc)
    both = rank_bitmask(tori + pl)
    log(f"   {name}: 4 个环面的穿原点秩 {rt} · 环面张成 ∩ 平面部分 ＝ {4 + len(pl) - both} 维"
        f" ⟹ 联合 7 ＝ 经原点 {6 - rt} ＋ 平面 {len(pl) - (4 + len(pl) - both)}")

log("\na ＝ 3 的六元组：")
for S in itertools.combinations(range(8), 6):
    if atype(S) == 3:
        zs = zvecs(S)
        log(f"   {S}: {triple(zs)} · O ∈ Z₂(S) {in_span(O, zs)}")
log(f"全 8 份之外，O 所需的最少拷贝数：" + str(min(k for k in range(1, 9) for S in itertools.combinations(range(8), k) if in_span(O, zvecs(S)))))
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
