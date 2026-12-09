"""
仿射化洗掉了什么 · 并补上一轮欠的两条闸.

三部分:
  [I] 洗掉的量 —— GL(3,2)(原点被标记) vs AGL(3,2)(原点被洗掉) 的轨道普查.
      V 的命题: "无标记点, 是因为本来该有的区分被去除了; 仿射这个动作会洗掉
      原对象的固有性质." 量纲取轨道数: 同一批胞, 两个群各分成几类.
      合并了多少类 = 洗掉了多少区分.
  [J] 同剖面阴性对照 (补上一轮的辖域②) —— 保持 lambda 的层剖面逐格不变,
      随机重排哪个胞落哪一层 (只接受 ∂-相容的重排), 看 D 的分布.
      上一轮的随机对照剖面与 lambda 不同族, 那条只算强提示.
  [K] 第二臂 (补辖域③) —— 用 galois 的 GF(2) 矩阵秩重算 D, 不用手写位掩码消元.

对象: F_2^3 的 8 点, 全 3-骨架. C = (8, 28, 56, 70).

预注册 (跑前写死, FAIL 照报):
  I1  |GL(3,2)| = 168, |AGL(3,2)| = 1344.  标准值, 非本框架产出. 作控制臂.
  I2  14 个 2-平面: GL 下劈成 7 + 7 (含原点/不含), AGL 下并成 1 个轨道.
      预测 PASS. 这是 "洗掉一个 S^0" 的最小实例.
  I3  逐维轨道数 GL vs AGL (读数, 无预测).
  J1  同剖面随机重排 200 次, D >= D(lambda)=26 的次数应为 0.
      预测 PASS —— 但这是本文件最可能 FAIL 的一条, FAIL 则 lambda 判死.
  K1  galois 第二臂给出 D(lambda)=26, D(delta)=0, 与第一臂逐格相同. 预测 PASS.

证伪臂: J1 是主张的命门. 若同剖面随机也能到 26, 则 lambda 的 26 只是剖面
        造成的, 与"用原点"无关, 上一轮结论作废. FAIL 照报不要模糊.
"""

from itertools import combinations, product
import random

random.seed(20260908)

try:
    import galois
    import numpy as np
    HAVE_G = True
except Exception as e:
    HAVE_G = False
    _ERR = repr(e)

PTS = list(range(8))
CELLS = {q: list(combinations(PTS, q + 1)) for q in range(4)}
ALL = [c for q in range(4) for c in CELLS[q]]
DIMOF = {c: len(c) - 1 for c in ALL}


def rank_f2(vs):
    b = []
    for v in vs:
        c = v
        for x in b:
            c = min(c, c ^ x)
        if c:
            b.append(c)
            b.sort(reverse=True)
    return len(b)


def lam(S):
    return len(S) - rank_f2(list(S))


def dlt(S):
    if len(S) == 1:
        return 0
    return (len(S) - 1) - rank_f2([p ^ S[0] for p in S[1:]])


def faces(S):
    return [S[:i] + S[i + 1:] for i in range(len(S))] if len(S) > 1 else []


FACES = {c: faces(c) for c in ALL}


def homology_total(cells_by_dim, rankfn):
    idx = {q: {c: i for i, c in enumerate(cs)} for q, cs in cells_by_dim.items()}
    ranks = {}
    for q in sorted(cells_by_dim):
        if q == 0:
            ranks[q] = 0
            continue
        low = idx.get(q - 1, {})
        rows = []
        for c in cells_by_dim[q]:
            m = 0
            for f in FACES[c]:
                if f in low:
                    m |= 1 << low[f]
            rows.append(m)
        ranks[q] = rankfn(rows, len(low))
    return sum(len(cs) - ranks.get(q, 0) - ranks.get(q + 1, 0)
               for q, cs in cells_by_dim.items())


def rank_bitmask(rows, ncol):
    return rank_f2(rows)


def rank_galois(rows, ncol):
    if not rows or ncol == 0:
        return 0
    GF = galois.GF(2)
    M = [[(r >> j) & 1 for j in range(ncol)] for r in rows]
    return int(np.linalg.matrix_rank(GF(M)))


def D_of(levelmap, rankfn):
    lv = {}
    for c in ALL:
        lv.setdefault(levelmap[c], {}).setdefault(DIMOF[c], []).append(c)
    e1 = sum(homology_total(d, rankfn) for d in lv.values())
    einf = homology_total(CELLS, rankfn)
    return e1 - einf


LAM = {c: lam(c) for c in ALL}
DLT = {c: dlt(c) for c in ALL}

lines = []
lines.append("=" * 74)
lines.append("仿射化洗掉了什么 · GL(3,2) vs AGL(3,2)")
lines.append("=" * 74)

# ---------- [I] 群与轨道 ----------
mats = []
for cols in product(range(8), repeat=3):
    if rank_f2(list(cols)) == 3:
        mats.append(cols)
GL = []
for cols in mats:
    perm = []
    for p in range(8):
        v = 0
        for i in range(3):
            if (p >> i) & 1:
                v ^= cols[i]
        perm.append(v)
    GL.append(tuple(perm))
GL = list(dict.fromkeys(GL))
AGL = list(dict.fromkeys(
    tuple(perm[p] ^ t for p in range(8)) for perm in GL for t in range(8)))

lines.append(f"  |GL(3,2)|  = {len(GL)}   (应 168)")
lines.append(f"  |AGL(3,2)| = {len(AGL)}   (应 1344)")
i1 = len(GL) == 168 and len(AGL) == 1344
lines.append(f"  I1 控制臂: {'PASS' if i1 else 'FAIL — 群构造有错, 全部作废'}")


def orbits(cells, group):
    seen, orbs = set(), []
    for c in cells:
        if c in seen:
            continue
        o = {tuple(sorted(g[p] for p in c)) for g in group}
        orbs.append(o)
        seen |= o
    return orbs


lines.append("")
lines.append("--- I3  逐维轨道普查 ---")
lines.append("   维  胞数   GL 轨道 (大小)            AGL 轨道 (大小)      合并掉")
washed_total = 0
for q in range(4):
    og = orbits(CELLS[q], GL)
    oa = orbits(CELLS[q], AGL)
    washed = len(og) - len(oa)
    washed_total += washed
    lines.append(f"   {q}  {len(CELLS[q]):>4}   {len(og):>2} 个 "
                 f"{sorted(len(o) for o in og)!s:<24} "
                 f"{len(oa):>2} 个 {sorted(len(o) for o in oa)!s:<16} {washed:>3}")
lines.append(f"  合计: GL 分成的类比 AGL 多 {washed_total} 个 "
             f"⟹ 仿射化合并掉 {washed_total} 个区分")

lines.append("")
lines.append("--- I2  14 个 2-平面上的最小实例 ---")
flats = [t for t in CELLS[3] if t[0] ^ t[1] ^ t[2] ^ t[3] == 0]
og = orbits(flats, GL)
oa = orbits(flats, AGL)
lines.append(f"  GL  轨道 {len(og)} 个, 大小 {sorted(len(o) for o in og)}")
lines.append(f"  AGL 轨道 {len(oa)} 个, 大小 {sorted(len(o) for o in oa)}")
i2 = sorted(len(o) for o in og) == [7, 7] and sorted(len(o) for o in oa) == [14]
lines.append(f"  I2  GL: 7+7 / AGL: 14 : {'PASS' if i2 else 'FAIL'}")
lines.append("      ⟹ 洗掉的恰是「含不含原点」这一个 S^0.")

# ---------- [J] 同剖面阴性对照 ----------
lines.append("")
lines.append("=" * 74)
lines.append("[J] 同剖面阴性对照 (补辖域②)")
lines.append("=" * 74)
D_lam = D_of(LAM, rank_bitmask)
D_dlt = D_of(DLT, rank_bitmask)
lines.append(f"  D(lambda) = {D_lam}   D(delta) = {D_dlt}")


def valid(lv):
    return all(lv[f] <= lv[c] for c in ALL for f in FACES[c])


Ds = []
cur = dict(LAM)
for trial in range(200):
    m = dict(LAM)
    # 只在同维内交换层号 ==> 剖面逐格不变
    for _ in range(400):
        q = random.randrange(4)
        a, b = random.sample(CELLS[q], 2)
        if m[a] == m[b]:
            continue
        m[a], m[b] = m[b], m[a]
        if not valid(m):
            m[a], m[b] = m[b], m[a]
    Ds.append(D_of(m, rank_bitmask))
lines.append(f"  同剖面随机重排 200 次: min {min(Ds)}  max {max(Ds)}  "
             f"均值 {sum(Ds)/len(Ds):.1f}")
ge = sum(1 for d in Ds if d >= D_lam)
lines.append(f"  D >= D(lambda) = {D_lam} 的次数: {ge}/200")
j1 = ge == 0
lines.append(f"  J1: {'PASS — lambda 的 26 不是剖面造成的' if j1 else 'FAIL — lambda 判死'}")

# ---------- [K] 第二臂 ----------
lines.append("")
lines.append("=" * 74)
lines.append("[K] 第二臂 · galois GF(2) 秩 (补辖域③)")
lines.append("=" * 74)
if not HAVE_G:
    lines.append(f"  galois 不可用: {_ERR}  ⟹ 来源数仍为 1, 照报.")
    k1 = False
else:
    D_lam2 = D_of(LAM, rank_galois)
    D_dlt2 = D_of(DLT, rank_galois)
    lines.append(f"  第二臂: D(lambda) = {D_lam2}   D(delta) = {D_dlt2}")
    lines.append(f"  第一臂: D(lambda) = {D_lam}    D(delta) = {D_dlt}")
    k1 = (D_lam2 == D_lam) and (D_dlt2 == D_dlt)
    lines.append(f"  K1: {'PASS — 来源数 1 -> 2' if k1 else 'FAIL — 两臂不一致'}")

lines.append("")
lines.append("=" * 74)
lines.append("闸汇总")
lines.append("=" * 74)
for nm, ok in (("I1 |GL|=168 |AGL|=1344", i1),
               ("I2 2-平面 GL 7+7 / AGL 14", i2),
               ("J1 同剖面对照 D<26", j1),
               ("K1 第二臂一致", k1)):
    lines.append(f"  {nm}: {'PASS' if ok else 'FAIL'}")
lines.append(f"  I3 仿射化合并掉的区分总数 = {washed_total}")

out = "\n".join(lines)
print(out)
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write(out + "\n")
