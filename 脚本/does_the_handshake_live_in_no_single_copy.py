"""
does_the_handshake_live_in_no_single_copy.py

算什么：`Epistropy` T3 §0 协边观察（cobordant observation）判据——「n 个系统共享边界 ⟹ 联合事件内容不住在任何单个系统里」。
        在 W³ 刚性摆法的 T 面集（88 面，典范标号，正规基）上逐拷贝子集 S 取面集并集，算
          dim Z₂(S)（mod 2 闭链空间）· 其在 12 张穿原点面（同宇称握手面，`who_shares_the_faces_through_the_origin.py`）
          上的投影秩 r(S)。
        子集：单份 · 同宇称一对（棱邻） · 异宇称一对（面邻 wt1 · 对径 wt3） · 一个宇称类 4 份 · 全 8 份。
辖域：面的边界取组合边界（三点三棱，退化面照计），与 `what_closes_around_the_observation_origin_full.py` 同口径；
      复现闸：全 8 份 dim Z₂ ＝ 29、r ＝ 12。秩两臂：手写位掩码消元 ＋ galois。
预注册：
  Q1 单份拷贝 r ＝ 0。
  Q2 同宇称一对 r ≥ 1；异宇称一对 r ＝ 0。
  Q3 一个宇称类（4 份）r ＝ 6（该类 K₄ 的 6 条棱），两类之和 ＝ 12。
证伪臂：Q1 若对单份给出 r>0 即 FAIL 照报。
"""
import io
import itertools
from collections import Counter

import numpy as np
import galois

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/does_the_handshake_live_in_no_single_copy_results.txt"
_LOG = []


def log(msg=""):
    print(str(msg), flush=True)
    _LOG.append(str(msg))


src = io.open(SRC, encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
loc_B, T, wt = ns["loc_B"], ns["T"], ns["wt"]
LOC = [[loc_B(b, x)[1:] for x in range(8)] for b in range(8)]
LINES = [sorted(L) for L in T]


def sub(a, b):
    return tuple(a[i] - b[i] for i in range(3))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def through_origin(f):
    p, q, r = sorted(f)
    n = cross(sub(q, p), sub(r, p))
    if n == (0, 0, 0) or dot(n, p) != 0:
        return False
    s = [dot(cross(sub(b, a), sub((0, 0, 0), a)), n) for a, b in ((p, q), (q, r), (r, p))]
    return all(x >= 0 for x in s) or all(x <= 0 for x in s)


FACES_OF = [{frozenset(LOC[b][x] for x in L) for L in LINES} for b in range(8)]
ALL = set().union(*FACES_OF)
HS = sorted((f for f in ALL if through_origin(f)), key=sorted)


def rank_bitmask(rows):
    basis = {}
    r = 0
    for v in rows:
        while v:
            h = v.bit_length() - 1
            if h in basis:
                v ^= basis[h]
            else:
                basis[h] = v
                r += 1
                break
    return r


def rank_galois(M):
    if M.size == 0 or M.shape[0] == 0 or M.shape[1] == 0:
        return 0
    return int(np.linalg.matrix_rank(galois.GF2(M)))


def cycles(faces):
    """返回闭链空间基（以面索引向量表示），两臂核秩。"""
    faces = sorted(faces, key=sorted)
    edges = sorted({frozenset(e) for f in faces for e in itertools.combinations(sorted(f), 2)}, key=sorted)
    ei = {e: i for i, e in enumerate(edges)}
    nF, nE = len(faces), len(edges)
    D = np.zeros((nE, nF), dtype=np.uint8)
    for j, f in enumerate(faces):
        for e in itertools.combinations(sorted(f), 2):
            D[ei[frozenset(e)], j] ^= 1
    K = galois.GF2(D).null_space() if nF else galois.GF2(np.zeros((0, 0), dtype=np.uint8))
    K = np.array(K, dtype=np.uint8)
    rD_g = rank_galois(D)
    rD_b = rank_bitmask([int("".join(map(str, D[:, j])), 2) for j in range(nF)]) if nF else 0
    assert rD_g == rD_b, "秩两臂不一致"
    assert K.shape[0] == nF - rD_g
    return faces, K


def handshake_rank(faces, K):
    cols = [i for i, f in enumerate(faces) if f in set(HS)]
    if not cols or K.shape[0] == 0:
        return 0
    P = K[:, cols]
    rg = rank_galois(P)
    rb = rank_bitmask([int("".join(map(str, row)), 2) for row in P])
    assert rg == rb, "投影秩两臂不一致"
    return rg


def run(S):
    faces = set().union(*(FACES_OF[b] for b in S))
    fs, K = cycles(faces)
    n_hs = sum(1 for f in faces if f in set(HS))
    return len(faces), K.shape[0], n_hs, handshake_rank(fs, K)


log(f"握手面 {len(HS)} 张 · T 并集 {len(ALL)} 张")
F, z, h, r = run(range(8))
gate = (F, z, r) == (88, 29, 12)
log(f"复现闸 全 8 份: 面 {F} · dim Z₂ {z} · 握手面在场 {h} · 投影秩 {r}  {'PASS' if gate else 'FAIL'}")

rows = []
log("\n单份:")
for b in range(8):
    rows.append(("单", (b,), run([b])))
    log(f"  {b:03b}: 面/Z₂/握手在场/投影秩 = {rows[-1][2]}")

log("\n一对（按卦限差重量）:")
pair_by_w = {1: [], 2: [], 3: []}
for a, b in itertools.combinations(range(8), 2):
    res = run([a, b])
    pair_by_w[wt(a ^ b)].append(res)
for w in (1, 2, 3):
    log(f"  wt {w}: {len(pair_by_w[w])} 对 · 读数分布 {Counter(pair_by_w[w])}")

even = [b for b in range(8) if wt(b) % 2 == 0]
odd = [b for b in range(8) if wt(b) % 2 == 1]
re, ro = run(even), run(odd)
log(f"\n偶宇称类 {[format(b, '03b') for b in even]}: {re}")
log(f"奇宇称类 {[format(b, '03b') for b in odd]}: {ro}")

q1 = all(r[2][3] == 0 for r in rows)
q2 = all(x[3] >= 1 for x in pair_by_w[2]) and all(x[3] == 0 for w in (1, 3) for x in pair_by_w[w])
q3 = re[3] == 6 and ro[3] == 6
log(f"\nQ1 单份投影秩 0 : {'PASS' if q1 else 'FAIL'}")
log(f"Q2 同宇称对 ≥1 · 异宇称对 0 : {'PASS' if q2 else 'FAIL'}")
log(f"Q3 每宇称类 6 : {'PASS' if q3 else 'FAIL'}")

log("\n单份闭链的曲面读数（拷贝 000）:")
fs0, K0 = cycles(FACES_OF[0])
sup = [fs0[i] for i in range(len(fs0)) if K0[0][i]]
V0 = {p for f in sup for p in f}
E0 = {frozenset(e) for f in sup for e in itertools.combinations(sorted(f), 2)}
inc = Counter(sum(1 for f in sup if e <= f) for e in E0)
log(f"  支集面 {len(sup)} · V {len(V0)} · E {len(E0)} · χ {len(V0) - len(E0) + len(sup)} · 棱-面关联 {dict(inc)}")
log("  （K₇ 的 21 条棱全在、每棱 2 面、χ=0 ⟹ 环面：7 顶点不能三角剖分 Klein 瓶，Franklin 1934，外部定理）")

log("\n全部子集（按大小 k）：键 ＝ (奇宇称份数, 偶宇称份数)")
log("  累计 ＝ dim Z₂(S) − k（只减各份环面）· 新 ＝ dim Z₂(S) − dim span{Z₂(S′) : S′ ⊊ S}（k 阶新内容）· 投影 ＝ 穿原点面投影秩")


def joint_new(S):
    fs, K = cycles(set().union(*(FACES_OF[b] for b in S)))
    idx = {f: i for i, f in enumerate(fs)}
    rows = []
    for T_ in itertools.combinations(S, len(S) - 1):
        ft, Kt = cycles(set().union(*(FACES_OF[b] for b in T_)))
        for row in Kt:
            v = 0
            for j, bit in enumerate(row):
                if bit:
                    v |= 1 << idx[ft[j]]
            rows.append(v)
    return K.shape[0] - rank_bitmask(rows)


for k in range(2, 9):
    c = Counter()
    for S in itertools.combinations(range(8), k):
        F_, z_, h_, r_ = run(S)
        n_odd = sum(wt(b) % 2 for b in S)
        c[((n_odd, k - n_odd), z_ - k, joint_new(S), r_)] += 1
    log(f"  k={k}: " + " · ".join(f"{key[0]} 累计{key[1]}/新{key[2]}/投影{key[3]} ×{v}" for key, v in sorted(c.items())))
io.open(OUT_PATH, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
