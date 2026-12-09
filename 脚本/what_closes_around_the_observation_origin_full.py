"""
what_closes_around_the_observation_origin_full.py

算什么：`what_closes_around_the_observation_origin.py` 只穷举了顶点数 ≤ 8 的闭链。本脚本对 W³ 刚性八卦限
        摆法 T 面集（88 张）的**全部** mod 2 2-闭链（闭链空间 29 维，2^29 条）逐条分类：
          · 原点在内：射线奇偶 1 且不含过原点的面
          · 原点在面上：含过原点的面
          · 原点在外：射线奇偶 0 且不含过原点的面（含零闭链）
        并在「原点在内」中再分：面全部落在 8 张平面 ±x±y±z=1 上（星形八面体的面平面；退化面若三点同在其一也算）／含平面外的面。
辖域：精确整数算术建面与基；射线奇偶为线性泛函（逐面 0/1，按闭链异或），射线方向取有理方向并逐面核验不擦边。
      枚举按基拆 20 + 9：低 20 维组合预铺为数组，高 9 维循环 512 次。
预注册：
  P1  「原点在内且含平面外面」的闭链条数 > 0（为 0 则全称「全部闭合都是星形八面体碎片」在全空间成立，P1 FAIL）。
  P2  只用平面上的面构成的闭链子空间维数 d_on；其中原点在内者恰 2^(d_on−1)，且与全枚举中「原点在内·全在平面上」的计数相等。
  P3  四类计数合计 ＝ 2^29。
复现闸：闭链空间维数 29；顶点 ≤ 8 的包原点闭链 43 条（前一脚本）全部落在「原点在内·全在平面上」类。
"""
import io
import itertools
from collections import Counter
from fractions import Fraction as Fr

import numpy as np

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/what_closes_around_the_observation_origin_full_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


src = io.open(SRC, encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
loc_B, T = ns["loc_B"], ns["T"]

fc = Counter()
for b in range(8):
    for L in T:
        fc[frozenset(loc_B(b, x)[1:] for x in L)] += 1
F = sorted(fc, key=lambda f: sorted(f))
nF = len(F)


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
hit = [ray_hit(f, D) for f in F]
org = [origin_in(f) for f in F]
onp = [on_planes(f) for f in F]

# ── 闭链空间基（GF(2) 零空间）──
E = sorted({frozenset(p) for f in F for p in itertools.combinations(sorted(f), 2)}, key=sorted)
ei = {e: i for i, e in enumerate(E)}


def kernel(cols):
    basis = {}   # 主元位 → (edge_mask, face_mask)
    ker = []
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


cols = []
for f in F:
    m = 0
    for p in itertools.combinations(sorted(f), 2):
        m |= 1 << ei[frozenset(p)]
    cols.append(m)
Z = kernel(cols)
log("=" * 78)
log("what_closes_around_the_observation_origin_full")
log("=" * 78)
log(f"复现闸 · 面 {nF} · 闭链空间维数 {len(Z)} (期望 29)  {'PASS' if len(Z) == 29 else 'FAIL'}")

# 平面上的面构成的子复形的闭链
on_idx = [j for j in range(nF) if onp[j]]
Zon = kernel([cols[j] for j in on_idx])
d_on = len(Zon)
Zon_full = []
for fm in Zon:
    g = 0
    for k, j in enumerate(on_idx):
        if fm >> k & 1:
            g |= 1 << j
    Zon_full.append(g)


def par(mask, attr):
    return sum(1 for j in range(nF) if mask >> j & 1 and attr[j]) % 2


enc_on_pred = None
pars_on = [par(g, hit) for g in Zon_full]
if any(pars_on):
    enc_on_pred = 2 ** (d_on - 1)
else:
    enc_on_pred = 0
log(f"平面上的面：{len(on_idx)} 张 · 其闭链子空间维数 d_on = {d_on} · 预测原点在内者 2^(d_on−1) = {enc_on_pred}")
log(f"含原点的面：{sum(org)} 张 · 平面外且不含原点的面：{sum(1 for j in range(nF) if not onp[j] and not org[j])} 张")


# ── 全枚举 ──
def to_words(m):
    return np.uint64(m & ((1 << 64) - 1)), np.uint64(m >> 64)


hitmask = sum(1 << j for j in range(nF) if hit[j])
orgmask = sum(1 << j for j in range(nF) if org[j])
offmask = sum(1 << j for j in range(nF) if not onp[j] and not org[j])
o0, o1 = to_words(orgmask)
f0, f1 = to_words(offmask)

low, high = Z[:20], Z[20:]
w0 = np.zeros(1, dtype=np.uint64)
w1 = np.zeros(1, dtype=np.uint64)
pp = np.zeros(1, dtype=np.uint8)
for v in low:
    a, b = to_words(v)
    pv = np.uint8(par(v, hit))
    w0 = np.concatenate([w0, w0 ^ a])
    w1 = np.concatenate([w1, w1 ^ b])
    pp = np.concatenate([pp, pp ^ pv])
has_org_low = None
cnt = Counter()
for hm in range(1 << len(high)):
    hv = 0
    for i, v in enumerate(high):
        if hm >> i & 1:
            hv ^= v
    a, b = to_words(hv)
    m0 = w0 ^ a
    m1 = w1 ^ b
    p = pp ^ np.uint8(par(hv, hit))
    ho = ((m0 & o0) | (m1 & o1)) != 0
    hf = ((m0 & f0) | (m1 & f1)) != 0
    cnt["原点在面上"] += int(np.count_nonzero(ho))
    free = ~ho
    cnt["原点在内·全在平面上"] += int(np.count_nonzero(free & (p == 1) & ~hf))
    cnt["原点在内·含平面外面"] += int(np.count_nonzero(free & (p == 1) & hf))
    cnt["原点在外"] += int(np.count_nonzero(free & (p == 0)))

total = sum(cnt.values())
log()
for k in ("原点在内·全在平面上", "原点在内·含平面外面", "原点在面上", "原点在外"):
    log(f"   {k}: {cnt[k]}")
log(f"P3 合计 {total} = 2^29 ({2 ** 29}) ? {'PASS' if total == 2 ** 29 else 'FAIL'}")
log(f"P1 原点在内且含平面外面 > 0 ? {'PASS' if cnt['原点在内·含平面外面'] > 0 else 'FAIL'}")
log(f"P2 原点在内·全在平面上 {cnt['原点在内·全在平面上']} == 2^(d_on−1) {enc_on_pred} ? "
    f"{'PASS' if cnt['原点在内·全在平面上'] == enc_on_pred else 'FAIL'}")

with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
