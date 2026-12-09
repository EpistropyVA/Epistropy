"""
who_shares_the_faces_through_the_origin.py

算什么：`W³ §1.6` ② 把 3-胞层（T 面集）闭链空间写成 29 ＝ 17 ⊕ 12，12 维每维一张穿观察原点的面；
        ③ 写 T 中重数 2 的面 ＝ 12 退化 ＋ 12 穿原点。两句合读 ⟹ 「原点在面上」的闭链 ＝ 用到拷贝间共享真面的闭链。
        本脚本逐面读出：每张穿原点面由哪几份拷贝、以哪条线（FANO／孪生）、以什么线型给出，落在哪张 σ_d 镜面上，
        两份拷贝的卦限差 b⊕b' 是什么。
辖域：典范标号（φ ＝ 恒等），正规基，构造取自 `why_the_rigid_shell_cannot_close_orbit_reading.py`（与
      `is_sharing_only_through_the_origin_for_every_phi.py` 同一取法）。整数精确。
预注册：
  P1 穿原点面 12 张，每张重数恰 2。
  P2 每张的两份拷贝卦限差 wt(b⊕b') ＝ 2（棱邻），且 12 张 ↔ 12 个棱邻拷贝对为双射。
  P3 每张穿原点面在两份拷贝里都来自 FANO 线（基·中·e₇ 型），不来自孪生。
  P4 每张 σ_d 镜面恰 2 张。
证伪臂：只打乱一份拷贝的标号，P2 的双射应被破坏。
"""
import io
import itertools
import random
from collections import Counter, defaultdict

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/who_shares_the_faces_through_the_origin_results.txt"
_LOG = []


def log(msg=""):
    print(str(msg), flush=True)
    _LOG.append(str(msg))


src = io.open(SRC, encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
loc_B, FANO_S, T, wt = ns["loc_B"], ns["FANO_S"], ns["T"], ns["wt"]

FANO = {frozenset(L) for L in FANO_S}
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
        return None
    s = [dot(cross(sub(b, a), sub((0, 0, 0), a)), n) for a, b in ((p, q), (q, r), (r, p))]
    if all(x >= 0 for x in s) or all(x <= 0 for x in s):
        g = [abs(c) for c in n if c]
        k = g[0]
        for c in g:
            while c:
                k, c = c, k % c
        n = tuple(c // k for c in n)
        if next(c for c in n if c) < 0:
            n = tuple(-c for c in n)
        return n
    return None


def ltype(L):
    w = sorted(wt(x) for x in L)
    name = {0: "缺", 1: "基", 2: "中", 3: "e7"}
    return "·".join(name[x] for x in w)


def analyse(LOC):
    occ = defaultdict(list)
    for b in range(8):
        for L in LINES:
            f = frozenset(LOC[b][x] for x in L)
            occ[f].append((b, "FANO" if frozenset(L) in FANO else "TWIN", ltype(L)))
    rows = []
    for f, lst in occ.items():
        n = through_origin(f)
        if n is not None:
            rows.append((n, sorted(f), lst))
    return rows


def report(rows, verbose):
    pairs = Counter()
    planes = Counter()
    ok1 = len(rows) == 12 and all(len(l) == 2 for _, _, l in rows)
    ok3 = True
    for n, f, lst in sorted(rows):
        planes[n] += 1
        bs = [b for b, _, _ in lst]
        if len(bs) == 2:
            pairs[frozenset(bs)] += 1
        if any(src != "FANO" or t != "基·中·e7" for _, src, t in lst):
            ok3 = False
        if verbose:
            d = bs[0] ^ bs[1] if len(bs) == 2 else None
            log(f"  法向 {n}  面 {f}  拷贝 {[format(b, '03b') for b in bs]}"
                f"  b⊕b'={format(d, '03b') if d is not None else '-'}  来源 {[(s, t) for _, s, t in lst]}")
    edge_pairs = {frozenset((a, b)) for a in range(8) for b in range(8) if wt(a ^ b) == 2}
    ok2 = set(pairs) == edge_pairs and all(v == 1 for v in pairs.values())
    ok4 = len(planes) == 6 and all(v == 2 for v in planes.values())
    return ok1, ok2, ok3, ok4, pairs, planes


LOC = [[loc_B(b, x)[1:] for x in range(8)] for b in range(8)]
log("== 典范标号：12 张穿原点面逐面 ==")
rows = analyse(LOC)
ok1, ok2, ok3, ok4, pairs, planes = report(rows, True)
log(f"\n穿原点面 {len(rows)} 张 · 重数分布 {Counter(len(l) for _, _, l in rows)}")
log(f"共享拷贝对 {len(pairs)} 个 · 卦限差重量分布 {Counter(wt(min(p) ^ max(p)) for p in pairs)}")
log(f"σ_d 镜面 {len(planes)} 张 · 每张面数 {sorted(planes.values())}")
log(f"P1 12 张且重数 2 : {'PASS' if ok1 else 'FAIL'}")
log(f"P2 ↔ 12 个棱邻对双射 : {'PASS' if ok2 else 'FAIL'}")
log(f"P3 两份都来自 FANO 基·中·e7 : {'PASS' if ok3 else 'FAIL'}")
log(f"P4 每张 σ_d 恰 2 张 : {'PASS' if ok4 else 'FAIL'}")
fix = 0
for n, f, lst in rows:
    b1, b2 = lst[0][0], lst[1][0]
    # 把拷贝 b1 的 8 个位置送到 b2 的同标号位置的那个逐坐标变号
    s = tuple(1 if LOC[b1][0][i] == LOC[b2][0][i] else -1 for i in range(3))
    carries = all(tuple(s[i] * LOC[b1][x][i] for i in range(3)) == LOC[b2][x] for x in range(8))
    fixes = {tuple(s[i] * p[i] for i in range(3)) for p in f} == set(f)
    if carries and fixes and s.count(-1) == 2:
        fix += 1
log(f"P5（补验）拷贝 b→b′ 的逐坐标变号是二坐标变号（绕一坐标轴 π 转动）且固定该面 : {fix}/{len(rows)}")

log("\n== 证伪臂：只打乱拷贝 000 的标号（3 次随机） ==")
rng = random.Random(0)
for t in range(3):
    perm = list(range(8))
    rng.shuffle(perm)
    L2 = [row[:] for row in LOC]
    L2[0] = [LOC[0][perm[x]] for x in range(8)]
    r2 = analyse(L2)
    o1, o2, o3, o4, p2, _ = report(r2, False)
    log(f"  perm {perm}: 穿原点面 {len(r2)} · 共享对 {len(p2)} · P2 {'PASS' if o2 else 'FAIL'}")

io.open(OUT_PATH, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
