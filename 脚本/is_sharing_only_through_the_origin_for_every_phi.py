"""
is_sharing_only_through_the_origin_for_every_phi.py

算什么：典范标号下（`observation_origin_five_followups.py` Q2）T 面集的读数是
        「重数 ≥2 的面 ＝ 恰为退化面（三点共线）或穿过观察原点的面」。
        本脚本对换标号 φ（全体拷贝用同一个 φ，`W³ §1.6` 的搜索空间）逐一重算，看这条是否结构性成立。
        两个面集：FANO（2-胞层）· T（3-胞层）。
        两个方向分开记：
          (⇒) 共享 ⟹ 退化或穿心：违反 ＝ 有共享的「真面」（非退化且不过原点）
          (⇐) 退化或穿心 ⟹ 共享：违反 ＝ 有独属的退化面或穿心面
辖域：φ 取合锁的 720 个（中点标号只在中点间置换 × 其余 5 标号间置换）与全部 8! = 40320 个。整数精确。
预注册：720 个合锁 φ 上 (⇒) 零违反；若有任一 φ 违反则 FAIL。(⇐) 不预注册，只报读数。
复现闸：φ = 恒等时，T 面集 88 张、重数 2 的 24 张（12 退化 ＋ 12 穿心），与 Q2 相同。
"""
import io
import itertools
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/is_sharing_only_through_the_origin_for_every_phi_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


src = io.open(SRC, encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
loc_B, FANO_S, T, wt = ns["loc_B"], ns["FANO_S"], ns["T"], ns["wt"]

LOC = [[loc_B(b, x)[1:] for x in range(8)] for b in range(8)]


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


_cache = {}


def kind(f):
    """'deg' 退化 · 'org' 非退化且含原点 · 'real' 其余。"""
    if f in _cache:
        return _cache[f]
    p, q, r = sorted(f)
    n = cross(sub(q, p), sub(r, p))
    if n == (0, 0, 0):
        k = "deg"
    elif dot(n, p) != 0:
        k = "real"
    else:
        s = [dot(cross(sub(b, a), sub((0, 0, 0), a)), n) for a, b in ((p, q), (q, r), (r, p))]
        k = "org" if (all(x >= 0 for x in s) or all(x <= 0 for x in s)) else "real"
    _cache[f] = k
    return k


def run(phi, lines):
    fc = Counter()
    for b in range(8):
        Lb = LOC[b]
        for L in lines:
            fc[frozenset(Lb[phi[x]] for x in L)] += 1
    v_fwd = sum(1 for f, m in fc.items() if m >= 2 and kind(f) == "real")
    v_bwd = sum(1 for f, m in fc.items() if m == 1 and kind(f) != "real")
    n_shared = sum(1 for m in fc.values() if m >= 2)
    kinds = Counter(kind(f) for f in fc)
    return v_fwd, v_bwd, n_shared, len(fc), kinds


LINES = {"FANO": [sorted(L) for L in FANO_S], "T": [sorted(L) for L in T]}
MIDS = [x for x in range(8) if wt(x) == 2]
REST = [x for x in range(8) if wt(x) != 2]


def locked_phis():
    for pm in itertools.permutations(MIDS):
        for pr in itertools.permutations(REST):
            phi = list(range(8))
            for a, b in zip(MIDS, pm):
                phi[a] = b
            for a, b in zip(REST, pr):
                phi[a] = b
            yield tuple(phi)


log("=" * 78)
log("is_sharing_only_through_the_origin_for_every_phi")
log("=" * 78)
v1, v2, ns_, nf, kd = run(tuple(range(8)), LINES["T"])
ok_rep = nf == 88 and ns_ == 24 and v1 == 0 and v2 == 0
log(f"复现闸 · φ=恒等 · T 面 {nf} · 共享 {ns_} · (⇒)违反 {v1} · (⇐)违反 {v2} · 面型 {dict(kd)}  "
    f"{'PASS' if ok_rep else 'FAIL'}")

for space, gen in (("合锁 720", locked_phis), ("全部 40320", lambda: itertools.permutations(range(8)))):
    for lname in ("FANO", "T"):
        tot = 0
        fwd_bad = 0
        bwd_bad = 0
        hist_shared = Counter()
        hist_fwd = Counter()
        for phi in gen():
            tot += 1
            a, b, s, _, _ = run(phi, LINES[lname])
            fwd_bad += a > 0
            bwd_bad += b > 0
            hist_shared[s] += 1
            hist_fwd[a] += 1
        log()
        log(f"[{space} · {lname}] φ 数 {tot}")
        log(f"   (⇒) 有共享真面的 φ：{fwd_bad}   共享真面张数分布 {dict(sorted(hist_fwd.items()))}")
        log(f"   (⇐) 有独属退化／穿心面的 φ：{bwd_bad}")
        log(f"   共享面张数分布 {dict(sorted(hist_shared.items()))}")
        if space == "合锁 720":
            log(f"   预注册 (⇒) 零违反：{'PASS' if fwd_bad == 0 else 'FAIL'}")

with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")


# ── 那 42 个（T 面集 (⇒) 零违反的合锁 φ）是谁 ──
FANO_SET = {frozenset(L) for L in FANO_S}


def preserves_fano(phi):
    return {frozenset(phi[x] for x in L) for L in FANO_SET} == FANO_SET


def odd_counts(phi):
    fcF = Counter()
    for b in range(8):
        for L in LINES["FANO"]:
            fcF[frozenset(LOC[b][phi[x]] for x in L)] += 1
    ec = Counter()
    for f in fcF:
        for p in itertools.combinations(sorted(f), 2):
            ec[frozenset(p)] += 1
    oddE = sum(1 for v in ec.values() if v % 2)
    fcT = Counter()
    for b in range(8):
        for L in LINES["T"]:
            fcT[frozenset(LOC[b][phi[x]] for x in L)] += 1
    oddF = sum(1 for v in fcT.values() if v % 2)
    return oddE, oddF


good = []
rest = []
for phi in locked_phis():
    a, b, _, _, _ = run(phi, LINES["T"])
    (good if a == 0 else rest).append(phi)
log()
log(f"T 面集 (⇒) 零违反的合锁 φ：{len(good)} 个")
log(f"   其中保 Fano 线集的：{sum(preserves_fano(p) for p in good)} · 其余 {len(rest)} 个中保 Fano 线集的：{sum(preserves_fano(p) for p in rest)}")
log(f"   (2-胞层奇棱, 3-胞层奇面) 分布 · 零违反组 = {dict(Counter(odd_counts(p) for p in good))}")
log(f"   (2-胞层奇棱, 3-胞层奇面) 分布 · 其余组   = {dict(Counter(odd_counts(p) for p in rest))}")
both = sum(1 for p in good if run(p, LINES["T"])[1] == 0)
log(f"   零违反组里 (⇐) 也零违反的：{both}")
with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
