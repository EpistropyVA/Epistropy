"""
who_closes_the_shared_tetrahedron_skeleton.py

算什么：同宇称三份拷贝的三重交 ＝ 一个正四面体的 1-骨架（4 点 6 棱 0 面，`where_does_the_three_copy_content_come_from.py`）。
        问：① 该四面体的 4 张面（以其 4 个角为顶点的三角形）在 T 面集中是否存在，由哪些拷贝给出、那些拷贝什么宇称、
               来自 FANO 线还是孪生线；
            ② 同宇称三元组 S 加一份异宇称拷贝 c 时，k 阶新闭链（减全部真子集之张成）为 1 的那几例，c 是不是恰为
               给出该四面体面的拷贝；
            ③ 全 8! 中「0 满 1 满」的 336 个 φ：φ 把 FANO 线集映到 FANO 线集（168）或映到孪生线集（另 168）？
辖域：典范标号、正规基，构造取自源脚本；𝔽₂。
预注册（运行前写）：
  W1 四面体 T± 的 4 张面全在 T 中，全部来自孪生线，给出者全是**异宇称**拷贝（FAIL 格：若有同宇称给出者）。
  W2 (1,3)／(3,1) 中新闭链 1 的 4＋4 例，c 恰为给出该三元组四面体面的那份异宇称拷贝。
  W3 另 168 个 φ 把 FANO 线集整体映到孪生线集（336 ＝ 保 T 线集，168 保两族、168 互换）。
证伪臂：W3 对全 8! 里不满足「0 满 1 满」的 φ 抽 200 个，保 T 线集者应为 0。
"""
import io
import itertools
import random
import runpy
import contextlib
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/who_closes_the_shared_tetrahedron_skeleton_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(BASE + "/where_does_the_three_copy_content_come_from.py")
    h = runpy.run_path(BASE + "/does_the_handshake_live_in_no_single_copy.py")
    s = runpy.run_path(BASE + "/is_sharing_only_through_the_origin_for_every_phi.py")
wt, inter, FACES_OF, LOC = g["wt"], g["inter"], g["FACES_OF"], h["LOC"]
FANO = {frozenset(L) for L in s["FANO_S"]}
LINES = [frozenset(L) for L in h["LINES"]]
TWIN = {L for L in LINES if L not in FANO}
joint_new = h["joint_new"]

# ① 四面体面的给出者
log("== ① 同宇称三元组共握四面体的 4 张面 ==")
W1 = True
for par in (0, 1):
    cls = [b for b in range(8) if wt(b) % 2 == par]
    S = tuple(cls[:3])
    V, E, F = inter(S)
    corners = sorted(next(iter(v)) for v in V)
    for tri in itertools.combinations(corners, 3):
        f = frozenset(tri)
        givers = []
        for b in range(8):
            for L in LINES:
                if frozenset(LOC[b][x] for x in L) == f:
                    givers.append((format(b, "03b"), "奇" if wt(b) % 2 else "偶", "FANO" if L in FANO else "孪生"))
        same = [x for x in givers if (x[1] == "奇") == bool(par)]
        W1 &= bool(givers) and not same and all(x[2] == "孪生" for x in givers)
        log(f"  三元组宇称 {'奇' if par else '偶'} · 面 {sorted(tri)} · 给出者 {givers}")
log(f"W1 四面体面全在 T、全来自孪生、给出者全异宇称 : {'PASS' if W1 else 'FAIL'}")

# ② (1,3) 新闭链 1 的 c 是否恰为面的给出者
log("\n== ② 同宇称三元组 ＋ 一份异宇称拷贝 ==")
rows = Counter()
W2 = True
for par in (0, 1):
    cls = [b for b in range(8) if wt(b) % 2 == par]
    other = [b for b in range(8) if wt(b) % 2 != par]
    for S in itertools.combinations(cls, 3):
        V, E, F = inter(S)
        corners = [next(iter(v)) for v in V]
        tri_faces = {frozenset(t) for t in itertools.combinations(corners, 3)}
        for c in other:
            gives = len(tri_faces & FACES_OF[c])
            n = joint_new(tuple(sorted(S + (c,))))
            rows[(n, gives)] += 1
            if (n == 1) != (gives > 0):
                W2 = False
log(f"  (k 阶新闭链, c 给出的四面体面数) : 例数 {dict(rows)}")
log(f"W2 新闭链 1 ⟺ c 给出该四面体的面 : {'PASS' if W2 else 'FAIL'}")

# ③ 336 个 φ 的线集去向
log("\n== ③ 「0 满 1 满」的 φ 与两族线 ==")
Tset = FANO | TWIN
def image(phi, Ls):
    return {frozenset(phi[x] for x in L) for L in Ls}
cnt = Counter()
for phi in itertools.permutations(range(8)):
    if image(phi, Tset) != Tset:
        continue
    cnt["保FANO" if image(phi, FANO) == FANO else ("FANO→孪生" if image(phi, FANO) == TWIN else "混")] += 1
log(f"  保 T 线集的 φ（全 8!）: {dict(cnt)} · 合计 {sum(cnt.values())}")
W3 = cnt.get("保FANO", 0) == 168 and cnt.get("FANO→孪生", 0) == 168 and not cnt.get("混", 0)
log(f"W3 336 ＝ 168 保两族 ＋ 168 互换 : {'PASS' if W3 else 'FAIL'}")
fp = s["kind"]
Lt = h["LINES"]
def share_sig(phi):
    fc = Counter()
    for b in range(8):
        for L in Lt:
            fc[frozenset(s["LOC"][b][phi[x]] for x in L)] += 1
    k = Counter(fp(f) for f, m in fc.items() if m >= 2)
    return (k["deg"], k["org"], k["real"])
sig_T = Counter()
for phi in itertools.permutations(range(8)):
    if image(phi, Tset) == Tset:
        sig_T[share_sig(phi)] += 1
log(f"  保 T 线集的 φ 的共享签名 (deg,org,real): {dict(sig_T)}")
rng = random.Random(0)
bad = 0
perms = list(itertools.permutations(range(8)))
for phi in rng.sample(perms, 400):
    if share_sig(phi) != (12, 12, 0) and image(phi, Tset) == Tset:
        bad += 1
log(f"证伪臂：随机 400 个 φ 中「非 0满1满 却保 T 线集」: {bad}（预期 0）")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
