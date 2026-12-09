# -*- coding: utf-8 -*-
"""分母素数的来源因子换表示（A_open → A_quot）后是否改变：素数归属相对 A_open。L ＝ 3 算 char(A_quot) 的各不可约因子在 −3 处的值，
看 41、7 的来源因子是否换（命题：「归属依赖表示」——换表示（A_open → A_quot）后来源因子会变）。

构造：A_open 与 B_S 逐字取自 `角亏格与边界微扰/bcc_wall_mismatch_is_wall_edge_incidence.py` 的 build_BS（其内部复用
      bcc_lemma_A_prime_exact 的 build_open / build_torus，不改）；A_quot ＝ A_open ＋ Σ_{S≠∅} B_S（§1.5 记：M ＝ A_quot − A_open）。
      char 用 python-flint fmpz_mat.charpoly（精确），因子用 fmpz_poly.factor。q(0) := ∏_{f ≠ x＋3} f(−3)（每个不同不可约因子一次）。
预期（先写后跑）：
  P0 校准：A_open 的因子表与 canon §1.3 一致（11 个不同因子；41 ← 7 次因子 f(−3) ＝ −3280；7 ← x²−2 与 11 次因子乙）
  P1 A_quot：x＋3 的重数 ＝ 108（桥引理：两侧平带同为 V）；δ(3) 分母素数 {2,3,5,7,11,13,17,41} ⊆ q_quot(0) 的素因子
  P2 逐素数来源表（41、7、5、11、13、17），与 A_open 并排
FAIL 格（预注册）：41 仍只来自同一个 7 次因子（与 A_open 的 7 次因子逐系数相同）且 7 仍有 x²−2 一源
                   ⟹ 「归属依赖表示」撤回。
证伪臂：判「同一因子」的比较器对 A_open 自身必须报「同一」（自比），对 A_open 的 7 次因子 vs 11 次因子必须报「不同」。
"""
import os, sys, time
import numpy as np
import flint
import sympy
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = HERE
sys.path.insert(0, SRC)
import bcc_wall_mismatch_is_wall_edge_incidence as WM  # noqa: E402
OUT = os.path.join(HERE, "does_the_prime_source_factor_change_from_open_to_quotient_results.txt")
LOG = []
def say(s=""):
    print(s, flush=True); LOG.append(s)

def factor_table(A):
    t0 = time.time()
    cp = flint.fmpz_mat(A.tolist()).charpoly()
    c, facs = cp.factor()
    rows = []
    for f, m in facs:
        coeffs = [int(f[i]) for i in range(f.degree() + 1)]
        val = int(f(-3))
        rows.append({"deg": f.degree(), "mult": m, "coeffs": tuple(coeffs), "f(-3)": val, "poly": str(f)})
    rows.sort(key=lambda r: (r["deg"], r["coeffs"]))
    return rows, time.time() - t0
def same_factor(r1, r2): return r1["coeffs"] == r2["coeffs"]
def sources(rows, p):
    return [r for r in rows if r["f(-3)"] != 0 and r["f(-3)"] % p == 0]
def short(r):
    return f"deg {r['deg']}(×{r['mult']}) f(−3)={r['f(-3)']}"

say("素数归属：A_open vs A_quot（L=3）")
faces, A_open_sp, B = WM.build_BS(3)
A_open = A_open_sp.toarray().astype(np.int64)
Msum = sum(b.toarray().astype(np.int64) for b in B.values())
A_quot = A_open + Msum
say(f"n = {A_open.shape[0]} · nnz(M) = {int(np.count_nonzero(Msum))}（canon 908）· A_quot 对称 {bool((A_quot == A_quot.T).all())}")
ro, to = factor_table(A_open)
rq, tq = factor_table(A_quot)
say(f"charpoly+factor: A_open {to:.1f}s · A_quot {tq:.1f}s")
for name, rows in (("A_open", ro), ("A_quot", rq)):
    say(f"{name}: {len(rows)} 个不同不可约因子 · Σ deg·mult = {sum(r['deg']*r['mult'] for r in rows)}")
    for r in rows:
        fz = sympy.factorint(abs(r["f(-3)"])) if r["f(-3)"] != 0 else "—"
        say(f"   deg={r['deg']:3d} mult={r['mult']:4d} f(−3)={r['f(-3)']:>14} {fz} · {r['poly'][:90]}")
def q0(rows):
    v = 1
    for r in rows:
        if r["f(-3)"] != 0: v *= r["f(-3)"]
    return v
qo, qq = q0(ro), q0(rq)
say(f"q_open(0) = {sympy.factorint(abs(qo))} · q_quot(0) = {sympy.factorint(abs(qq))}")
m3 = next(r["mult"] for r in rq if r["coeffs"] == (3, 1))
den_primes = [2, 3, 5, 7, 11, 13, 17, 41]
P1 = m3 == 108 and all(qq % p == 0 for p in den_primes)
say(f"P1 A_quot 中 x+3 重数 = {m3} · δ(3) 分母素数全整除 q_quot(0): {all(qq % p == 0 for p in den_primes)}")
# P0 calibration
f7o = [r for r in ro if r["deg"] == 7]
P0 = len(ro) == 11 and len(f7o) == 1 and f7o[0]["f(-3)"] == -3280
say(f"P0 A_open 校准（11 因子 · 7 次因子 f(−3)=−3280）: {P0}")
say("P2 逐素数来源（A_open | A_quot）：")
for p in (41, 7, 5, 11, 13, 17):
    so, sq = sources(ro, p), sources(rq, p)
    say(f"   {p:2d}: open [{'; '.join(short(r) for r in so)}] | quot [{'; '.join(short(r) for r in sq)}]")
s41o, s41q = sources(ro, 41), sources(rq, 41)
s7q = sources(rq, 7)
x2m2 = (-2, 0, 1)
same41 = len(s41q) == 1 and len(s41o) == 1 and same_factor(s41q[0], s41o[0])
x2_src7 = any(r["coeffs"] == x2m2 for r in s7q)
shared = [r for r in rq if any(same_factor(r, s) for s in ro)]
say(f"   41 在 A_quot 只来自与 A_open 同一个 7 次因子 : {same41} · 7 在 A_quot 仍有 x²−2 一源 : {x2_src7}")
say(f"   A_quot 与 A_open 共有的不可约因子 {len(shared)}/{len(rq)}: {[r['deg'] for r in shared]}")
fail_cell = same41 and x2_src7
# arm
arm_self = all(same_factor(r, r) for r in ro)
arm_diff = not same_factor(f7o[0], [r for r in ro if r["deg"] == 11][0])
say(f"证伪臂 比较器自比报同一 {arm_self} · 7 次 vs 11 次报不同 {arm_diff}")
verdict = "命中 FAIL 格（「归属依赖表示」撤回）" if fail_cell else "命题成立（归属随表示变）"
head = f"VERDICT: {verdict} · 41 同源 {same41} · 7 仍有 x²−2 源 {x2_src7} · x+3 重数 {m3} · 臂 {'正常' if arm_self and arm_diff else '异常'}"
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join([head] + LOG) + "\n")
print(head)
