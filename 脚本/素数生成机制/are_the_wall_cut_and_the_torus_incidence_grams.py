# -*- coding: utf-8 -*-
"""墙截断 C 与周期面图 A_per 是否都是关联阵 Gram：M ＝ 2, 3 上 C ＋ 3I ＝ N_Cᵀ N_C 与 A_per ＋ 3I ＝ N_perᵀ N_per 逐元相等。

构造：逐字复用 `素数生成机制/does_the_mirror_sector_equal_the_cut.py` 的 geom(M) / mats(M)（不改）：
      A_per ＝ 周期面图（N ＝ 2M，20N³ 面），C ＝ 两镜面间（重心 0 < x < M）诱导子图，S₋ ＝ C − A[rep, R·rep]。
      N_per ＝ 环面面复形的边–面关联阵（边 ＝ 顶点对，按 canonical 顶点），N_C ＝ N_per 限到 rep 列（去掉空行）。
预期（先写后跑）：P1 A_per ＋ 3I ＝ N_perᵀN_per · P2 C ＋ 3I ＝ N_CᵀN_C（皆整数逐元）· P3 #边 ＝ 14N³（per）、14MN² ＋ 2N²（C）
      P4 rank_{𝔽_p} N ＝ #边（p ＝ 5,7,11,13）⟹ dim ker_{𝔽_p}(X＋3I) ＝ F − E 对 A_per、C（K5 推论；Nᵀ 单射 ⟹ ker NᵀN ＝ ker N）
      对照 canon §1.10 表的 ℚ 值：A_per 384 / 1296，C 160 / 576。
FAIL 格（预注册）：任一不相等。
证伪臂：S₋ ＋ 3I 与 N_CᵀN_C 必须不相等（S₋ ＝ C − P，P ≠ 0）。
"""
import os, sys, itertools, time
import numpy as np
import scipy.sparse as sps
import flint
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = HERE
sys.path.insert(0, SRC)
import does_the_mirror_sector_equal_the_cut as MS  # noqa: E402
OUT = os.path.join(HERE, "are_the_wall_cut_and_the_torus_incidence_grams_results.txt")
LOG = []
def say(s=""):
    print(s, flush=True); LOG.append(s)

def incidence(faces, cols):
    rows = {}
    for c, f in enumerate(cols):
        for e in itertools.combinations(sorted(faces[f]), 2):
            rows.setdefault(e, []).append(c)
    r, cc = [], []
    for k, fl in enumerate(rows.values()):
        r += [k] * len(fl); cc += fl
    return sps.csr_matrix((np.ones(len(r), dtype=np.int64), (r, cc)), shape=(len(rows), len(cols)))

def rank_modp(Nm, p):
    M = flint.nmod_mat(Nm.shape[0], Nm.shape[1], [int(x) for x in Nm.toarray().ravel()], p)
    return M.rank()

say("C＋3I ＝ N_CᵀN_C · A_per＋3I ＝ N_perᵀN_per")
allok = True; arm_ok = True
QVAL = {(2, "Aper"): 384, (3, "Aper"): 1296, (2, "C"): 160, (3, "C"): 576}
for M in (2, 3):
    t0 = time.time()
    N, faces, idx, bx = MS.geom(M)
    Nn, n, A, Rp, comm, fixed, rep, onm, bx2 = MS.mats(M)
    Ai = A.astype(np.int64)
    I = np.eye(n, dtype=np.int64)
    Nper = incidence(faces, list(range(n)))
    G = (Nper.T @ Nper).toarray()
    p1 = np.array_equal(G, Ai + 3 * I)
    C = Ai[np.ix_(rep, rep)]
    Sm = C - Ai[np.ix_(rep, Rp[rep])]
    NC = incidence(faces, list(rep))
    GC = (NC.T @ NC).toarray()
    m = len(rep)
    p2 = np.array_equal(GC, C + 3 * np.eye(m, dtype=np.int64))
    arm_eq = np.array_equal(GC, Sm + 3 * np.eye(m, dtype=np.int64))
    Eper, EC = Nper.shape[0], NC.shape[0]
    p3 = Eper == 14 * N ** 3 and EC == 14 * M * N * N + 2 * N * N
    say(f"M={M} N={N}: faces={n} rep={m} · P1 A_per+3I==N_perᵀN_per {p1} · P2 C+3I==N_CᵀN_C {p2} · "
        f"#边 per={Eper} (14N³={14*N**3}) C={EC} (14MN²+2N²={14*M*N*N+2*N*N}) · 证伪臂 S₋+3I==N_CᵀN_C {arm_eq}（应 False）")
    p4 = True
    for p in (5, 7, 11, 13):
        rp_, rc_ = rank_modp(Nper, p), rank_modp(NC, p)
        kp, kc = n - rp_, m - rc_
        ok = rp_ == Eper and rc_ == EC and kp == QVAL[(M, "Aper")] and kc == QVAL[(M, "C")]
        p4 &= ok
        say(f"   p={p}: rank N_per={rp_}/{Eper} rank N_C={rc_}/{EC} ⟹ F−rank: A_per {kp} (canon ℚ {QVAL[(M,'Aper')]}) · C {kc} (canon ℚ {QVAL[(M,'C')]}) {'✓' if ok else '✗'}")
    say(f"   P4 {p4} · {time.time()-t0:.1f}s")
    allok &= p1 and p2 and p3 and p4
    arm_ok &= not arm_eq
head = f"VERDICT: {'命题成立' if allok else '命中 FAIL 格'} · M=2,3 两恒等式逐元成立 · rank_p N = E (p=5..13) · 臂 {'FAIL（预期）' if arm_ok else 'PASS（异常）'}"
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join([head] + LOG) + "\n")
print(head)
