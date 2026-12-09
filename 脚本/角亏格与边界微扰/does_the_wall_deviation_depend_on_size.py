"""does_the_wall_deviation_depend_on_size.py

算什么
    Part A（单墙 slab）：开 x（W 层）、y,z 周期（grid_n × grid_n 个 Bloch 动量）的真开边界 slab，
        直接对角化取最外层 face 偏差 dev_face(W)，与镜像预言 1+S1 比，W = 1..8，grid_n = 16 与 32。
        构造与 dev_face 的定义逐字复用 bcc_slab_rod_lemmas_BC.slab_face_deviation（同目录，不改）；
        参考值 1+S1 本脚本以 N_k=32 体内核现算（S1 := Tr[Π_xᵀ P_bulk(−1,0,0)]，三轴平均）。
    Part B（立方体）：角点 δ(L) 与「2L 环面核的镜像和」3(1+S1_{2L}) + 3·D2_{2L} + T3_{2L} 比，L = 3..6；
        S1_{2L} 等是把体内核换成 N_k = 2L 网格（即 2L 环面核）后的同一迹。δ(L) 取
        bcc_exact_rational_L4L5_saturation_results.txt 的精确分数（浮点 15 位）。
        依据：桥引理对每个 L 精确（开边界平带 ＝ 2L 环面商平带），故 δ(L) 应恰为 2L 环面核的镜像和，
        δ(L) − δ∞ ＝ 环面核相对体内核的卷绕项。
    Part C（slab 的同一机制）：y,z 网格取 2W 的 slab（即 2W 环面对 x 反射的商）与 1+S1_{2W} 比，W = 3..6；
        若相合，slab 的 W 依赖即 2W 环面核的卷绕项，与 Part B 同一机制。

辖域
    浮点 float64；Part A 的 W ≤ 8（W ≥ 8 时 |dev − (1+S1)| 落到 ~1e-13 舍入底）；Part B 的 L = 3..6。
    S1/D2/T3 的迹约定与镜像置换取自 bcc_slab_rod_lemmas_BC（build_mirror_perm / compose / trace_with_perm）。

预注册（先写后跑）
    A1  若「slab 偏差严格 W 无关」为真，则 W = 3..6 的 |dev_face(W) − (1+S1)| 全部 ≤ 1e-12。
        FAIL 格：任一 W ∈ {3,4,5,6} 超出 ⟹ 该句判否，报逐层比。
    A2  grid_n 16 与 32 的 dev_face 逐 W 互差 ≤ 1e-13（排除 y,z 网格截断）。FAIL 格：任一 W 超出。
    B1  L = 3..6：|δ(L) − [3(1+S1_{2L}) + 3·D2_{2L} + T3_{2L}]| ≤ 1e-11。FAIL 格：任一 L 超出。
    ARM（证伪臂）B1 中把 2L 环面核换成体内核（N_k = 32）：L = 3 的差必须 > 1e-6（应约等于 δ∞ − δ(3) ≈ 7.9e-5）。
        若也 ≤ 1e-11 ⟹ B1 分不出环面核与体内核，作废。
    C1  W = 3..6：|dev_face(W; grid 2W) − (1 + S1_{2W})| ≤ 1e-12。FAIL 格：任一 W 超出。
结果写 does_the_wall_deviation_depend_on_size_results.txt（同目录），首行为判词。
"""
import io
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bcc_slab_rod_lemmas_BC as s  # noqa: E402  (same-directory reuse, unmodified)

OUT = os.path.join(HERE, "does_the_wall_deviation_depend_on_size_results.txt")
LOG = []

# exact corner deviations, float of the exact fractions (bcc_exact_rational_L4L5_saturation_results.txt, CROSS-L block)
DELTA_EXACT = {3: 0.013782448753754, 4: 0.013860972404878, 5: 0.013861469165205, 6: 0.013861472502280}


def log(x=""):
    print(x, flush=True)
    LOG.append(x)


def image_sum(T, perms, N_k):
    pix, piy, piz, pixy, pixz, piyz, pixyz = perms
    dRs = [(-1, 0, 0), (0, -1, 0), (0, 0, -1), (-1, -1, 0), (-1, 0, -1), (0, -1, -1), (-1, -1, -1)]
    P, mfd = s.bulk_flat_projector_kernel_fast(T, N_k, dRs)
    tr = lambda dR, p: s.trace_with_perm(np.real(P[dR]), p)
    S1 = (tr((-1, 0, 0), pix) + tr((0, -1, 0), piy) + tr((0, 0, -1), piz)) / 3.0
    D2 = (tr((-1, -1, 0), pixy) + tr((-1, 0, -1), pixz) + tr((0, -1, -1), piyz)) / 3.0
    T3 = tr((-1, -1, -1), pixyz)
    return S1, D2, T3, mfd


def main():
    t0 = time.time()
    T = s.build_T_matrices()
    pix, piy, piz = s.build_mirror_perm(0), s.build_mirror_perm(1), s.build_mirror_perm(2)
    pixy, pixz, piyz = s.compose(pix, piy), s.compose(pix, piz), s.compose(piy, piz)
    pixyz = s.compose(pixy, piz)
    perms = (pix, piy, piz, pixy, pixz, piyz, pixyz)

    S1, D2, T3, mfd = image_sum(T, perms, 32)
    face_ref = 1.0 + S1
    corner_inf = 3 * (1 + S1) + 3 * D2 + T3
    log(f"[ref] bulk kernel N_k=32: S1={S1:.15f} D2={D2:.15f} T3={T3:.15f} maxflatdev={mfd:.1e}")
    log(f"[ref] 1+S1 = {face_ref:.15f} ; corner 3(1+S1)+3D2+T3 = {corner_inf:.15f}")

    log("\nPart A: open slab, face deviation vs 1+S1")
    devs = {}
    for grid_n in (16, 32):
        for W in (1, 2, 3, 4, 5, 6, 8):
            dev, mf, _ = s.slab_face_deviation(T, W, grid_n)
            devs[(grid_n, W)] = dev
            log(f"  grid={grid_n:2d} W={W}: dev_face={dev:.15f}  dev-(1+S1)={dev - face_ref:+.4e}  maxflatdev={mf:.1e}")
    a1 = [abs(devs[(32, W)] - face_ref) for W in (3, 4, 5, 6)]
    A1_exact_independence = all(d <= 1e-12 for d in a1)
    ratios = [a1[i] / a1[i + 1] for i in range(3)]
    log(f"  A1 |dev-(1+S1)| W=3..6 (grid 32): {', '.join(f'{d:.4e}' for d in a1)} ; successive ratios {', '.join(f'{r:.1f}' for r in ratios)}")
    log(f"  A1 strict W-independence: {'holds' if A1_exact_independence else 'FALSIFIED'}")
    a2 = max(abs(devs[(16, W)] - devs[(32, W)]) for W in (1, 2, 3, 4, 5, 6, 8))
    A2 = a2 <= 1e-13
    log(f"  A2 max |grid16 - grid32| = {a2:.2e} -> {'PASS' if A2 else 'FAIL'}")

    log("\nPart B: cube corner delta(L) vs image sum on the 2L torus")
    B1 = True
    for L in (3, 4, 5, 6):
        S1t, D2t, T3t, _ = image_sum(T, perms, 2 * L)
        pred = 3 * (1 + S1t) + 3 * D2t + T3t
        diff = DELTA_EXACT[L] - pred
        ok = abs(diff) <= 1e-11
        B1 &= ok
        log(f"  L={L}: 2L-torus image sum = {pred:.15f}  delta(L) = {DELTA_EXACT[L]:.15f}  diff = {diff:+.2e}  {'ok' if ok else 'MISMATCH'}")
    arm = abs(DELTA_EXACT[3] - corner_inf)
    ARM = arm > 1e-6
    log(f"  ARM bulk kernel instead of 2L torus at L=3: diff = {arm:.3e} (must be > 1e-6) -> {'PASS' if ARM else 'FAIL'}")

    log("\nPart C: slab with y,z grid 2W vs 1+S1 on the 2W torus")
    C1 = True
    for W in (3, 4, 5, 6):
        dev, _, _ = s.slab_face_deviation(T, W, 2 * W)
        S1t, _, _, _ = image_sum(T, perms, 2 * W)
        diff = dev - (1 + S1t)
        ok = abs(diff) <= 1e-12
        C1 &= ok
        log(f"  W={W}: slab(grid {2 * W}) dev_face = {dev:.15f}  1+S1_(2W) = {1 + S1t:.15f}  diff = {diff:+.2e}  {'ok' if ok else 'MISMATCH'}")

    head = ("VERDICT: slab strict W-independence FALSIFIED (A1 FAIL cell hit), finite-size deviation decays exponentially"
            if not A1_exact_independence else "VERDICT: slab strict W-independence NOT falsified at W=3..6")
    head += f" · A2 {'PASS' if A2 else 'FAIL'} · B1 {'PASS' if B1 else 'FAIL'} · ARM {'PASS' if ARM else 'FAIL'} · C1 {'PASS' if C1 else 'FAIL'}"
    log("")
    log(head)
    log(f"Total {time.time() - t0:.1f}s")
    with io.open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join([head] + LOG) + "\n")


if __name__ == "__main__":
    main()
