"""is_the_diagonal_tower_the_merged_rotation — D₈ 对角类 {11} 那根细塔是否来自 x、y 经 σ 合并成的 90° 转动 ⟨r⟩。

对象：D₈ ＝ (ℤ/2)²⋊σ（`does_the_twist_move_the_origin_class.py`）。σ ＝ 等分线 y＝x 的反射；
      r ＝ (1,0)σ（90° 转动），r² ＝ (1,1) ＝ e_x + σ(e_x)（σ 下的迹）。
      j: F_2[ℤ/4] → F_2[D₈]，k ↦ r^k，逐槽作用于 (b,B) 链 ⟹ 链映射，与 S 交换，ℤ/4 扇区 2 → D₈ 类 {11}。
读法：合并塔，类似 xy 轴的合并，乘法的迹轴在等分角上。
单轴一半由函子性判掉（不测）：H×H 的扇区 (1,1) 上 S ≡ 0（上游实测），其像不可能带塔。

预注册（跑前写定）：
  P1 塔来自 ⟨r⟩：n ≤ 4 每度 rank(S^{⌊n/2⌋} ∘ j_*) ＝ rank S^{⌊n/2⌋}（D₈ 对角类上，即通到底的那一维被像盖住）。
     FAIL ⟺ 某度 j_* 的像不触塔。
  探索（不设闸）：ℤ/4 扇区 2 每度生一根新塔，D₈ 对角只两根 ⟹ 报 rank j_* 与 rank S^k∘j_*（全部 k），看多根塔在像里如何并。
  闸① j 为链映射：对每个 ℤ/4 代表元 z，j(z) 在 D₈ 为闭链（d j z ＝ 0）。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import do_pairs_interfere_on_the_cyclic_axis as M  # noqa: E402
import does_the_twist_move_the_origin_class as T  # noqa: E402

N = 4


def build(S, N):
    bnd, reps = {}, {}
    for n in range(N + 1):
        piv = {}
        for r in S.d_rows(n + 1):
            M.echelon_add(piv, r)
        bnd[n] = piv
        Z = M.kernel(S.d_rows(n), S.tot_dim[n]) if n >= 1 else [1 << i for i in range(S.tot_dim[0])]
        p2 = dict(piv)
        reps[n] = [z for z in Z if M.echelon_add(p2, z)]
    return bnd, reps


def flat_index(S, n):
    out = []
    for c in range(n, -1, -2):
        out.extend((c, t) for t in S.bases[c])
    return out


def rank_mod(vecs, bnd):
    piv = dict(bnd)
    return sum(1 for v in vecs if M.echelon_add(piv, v))


def main():
    Z4 = M.Group((2,))
    D = T.D8()
    r = D.idx[(1, 0, 1)]
    pw = [0]
    for _ in range(3):
        pw.append(D.mul[pw[-1]][r])
    assert D.mul[pw[3]][r] == 0 and pw[2] == D.idx[(1, 1, 0)], "r 不是 4 阶或 r² ≠ 11"
    jmap = {k: pw[k] for k in range(4)}

    Sz = M.Sector(Z4, 2, N)
    K11 = next(K for K in D.classes() if D.label(K[0]) == "11")
    Sd = T.Sector(D, K11, N)
    bz, rz = build(Sz, N)
    bd, rd = build(Sd, N)

    print(f"ℤ/4 扇区 2：HC {[len(rz[n]) for n in range(N + 1)]} · D₈ 类 {{11}}：HC {[len(rd[n]) for n in range(N + 1)]}")
    p1 = True
    for n in range(N + 1):
        fz = flat_index(Sz, n)
        imgs = []
        for z in rz[n]:
            v, out = z, 0
            while v:
                low = v & -v
                c, t = fz[low.bit_length() - 1]
                t2 = tuple(jmap[a] for a in t)
                out |= 1 << (Sd.tot_off[n][c] + Sd.cidx[c][t2])
                v ^= low
            if n >= 1:
                assert Sd.apply_d(n, out) == 0, "闸① FAIL：j(z) 非闭链"
            imgs.append(out)
        row = []
        for k in range(n // 2 + 1):
            shd = Sd.s_shift(n, k)
            rk_img = rank_mod([v >> shd for v in imgs], bd[n - 2 * k])
            rk_full = rank_mod([v >> shd for v in rd[n]], bd[n - 2 * k])
            row.append((k, rk_img, rk_full))
        kk, ri, rf = row[-1]
        ok = ri == rf
        p1 &= ok
        desc = " · ".join(f"S^{k}: 像 {a}／全 {b}" for k, a, b in row)
        print(f"  n={n}  {desc}   {'✓' if ok else '✗'}（通到底那格）")
    print(f"\n闸① j 为链映射：PASS（断言）")
    print(f"P1 塔被 ⟨r⟩ 的像盖住：{'PASS' if p1 else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
