"""which_differential_trims_the_diagonal_tower — D₈ 对角类 {11} 的细塔由哪一阶微分削出。

对象：(b,B) 双复形按列（u 幂次 i）过滤：E¹_{i,n} ＝ HH_{n−2i}，d¹ ＝ Connes B: HH_c → HH_{c+1}（落到列 i−1）。
      第 0 列（最高列）无出边 ⟹ E²_{0,n} ＝ HH_n / B(HH_{n−1})；i ≥ 1：E² ＝ ker B / im B。
      E^∞ 总维 ＝ HC_n。Σ_i E²_{i,n} ＝ HC_n（全部 n ≤ N）⟹ 只 d¹ 在削；否则更高阶。
      上游：`does_the_twist_move_the_origin_class.py`（D₈ 各类 HH、HC 实测）。

预注册（跑前写定）：
  闸① 对照臂：交换 (ℤ/2)² 原点扇区 B 在 HH 上恒 0（两区互斥：2G 内 B＝0），E¹ ＝ E² ＝ E^∞。
     ⚠ 此「B＝0」是 SBI 的连接映射，与 HH 上的 Connes B 是不同映射；对照臂测的就是这一点，不预设相等。
  读数（EDA，不设 FAIL）：D₈ {00}、{11}、{01,10} 三类的 rank B_c、Σ E² 与 HC 的差。
  判词规则：Σ E² ≠ HC 于某 n ⟹ 报「存在 ≥2 阶微分」；全等 ⟹「只 d¹」。辖域 n ≤ 4。
"""

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import do_pairs_interfere_on_the_cyclic_axis as M  # noqa: E402
import does_the_twist_move_the_origin_class as T  # noqa: E402

N = 4


def hh_data(S, bterms):
    """每度：b-边界阶梯（C_c 坐标）与 HH 代表元（b-闭链）。"""
    G = S.G
    rows = {}
    for c in range(N + 3):
        if c not in S.bases:
            break
    bmat = {}
    for c in range(1, N + 2):
        out = []
        for t in S.bases[c]:
            acc = defaultdict(int)
            for s in bterms(G, t):
                acc[s] ^= 1
            r = 0
            for s, v in acc.items():
                if v:
                    r |= 1 << S.cidx[c - 1][s]
            out.append(r)
        bmat[c] = out
    bnd, reps = {}, {}
    for c in range(N + 1):
        piv = {}
        for r in bmat.get(c + 1, []):
            M.echelon_add(piv, r)
        bnd[c] = piv
        Z = M.kernel(bmat[c], S.cdim[c]) if c >= 1 else [1 << i for i in range(S.cdim[0])]
        p2 = dict(piv)
        reps[c] = [z for z in Z if M.echelon_add(p2, z)]
    return bnd, reps


def B_apply(S, c, vec):
    out = 0
    v = vec
    while v:
        low = v & -v
        t = S.bases[c][low.bit_length() - 1]
        for s in M.B_terms(t):
            out ^= 1 << S.cidx[c + 1][s]
        v ^= low
    return out


def analyze(name, S, bterms, hc):
    bnd, reps = hh_data(S, bterms)
    hh = [len(reps[c]) for c in range(N + 1)]
    rkB = {}
    for c in range(N):
        piv = dict(bnd[c + 1])
        rkB[c] = sum(1 for z in reps[c] if M.echelon_add(piv, B_apply(S, c, z)))
    rkB[-1] = 0
    rkB[N] = None

    def e2(i, n):
        c = n - 2 * i
        inn = rkB[c - 1] if c >= 1 else 0
        if i == 0:
            return hh[c] - inn
        out = rkB[c] if c < N else 0
        return hh[c] - out - inn
    tot = []
    for n in range(N + 1):
        s = sum(e2(i, n) for i in range(n // 2 + 1))
        tot.append(s)
    # 第 0 列在 n ＝ N 时需要 rkB[N−1]（已有）；i≥1 时 c ≤ N−2 ⟹ rkB[c] 已有
    diff = [hc[n] - tot[n] for n in range(N + 1)]
    print(f"  {name:22s} HH {hh}  rank B(HH_c→HH_c+1) {[rkB[c] for c in range(N)]}")
    print(f"  {'':22s} ΣE² {tot}  HC {hc}  差 {diff}   ⟹ {'只 d¹' if not any(diff) else '存在 ≥2 阶微分'}")
    return rkB, diff


def main():
    print("闸① 对照：交换 (ℤ/2)² 原点扇区")
    Gab = M.Group((1, 1))
    Sab = M.Sector(Gab, 0, N)
    _, rk = M.hc_sector(Sab)
    hc_ab = [rk[n][0] for n in range(N + 1)]
    rkB, diff = analyze("(ℤ/2)² w=00", Sab, M.b_terms, hc_ab)
    print(f"  闸① B 于 HH 恒 0：{'PASS' if all(rkB[c] == 0 for c in range(N)) else 'FAIL（Connes B ≠ 0，与 SBI 连接映射 B＝0 不同物）'}")

    print("\nD₈ ＝ (ℤ/2)²⋊σ")
    D = T.D8()
    for lab in ("00", "11", "01"):
        K = next(K for K in D.classes() if D.label(K[0]) == lab)
        S = T.Sector(D, K, N)
        _, rk = M.hc_sector(S)
        hc = [rk[n][0] for n in range(N + 1)]
        analyze(f"类 {{{', '.join(D.label(x) for x in K)}}}", S, T.b_terms, hc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
