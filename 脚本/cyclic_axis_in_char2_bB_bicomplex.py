"""cyclic_axis_in_char2_bB_bicomplex — char 2 上用 (b,B) 双复形算 HH 与 HC。

算什么：对 A_k = F_2[(Z/2)^k]（k=1,2,3，dim 2/4/8）构造规范化 Hochschild 复形
        C_n = A ⊗ Abar^{⊗n}，两个微分 b（降一度）与 B（升一度），
        取 (b,B) 双复形的全复形 Tot_n = ⊕_{i>=0} C_{n-2i}，微分 b+B，
        逐度算 dim HH_n 与 dim HC_n。
辖域：char 2。**λ-复形在 char 2 不算 HC**（要把 n+1 求逆，char 2 除不动偶数），
      故走 (b,B)。系数域固定 F_2，不做别的特征。
      k=3 的底集就是框架的 8 个点（F_2^3），此处第一次给它装乘法：
      它一直只作集合（同名登记 §25 的 #4/#5）与 GL(3,2)-模，从未作代数。

预注册判据（写在跑之前，读数不得改动本段）：
  闸① 机器自证：b^2 = 0 · B^2 = 0 · bB + Bb = 0（char 2 即 bB = Bb）逐度断言。
      任一条失败 ⟹ 实现错，后面全部读数作废。
  闸② 第二臂：dim HH_n 对照闭式 2^k · C(n+k-1, k-1)
      （机制：G 交换 ⟹ 伴随作用平凡 ⟹ HH_*(kG) = H_*(G;k) ⊗ kG；
        H_*((Z/2)^k; F_2) 每度维数 = C(n+k-1, k-1)）。
      **该闭式是文献机制，不是本脚本产出**；两者不符即报，不调参去凑。
  闸③ 承重 —— 周期性：HC_n 是否 ≅ HC_{n-2}（此处只比维数）。
      成立 ⟹ 无穷塔卷成有限格，「链复形停不下来」这一问有解。
      不成立 ⟹ 反压存在与否另说，但**不是 Connes 的那个周期**，
      引进循环轴等于买进一个付不起的无穷。
  闸④ 分辨力 —— HH 与 HC 在某度读数不同吗？三个 k 之间读数可分辨吗？
      处处同读 ⟹ 循环轴在 char 2 无内容，重演「谱序列零新分辨」。
      ⚠ 预期它可能失败：互洽（终） ⟦锚:谱序列自指零新分辨⟧ 的 ◇ 读法（按住不焊，未推出）「谱序列＝链复形自指＝1^1」零新分辨，
        循环轴唯一的逃生口是它来自度内部的群作用、不来自滤过。本闸测的就是这一点。

读数：每个 k 打印逐度 dim C_n · dim HH_n（含闭式对照）· dim Tot_n · dim HC_n · 周期比对。
⚠ 规模：dim C_n = d·(d-1)^n。k=3 时 C_4 = 19208 ⟹ 默认最高度按 k 分档，见 MAXDEG。
"""

import argparse
import itertools
import math
import sys
from collections import defaultdict

# 按 k 分档的最高度：dim C_n = d(d-1)^n，Tot_{n+1} 是消元的源
MAXDEG = {1: 12, 2: 6, 3: 3}


def basis_C(d, n):
    """C_n = A ⊗ Abar^{⊗n} 的基：(a_0, a_1..a_n)，a_0 ∈ 0..d-1，a_i ∈ 1..d-1。

    群元用 0..d-1 编号，乘法 = XOR，单位元 = 0。Abar = A/<1> ⟹ 后面各槽非零。
    """
    return list(itertools.product(range(d), *([range(1, d)] * n)))


def b_terms(t):
    """b(a_0,...,a_n) = Σ_{i<n} (..., a_i·a_{i+1}, ...) + (a_n·a_0, a_1,...,a_{n-1})。

    char 2 ⟹ 全部符号消失。规范化 ⟹ 合并后落在槽 >=1 且等于单位元的项丢弃。
    """
    n = len(t) - 1
    out = []
    for i in range(n):
        merged = t[i] ^ t[i + 1]
        if i >= 1 and merged == 0:
            continue
        out.append(t[:i] + (merged,) + t[i + 2:])
    if n >= 1:
        out.append((t[n] ^ t[0],) + t[1:n])
    return out


def B_terms(t):
    """B(a_0,...,a_n) = Σ_{i=0..n} 1 ⊗ a_i ⊗ ... ⊗ a_n ⊗ a_0 ⊗ ... ⊗ a_{i-1}。

    char 2 ⟹ 符号消失。落点 C_{n+1}，槽 0 放单位元 0，其余槽须非零
    （a_0 若是单位元，凡它被转到槽 >=1 的项一律丢弃 —— 这就是规范化投影）。
    """
    n = len(t) - 1
    out = []
    for i in range(n + 1):
        rot = t[i:] + t[:i]
        if any(x == 0 for x in rot):
            continue
        out.append((0,) + rot)
    return out


def f2_rank(rows):
    """F_2 上求秩。行用 Python int 作位图，主元消元。rows 原地消耗。"""
    pivots = {}
    rank = 0
    for r in rows:
        while r:
            hi = r.bit_length() - 1
            if hi not in pivots:
                pivots[hi] = r
                rank += 1
                break
            r ^= pivots[hi]
    return rank


def matrix_rank(src_basis, dst_index, term_fn):
    """把 term_fn 作用在每个源基上，落到 dst_index 的位图，求秩。"""
    rows = []
    for t in src_basis:
        acc = defaultdict(int)
        for s in term_fn(t):
            acc[s] ^= 1
        r = 0
        for s, c in acc.items():
            if c and s in dst_index:
                r |= 1 << dst_index[s]
        if r:
            rows.append(r)
    return f2_rank(rows)


def assert_gate1(d, maxdeg):
    """闸① b^2 = 0 · B^2 = 0 · bB + Bb = 0。逐度在基上直接验，不靠矩阵。"""
    for n in range(1, min(maxdeg, 4) + 1):
        for t in basis_C(d, n):
            acc = defaultdict(int)
            for s in b_terms(t):
                for u in b_terms(s):
                    acc[u] ^= 1
            assert not any(acc.values()), f"b^2 != 0 at n={n}, t={t}"
    for n in range(0, min(maxdeg, 3) + 1):
        for t in basis_C(d, n):
            acc = defaultdict(int)
            for s in B_terms(t):
                for u in B_terms(s):
                    acc[u] ^= 1
            assert not any(acc.values()), f"B^2 != 0 at n={n}, t={t}"
    for n in range(1, min(maxdeg, 3) + 1):
        for t in basis_C(d, n):
            acc = defaultdict(int)
            for s in b_terms(t):
                for u in B_terms(s):
                    acc[u] ^= 1
            for s in B_terms(t):
                for u in b_terms(s):
                    acc[u] ^= 1
            assert not any(acc.values()), f"bB+Bb != 0 at n={n}, t={t}"
    return True


def run(k, maxdeg):
    d = 2 ** k
    print(f"\n{'=' * 66}")
    print(f"A = F_2[(Z/2)^{k}] = F_2[u_1..u_{k}]/(u_i^2)   dim A = {d}"
          + ("   ← 框架的 8 个点，此处第一次作代数" if k == 3 else ""))
    print(f"{'=' * 66}")

    print("闸① b^2=0 · B^2=0 · bB+Bb=0 ...", end=" ", flush=True)
    assert_gate1(d, maxdeg)
    print("PASS")

    bases = {n: basis_C(d, n) for n in range(maxdeg + 2)}
    index = {n: {t: i for i, t in enumerate(bases[n])} for n in bases}
    dims = {n: len(bases[n]) for n in bases}

    # ── HH：只用 b ──
    rank_b = {}
    for n in range(1, maxdeg + 2):
        rank_b[n] = matrix_rank(bases[n], index[n - 1], b_terms)
    rank_b[0] = 0
    hh = {n: dims[n] - rank_b[n] - rank_b[n + 1] for n in range(maxdeg + 1)}

    print("\n闸② HH 对照闭式 2^k·C(n+k-1,k-1)（文献机制，非本脚本产出）")
    print(f"  {'n':>3} {'dim C_n':>10} {'dim HH_n':>10} {'闭式':>8}  判")
    gate2 = True
    for n in range(maxdeg + 1):
        want = d * math.comb(n + k - 1, k - 1)
        ok = (hh[n] == want)
        gate2 &= ok
        print(f"  {n:>3} {dims[n]:>10} {hh[n]:>10} {want:>8}  {'ok' if ok else 'MISMATCH'}")
    print(f"  闸② {'PASS' if gate2 else 'FAIL —— 不调参，照报'}")

    # ── HC：Tot_n = ⊕_{i>=0} C_{n-2i}，微分 b+B ──
    def tot_parts(n):
        return [n - 2 * i for i in range((n // 2) + 1)]

    tot_index, tot_dim = {}, {}
    for n in range(maxdeg + 2):
        idx, off = {}, 0
        for c in tot_parts(n):
            for t, j in index[c].items():
                idx[(c, t)] = off + j
            off += dims[c]
        tot_index[n] = idx
        tot_dim[n] = off

    def tot_rank(n):
        """d: Tot_n → Tot_{n-1}，x ∈ C_c ↦ b(x) ∈ C_{c-1} 与 B(x) ∈ C_{c+1}。"""
        if n == 0:
            return 0
        dst = tot_index[n - 1]
        rows = []
        for c in tot_parts(n):
            for t in bases[c]:
                acc = defaultdict(int)
                for s in b_terms(t):
                    acc[(c - 1, s)] ^= 1
                for s in B_terms(t):
                    acc[(c + 1, s)] ^= 1
                r = 0
                for key, cnt in acc.items():
                    if cnt and key in dst:
                        r |= 1 << dst[key]
                if r:
                    rows.append(r)
        return f2_rank(rows)

    rank_t = {}
    for n in range(maxdeg + 2):
        rank_t[n] = tot_rank(n)
    hc = {n: tot_dim[n] - rank_t[n] - rank_t[n + 1] for n in range(maxdeg + 1)}

    print("\n闸③ 周期性 HC_n vs HC_{n-2}（承重）")
    print(f"  {'n':>3} {'dim Tot_n':>10} {'dim HC_n':>10} {'HC_{n-2}':>10}  判")
    gate3 = None
    for n in range(maxdeg + 1):
        prev = hc[n - 2] if n >= 2 else None
        mark = "" if prev is None else ("周期" if hc[n] == prev else "**断**")
        if prev is not None:
            gate3 = (hc[n] == prev) if gate3 is None else (gate3 and hc[n] == prev)
        print(f"  {n:>3} {tot_dim[n]:>10} {hc[n]:>10} "
              f"{'—' if prev is None else prev:>10}  {mark}")
    print(f"  闸③ {'PASS 2-周期' if gate3 else ('FAIL 非 2-周期' if gate3 is not None else '度数不足，无法判')}")

    print("\n闸④ 分辨力 —— HH 与 HC 在哪些度读数不同")
    diff = [n for n in range(maxdeg + 1) if hh[n] != hc[n]]
    print(f"  分开的度：{diff if diff else '一个都没有 ⟹ 循环轴在此载体无内容'}")
    print(f"  闸④ {'PASS' if diff else 'FAIL 处处同读'}")

    return {"k": k, "hh": hh, "hc": hc, "g2": gate2, "g3": gate3, "g4": bool(diff)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="*", default=[1, 2, 3])
    ap.add_argument("--maxdeg", type=int, default=None,
                    help="覆盖分档最高度（调试用；默认按 MAXDEG）")
    args = ap.parse_args()

    out = []
    for k in args.k:
        md = args.maxdeg if args.maxdeg is not None else MAXDEG.get(k, 3)
        out.append(run(k, md))

    print(f"\n{'=' * 66}\n总表\n{'=' * 66}")
    print(f"  {'k':>3} {'dim A':>6} {'闸②':>6} {'闸③':>10} {'闸④':>6}")
    for r in out:
        g3 = "—" if r["g3"] is None else ("2-周期" if r["g3"] else "非周期")
        print(f"  {r['k']:>3} {2 ** r['k']:>6} {'PASS' if r['g2'] else 'FAIL':>6} "
              f"{g3:>10} {'PASS' if r['g4'] else 'FAIL':>6}")
    print("\n⚠ k=3 的最高度受规模限制（dim C_n = 8·7^n），周期比对样本少，"
          "读数是读数不是定论。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
