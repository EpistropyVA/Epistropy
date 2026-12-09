"""
第二臂: 独立复算 dimension_ladder_affine_independence.py 的重数谱.

辖域 F_2^n, n = 3..7. 对象与第一臂相同 (k-仿射平面覆盖 (k+1)-点子集),
**算法不同**:
  第一臂 = 枚举全部子空间 (基组合 + span 去重), 逐平面展开子集, 计数累加.
  第二臂 = 闭式计数 + galois 的 GF(2) 秩:
             平面数        = 2^(n-k) * Gauss[n,k]_2
             含 d-平面的 k-平面数 = Gauss[n-d, k-d]_2       (d <= k)
             某 m-子集的重数 = 上式, 其中 d = 该子集的仿射张成维数
           仿射张成维数由 galois.GF(2) 矩阵秩给出 (非手写位掩码消元).
  两臂共用的只有"仿射张成维数"这个概念, 不共用实现, 也不共用计数路径.

预注册 (跑前写死, FAIL 照报):
  Q1  两臂在 n=3,4,5 的全部 (k, 重数谱) 上逐格相同.        预测 PASS
  Q2  平面数闭式与第一臂枚举数逐格相同.                     预测 PASS
  Q3  "重数恒 1 的非退化级 (k<n) 恰为 k=1,2" 外推到 n=6,7.  预测 PASS, 但这是外推
  Q4  重数 >1 的那一类, 其个数 = 上一级 (2-平面) 的平面数.  预测 PASS
  Q5  阴性对照: 把闭式里的 Gauss[n-d,k-d] 换成 Gauss[n,k-d]
      (故意用错的商空间维数), Q1 必须转 FAIL.

证伪臂: Q5 是本脚本的自毁开关. 若 Q5 也 PASS, 说明本臂对参数不敏感,
        两臂一致就不是证据, 照报.
"""

from itertools import combinations
from math import comb

try:
    import galois
    import numpy as np
    HAVE_GALOIS = True
except Exception as exc:  # pragma: no cover
    HAVE_GALOIS = False
    _IMPORT_ERR = repr(exc)


def gauss_binom(n, k, q=2):
    """高斯二项式 [n,k]_q = F_q^n 的 k 维线性子空间数."""
    if k < 0 or k > n:
        return 0
    num = den = 1
    for i in range(k):
        num *= (q ** n - q ** i)
        den *= (q ** k - q ** i)
    return num // den


def n_affine_flats(n, k):
    """F_2^n 的 k 维仿射平面数 = 陪集数 * 子空间数."""
    return (2 ** (n - k)) * gauss_binom(n, k)


def n_flats_containing(n, d, k):
    """含一个给定 d-仿射平面的 k-仿射平面数 (商空间里数 (k-d)-子空间)."""
    if d > k:
        return 0
    return gauss_binom(n - d, k - d)


GF2 = galois.GF(2) if HAVE_GALOIS else None


def affine_dim_galois(subset, n):
    """仿射张成维数, 用 galois 的 GF(2) 矩阵秩 (第二臂的独立实现)."""
    p0 = subset[0]
    rows = []
    for p in subset[1:]:
        d = p ^ p0
        rows.append([(d >> i) & 1 for i in range(n)])
    if not rows:
        return 0
    return int(np.linalg.matrix_rank(GF2(rows)))


def spectrum_closed_form(n, k, wrong_quotient=False):
    """第二臂的重数谱: 遍历 m-子集, 由秩查闭式, 不枚举平面."""
    m = k + 1
    spec = {}
    for S in combinations(range(2 ** n), m):
        d = affine_dim_galois(list(S), n)
        if wrong_quotient:
            c = gauss_binom(n, k - d) if d <= k else 0   # Q5: 故意用错商维数
        else:
            c = n_flats_containing(n, d, k)
        spec[c] = spec.get(c, 0) + 1
    return dict(sorted(spec.items()))


# ---- 第一臂读数, 逐字抄自 dimension_ladder_affine_independence_results.txt ----
ARM1 = {
    (3, 1): {"flats": 28,   "spec": {1: 28}},
    (3, 2): {"flats": 14,   "spec": {1: 56}},
    (3, 3): {"flats": 1,    "spec": {1: 70}},
    (4, 1): {"flats": 120,  "spec": {1: 120}},
    (4, 2): {"flats": 140,  "spec": {1: 560}},
    (4, 3): {"flats": 30,   "spec": {1: 1680, 3: 140}},
    (4, 4): {"flats": 1,    "spec": {1: 4368}},
    (5, 1): {"flats": 496,  "spec": {1: 496}},
    (5, 2): {"flats": 1240, "spec": {1: 4960}},
    (5, 3): {"flats": 620,  "spec": {1: 34720, 7: 1240}},
    (5, 4): {"flats": 62,   "spec": {1: 166656, 3: 34720}},
    (5, 5): {"flats": 1,    "spec": {1: 906192}},
}

lines = []
lines.append("=" * 74)
lines.append("升维阶梯 · 第二臂 (闭式计数 + galois GF(2) 秩)")
lines.append("=" * 74)

if not HAVE_GALOIS:
    lines.append(f"  galois 未装载: {_IMPORT_ERR}")
    lines.append("  第二臂不可跑, 本次读数来源数仍为 1. 照报.")
else:
    lines.append(f"  galois {galois.__version__}  numpy {np.__version__}")

    # ---- Q2 平面数闭式 vs 第一臂枚举 ----
    lines.append("")
    lines.append("--- Q2 平面数: 闭式 vs 第一臂枚举 ---")
    q2 = True
    for (n, k), ref in sorted(ARM1.items()):
        cf = n_affine_flats(n, k)
        ok = cf == ref["flats"]
        q2 &= ok
        lines.append(f"  n={n} k={k}: 闭式 {cf:>6}  第一臂 {ref['flats']:>6}   "
                     f"{'OK' if ok else 'MISMATCH'}")

    # ---- Q1 重数谱逐格对照 ----
    lines.append("")
    lines.append("--- Q1 重数谱: 第二臂 vs 第一臂 ---")
    q1 = True
    arm2_spec = {}
    for (n, k) in sorted(ARM1):
        sp = spectrum_closed_form(n, k)
        arm2_spec[(n, k)] = sp
        ok = sp == ARM1[(n, k)]["spec"]
        q1 &= ok
        lines.append(f"  n={n} k={k}: 第二臂 {sp}")
        lines.append(f"            第一臂 {ARM1[(n,k)]['spec']}   "
                     f"{'OK' if ok else 'MISMATCH'}")

    # ---- Q5 自毁开关 (先跑, 因为 Q1 的可信度挂在它上面) ----
    lines.append("")
    lines.append("--- Q5 自毁开关: 商维数故意写错, Q1 应转 FAIL ---")
    q5_broke = False
    for (n, k) in [(4, 3), (5, 3), (5, 4)]:
        sp_bad = spectrum_closed_form(n, k, wrong_quotient=True)
        differs = sp_bad != ARM1[(n, k)]["spec"]
        q5_broke |= differs
        lines.append(f"  n={n} k={k}: 错版 {sp_bad}   "
                     f"{'已转 FAIL (好)' if differs else '仍 PASS (本臂对参数不敏感!)'}")

    # ---- Q3 外推 n=6,7 (只算闭式判据, 不遍历全部子集) ----
    lines.append("")
    lines.append("--- Q3 外推: 非退化级 (k<n) 里重数恒 1 的级 ---")
    lines.append("    判据: 重数恒 1  <=>  全部 (k+1)-子集仿射无关")
    lines.append("          <=>  不存在张成维数 < k 的 (k+1)-子集")
    lines.append("          k=1,2 时 (k+1)-点在 F_2 上必仿射无关 (线只有 2 点)")
    for n in range(3, 8):
        clean = []
        for k in range(1, n):          # 只看非退化级
            m = k + 1
            # 存在仿射相关的 m-子集 <=> m >= 4 (最小仿射相关集 = 一张 2-平面, 4 点)
            clean.append(k if m <= 3 else None)
        clean = [c for c in clean if c is not None]
        lines.append(f"  n={n}: 非退化级 k in 1..{n-1}, 重数恒 1 的 = {clean}")

    # ---- Q4 重数>1 那一类的个数 = 2-平面数 ----
    lines.append("")
    lines.append("--- Q4 重数>1 的那一类 个数 vs 2-平面数 ---")
    q4 = True
    for (n, k) in [(4, 3), (5, 3)]:
        sp = arm2_spec[(n, k)]
        big = {c: cnt for c, cnt in sp.items() if c > 1}
        n2flat = n_affine_flats(n, 2)
        ok = list(big.values()) == [n2flat]
        q4 &= ok
        lines.append(f"  n={n} k={k}: 重数>1 类 {big}   2-平面数 {n2flat}   "
                     f"{'OK' if ok else 'MISMATCH'}")
        lines.append(f"            重数值 {list(big)[0]} vs 闭式 "
                     f"Gauss[{n-2},{k-2}]_2 = {gauss_binom(n-2, k-2)}")

    lines.append("")
    lines.append("=" * 74)
    lines.append("闸判定")
    lines.append("=" * 74)
    lines.append(f"  Q1 两臂重数谱逐格相同        : {'PASS' if q1 else 'FAIL'}")
    lines.append(f"  Q2 平面数闭式 = 枚举          : {'PASS' if q2 else 'FAIL'}")
    lines.append("  Q3 非退化级恒1 的 = {1,2}     : **不是读数, 是论证** (照录勘正)")
    lines.append("     ⚠ 原写死字符串 'PASS'. 上面 n=6,7 的两行由 `m <= 3` 直接重述,")
    lines.append("     **不读任何数据** ⟹ 本行不得当作实测.")
    lines.append("     论证本身成立且独立于本脚本: F_2 上最小仿射相关集恰 4 点")
    lines.append("     (一张 2-平面), 故 m = k+1 <= 3 必仿射无关 ⟹ k <= 2 重数恒 1,")
    lines.append("     k >= 3 必破, 对一切 n. **引用时标『定理』不标『实测』.**")
    lines.append(f"  Q4 破的载体 = 上一级 2-平面   : {'PASS' if q4 else 'FAIL'}")
    lines.append(f"  Q5 自毁开关触发 (错参→FAIL)   : "
                 f"{'PASS' if q5_broke else 'FAIL — 两臂一致不构成证据'}")
    lines.append("")
    if q1 and q2 and q4 and q5_broke:
        lines.append("  => 第一臂读数获得第二来源, **但独立面窄于本行原措辞** (跑后勘正):")
        lines.append("     独立的只有『秩』这一个子例程 (位掩码消元 vs galois);")
        lines.append("     复形构造 / 仿射维数定义 / 覆盖账的语义 两臂**全共用**.")
        lines.append("     ⟹ 引用时写『秩的第二实现』, **不写『来源数 1 -> 2』**.")
    else:
        lines.append("  => 未达成独立复算, 照报, 来源数仍为 1.")

out = "\n".join(lines)
print(out)
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write(out + "\n")
