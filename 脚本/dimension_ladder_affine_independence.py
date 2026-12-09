"""
辖域: F_2^n (n = 3,4,5) 的仿射 k-平面, 对 (k+1)-点子集的覆盖账.
读数: 每一级 (1) 仿射无关子集占比 (2) 每个子集被多少个 k-平面包含 (重数谱).

问句: 「每个 (k+1)-点子集恰住唯一一个 k-平面」这条在哪一级破.
      破的那一级 = 升维阶梯断掉的那一级.

预注册 (跑前写死, FAIL 照报):
  P1  n=3, m=2 (点对 -> 1-平面):   重数恒 1.                    预测 PASS
  P2  n=3, m=3 (三点 -> 2-平面):   重数恒 1, 计数 14x4 = 56/56.  预测 PASS (复现 S0串联 1b.36)
  P3  n=3, m=4 (四点 -> 3-平面):   重数**不**恒 1 或退化.        预测 FAIL-to-1
        机制候选: 14 个 2-平面本身是仿射相关的 4-点集 (a^b^c^d = 0).
  P4  n=4,5 上断点位置是否随 n 移动.                             无预测, 真开口
  P5  阴性对照: 同基数随机 m-子集族, 重数不得恒 1.

证伪臂: 预期至少 P3 一条断言会失败于"恒 1", FAIL 照报不要模糊.

跑后勘正 (照录, 不擦):
  P3 判 FAIL. 但 FAIL 的原因不是阶梯没断, 是 **P3 这道闸本身是空闸**:
  k = n 那一级只有一个仿射平面 (整个空间), 重数被前置约束压成恒 1,
  与仿射相关性无关 (n=3,k=3 的仿射无关比只有 0.80, 重数照样恒 1).
  枚举集大小 = 1 = 单路径冒充结构 (空闸第九型).
  ⟹ **k = n 一律不作读数.** 有效级只有 k < n.
  去掉退化级后的真读数: 重数恒 1 的非退化级 = {k=1, k=2}, 对 n=3,4,5 全同;
  k>=3 一律破, 破的载体是上一级的产物 ——
  重数 > 1 的那一类恰是 2-平面 (n=4: 140 个, 重数 3; n=5: 1240 个, 重数 7),
  重数 = 2^(n-2) - 1 = 含给定 2-平面的 3-平面数.
"""

from itertools import combinations
import random

random.seed(20260908)


def rank_f2(vectors):
    """F_2 上一组向量 (int 位掩码) 的秩, 高斯消元."""
    basis = []
    for v in vectors:
        cur = v
        for b in basis:
            cur = min(cur, cur ^ b)
        if cur:
            basis.append(cur)
            basis.sort(reverse=True)
    return len(basis)


def affine_span_dim(subset):
    """点集的仿射张成维数 = rank{p_i ^ p_0}."""
    p0 = subset[0]
    return rank_f2([p ^ p0 for p in subset[1:]])


def linear_subspaces(n, k):
    """F_2^n 的全部 k 维线性子空间, 以 frozenset(点) 表示."""
    pts = range(1, 1 << n)
    seen = set()
    for basis in combinations(pts, k):
        if rank_f2(list(basis)) != k:
            continue
        span = {0}
        for b in basis:
            span |= {s ^ b for s in span}
        seen.add(frozenset(span))
    return seen


def affine_flats(n, k):
    """F_2^n 的全部 k 维仿射平面 (线性子空间的全部陪集)."""
    flats = set()
    for W in linear_subspaces(n, k):
        for v in range(1 << n):
            flats.add(frozenset(w ^ v for w in W))
    return flats


def level_report(n, k):
    """第 k 级: (k+1)-点子集 vs k-平面."""
    m = k + 1
    N = 1 << n
    flats = affine_flats(n, k)
    size = 1 << k
    if m > size:
        return None  # 子集比平面还大, 该级无定义

    mult = {}
    for F in flats:
        for S in combinations(sorted(F), m):
            mult[S] = mult.get(S, 0) + 1

    all_subsets = list(combinations(range(N), m))
    indep = sum(1 for S in all_subsets if affine_span_dim(list(S)) == m - 1)

    spectrum = {}
    for S in all_subsets:
        c = mult.get(S, 0)
        spectrum[c] = spectrum.get(c, 0) + 1

    return {
        "n": n,
        "k": k,
        "m": m,
        "n_flats": len(flats),
        "pts_per_flat": size,
        "subsets_per_flat": len(list(combinations(range(size), m))),
        "total_subsets": len(all_subsets),
        "affinely_independent": indep,
        "indep_ratio": indep / len(all_subsets),
        "multiplicity_spectrum": dict(sorted(spectrum.items())),
        "multiplicity_is_constant_1": spectrum == {1: len(all_subsets)},
    }


def negative_control(n, k, n_families=200):
    """P5: 随机抽同基数同大小的点集族, 看重数会不会也恒 1."""
    m = k + 1
    N = 1 << n
    size = 1 << k
    flats = affine_flats(n, k)
    n_fam, hits = len(flats), 0
    all_pts = list(range(N))
    for _ in range(n_families):
        fam = [frozenset(random.sample(all_pts, size)) for _ in range(n_fam)]
        mult = {}
        for F in fam:
            for S in combinations(sorted(F), m):
                mult[S] = mult.get(S, 0) + 1
        if all(mult.get(S, 0) == 1 for S in combinations(range(N), m)):
            hits += 1
    return hits, n_families


lines = []
lines.append("=" * 72)
lines.append("升维阶梯 · 仿射无关性与覆盖重数")
lines.append("辖域 F_2^n, n = 3,4,5. 问: 「(k+1)-点子集恰住唯一 k-平面」在哪一级破")
lines.append("=" * 72)

results = {}
for n in (3, 4, 5):
    lines.append("")
    lines.append(f"--- n = {n}  (|F_2^n| = {1 << n} 点) ---")
    for k in range(1, n + 1):
        r = level_report(n, k)
        if r is None:
            lines.append(f"  k={k}: 该级无定义 (m={k+1} > 平面点数 {1<<k})")
            continue
        results[(n, k)] = r
        lines.append(
            f"  k={k}  m={r['m']}  平面数={r['n_flats']:>5}"
            f"  每面 {r['pts_per_flat']} 点 / {r['subsets_per_flat']} 个 m-子集"
            f"  总 m-子集={r['total_subsets']:>6}"
        )
        lines.append(
            f"        登记数 = {r['n_flats'] * r['subsets_per_flat']:>6}"
            f"   仿射无关 {r['affinely_independent']}/{r['total_subsets']}"
            f" = {r['indep_ratio']:.4f}"
        )
        lines.append(
            f"        重数谱 {r['multiplicity_spectrum']}"
            f"   恒1? {'YES' if r['multiplicity_is_constant_1'] else 'NO'}"
        )

lines.append("")
lines.append("=" * 72)
lines.append("预注册闸判定")
lines.append("=" * 72)


def gate(name, cond, detail):
    lines.append(f"  {name}: {'PASS' if cond else 'FAIL'}   {detail}")
    return cond


r31 = results.get((3, 1))
gate("P1  n=3 k=1 重数恒1", bool(r31 and r31["multiplicity_is_constant_1"]),
     f"谱 {r31['multiplicity_spectrum'] if r31 else 'N/A'}")

r32 = results.get((3, 2))
p2 = bool(r32 and r32["multiplicity_is_constant_1"]
          and r32["n_flats"] == 14 and r32["total_subsets"] == 56)
gate("P2  n=3 k=2 重数恒1 且 14x4=56", p2,
     f"平面数 {r32['n_flats'] if r32 else '-'}, 登记 "
     f"{r32['n_flats']*r32['subsets_per_flat'] if r32 else '-'}, "
     f"总子集 {r32['total_subsets'] if r32 else '-'}")

r33 = results.get((3, 3))
p3 = bool(r33 and not r33["multiplicity_is_constant_1"])
gate("P3  n=3 k=3 重数**不**恒1 (预测阶梯在此断)", p3,
     f"谱 {r33['multiplicity_spectrum'] if r33 else 'N/A'}, "
     f"仿射无关比 {r33['indep_ratio']:.4f}" if r33 else "N/A")

lines.append("")
lines.append("  P4  断点位置随 n 的走向 (无预测, 读数):")
for n in (3, 4, 5):
    row = []
    for k in range(1, n + 1):
        r = results.get((n, k))
        if r is None:
            row.append(f"k{k}:-")
        else:
            row.append(f"k{k}:{'1' if r['multiplicity_is_constant_1'] else 'X'}")
    lines.append(f"        n={n}  " + "  ".join(row)
                 + "     (1 = 重数恒1, X = 破, - = 无定义)")

hits, tot = negative_control(3, 2)
gate("P5  阴性对照 n=3 k=2 随机族重数恒1 的次数应为 0",
     hits == 0, f"{hits}/{tot}")

lines.append("")
lines.append("=" * 72)
lines.append("读数")
lines.append("=" * 72)
for n in (3, 4, 5):
    clean = [k for k in range(1, n + 1)
             if results.get((n, k)) and results[(n, k)]["multiplicity_is_constant_1"]]
    lines.append(f"  n={n}: 重数恒1 的级 = {clean}"
                 f"  ⟹ 干净台阶数 = {len(clean)}")

out = "\n".join(lines)
print(out)
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write(out + "\n")
