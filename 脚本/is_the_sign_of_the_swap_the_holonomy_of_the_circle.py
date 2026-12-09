"""is_the_sign_of_the_swap_the_holonomy_of_the_circle.py

算什么
  `区分的常性` 的 H¹ 行有一条常性「等同（±1）」，居所 π₁(Config_n)；同文 §6 写「S¹ 上两个自旋结构 ↔ S⁰ 的两个值」。
  两点模型里有两个箭头 τ − id 与 τ + id。待验：这三样是同一个 ±1 ——
    (a) 换位 τ 在一维表示上的特征值 s = ±1；
    (b) 圆周上平坦线丛的和乐 s（绕一圈乘 s）；
    (c) 两个箭头里哪一个在该纤维上变成零（s = +1 ⟹ τ − id 为零；s = −1 ⟹ τ + id 为零）。
  做法：独立写出带和乐 s 的圆周胞腔复形（m 个顶点、m 条边，m = 1..4，扭的那条边放在每个位置各试一次），
  系数环 R = ℤ/k，穷举 R^m 得 |H₀| = |C₀/im ∂| 与 |H₁| = |ker ∂|；
  与 1×1 复形 R →(s − 1) R 的 |R/(s−1)R|、|ker(s−1)| 对账。

辖域
  R ∈ {ℤ/2, ℤ/3, ℤ/4, ℤ/5, ℤ/8, ℤ/9}；m = 1..4；s ∈ {+1, −1}；扭边位置全试。只比群的阶，不比群结构。
  ℤ 系数未算（无穷举；有限环族里 k = 4, 8, 9 带挠，足以分开 R/2R 与 R）。
  ⚠ 本脚本验的是 (a)(b)(c) 三者相等。「文档里的『等同』常性就是 (a)」取自该行自己的写法（±1 · π₁(Config_n) ·
    玻色子定向／费米子 Möbius），不是本脚本的读数。

预注册（括号里是哪一格会 FAIL）
  G0 存活：每个 (R, m, s, 位置) 都算出了读数；且存在 s=+1 与 s=−1 读数不同的环（否则对账是零基线）
  G1 圆周读数与 m 无关、与扭边位置无关（任一组合不同 ⟹ FAIL）
  G2 s = +1：|H₀| = |H₁| = |R|；s = −1：|H₀| = |R/2R|，|H₁| = |R[2]|（任一环不符 ⟹ FAIL）
       竞争模型「和乐不影响同调」在 k 奇处分开：它给 (k, k)，本条给 (1, 1)
  G3 2 不可逆的环上两种和乐读数相同只发生在 ℤ/2（ℤ/4、ℤ/8 上仍不同；若 ℤ/4 上相同 ⟹ FAIL）
  G4 分裂：R[S⁰] = im(τ+id) ⊕ im(τ−id)（交为零且和为全体）⟺ 2 在 R 中可逆（k 奇）。
       k 偶处若分裂、或 k 奇处不分裂 ⟹ FAIL
  G5 (c)：在 s 的特征子模 {v : τv = s·v} 上，τ − s·id 为零映射而 τ + s·id 是乘 2s（逐元穷举）

变异臂
  --mutate ：扭边的和乐不写进边界矩阵（恒用 +1）。预期 G0 的「存在读数不同的环」与 G2 FAIL。

调用方：一次性验证件，读数落同名 `_results.txt`（并排）。
"""
import itertools
import sys

KS = [2, 3, 4, 5, 8, 9]
MS = [1, 2, 3, 4]


def circle_sizes(k, m, s, pos, mutate=False):
    """m 顶点 m 边的圆周，边 i: v_i -> v_{i+1 mod m}；第 pos 条边带和乐 s。
    ∂e_i = (和乐)·v_{i+1} − v_i。返回 (|H0|, |H1|)。"""
    im, ker_n = set(), 0
    for c in itertools.product(range(k), repeat=m):  # c = 边上的系数
        out = [0] * m
        for i, x in enumerate(c):
            hol = s if (i == pos and not mutate) else 1
            out[(i + 1) % m] = (out[(i + 1) % m] + hol * x) % k
            out[i] = (out[i] - x) % k
        t = tuple(out)
        im.add(t)
        if not any(t):
            ker_n += 1
    return (k ** m) // len(im), ker_n


def one_by_one(k, s):
    im = {((s - 1) * x) % k for x in range(k)}
    ker = [x for x in range(k) if ((s - 1) * x) % k == 0]
    return k // len(im), len(ker)


def main():
    mutate = "--mutate" in sys.argv
    out = []
    P = out.append
    verdict = {}

    table = {}
    complete = True
    for k in KS:
        for s in (1, -1):
            vals = set()
            for m in MS:
                for pos in range(m):
                    vals.add(circle_sizes(k, m, s, pos, mutate))
            table[(k, s)] = vals
            complete &= len(vals) >= 1
    P("圆周（独立胞腔复形）读数 (|H0|, |H1|)，对 m=1..4 与全部扭边位置取集合；右为 1×1 复形 R→(s−1)R 的读数")
    for k in KS:
        P(f"  Z/{k}: s=+1 {sorted(table[(k, 1)])} | 1×1 {one_by_one(k, 1)}   ·   s=−1 {sorted(table[(k, -1)])} | 1×1 {one_by_one(k, -1)}")
    P("")
    differs = [k for k in KS if table[(k, 1)] != table[(k, -1)]]
    verdict["G0 存活（含非零基线）"] = complete and len(differs) > 0
    verdict["G1 与 m、扭边位置无关"] = all(len(v) == 1 for v in table.values())
    verdict["G2 圆周读数 = 1×1 读数"] = all(table[(k, s)] == {one_by_one(k, s)} for k in KS for s in (1, -1))
    same = [k for k in KS if table[(k, 1)] == table[(k, -1)]]
    verdict["G3 两种和乐读数相同只在 Z/2"] = same == [2]
    P(f"  两种和乐读数相同的环：{['Z/%d' % k for k in same]}")

    # G4 分裂
    g4 = True
    row = []
    for k in KS:
        vecs = list(itertools.product(range(k), repeat=2))
        plus = {((a + b) % k, (a + b) % k) for a, b in vecs}        # (τ+id)(a,b)
        minus = {((b - a) % k, (a - b) % k) for a, b in vecs}       # (τ−id)(a,b)
        inter = plus & minus
        total = {((p[0] + q[0]) % k, (p[1] + q[1]) % k) for p in plus for q in minus}
        split = (inter == {(0, 0)}) and (len(total) == k * k)
        g4 &= split == (k % 2 == 1)
        row.append(f"Z/{k} 分裂={split}")
    verdict["G4 分裂 ⟺ 2 可逆"] = g4
    P("  " + " · ".join(row))

    # G5 特征子模上哪个箭头为零
    g5 = True
    for k in KS:
        vecs = list(itertools.product(range(k), repeat=2))
        for s in (1, -1):
            eig = [(a, b) for a, b in vecs if (b - s * a) % k == 0 and (a - s * b) % k == 0]  # τ(a,b)=(b,a)=s(a,b)
            for a, b in eig:
                zero_arrow = ((b - s * a) % k, (a - s * b) % k)          # (τ − s·id)(a,b)
                other = ((b + s * a) % k, (a + s * b) % k)               # (τ + s·id)(a,b)
                g5 &= zero_arrow == (0, 0) and other == ((2 * s * a) % k, (2 * s * b) % k)
    verdict["G5 特征子模上 τ−s·id=0、τ+s·id=乘2s"] = g5
    P("")
    npass = sum(verdict.values())
    for kname, v in verdict.items():
        P(f"{'PASS' if v else 'FAIL'}  {kname}")
    P(f"合计 PASS {npass} · FAIL {len(verdict) - npass} · 闸共 {len(verdict)}" + ("  ［变异臂］" if mutate else ""))
    text = "\n".join(out)
    print(text)
    if not mutate:
        with open(__file__[:-3] + "_results.txt", "w", encoding="utf-8") as f:
            f.write(text + "\n")
    sys.exit(0 if npass == len(verdict) else 1)


if __name__ == "__main__":
    main()
