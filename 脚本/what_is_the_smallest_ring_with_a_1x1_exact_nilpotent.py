"""what_is_the_smallest_ring_with_a_1x1_exact_nilpotent.py

算什么
  两点模型里 N = τ − id 是 𝔽₂ 上的 2×2 矩阵。问：能否把它写成 1×1 矩阵 (r)，即某个有限幺环 R 里的
  一个元素 r，使「乘以 r」这个映射 R → R 同样满足
      r ≠ 0   且   r·r = 0   且   ker(r·) = im(r·)
  枚举小阶幺环（含非交换），列出全部 (R, r)，并读 g := 1 + r 的乘法阶。

辖域
  搜索空间 ＝ 加法群为 ℤ/n（n = 1..7, 9）、(ℤ/2)²、(ℤ/3)² 上的全部双线性乘法表，
  留下结合且有双边幺元的（即这些加法群上的全部幺环结构，未去同构重复）。
  阶 8 未搜：(ℤ/2)³ 上乘法表 8⁹ 张，超出穷举；但 |R| = |ker|·|im| = |im|² ⟹ 有解的阶必为平方数，
  故阶 8 无解由计数给出，不由本脚本给出。阶 ≥ 16 未搜。
  同构类用不变量区分（加法群型 · 单位数 · 幂等元数 · 幂零元数 · 是否交换），不做同构判定。
  左乘与右乘分别判定，两侧都过才计。

预注册（括号里是哪一格会 FAIL）
  G0 存活：每个加法群上至少找到一个幺环（ℤ/n 自身）；全表解数 > 0
  G1 阶 1,2,3,5,6,7 无解（任一解出现 ⟹ FAIL）。其中阶 2 即「𝔽₂ 上的 1×1 矩阵不可能是非零幂零」
       ⚠ 本闸按构造必过，0 bit：ker = im ⟹ |R| = |im|²，非平方阶不可能有解。它只核实现没走样，不是读数。
       承重的是 G2（阶 4 恰两类）与 G3。「两类」按不变量区分，未做同构判定。
  G2 阶 4 的解恰落在两个类：加法群 ℤ/4（r = 2）与加法群 (ℤ/2)² 的对偶数环 𝔽₂[ε]/ε²（r = ε）；
       𝔽₄、𝔽₂×𝔽₂ 无解（出现第三类，或两类缺一 ⟹ FAIL）
  G3 全部解里 g = 1 + r 满足 g ≠ 1 且 g·g = 1 ⟺ 阶 4（阶 9 的解若 g² = 1 ⟹ FAIL；阶 4 的解若 g² ≠ 1 ⟹ FAIL）
  读数（不设闸）：阶 9 的解的类与 g 的阶；每个解环的单位／幂等／幂零个数。

变异臂
  --mutate ：G2 改成「只认 (ℤ/2)² 那一类」。预期恰 G2 一格 FAIL（ℤ/4 的 r = 2 仍在）。

调用方：一次性验证件，读数落同名 `_results.txt`（并排）。
"""
import itertools
import sys

GROUPS = [(n,) for n in (1, 2, 3, 4, 5, 6, 7, 9)] + [(2, 2), (3, 3)]


def elements(mods):
    return list(itertools.product(*[range(m) for m in mods]))


def add(x, y, mods):
    return tuple((a + b) % m for a, b, m in zip(x, y, mods))


def scale(k, x, mods):
    return tuple((k * a) % m for a, m in zip(x, mods))


def rings_on(mods):
    """该加法群上全部结合幺环的乘法表（字典 (x,y) -> xy）。"""
    els = elements(mods)
    zero = tuple(0 for _ in mods)
    d = len(mods)
    # 生成元乘积 e_i e_j 必须被 gcd 约束杀掉：m_i·(e_i e_j) = 0 且 m_j·(e_i e_j) = 0
    slots = []
    for i in range(d):
        for j in range(d):
            ok = [c for c in els if scale(mods[i], c, mods) == zero and scale(mods[j], c, mods) == zero]
            slots.append(ok)
    for choice in itertools.product(*slots):
        gen = {(i, j): choice[i * d + j] for i in range(d) for j in range(d)}
        table = {}
        for x in els:
            for y in els:
                acc = zero
                for i in range(d):
                    for j in range(d):
                        k = x[i] * y[j]
                        if k:
                            acc = add(acc, scale(k, gen[(i, j)], mods), mods)
                table[(x, y)] = acc
        if any(table[(table[(x, y)], z)] != table[(x, table[(y, z)])] for x in els for y in els for z in els):
            continue
        units = [u for u in els if all(table[(u, x)] == x and table[(x, u)] == x for x in els)]
        if len(units) != 1 or len(els) == 1:
            if len(els) == 1:
                yield table, els[0]
            continue
        yield table, units[0]


def invariants(table, one, els, mods):
    zero = tuple(0 for _ in mods)
    n_units = sum(1 for x in els if any(table[(x, y)] == one and table[(y, x)] == one for y in els))
    n_idem = sum(1 for x in els if table[(x, x)] == x)

    def nilp(x):
        p = x
        for _ in range(len(els)):
            if p == zero:
                return True
            p = table[(p, x)]
        return p == zero

    n_nil = sum(1 for x in els if nilp(x))
    comm = all(table[(x, y)] == table[(y, x)] for x in els for y in els)
    return (mods, n_units, n_idem, n_nil, comm)


def mult_order(g, table, one, els):
    p, k = g, 1
    while p != one:
        p = table[(p, g)]
        k += 1
        if k > len(els):
            return None
    return k


def main():
    mutate = "--mutate" in sys.argv
    out = []
    P = out.append
    verdict = {}
    sols = []  # (order, invariants, r, g_order)
    ring_count = {}
    for mods in GROUPS:
        els = elements(mods)
        zero = tuple(0 for _ in mods)
        cnt = 0
        for table, one in rings_on(mods):
            cnt += 1
            inv = invariants(table, one, els, mods)
            for r in els:
                if r == zero or table[(r, r)] != zero:
                    continue
                left_im = {table[(r, x)] for x in els}
                left_ker = {x for x in els if table[(r, x)] == zero}
                right_im = {table[(x, r)] for x in els}
                right_ker = {x for x in els if table[(x, r)] == zero}
                if left_im == left_ker and right_im == right_ker:
                    g = add(one, r, mods)
                    sols.append((len(els), inv, r, mult_order(g, table, one, els)))
        ring_count[mods] = cnt
    P("各加法群上的幺环乘法表数（未去同构）：" + " · ".join(f"{m}:{c}" for m, c in ring_count.items()))
    P(f"解 (R, r) 总数：{len(sols)}")
    classes = {}
    for order, inv, r, go in sols:
        classes.setdefault((order, inv), []).append((r, go))
    P("按（阶，不变量＝加法群型·单位数·幂等数·幂零数·交换）汇总： 解数 · r 的取值 · g=1+r 的乘法阶")
    for key in sorted(classes, key=str):
        rs = sorted({r for r, _ in classes[key]})
        gos = sorted({go for _, go in classes[key]})
        P(f"  阶{key[0]} {key[1]}: {len(classes[key])} · r∈{rs} · g阶∈{gos}")
    P("")

    verdict["G0 存活"] = all(c >= 1 for c in ring_count.values()) and len(sols) > 0
    verdict["G1 阶1,2,3,5,6,7 无解"] = not any(o in (1, 2, 3, 5, 6, 7) for o, _, _, _ in sols)
    order4 = {inv[0] for (o, inv) in classes if o == 4}
    order4_classes = {inv for (o, inv) in classes if o == 4}
    if mutate:
        verdict["G2 阶4 恰两类"] = order4 == {(2, 2)}
    else:
        verdict["G2 阶4 恰两类"] = order4 == {(4,), (2, 2)} and len(order4_classes) == 2
    P(f"  G2：阶 4 有解的类 {sorted(order4_classes, key=str)}")
    g3 = all((go == 2) == (o == 4) for o, _, _, go in sols)
    verdict["G3 g²=1（g≠1）⟺ 阶4"] = g3
    P("")
    npass = sum(verdict.values())
    for k, v in verdict.items():
        P(f"{'PASS' if v else 'FAIL'}  {k}")
    P(f"合计 PASS {npass} · FAIL {len(verdict) - npass} · 闸共 {len(verdict)}" + ("  ［变异臂］" if mutate else ""))
    text = "\n".join(out)
    print(text)
    if not mutate:
        with open(__file__[:-3] + "_results.txt", "w", encoding="utf-8") as f:
            f.write(text + "\n")
    sys.exit(0 if npass == len(verdict) else 1)


if __name__ == "__main__":
    main()
