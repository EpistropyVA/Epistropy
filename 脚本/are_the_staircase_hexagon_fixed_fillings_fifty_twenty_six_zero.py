"""2×3×2 盒子（阶梯六边形）的填充与「换轴」「补」的不动数。

被引：`谱序列` §8.3.2 表「2×3×2 阶梯六边形「换轴∘补」的不动填充 0」行（50 · 20 · 6 · 0）。
该行原留「20 与 6 所引节无，冷读按文献公式手核为 C(6,3) 与 SCPP(3,2,2)，未重算」，本脚本即重算。

填充 := 盒子 [2]×[3]×[2] 中单位立方体的下闭集（平面分拆的立体图）
换轴 := (i,j,k) ↦ (k,j,i)（交换两条长 2 的轴）
补   := S ↦ { (1−i, 2−j, 1−k) : (i,j,k) ∉ S }（盒内取补再中心反演）
四元稳定子 {id, 换轴, 补, 换轴∘补}，逐元数不动填充。方法：2¹² 子集穷举，整数精确。

预注册：
  P1 全部填充 50（MacMahon 盒公式，文献值）
  P2 换轴不动 20
  P3 补不动 6
  P4 换轴∘补不动 0
  C1 对照：盒子换成 2×2×2，全部填充 ＝ 20 ≠ 50 ⟹「P1 的 50 依赖盒形」这一格应 FAIL（即 C1 的 50 断言失败）
运行：python are_the_staircase_hexagon_fixed_fillings_fifty_twenty_six_zero.py
"""
import itertools, sys
sys.stdout.reconfigure(encoding='utf-8')


def fillings(a, b, c):
    cells = [(i, j, k) for i in range(a) for j in range(b) for k in range(c)]
    idx = {x: n for n, x in enumerate(cells)}
    out = []
    for mask in range(1 << len(cells)):
        S = {cells[n] for n in range(len(cells)) if mask >> n & 1}
        ok = all(((i - 1, j, k) in S or i == 0) and ((i, j - 1, k) in S or j == 0) and ((i, j, k - 1) in S or k == 0)
                 for (i, j, k) in S)
        if ok:
            out.append(frozenset(S))
    return cells, out


def run(a, b, c):
    cells, F = fillings(a, b, c)
    full = set(cells)
    swap = lambda S: frozenset((k, j, i) for (i, j, k) in S)
    comp = lambda S: frozenset((a - 1 - i, b - 1 - j, c - 1 - k) for (i, j, k) in full - S)
    n_id = len(F)
    n_sw = sum(swap(S) == S for S in F) if a == c else None
    n_co = sum(comp(S) == S for S in F)
    n_sc = sum(swap(comp(S)) == S for S in F) if a == c else None
    return n_id, n_sw, n_co, n_sc


res = run(2, 3, 2)
print('2×3×2 : 全部 · 换轴 · 补 · 换轴∘补 =', res)
checks = [('P1 全部 50', res[0] == 50), ('P2 换轴不动 20', res[1] == 20), ('P3 补不动 6', res[2] == 6), ('P4 换轴∘补不动 0', res[3] == 0)]
ctrl = run(2, 2, 2)
print('2×2×2 : 全部 · 换轴 · 补 · 换轴∘补 =', ctrl)
checks.append(('C1 2×2×2 全部亦 50（预期 FAIL）', ctrl[0] == 50))
for name, ok in checks:
    print(('PASS' if ok else 'FAIL'), name)
