"""is_the_equals_sign_the_line_not_the_s0.py

问句：1 = 1′ 里的「=」是 S⁰（两个点）还是连接两点的那条线 D¹？

算什么（增广链复形 C₁ →∂₁ C₀ →ε 𝔽 ，ε 把每个 0-胞送到 1，即「每个点都是 1 的一个像」）：
  E1  只有 S⁰ = {1, 1′}，没有 1-胞：H̃₀ = ker ε / im ∂₁ 的秩。预注册：= 1 ⇒ 1 与 1′ 在 H₀ 里不相等
  E2  加一条 1-胞：枚举 ∂₁ 的全部取值（𝔽₂ 上 2² 个），哪些满足 ε∂₁ = 0 且 H̃₀ = 0。预注册：恰 [1,1]ᵀ 一个
  E3  同一问题在 ℤ 上，系数取 {−1,0,1}：预注册：恰 ±(1′ − 1) 两个 ⇒ 两个解只差一个符号 ＝ 线的两个定向
  E4  n 个点（1 的 n 个像）：使 H̃₀ = 0 的最少 1-胞数与最少解的个数（𝔽₂，两端各一点的边）。预注册：n − 1 条，解数 n^{n−2}（生成树）
辖域：𝔽₂ 与 ℤ 系数；E2/E3 只到一条 1-胞；E4 只枚举「每条边恰两端」的 1-胞（单纯图），n = 2..5。
证伪臂：
  A1  E2 里允许 ∂e 只有一个端点（[1,0]ᵀ）：预期 ε∂₁ ≠ 0，不是链复形（一个端点的线连不上任何东西）
  A2  E1 若把「=」当成 S⁰ 本身：读到的是 H̃₀ = 1，即「不相等」——预期这一格与「=」的含义相反
"""
import itertools
import os
import sys

from sympy import Matrix

sys.stdout.reconfigure(encoding='utf-8')
out = []
def say(s=''):
    out.append(s); print(s)
verdicts = []
def gate(name, ok, note=''):
    verdicts.append((name, ok)); say('[%s] %s  %s' % ('PASS' if ok else '**FAIL**', name, note))


def rank_f2(rows):
    rows = [list(r) for r in rows]
    r = 0
    ncol = len(rows[0]) if rows else 0
    for c in range(ncol):
        piv = next((i for i in range(r, len(rows)) if rows[i][c] % 2), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i][c] % 2:
                rows[i] = [(a + b) % 2 for a, b in zip(rows[i], rows[r])]
        r += 1
    return r


def reduced_h0_f2(n_pts, edges_cols):
    """edges_cols: 每条 1-胞的边界向量（长 n_pts）。返回 (ε∂=0?, dim H̃₀)。"""
    eps_ok = all(sum(col) % 2 == 0 for col in edges_cols)
    rk = rank_f2([list(col) for col in edges_cols]) if edges_cols else 0
    return eps_ok, (n_pts - 1) - rk


say('E1  只有 S⁰ = {1, 1′}')
ok, h = reduced_h0_f2(2, [])
say('  H̃₀ 秩 = %d' % h)
gate('E1', h == 1, '无线：1 与 1′ 在 H₀ 里是两个类 ⇒ 不相等（S⁰ 是区分，不是等号）')
gate('A2 证伪臂', h != 0, '把「=」当成 S⁰ 本身 ⇒ 读到的是「不相等」，与 = 的含义相反（预期出现）')

say(); say('E2  加一条 1-胞，𝔽₂ 上枚举 ∂e')
sols = []
for col in itertools.product((0, 1), repeat=2):
    ok, h = reduced_h0_f2(2, [col])
    say('  ∂e = %s   ε∂=0: %s   H̃₀ = %d' % (list(col), ok, h))
    if ok and h == 0:
        sols.append(col)
gate('E2', sols == [(1, 1)], '唯一解 [1,1]ᵀ：线连两端 ⇒ 1 = 1′；𝔽₂ 上 −1 = +1，线无定向')
ok, _ = reduced_h0_f2(2, [(1, 0)])
gate('A1 证伪臂', not ok, '∂e 只一个端点 ⇒ ε∂₁ ≠ 0，不是链复形（预期 FAIL 格出现）')

say(); say('E3  ℤ 上，系数 {−1,0,1}')
zsols = []
for a, b in itertools.product((-1, 0, 1), repeat=2):
    if a + b != 0:            # ε∂ = 0
        continue
    if (a, b) == (0, 0):
        continue
    # ker ε = ℤ·(1′ − 1)；im ∂₁ = ℤ·(a,b)；H̃₀ = 0 ⟺ (a,b) = ±(−1,1)
    gen = Matrix([[-1], [1]])
    col = Matrix([[a], [b]])
    if col == gen or col == -gen:
        zsols.append((a, b))
say('  解：%s' % zsols)
gate('E3', sorted(zsols) == [(-1, 1), (1, -1)], '恰两个，互为相反数 ⇒ 线的两个定向 ＝ 1′ − 1 与 1 − 1′；定向在有符号（减法）时才出现')

say(); say('E4  n 个像全部连通：最少线数与解数（𝔽₂）')
e4 = True
for n in range(2, 6):
    allcols = []
    for i, j in itertools.combinations(range(n), 2):
        v = [0] * n; v[i] = v[j] = 1
        allcols.append(tuple(v))
    best = None
    for k in range(0, len(allcols) + 1):
        cnt = sum(1 for S in itertools.combinations(allcols, k) if reduced_h0_f2(n, list(S))[1] == 0)
        if cnt:
            best = (k, cnt); break
    want = (n - 1, n ** (n - 2))
    say('  n = %d：最少 %d 条，解 %d 个（预期 %d 条，%d 个）' % (n, best[0], best[1], *want))
    e4 &= best == want
gate('E4', e4, '1 的 n 个像要连成一片，最少 n − 1 条线，最少解恰为生成树（Cayley n^{n−2}）')

say(); say('闸门汇总：%d/%d PASS（证伪臂 PASS ＝ 预期的反向读数确实出现）' % (sum(ok for _, ok in verdicts), len(verdicts)))

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'is_the_equals_sign_the_line_not_the_s0_results.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')
