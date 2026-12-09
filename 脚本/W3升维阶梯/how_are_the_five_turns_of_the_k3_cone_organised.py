# 绕 5 圈的内部：① 算术层（与粘法无关）② 曲面层：25 类各自的顶点稳定子把 12 个角切成几块、每块跨几圈；绕顶点的三角形序列有无内周期
import random, sys
from math import gcd
sys.argv = ['x', '400000']
src = open('d:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/W3升维阶梯/which_genus2_gluings_carry_the_k3_pair.py', encoding='utf-8').read().split("print('== D₄ 那一类细看')")[0]
src = src.replace("rows.sort(reverse=True)", "rows.sort(reverse=True); rows=[]")
import io, contextlib
g = {}
with contextlib.redirect_stdout(io.StringIO()): exec(src, g)
found, autos, vertices, PHI = g['found'], g['autos'], g['vertices'], g['PHI']
print('① 算术层（只依赖 α=5π/6、12 个角）')
seq = [(5*j) % 12 for j in range(12)]
print('   第 j 个角的起始方向（×30°）：', seq, '⟹ 星形 {12/5}，每个方向恰一次')
turn = [(150*j)//360 for j in range(12)]
print('   各角起点落在第几圈：', turn, '⟹ 每圈角数', [turn.count(t) for t in range(5)])
print('   12/5 的欧几里得链：12=2·5+2，5=2·2+1，2=2·1 ⟹ [2;2,2]')
units = [m for m in range(12) if gcd(m, 12) == 1]
print('   (ℤ/12)^× =', units, '各元平方 mod12 =', [m*m % 12 for m in units], '⟹ V₄')
print('   ×5 的不动方向：', [x for x in range(12) if 5*x % 12 == x], '· 互换对：', sorted({tuple(sorted((x, 5*x % 12))) for x in range(12) if 5*x % 12 != x}))
print('   ζ₁₂↦ζ₁₂⁵ 在 cos(π/6)=√3/2 上：→ cos(5π/6)=−√3/2（√3 翻号）；在 i=ζ³ 上：ζ¹⁵=ζ³（i 不动）')
print('② 曲面层：每类取顶点 0，稳定子阶 s ⟹ 12 个角切成 s 块，每块 12/s 个角 ＝ k=3 下跨 (12/s)·150°')
rows = []
for alpha in found.values():
    A = autos(alpha); cyc = vertices(alpha)
    # 顶点 0 的角序列（按 σ 循环），记每个角属于哪个三角形
    v0 = cyc[0]; pos = {d: i for i, d in enumerate(v0)}
    tri = [d // 3 for d in v0]
    stab = [m for m in A if m[v0[0]] in pos]
    shifts = sorted({(pos[m[v0[0]]] - 0) % 12 for m in stab})
    # 三角形序列的最小循环周期（字面相等的平移）
    per = next(p for p in range(1, 13) if 12 % p == 0 and all(tri[i] == tri[(i+p) % 12] for i in range(12)))
    # 模稳定子轨道后的序列周期：把三角形换成它在 Aut 下的轨道号
    orb = {}
    for t in range(8):
        if t in orb: continue
        o = {m[3*t] // 3 for m in A}
        for u in o: orb[u] = min(o)
    otri = [orb[t] for t in tri]
    operiod = next(p for p in range(1, 13) if 12 % p == 0 and all(otri[i] == otri[(i+p) % 12] for i in range(12)))
    mult = sorted([tri.count(t) for t in set(tri)], reverse=True)
    rows.append((len(A), len(stab), tuple(shifts), per, operiod, tuple(mult)))
rows.sort(reverse=True)
from collections import Counter
for r, n in Counter(rows).most_common():
    s = r[1]; span = 12//s*150
    print(f'   ×{n}  |Aut⁺|={r[0]} 稳定子阶={s} 位移={r[2]} 每块{12//s}角={span}°={span/360:g}圈  三角形序列周期={r[3]}  轨道序列周期={r[4]}  各三角形在此顶点出现次数={r[5]}')
