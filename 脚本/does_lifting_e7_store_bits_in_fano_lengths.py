"""e₇ 从 2D 位置升到 3D，Fano 的长度／面积／体积按 log₂ 多了几位？（v615，V 11-08）

载体：W² §4.3.7 的 e₇(t)=(t,t,t)；t=1/3 为基三角形重心（W² 称四面体退化为 2D），t=1 为 111，t=0 为 000（A 的洞 ＝ B 的 e₇）。
其余 6 点固定为单位立方体顶点。sympy 精确。
预注册目标（Hamming 侧读数，fano_checks_seven_s0_and_what_e7_reads）：1 · 3 · 4 · log₂7 · 3−log₂7。
⚠ 量纲：长度本身不是 bit（intel v589/F2上S0无长度）；只取**同一量在两个 t 的比**的 log₂。
⚠ 多重比较：候选量 × t 对 × 目标值 —— 命中要和尝试次数一起报。
"""
import sympy as sp
from itertools import combinations
t = sp.symbols('t', real=True)
pts = {1: (1,0,0), 2: (0,1,0), 3: (1,1,0), 4: (0,0,1), 5: (1,0,1), 6: (0,1,1)}
P = lambda T: {**{k: sp.Matrix(v) for k, v in pts.items()}, 7: sp.Matrix([T, T, T])}
LINES = [l for l in combinations(range(1, 8), 3) if l[0] ^ l[1] == l[2]]
def Q(T):
    p = P(T)
    E = [(p[a]-p[b]).norm() for a, b in combinations(range(1, 8), 2)]
    area = sum(((p[b]-p[a]).cross(p[c]-p[a])).norm()/2 for a, b, c in LINES)
    vol = abs((p[2]-p[1]).cross(p[4]-p[1]).dot(p[7]-p[1]))/6       # 四面体 {e₁,e₂,e₄,e₇}
    h = abs(sum(p[7]) - 1)/sp.sqrt(3)                               # e₇ 到基平面 x+y+z=1
    return {"21 边总长": sum(E), "21 边平方和": sum(e**2 for e in E), "7 线三角形面积和": area,
            "四面体体积": vol, "e₇ 离基面高": h, "e₇ 六条边平方和": sum((p[7]-p[k]).norm()**2 for k in range(1, 7))}
T0, T2D, T3D, Tc = sp.Integer(0), sp.Rational(1, 3), sp.Integer(1), sp.Rational(1, 2)
vals = {T: Q(T) for T in (T0, T2D, Tc, T3D)}
print("t:", [str(x) for x in vals])
for k in vals[T3D]:
    print(f"  {k}: " + " · ".join(f"t={x}: {sp.nsimplify(sp.simplify(vals[x][k]))} ≈ {float(vals[x][k]):.4f}" for x in vals))
targets = {"1": 1, "3": 3, "4": 4, "log₂7": sp.log(7, 2), "3−log₂7": 3 - sp.log(7, 2)}
print("\nlog₂ 比值（只对非零量）与目标的命中（|差| < 1e-9）")
tries = hits = 0
for k in vals[T3D]:
    for a, b in [(T3D, T2D), (T3D, T0), (T0, T2D)]:
        A, B = vals[a][k], vals[b][k]
        if B == 0 or A == 0: 
            print(f"  {k} t={a}/t={b}: 有零，不取"); continue
        r = sp.log(sp.simplify(A/B), 2); rf = float(r); tries += 1
        hit = [n for n, v in targets.items() if abs(rf - float(v)) < 1e-9]
        hits += bool(hit)
        print(f"  {k} t={a}/t={b}: log₂ = {rf:+.6f}" + (f"  ← 命中 {hit}" if hit else ""))
print(f"\n尝试 {tries} · 命中 {hits}")
print("Σd² 对称性：e₇ 六条边平方和 =", sp.expand(sum((P(t)[7]-P(t)[k]).norm()**2 for k in range(1, 7)).subs({sp.Abs(t): t})))

print("\n[事后·单独验] t=½（体心 ＝ 代表点，`谱序列 ⟦锚:代表点即σ不动点⟧`）→ t=1 的 21 边平方和之比")
print("  ⚠ 这一对不在上面的预注册尝试里：是看表时发现的，单列，不计入命中")
r = sp.nsimplify(vals[T3D]["21 边平方和"] / vals[Tc]["21 边平方和"])
print(f"  d=3：{vals[T3D]['21 边平方和']} / {vals[Tc]['21 边平方和']} = {r} · log₂ = {float(sp.log(r, 2)):.6f} · 3−log₂7 = {float(3 - sp.log(7, 2)):.6f}")
# 推广：d 维立方体，A ＝ 去掉原点的 2^d−1 个顶点；C ＝ 再把 1…1 挪到体心
# 臂 1 穷举两两平方距离；臂 2 闭式 N/(N−1)，N=2^d（推导：Σ_pairs |p_i−p_j|² = n·Σ|p_i−c̄|²）
from itertools import product as iprod
ok = True
for d in range(2, 7):
    cube = [sp.Matrix(v) for v in iprod((0, 1), repeat=d)]
    A = [v for v in cube if any(v)]
    C = [v for v in A if not all(v)] + [sp.Matrix([sp.Rational(1, 2)] * d)]
    s = lambda S: sum(((a - b).T * (a - b))[0] for a, b in combinations(S, 2))
    ratio = sp.nsimplify(s(A) / s(C)); N = 2 ** d
    good = ratio == sp.Rational(N, N - 1); ok &= good
    print(f"  d={d}: 穷举 {ratio} · 闭式 {N}/{N-1} · {'PASS' if good else 'FAIL'} · log₂ = d − log₂(2^d−1) = {float(sp.log(ratio, 2)):.6f}")
# 证伪臂：若参照点取 2D 位置 t=1/3（W² 所称退化位置）而非体心，d=3 给 36/32 = 9/8 ≠ 8/7
bad = sp.nsimplify(vals[T3D]["21 边平方和"] / vals[T2D]["21 边平方和"])
print(f"  [F] 参照取 t=1/3：{bad} {'≠' if bad != sp.Rational(8, 7) else '='} 8/7 ⟹ 税只在参照 ＝ 体心时出现")
print("  " + ("0 FAIL" if ok and bad != sp.Rational(8, 7) else "FAIL"))
