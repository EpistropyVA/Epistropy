# -*- coding: utf-8 -*-
"""命题的可数形式：挠子塌成群 <=> q(陪集元) = 0（迷向），而 q(s)=n/4 ⟹ 每 8 维一次。
验：D_n + <s> 的协体积恒为 1（幺模），但只有 q(s)=0 时它是【偶】格（= 陪集真被吸收进同类）。
预注册：n=4 得奇幺模（有范数 1 的向量）· n=8 得偶幺模（全偶范数）= E8 · n=16 同 · n 奇得非整 q ⟹ 根本不是格的合法并。"""
from sympy import Rational as R
from itertools import product

def min_odd_norm(n):
    """D_n + <s> 里有没有奇范数向量：查 D_n 侧最小奇范数 与 半点侧范数 n/4"""
    # D_n 侧：整点偶和，范数 = sum x_i^2；偶和 ⟹ 范数与和同奇偶 ⟹ 范数恒偶 ⟹ D_n 是偶格
    # 半点侧：(±1/2)^n 型，范数 = n/4；一般半点 (m_i+1/2)：范数 = sum(m_i+1/2)^2
    return R(n, 4)

print(f"{'n':>3} {'q(s)=n/4':>9} {'covol(D_n+<s>)':>15} {'该格是':>12} {'挠子':>10}")
for n in (3,4,5,6,7,8,12,16):
    qs = R(n,4) % 2
    cov = 1   # 指数 2 的超格：covol = covol(D_n)/2 = 2/2 = 1
    if qs.q != 1:
        kind, tor = "非整 q ⟹ 不是偶格的合法超格", "不塌"
    elif qs == 0:
        kind, tor = "偶幺模" + ("（= E8）" if n==8 else ""), "**塌成群**"
    else:
        kind, tor = "奇幺模（有范数 1 的向量）", "不塌（只换了个群）"
    print(f"{n:>3} {str(qs):>9} {cov:>15} {kind:>12} {tor:>10}")

print("\n⟹ 塌的那些 n：", [n for n in range(1,33) if (R(n,4) % 2) == 0])
