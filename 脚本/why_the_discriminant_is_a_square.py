# -*- coding: utf-8 -*-
"""判别式为何是完全平方：D_n ⊂ M ⊂ D_n*，两段指数各 2，幺模格是协体积的等比中项。

算什么
  covol(D_n) · covol(Z^n) · covol(D_n*) 逐 n
  三个非零类各自生成的中间格 D_n + <类> 的协体积
  ⚠ 该列随 n 的奇偶分叉，这是本脚本的主读数（原版只跑 n=4 即推广，为过度声称；由独立复算检出）

辖域
  D_n，n = 3..12；整数与精确有理，无浮点。
  「det 完全平方 ⟸ 存在幺模中间格」的逆方向不在本脚本内，反例 diag(3,3) 见 is_square_det_enough_for_a_unimodular_midpoint.py。

读数（n = 3..12 现算，不存值）
  covol: D_n = 2 · Z^n = 1 · D_n* = 1/2，全 n。
  中间格：n 偶 ⟹ 三个类各生成一个幺模格（covol = 1）；
          n 奇 ⟹ D_n*/D_n ≅ Z/4 由 s 生成，ord(s) = ord(c) = 4 ⟹ <s> = <c> = 全群
                 ⟹ D_n + <s> = D_n + <c> = D_n*，covol = 1/2，只有 <v> 给幺模格。
"""
from sympy import Matrix, Rational as R
from sympy.matrices.normalforms import smith_normal_form


def Dn_basis(n):
    """D_n 的一组基：e1-e2, e2-e3, ..., e_{n-1}-e_n, e_{n-1}+e_n"""
    rows = [[0] * n for _ in range(n)]
    for i in range(n - 1):
        rows[i][i] = 1
        rows[i][i + 1] = -1
    rows[n - 1][n - 2] = 1
    rows[n - 1][n - 1] = 1
    return Matrix(rows)


def class_reps(n):
    return {
        'v': [1] + [0] * (n - 1),
        's': [R(1, 2)] * n,
        'c': [R(1, 2)] * (n - 1) + [R(-1, 2)],
    }


def in_Dn(x):
    return all(t == int(t) for t in x) and sum(int(t) for t in x) % 2 == 0


def order_of_class(x):
    """最小 k > 0 使 k*x 落回 D_n"""
    for k in (1, 2, 3, 4):
        if in_Dn([k * t for t in x]):
            return k
    return None


def covol_with(B, extra):
    """D_n + <extra> 的协体积：公分母 2 上取 Smith 正规形"""
    n = B.rows
    rows = [[int(2 * t) for t in r] for r in B.tolist()] + [[int(2 * t) for t in extra]]
    S = smith_normal_form(Matrix(rows))
    d = [S[i, i] for i in range(n)]
    prod = 1
    for x in d:
        prod *= abs(x)
    return R(prod, 2 ** n)


def main():
    print(f"{'n':>3} {'covol(D_n)':>11} {'det':>5} "
          f"{'ord(v,s,c)':>12} {'covol(D_n+<v>,<s>,<c>)':>26}")
    for n in range(3, 13):
        B = Dn_basis(n)
        cov = abs(B.det())
        reps = class_reps(n)
        ords = [order_of_class(reps[k]) for k in ('v', 's', 'c')]
        covs = [covol_with(B, reps[k]) for k in ('v', 's', 'c')]
        print(f"{n:>3} {int(cov):>11} {int(cov) ** 2:>5} "
              f"{str(ords):>12} {str([str(x) for x in covs]):>26}")

    print()
    print("链（M = Z^n，对全部 n 成立）：covol 2 -> 1 -> 1/2，两段指数各 2，"
          "幺模格是等比中项 covol(M) = sqrt(covol(L)*covol(L*))")
    print("⚠ n 奇时 <s> = <c> = 全群（4 阶）⟹ D_n + <s> = D_n*，不是幺模中间格；"
          "只有 <v> 给幺模格。n 偶时三个类才都给幺模格。")


if __name__ == '__main__':
    main()
