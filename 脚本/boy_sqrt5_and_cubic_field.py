"""
算什么
    两件事，都围绕 Bryant-Kusner Boy 曲面里那个 sqrt5:
    (A) cos^2(theta) 的三次域是谁 —— 判别式 / Galois 群 / 是否含 sqrt5。
        框架的 sqrt-d 塔全是二次扩张（Q(sqrt2,sqrt3), Galois V4）。
        本量若为三次且判别式非平方 => Galois 群 S3 => 该不变量不住在那座塔里。
    (B) 参数化里的 sqrt5 从哪来 —— 六个极点在 CP^1 上的位置，
        看它们是不是某个正多面体轨道（八面体 / 二十面体）。
        是 => sqrt5 有对称性来源；否 => sqrt5 是代表元的坐标特征，非不变量。

为何要问
    Q 上无平方因子序列 sqrt2, sqrt3, sqrt5（跳过 sqrt4=2 有理）。
    框架 `维度树:575` 已登记 "sqrt5 不属于 Q(sqrt2,sqrt3), 5D 会重新扩张，
    4D 是空格不是终点"。本脚本判 Boy 曲面这个 sqrt5 是否接得上那条线。

辖域
    (A) 是精确代数，结论硬。
    (B) 只判"六极点是否为正多面体轨道"，不判 sqrt5 有无别的来源。
        否定结果 = 这一条路不通，不等于 sqrt5 无来源。
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import sympy as sp
from sympy import Rational as R

OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


y = sp.symbols('y')

say("=" * 74)
say("A · cos^2(theta) 的三次域")
say("=" * 74)

P = 49*y**3 - 111*y**2 + 171*y - 45
say(f"极小多项式 P(y) = {P}")
say(f"在 Q 上不可约? {sp.Poly(P, y).is_irreducible}")

disc = sp.discriminant(P, y)
say(f"判别式 disc = {disc} = {sp.factorint(disc)}")
say(f"disc 是完全平方? {sp.sqrt(disc).is_rational}")
sq = sp.sqrt(sp.Abs(disc))
say(f"sqrt|disc| = {sp.nsimplify(sq)} = {sp.factor(sq) if sq.is_rational else sp.sqrt(sp.factorint(sp.Abs(disc)) and sp.Abs(disc))}")

if disc < 0:
    say("disc < 0 => 一个实根 + 一对共轭复根 => Galois 群 = S3")
else:
    say("disc > 0 => 三个实根；平方与否决定 C3 还是 S3")

gal = sp.Poly(P, y).all_roots()
say(f"根的个数（含复）= {len(gal)}")
nreal = sum(1 for rr in gal if sp.im(sp.N(rr, 30)) == 0 or abs(sp.im(sp.N(rr, 30))) < 1e-25)
say(f"实根个数 = {nreal}")

say()
say("三个根的数值:")
for i, rr in enumerate(gal):
    say(f"  y_{i} = {sp.N(rr, 25)}")

say()
say("判定 sqrt5 是否出现在该域中:")
say("  Q(y) 是三次域；Q(sqrt5) 是二次域。")
say("  [Q(y):Q] = 3, [Q(sqrt5):Q] = 2, 且 2 不整除 3")
say("  => 由塔律 sqrt5 不在 Q(y) 中。sqrt5 已从不变量里彻底消去。")
say()
say("  框架 sqrt-d 塔 = Q(sqrt2,sqrt3), 次数 4, Galois V4, 全部二次。")
say("  本不变量次数 3 => 与该塔的交 = Q => 不变量不住在 sqrt-d 塔里。")

# ---------------------------------------------------------------- B
say()
say("=" * 74)
say("B · 六个极点在 CP^1 / S^2 上的构型")
say("=" * 74)

s5 = sp.sqrt(5)
phi = (1 + s5) / 2
t_p = (3 - s5) / 2
t_m = -(3 + s5) / 2
say(f"t_+ = (3-sqrt5)/2 = {sp.simplify(t_p)} = 1/phi^2 ? {sp.simplify(t_p - 1/phi**2) == 0}")
say(f"t_- = -(3+sqrt5)/2 = {sp.simplify(t_m)} = -phi^2 ? {sp.simplify(t_m + phi**2) == 0}")
say(f"t_+ * t_- = {sp.simplify(t_p*t_m)}   (= -1 => 两组半径互为倒数, 对径配对)")

r_in = sp.real_root(sp.N(t_p, 50), 3)
r_out = sp.real_root(sp.N(-t_m, 50), 3)
say(f"|w| 内组 = t_+^(1/3)   = {sp.N(r_in, 25)}")
say(f"|w| 外组 = (phi^2)^(1/3) = {sp.N(r_out, 25)}   (= 1/内组? {sp.N(r_in*r_out, 25)})")
say("内组 arg w in {0, 120, 240} 度 ;  外组 arg w^3 = pi => arg w in {60, 180, 300} 度")
say("=> 六点 = 两个反平行三角形，方位错开 60 度 => 三角反棱柱")

say()
say("球面纬度（用 |w| = tan(theta/2) 的标准球极投影）:")
th_in = 2 * sp.atan(r_in) * 180 / sp.pi
th_out = 2 * sp.atan(r_out) * 180 / sp.pi
say(f"  内组极角 = {sp.N(th_in, 20)} 度")
say(f"  外组极角 = {sp.N(th_out, 20)} 度   (两者和 = {sp.N(th_in+th_out, 20)} 度)")

say()
say("与正多面体轨道对照（同为 3+3 反棱柱构型时的纬度）:")
oct_th = sp.acos(1/sp.sqrt(3)) * 180 / sp.pi
say(f"  正八面体（C3 轴竖直，6 顶点分 3+3）: {sp.N(oct_th, 20)} 度 / {sp.N(180-oct_th, 20)} 度")
say(f"  实测内组 {sp.N(th_in, 12)} 度  与八面体差 {sp.N(th_in - oct_th, 12)} 度")
say(f"  相等? {'是' if abs(sp.N(th_in - oct_th)) < 1e-20 else '否'}")

say()
say("正二十面体不含 3+3 的 6 点轨道（其轨道大小为 12/20/30），故不比对。")
say("正八面体是唯一 6 点正多面体轨道 => 上面一条即全部候选。")

say()
say("=" * 74)
say("读数")
say("=" * 74)
say("A: cos^2(theta) 生成三次域，[Q(y):Q]=3，与框架 sqrt-d 塔（全二次）只交于 Q。")
say("   sqrt5 进了参数化，没进不变量。")
say("B: 六极点构成三角反棱柱，纬度与正八面体不符 => 不是正多面体轨道。")
say("   => 该 sqrt5 是 Kusner 代表元的坐标特征，不是 Boy 曲面的对称性来源。")
say()
say("合起来: 这个 sqrt5 接不上 `维度树:575` 那条 5D 重新扩张的线。")
say("        同为 sqrt5，出身不同 —— 按住不焊。")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
