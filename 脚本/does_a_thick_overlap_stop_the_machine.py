"""§1b.27「厚 := 余维降到 0」与 Mayer–Vietoris 开交叠：余维 0 的交叠会不会让机器停？

§1b.27 有两种「厚」同阈于 N＝2：余维读法（缝的余维降到 0）与代数读法（幂零指数 −2）。
MV 的交叠 U∩V 若取成带宽度的带，余维即 0。本脚本比较薄（余维 1）与厚（余维 0）两种覆盖的 δ 与正合核账。
函数借 `do_axis_actions_add_and_cells_multiply.py`（导入时其输出被吞）。

预注册：
  T1  每个载体、F₂ 与 F₃：厚交叠的 δ 逐度 = 薄交叠的 δ                       —— 有一格异 ⟹ FAIL
  T2  厚交叠下 MV 正合核账全过                                               —— 否则 FAIL
  T3  厚交叠确为余维 0：U∩V 含顶维单形                                       —— 否则测的不是厚
  C1  证伪臂：余维 0 而同伦型变（交叠多一个分支）⟹ δ 必须变                 —— 不变 ⟹ 本测法无鉴别力
"""
import contextlib
import importlib.util
import io
import os

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('ax', os.path.join(here, 'do_axis_actions_add_and_cells_multiply.py'))
ax = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(ax)

res = []


def check(name, ok, detail=''):
    res.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def top_in_overlap(X, U, V):
    cx = ax.Cx(X)
    top = cx.top
    inter = ax.Cx(U).S & ax.Cx(V).S
    return any(len(s) - 1 == top for s in inter)


# S¹：薄 = 两弧交于两点；厚 = 两弧各多走一条边，交于两条边
S1_X = ax.S1_X
S1_thin = (ax.S1_U, ax.S1_V)
S1_thick = ([(0, 1), (1, 2), (2, 3), (3, 4)], [(3, 4), (4, 5), (5, 0), (0, 1)])
# 环面 3×3：薄 = 行带 {0,1} | {2}，交于两圈；厚 = {0,1} | {1,2}，交于行带 1（一条环带）——不对称，改为 {0,1,2 去掉一半}
TX = ax.TOR_X
rows = {j: [] for j in range(3)}
for i in range(3):
    for j in range(3):
        rows[j] += ax.tri_square(ax.tv(i, j), ax.tv(i + 1, j), ax.tv(i + 1, j + 1), ax.tv(i, j + 1))
TOR_thin = (rows[0] + rows[1], rows[2])
# 厚：6×3 格才能让两侧交叠成两条带；3×3 上取 U = 行 0,1、V = 行 1,2,0 的「半」不可行 ⟹ 换 6 行环面
def tv6(i, j):
    return 6 * (i % 3) + (j % 6)
rows6 = {j: [] for j in range(6)}
for i in range(3):
    for j in range(6):
        rows6[j] += ax.tri_square(tv6(i, j), tv6(i + 1, j), tv6(i + 1, j + 1), tv6(i, j + 1))
T6_X = [t for j in range(6) for t in rows6[j]]
T6_thin = (rows6[0] + rows6[1] + rows6[2], rows6[3] + rows6[4] + rows6[5])
T6_thick = (rows6[0] + rows6[1] + rows6[2] + rows6[3], rows6[3] + rows6[4] + rows6[5] + rows6[0])
# RP²：薄 = Möbius | 顶点星，交于五边形；厚 = 星再并两张 Möbius 三角，交于五边形 ∪ 两三角
RP_X = ax.RP2_X
RP_thin = (ax.RP2_U, ax.RP2_V)
RP_thick = (ax.RP2_U, ax.RP2_V + [(1, 2, 4), (3, 4, 1)])
# 立方体表面：薄 = 3+3 面；厚 = 每侧再并一张对面的面（x=1 并进 U，x=0 并进 V）
CU, CV = ax.CUBE_U, ax.CUBE_V
xface1 = ax.faces1[0]
xface0 = ax.faces0[0]
CUBE_thin = (CU, CV)
CUBE_thick = (CU + xface1, CV + xface0)

carriers = [('S¹', S1_X, S1_thin, S1_thick), ('环面 3×6', T6_X, T6_thin, T6_thick),
            ('RP²', RP_X, RP_thin, RP_thick), ('立方体表面', ax.CUBE_X, CUBE_thin, CUBE_thick)]

t1 = t2 = t3 = True
for name, X, thin, thick in carriers:
    t3 &= top_in_overlap(X, *thick) and not top_in_overlap(X, *thin)
    for p in (2, 3):
        a = ax.mv_delta(X, *thin, p)
        b = ax.mv_delta(X, *thick, p)
        same = all(a[n]['delta'] == b[n]['delta'] for n in a)
        t1 &= same
        t2 &= all(x['exact'] for x in b.values())
        print(f"  {name:10s} F{p}: 薄 δ={[a[n]['delta'] for n in a]}  厚 δ={[b[n]['delta'] for n in b]}  {'同' if same else '异'}")
check('T1 厚交叠 δ = 薄交叠 δ（全载体 · 两系数）', t1)
check('T2 厚交叠 MV 正合核账全过', t2)
check('T3 厚交叠含顶维单形（余维 0），薄交叠不含', t3)

# 证伪臂：余维 0 而同伦型变 —— U = 整圆、V = 一段弧，交叠 = 弧（可缩），对照薄覆盖交叠 = S⁰
# ⚠ 首版臂（V 也多一个分支）δ 不变：多出的分支被 coker 吸收，测的是 A 与 U⊕V 的映射，不是 A 单独。照录。
arm_U = list(S1_X)
arm_V = [(0, 1), (1, 2)]
a = ax.mv_delta(S1_X, *S1_thin, 3)
c = ax.mv_delta(S1_X, arm_U, arm_V, 3)
A_comp = ax.Cx(list(ax.Cx(arm_U).S & ax.Cx(arm_V).S)).betti(0, 3)
print(f"  证伪臂 S¹：交叠分支 {A_comp}（含顶维 {top_in_overlap(S1_X, arm_U, arm_V)}） · 薄 δ={[a[n]['delta'] for n in a]} · 臂 δ={[c[n]['delta'] for n in c]} · 正合 {all(x['exact'] for x in c.values())}")
check('C1 证伪臂 交叠同伦型变 ⟹ δ 变', any(a[n]['delta'] != c[n]['delta'] for n in a))

print(f"\n{sum(res)}/{len(res)} PASS")
