"""W² 4.5a「鞍面」定义的据（`⟦锚:S2刚性坐标表⟧` 节 `记: 鞍面`）：6 个非极点按方位角成环、z 高低交替。
名「鞍」的来由（v256）：中点比基底低——e₇ 与基底夹 109.5° > 90° ⟹ 基底在赤道下 ⟹ 球面取中把弦中点沿径向外推 ⟹ 更低。P5 核这条机制。
运行：python is_the_C3v_saddle_the_zigzag_hexagon_of_the_triangle.py
预注册：P1 实现 B（S² 坐标表）按方位角排序后 z 严格交替 · P2 环上相邻两点同在三角形 {e1,e2,e4} 的一条边线上
P3 实现 A（立方体顶点，e7 轴朝北）同序也交替但相位相反（XOR 点高于基底）· P4 z 关于方位角的 C3v：转 120° 不变、过 e1 的竖直镜面不变
P5 每对基底 a, b：球面中点 z ＝ (z_a + z_b)/|a + b| ＝ −1/√3 < −1/3（|a + b| ＝ 2/√3 < 2）；即中点 ＝ 弦中点沿径向外推
C1（证伪臂）把 e3 的 z 换成 −1/3（与基底同高）⟹ P1 FAIL
C2（证伪臂）基底翻到赤道上（z ＝ +1/3，同法取中）⟹ 中点高于基底，P5 的「更低」FAIL"""
import sympy as sp
r2, r3, r6 = sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)
B = {  # 实现 B：W² 4.5a S² 刚性坐标表逐字
    "e1": (0, 2*r2/3, -sp.Rational(1, 3)), "e2": (r6/3, -r2/3, -sp.Rational(1, 3)), "e4": (-r6/3, -r2/3, -sp.Rational(1, 3)),
    "e3": (r2/2, r6/6, -1/r3), "e5": (-r2/2, r6/6, -1/r3), "e6": (0, -r6/3, -1/r3)}
bits = {"e1": (1, 0, 0), "e2": (0, 1, 0), "e4": (0, 0, 1), "e3": (1, 1, 0), "e5": (1, 0, 1), "e6": (0, 1, 1)}
lines = [{"e1", "e2", "e3"}, {"e2", "e4", "e6"}, {"e1", "e4", "e5"}]   # 三角形 {e1,e2,e4} 的三条边线（不过 e7）


def azim(p):
    return sp.N(sp.atan2(p[1], p[0]) * 180 / sp.pi) % 360


def ring(P):
    return sorted(P, key=lambda k: azim(P[k]))


def alternates(P, order):
    zs = [P[k][2] for k in order]
    s = [sp.sign(sp.nsimplify(zs[(i + 1) % 6] - zs[i])) for i in range(6)]
    return all(s[i] == -s[(i + 1) % 6] and s[i] != 0 for i in range(6)), zs


def cubeA():
    """实现 A：立方体顶点 (b - ½)·2，旋到 e7=111 朝 +z；同一 e1 方位对齐 B。"""
    v = {k: sp.Matrix([2*b - 1 for b in bits[k]]) for k in bits}
    z = sp.Matrix([1, 1, 1]) / r3
    x = (v["e1"] - (v["e1"].dot(z)) * z); x = x / sp.sqrt(x.dot(x))
    y = z.cross(x)
    # 方位以 e1 为 90° 对齐实现 B
    return {k: (sp.simplify(-v[k].dot(y) / r3), sp.simplify(v[k].dot(x) / r3), sp.simplify(v[k].dot(z) / r3)) for k in v}


res = {}
oB = ring(B); okB, zB = alternates(B, oB)
res["P1 B 交替"] = okB
res["P2 相邻同边线"] = all(any({oB[i], oB[(i + 1) % 6]} <= L for L in lines) for i in range(6))
A = cubeA(); oA = ring(A); okA, zA = alternates(A, oA)
phaseB = sp.sign(sp.nsimplify(B["e3"][2] - B["e1"][2])); phaseA = sp.sign(sp.nsimplify(A["e3"][2] - A["e1"][2]))
edges = lambda o: {frozenset((o[i], o[(i + 1) % 6])) for i in range(6)}
res["P3 A 交替且相位相反（无向环同；首跑按有向序比 FAIL：A 为 B 的镜像绕向）"] = okA and edges(oA) == edges(oB) and phaseA == -phaseB
# P4：z 作为方位角函数，转 120° 与过 e1 的镜面
az = {k: azim(B[k]) for k in B}
zof = {round(float(az[k])) % 360: B[k][2] for k in B}
rot = all(sp.simplify(zof[a] - zof[(a + 120) % 360]) == 0 for a in zof)
mir = all(sp.simplify(zof[a] - zof[(180 - a) % 360]) == 0 for a in zof)   # e1 在 90°，镜面 φ ↦ 180° − φ
res["P4 C3v"] = rot and mir
def mid_lower(P):
    ok = True
    for a, b, m in (("e1", "e2", "e3"), ("e1", "e4", "e5"), ("e2", "e4", "e6")):
        va, vb = sp.Matrix(P[a]), sp.Matrix(P[b]); s_ = va + vb
        zm = sp.simplify(s_[2] / sp.sqrt(s_.dot(s_)))
        ok &= sp.simplify(zm - P[m][2]) == 0 and bool(zm < P[a][2]) and bool(sp.sqrt(s_.dot(s_)) < 2)
    return ok


res["P5 球面取中 ⟹ 中点低于基底"] = mid_lower(B)
up = {k: (v[0], v[1], -v[2]) for k, v in B.items()}
res["C2 证伪臂：基底在赤道上（应 FAIL）"] = mid_lower(up)
B2 = dict(B); B2["e3"] = (B["e3"][0], B["e3"][1], -sp.Rational(1, 3))
res["C1 证伪臂（应 FAIL）"] = alternates(B2, ring(B2))[0]
print("B 序", oB, [sp.nsimplify(z) for z in zB])
print("A 序", oA, [sp.nsimplify(z) for z in zA])
for k, v in res.items():
    print(k, "PASS" if v else "FAIL")
