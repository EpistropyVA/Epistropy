"""
how_far_is_each_fano_line_from_flat_on_the_rigid_sphere.py

算什么：W² §4.5a S² 刚性坐标（R＝1）上，7 条 Fano 线各作测地球面三角形，与 (a) 平面弦三角形、(b) W² §4.3 内蕴模型
        （全角 120°、边 d₀√K ＝ arccos(−1/3)、每面角盈 π、合 7π）逐条比。问：fano 实际上不在平面上（否则 e3 e5 e6 那个圈的长度不是标准的 1），
        曲面和平面之间的差值是多少？
辖域：§4.5a 表 7 点坐标（sympy 精确）；7 条线；不含面心、(000)。
预注册（运行前写）：
  W1 基底线 {1,2,4} 之外无此线；L₇＝{3,5,6} 三边皆 π/2、三角皆 π/2、角盈 π/2（八分之一球）。FAIL 格：不符。
  W2 刚性 7 面角盈之和 ≠ 7π（刚性实现不是 §4.3 的内蕴模型）。FAIL 格：恰 7π ⟹ 两模型同。
  W3 证伪臂：把 7 点换成 §4.3 内蕴模型要求的「每面等边、边 arccos(−1/3)」检查——刚性坐标下这样的面有几条（报数，
     预期仅含 e₇ 与基底组成的线；若 7/7 ⟹ W2 必 FAIL，两读数一致）。
报：每线 (边弧长, 弦长, 角, 角盈) 及按「含 e₇ / 含中点数」分类。
尾注（运行后）：Hub 三线三点共大圆，「角盈 2π」取哪半球是约定 ⟹ W2 的和 13π/2 不成读数。逐线读数与 `维度树 §D 球面超额` 逐格同（复算，非新结果）；
     新增的只有读法：三重积 0 ⟺ 三点与球心共面 ⟹ 6 条线本在过心平面内，唯 L₇ 离面。
"""
import sympy as sp

OUT = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/how_far_is_each_fano_line_from_flat_on_the_rigid_sphere_results.txt"
r2, r3, r6 = sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)
P = {7: (0, 0, 1),
     1: (0, 2 * r2 / 3, -sp.Rational(1, 3)), 2: (r6 / 3, -r2 / 3, -sp.Rational(1, 3)), 4: (-r6 / 3, -r2 / 3, -sp.Rational(1, 3)),
     3: (r2 / 2, r6 / 6, -1 / r3), 5: (-r2 / 2, r6 / 6, -1 / r3), 6: (0, -r6 / 3, -1 / r3)}
P = {k: sp.Matrix(v) for k, v in P.items()}
assert all(sp.simplify(v.dot(v) - 1) == 0 for v in P.values())
LINES = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (1, 6, 7), (2, 5, 7), (3, 4, 7), (3, 5, 6)]
for l in LINES:
    assert l[0] ^ l[1] == l[2] or l[0] ^ l[2] == l[1]


def ang_at(a, b, c):
    """球面三角形在顶点 a 的角：切向量 b−(a·b)a 与 c−(a·c)a 的夹角。"""
    tb = P[b] - P[a].dot(P[b]) * P[a]
    tc = P[c] - P[a].dot(P[c]) * P[a]
    return sp.acos(sp.nsimplify(sp.simplify(tb.dot(tc) / sp.sqrt(tb.dot(tb) * tc.dot(tc)))))


lines = []
log = lines.append
ok = {}
tot = 0
eq_d0 = 0
for l in LINES:
    a, b, c = l
    arcs = [sp.acos(sp.simplify(P[x].dot(P[y]))) for x, y in ((a, b), (b, c), (a, c))]
    chords = [sp.sqrt(sp.simplify((P[x] - P[y]).dot(P[x] - P[y]))) for x, y in ((a, b), (b, c), (a, c))]
    angs = [ang_at(a, b, c), ang_at(b, a, c), ang_at(c, a, b)]
    exc = sp.simplify(sum(angs) - sp.pi)
    tot += exc
    kind = ("含e₇" if 7 in l else "不含e₇") + f"·中点{sum(1 for x in l if x in (3, 5, 6))}"
    d0 = all(sp.simplify(x - sp.acos(-sp.Rational(1, 3))) == 0 for x in arcs)
    eq_d0 += d0
    log(f"{l} [{kind}] 弧 {[sp.nsimplify(x) for x in arcs]}≈{[round(float(x), 4) for x in arcs]} · 弦 {[sp.simplify(x) for x in chords]} · "
        f"角≈{[round(float(x * 180 / sp.pi), 3) for x in angs]}° · 角盈 {sp.nsimplify(exc)}≈{float(exc):.4f}")
    if l == (3, 5, 6):
        ok["W1"] = all(sp.simplify(x - sp.pi / 2) == 0 for x in arcs + angs) and sp.simplify(exc - sp.pi / 2) == 0
tot = sp.simplify(tot)
log(f"W1 L₇ 八分之一球: {'PASS' if ok['W1'] else 'FAIL'}")
ok["W2"] = sp.simplify(tot - 7 * sp.pi) != 0
log(f"W2 刚性 7 面角盈和 ＝ {sp.nsimplify(tot)} ≈ {float(tot):.5f}（内蕴模型 7π ≈ {float(7 * sp.pi):.5f}，差 {float(7 * sp.pi - tot):.5f}）: {'PASS' if ok['W2'] else 'FAIL'}")
log(f"W3 刚性下等边 arccos(−1/3) 的面 {eq_d0}/7")
log(f"总: {'ALL PASS' if all(ok.values()) else 'FAIL ' + str([k for k, v in ok.items() if not v])}")
if __name__ == "__main__":
    txt = "\n".join(lines)
    print(txt)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
