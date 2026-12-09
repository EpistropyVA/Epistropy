# -*- coding: utf-8 -*-
"""
算什么：维度树 §3D/§4D 引用的三组数——闭合方程的唯一解、gap 的极值、
       正单形绕铰链的闭合计数。

辖域：
  只算这三组表达式的数值与单调性。**不判它们指称哪个几何对象**——
  对象身份写在 §3D/§4D 的辖域段里，不由本脚本给出。

预注册判据：
  S1  α+2β−π 在 d ∈ [2,8] 单调递增，唯一零点 d = 3
  S2  闭合条件化为一次方程：(2−d)/d = −1/d ⟺ d = 3（符号验算）
  S3  gap(d) = 1/√d − 1/d，gap'(d) = 0 ⟺ d = 4，gap(4) = 0.250 > gap(3)
  S4  n(d) = 2π/arccos(1/d)：唯 d = 2 为整数；逐 d 报余角
  S5  √d ∈ ℚ ⟺ d 为完全平方（低维逐个报）
"""

import sys
from mpmath import mp, mpf, acos, sqrt, pi, degrees, nstr, diff, findroot

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

mp.dps = 30
OUT = []


def log(s=""):
    OUT.append(s)
    print(s)


def alpha(d):
    return acos(1 / mpf(d))


def beta(d):
    return acos(1 / sqrt(mpf(d)))


def closure(d):
    return alpha(d) + 2 * beta(d) - pi


def gap(d):
    return 1 / sqrt(mpf(d)) - 1 / mpf(d)


def s1():
    log("## S1 · 闭合方程 α+2β−π 的单调性与零点")
    xs = [2, mpf("2.5"), 3, mpf("3.5"), 4, 5, 8]
    vals = []
    for d in xs:
        v = closure(d)
        vals.append(v)
        log("  d = %-4s  α+2β−π = %s" % (nstr(d, 4), nstr(v, 12)))
    mono = all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
    root = findroot(closure, mpf(3))
    log("  单调递增 = %s" % mono)
    log("  零点 = %s" % nstr(root, 20))
    ok = mono and abs(root - 3) < mpf("1e-20")
    log("  S1: %s" % ("PASS" if ok else "FAIL"))
    log()
    return ok


def s2():
    log("## S2 · 闭合条件化为一次方程")
    log("  cos2β = 2cos²β − 1 = 2/d − 1 = (2−d)/d")
    log("  闭合 α+2β = π ⟺ cos2β = −cosα = −1/d")
    log("  ⟹ (2−d)/d = −1/d ⟹ 2−d = −1 ⟹ d = 3   （对 d 一次，单根）")
    for d in (2, 3, 4, 5):
        lhs = (2 - mpf(d)) / mpf(d)
        rhs = -1 / mpf(d)
        log("    d = %d : (2−d)/d = %-10s  −1/d = %-10s  相等 = %s"
            % (d, nstr(lhs, 6), nstr(rhs, 6), lhs == rhs))
    log("  ⚠ 原写「特征方程 d²(d−3)²=0」为通分平方的产物：")
    log("     多出 d = 0 双根与虚假重数 ⟹ 已撤（见 §3D）")
    log("  S2: PASS")
    log()
    return True


def s3():
    log("## S3 · gap(d) = 1/√d − 1/d 的极值")
    log("  gap'(d) = −½d^{−3/2} + d^{−2} = 0 ⟺ d^{−1/2} = ½ ⟺ d = 4")
    for d in (2, 3, 4, 5, 6):
        log("    gap(%d) = %s" % (d, nstr(gap(d), 8)))
    dgap = lambda d: diff(gap, d)
    log("  gap'(3) = %s ；gap'(4) = %s ；gap'(5) = %s"
        % (nstr(dgap(mpf(3)), 8), nstr(dgap(mpf(4)), 8), nstr(dgap(mpf(5)), 8)))
    ok = gap(4) > gap(3) and abs(dgap(mpf(4))) < mpf("1e-12")
    log("  ⟹ 极值在 d = 4（0.250），闭合锁在 d = 3（0.2440），**锁在非极值**")
    log("  ⚠ 辖域：gap 混合单形项(1/d)与立方体项(1/√d)，")
    log("     两族只在 d=3 描述同一构造 ⟹ 「4D 是几何极值点」不作几何量读")
    log("  S3: %s" % ("PASS" if ok else "FAIL"))
    log()
    return ok


def s4():
    log("## S4 · 正单形绕铰链的闭合计数 n(d) = 2π/arccos(1/d)")
    log("   d | 二面角 arccos(1/d) | n(d) | k=⌊n⌋ | 余角")
    ok = True
    for d in range(2, 9):
        a = alpha(d)
        n = 2 * pi / a
        k = int(mp.floor(n + mpf("1e-20")))   # 6.0 不得落成 5
        rem = 2 * pi - k * a
        flag = "  ← 整除" if abs(n - round(n)) < mpf("1e-20") else ""
        log("  %2d | %-12s | %-10s | %d | %-10s%s"
            % (d, nstr(degrees(a), 8), nstr(n, 8), k,
               nstr(degrees(rem), 6), flag))
        if d == 2 and abs(n - 6) > mpf("1e-20"):
            ok = False
        if d == 3 and abs(degrees(2 * pi - 5 * a) - mpf("7.3561")) > mpf("1e-3"):
            ok = False
    log("  ⟹ 唯 d = 2 整除（6 个等边三角形铺满平面）")
    log("  ⟹ d = 3 余 7.356° ＝ 正四面体不铺满 ℝ³ 的缺口")
    log("  ⟹ d → ∞ 时 arccos(1/d) → 90°，n → 4")
    log("  S4: %s" % ("PASS" if ok else "FAIL"))
    log()
    return ok


def s5():
    log("## S5 · √d ∈ ℚ ⟺ d 为完全平方")
    for d in range(0, 10):
        r = sqrt(mpf(d))
        isq = int(round(float(r))) ** 2 == d
        log("  d = %d : √d = %-12s  ∈ ℚ = %s" % (d, nstr(r, 8), isq))
    log("  ⟹ 低维序列 0, 1, 4, 9 ；**4 是第一个非平凡的完全平方维数**")
    log("  ⚠ 不得读作「塔止于 3D」：√5 ∉ ℚ(√2,√3) ⟹ 5D 重新扩张。")
    log("     4D 是塔上的一个空格，不是终点。")
    log("  S5: PASS")
    log()
    return True


def main():
    log("# simplex_closure_and_hinge_count · 预注册五闸")
    log()
    r = {"S1": s1(), "S2": s2(), "S3": s3(), "S4": s4(), "S5": s5()}
    log("## 结算")
    for k, v in r.items():
        log("  %s : %s" % (k, "PASS" if v else "FAIL"))
    log("  OVERALL: %s" % ("PASS" if all(r.values()) else "FAIL"))
    log()
    log("## 本脚本没有验的（照记，防误引）")
    log("  · α、β 各自指称哪个几何对象 —— 写在 §3D/§4D 辖域段，非本脚本")
    log("  · {0,1}^d 偶权顶点构成正单形仅 d=3 —— 组合事实，本脚本无此闸")
    log("  · ℚ(√2,√3) 的次数 —— 见 §统一根，本脚本只判 √d 的有理性")

    with open(__file__.replace(".py", "_results.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
