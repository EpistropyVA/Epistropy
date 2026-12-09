# -*- coding: utf-8 -*-
"""
the_two_at_the_interface_three_states.py

算什么
  接 f2_versus_z4_what_the_four_segments_carry.py。那份定位了 1D∩2D 界面上的
  不变量是命中重数 2；本份问三件事：

    Q1  这个 2 在一个环里到底有几种命运？「两个旋钮」在这个数上还是两个吗？
    Q2  为什么 4 —— 是任选的窗口，还是被逼出来的最小值？
    Q3  探针读数里那些 2，是对象的 2 还是探针自己的 2？

  三条臂：

  臂 1  2 的命运 · 穷举 m = 1..32 与 Q
        对每个环判：2 = 0 ? · 2 可逆 ? · -1 != +1 ?
        看这三个判据在这个数上是不是三个独立的问题。

  臂 2  4 的最小性
        在同一张穷举表里找「2 != 0 且 2 不可逆」的最小模数。
        若是 4，则 4 不是选的，是逼出来的。

  臂 3  自由模判据 · 探针读数里的数属于谁
        对每个 (对象, Z/m)：判 H_i(X; Z/m) 是不是自由 Z/m-模（即 = (Z/m)^d）。
        自由 ==> 读数只剩一个维数 d，环里的数全是环自己的；
        非自由 ==> 读数里出现了 Z/m 的真商，那个数是对象的。
        再判：Z/4 比 F_2 多分开的那些对，是不是恰好落在非自由的槽位上。

预注册（写在运行之前）
  P1  在任何非零环里，「2 = 0」与「-1 = +1」是同一个方程（-1 = +1 <=> 2 = 0）。
      故 §1b.11b 的「char 旋钮」与「符号旋钮」在**这个数上**不是两个旋钮。
      真正独立的一对是「2 = 0」与「2 可逆」，且两者不可同真（否则 1 = 0）。
      ==> 2 的命运是**三态**，不是二乘二。
  P2  三态在 m = 1..32 上的分布：char 态 = {1,2}；可逆态 = 全体奇数 m 与 Q；
      保住态 = 全体 m >= 4 的偶数。最小保住态 m = 4。
  P3  对每个素数 p 与每个对象，H_i(X; F_p) 恒为自由 F_p-模（零例外）。
      ==> 域读数里没有任何一个数来自对象；「域只读维数」的机制陈述。
  P4  Z/4 上存在非自由槽位。
  P5  Z/4 比 F_2 多分开的对，每一对至少有一侧带非自由槽位。
      ==> 分辨力的来源就是那个真商。

  FALSIFICATION ARM
    F1  若存在 m < 4 落在保住态，「4 是逼出来的」死，照报。
    F2  若某个素域上出现非自由 H_i，P3 死，「域只读维数」须重判，照报。
    F3  若 Z/4 多分开的对里有一对两侧全自由，P5 死，分辨力另有来源，照报。
    预期至少一条断言会失败；FAIL 照报，不模糊。

辖域
  有限生成自由 Z-链复形，次数 0..2，对象集照抄 Z_is_register_not_probe.py 九个。
  臂 1/臂 2 的穷举只走 Z/m (m <= 32) 与 Q，不含 F_4、Z_(2)、多项式环
  ——「最小」是**在这一列里**最小，不是在一切环里最小。
  只算加法结构，不碰上积、不碰 Steenrod。

  ⚠ 同名警示（落笔前已查 `同名登记`）：
    本脚本的 Z/4 是**系数环**。`同名登记 §20` 已登记的 Z/4 = <i> 是**和乐群**
    （旗计数定理，W³）。两者同记号不同对象，**本脚本不主张任何映射**。
    同理，`边界层析 §附录B v432` 收窄出的「∂^n 按 mod2 / mod4 / mod8 归零」
    是 **∂ 的幂次周期**，本脚本的 Z/2^k 阶梯是**系数环深度**。两者未焊。

来源计数
  臂 1/2 是纯算术穷举，与臂 3 的同调计算零共用。
  臂 3 的自由性判据只读 (free_rank, tors)，不读分辨对；分辨对由另一段独立算出，
  两者在 P5 处才第一次相遇。
"""
import sys
import os

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from f2_versus_z4_what_the_four_segments_carry import (  # noqa: E402
    OBJECTS, homology_mod_m, homology_Z, invariant_factors_int,
    group_str, gcd, zero)

OUT = []
GATES = []


def emit(s=""):
    OUT.append(s)
    print(s)


def gate(name, ok, note=""):
    GATES.append((name, ok))
    emit("[%s] %s   %s" % ("PASS" if ok else "**FAIL**", name, note))


# ==================================================== 臂 1 + 臂 2

def arm_12():
    emit("=" * 86)
    emit("臂 1 · 那个 2 在一个环里有几种命运   |   臂 2 · 4 是选的还是逼出来的")
    emit("=" * 86)
    emit("")

    MMAX = 32
    states = {}
    same_equation = True
    for m in range(1, MMAX + 1):
        is_zero = (2 % m == 0)
        invertible = (gcd(2, m) == 1) and m > 1
        sign_alive = ((-1) % m != 1 % m)
        # P1：-1 = +1  <=>  2 = 0
        if is_zero != (not sign_alive):
            same_equation = False
        if is_zero:
            st = "char"
        elif invertible:
            st = "inv"
        else:
            st = "keep"
        states[m] = (is_zero, invertible, sign_alive, st)
    # Q
    states["Q"] = (False, True, True, "inv")

    emit("  「-1 = +1」与「2 = 0」在 m = 1..%d 上逐个比对：%s"
         % (MMAX, "恒为同一方程" if same_equation else "**出现分歧**"))
    emit("  「2 = 0」与「2 可逆」同真的 m：%s（同真则 1 = 0）"
         % [m for m in range(1, MMAX + 1) if states[m][0] and states[m][1]])
    emit("")
    gate("P1  2 的命运是三态，不是两个独立旋钮",
         same_equation and not any(states[m][0] and states[m][1]
                                   for m in range(1, MMAX + 1)),
         "符号旋钮 = char 旋钮（同一方程）；char 与可逆互斥")

    emit("")
    hdr = "%-10s %-46s" % ("态", "落在这一态的环（m = 1..%d，加 Q）" % MMAX)
    emit(hdr)
    emit("-" * len(hdr))
    for st, label in (("char", "char 态 · 2 = 0 · 符号同时死"),
                      ("inv", "可逆态 · 2 被求逆"),
                      ("keep", "**保住态** · 2 != 0 且不可逆")):
        ms = [m for m in list(range(1, MMAX + 1)) if states[m][3] == st]
        if st == "inv":
            ms = ms + ["Q"]
        show = ", ".join(str(x) for x in ms[:12])
        if len(ms) > 12:
            show += ", ...(共 %d)" % len(ms)
        emit("%-10s %-46s" % (label.split(" · ")[0], show))
    emit("")
    for st, label in (("char", "char 态"), ("inv", "可逆态"), ("keep", "保住态")):
        ms = [m for m in range(1, MMAX + 1) if states[m][3] == st]
        emit("  %s：%s" % (label, ms))

    keep_ms = [m for m in range(1, MMAX + 1) if states[m][3] == "keep"]
    min_keep = min(keep_ms) if keep_ms else None
    emit("")
    emit("  最小保住态模数 = %s" % min_keep)
    emit("  保住态是否恰为「m >= 4 的偶数」：%s"
         % (keep_ms == [m for m in range(4, MMAX + 1) if m % 2 == 0]))
    emit("")
    gate("P2  最小保住态 m = 4（4 不是选的，是逼出来的）",
         min_keep == 4 and keep_ms == [m for m in range(4, MMAX + 1) if m % 2 == 0],
         "辖域：在 Z/m (m<=32) 与 Q 这一列里最小")
    gate("F1  不存在 m < 4 落在保住态", all(states[m][3] != "keep" for m in (1, 2, 3)),
         "m=1 平凡, m=2 char 态, m=3 可逆态")
    return states


# ==================================================== 臂 3

RINGS_M = [2, 3, 4, 5, 7, 8, 9]


def is_free_module(free_rank, tors, m):
    """H = (Z/m)^d ?  ——  即 free_rank = 0 且每个不变因子恰为 m。"""
    return free_rank == 0 and all(t == m for t in tors)


def arm_3():
    emit("")
    emit("=" * 86)
    emit("臂 3 · 探针读数里的那些数属于谁 · 自由模判据")
    emit("=" * 86)
    emit("")
    emit("判据：H_i(X; Z/m) = (Z/m)^d ?")
    emit("  是  ==> 读数只剩维数 d，出现的每个数都是环自己的")
    emit("  否  ==> 读数里出现 Z/m 的真商，那个数来自对象")
    emit("")

    hdr = "%-22s %s" % ("对象", "  ".join("%-9s" % ("Z/%d" % m) for m in RINGS_M))
    emit(hdr)
    emit("-" * len(hdr))
    nonfree = {}      # m -> set of object names having a non-free slot
    detail = {}
    for name, obj in OBJECTS:
        cells = []
        for m in RINGS_M:
            slots = [homology_mod_m(obj, d, m) for d in (0, 1, 2)]
            free = all(is_free_module(fr, t, m) for (fr, t) in slots)
            if not free:
                nonfree.setdefault(m, set()).add(name)
                bad = [group_str(fr, t) for (fr, t) in slots
                       if not is_free_module(fr, t, m)]
                detail[(name, m)] = bad
            cells.append("自由" if free else "**非自由**")
        emit("%-22s %s" % (name, "  ".join("%-9s" % c for c in cells)))

    emit("")
    primes = [2, 3, 5, 7]
    prime_bad = {m: sorted(nonfree.get(m, set())) for m in primes}
    emit("  素数模上的非自由槽位：%s" % {m: prime_bad[m] for m in primes})
    gate("P3  每个素域上 H_i 恒为自由模（零例外）",
         all(not prime_bad[m] for m in primes),
         "==> 域读数里没有一个数来自对象。这就是「域只读维数」的机制")
    gate("F2  素域上未出现非自由槽位", all(not prime_bad[m] for m in primes))

    z4_bad = sorted(nonfree.get(4, set()))
    emit("")
    emit("  Z/4 上的非自由槽位：")
    for name in z4_bad:
        emit("    %-22s %s" % (name, detail[(name, 4)]))
    gate("P4  Z/4 上存在非自由槽位", len(z4_bad) > 0,
         "共 %d 个对象" % len(z4_bad))

    # ---- P5：Z/4 比 F_2 多分开的对，是否落在非自由槽位上
    emit("")
    names = [n for n, _ in OBJECTS]
    objd = dict(OBJECTS)

    def reading(name, m):
        return tuple(group_str(*homology_mod_m(objd[name], d, m)) for d in (0, 1, 2))

    def reading_Z(name):
        return tuple(group_str(*homology_Z(objd[name], d)) for d in (0, 1, 2))

    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    sep4 = {(a, b) for a, b in pairs if reading(a, 4) != reading(b, 4)}
    sep2 = {(a, b) for a, b in pairs if reading(a, 2) != reading(b, 2)}
    sepZ = {(a, b) for a, b in pairs if reading_Z(a) != reading_Z(b)}
    extra = sorted(sep4 - sep2)

    emit("  Z/4 比 F_2 多分开 %d 对（sep: F_2 %d -> Z/4 %d，Z 为 %d）："
         % (len(extra), len(sep2), len(sep4), len(sepZ)))
    hdr2 = "%-22s %-22s %-30s" % ("对象 A", "对象 B", "哪一侧带非自由槽位")
    emit("  " + hdr2)
    emit("  " + "-" * len(hdr2))
    all_covered = True
    for a, b in extra:
        side = []
        if a in nonfree.get(4, set()):
            side.append("A")
        if b in nonfree.get(4, set()):
            side.append("B")
        if not side:
            all_covered = False
        emit("  %-22s %-22s %-30s" % (a, b, "+".join(side) if side else "**两侧全自由**"))
    emit("")
    gate("P5  Z/4 多分开的每一对都至少一侧非自由", all_covered and len(extra) > 0,
         "分辨力的来源 = 那个真商")
    gate("F3  不存在两侧全自由却被 Z/4 分开的对", all_covered)


# ==================================================== main

def main():
    emit("the_two_at_the_interface_three_states.py")
    emit("")
    emit("Q1 这个 2 在一个环里有几种命运？「两个旋钮」在这个数上还是两个吗？")
    emit("Q2 为什么 4 —— 是任选的窗口，还是被逼出来的最小值？")
    emit("Q3 探针读数里那些 2，是对象的 2 还是探针自己的 2？")
    emit("")
    arm_12()
    arm_3()

    emit("")
    emit("=" * 86)
    emit("闸门汇总")
    emit("=" * 86)
    for name, ok in GATES:
        emit("  [%s] %s" % ("PASS" if ok else "**FAIL**", name))
    nf = sum(1 for _, ok in GATES if not ok)
    emit("")
    emit("OVERALL: %s   (%d/%d)" % (
        "PASS" if nf == 0 else "**%d FAIL**" % nf, len(GATES) - nf, len(GATES)))
    with open("the_two_at_the_interface_three_states_results.txt", "w",
              encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
