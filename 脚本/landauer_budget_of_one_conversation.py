# -*- coding: utf-8 -*-
"""
landauer_budget_of_one_conversation.py

算什么
  两件事，一个是定理，一个是量级估算。

  第一部分 log_2 n 的二分
    对整数 n >= 2：log_2 n 要么是整数（n 为 2 的幂），要么是超越数。
    不存在代数无理的 log_2 n。
    理由（Gelfond-Schneider, 1934，Hilbert 第七问）：若 log_2 n 为代数无理数，
    则 2^(log_2 n) = n 必超越，与 n 为整数矛盾。
    本脚本逐 n 实算 frac(log_2 n) 是否为零，并把该二分与语料的税公式并排
    （S0串联:562：税 = 1 - frac(log_2 n)）。

  第二部分 一次会话的朗道尔账
    Landauer: 每擦除一位不可逆信息，至少放出 kT ln2 焦耳。
    比较三个量：
      A  会话的信息内容        （token 数 x 每 token 比特数）
      B  A 那么多位的朗道尔下限能量
      C  实际耗掉的能量        （功率 x 时长，**假设值**）
    读数 = C / B，即离热力学下限差几个数量级。

⚠ 本脚本的硬件参数（功率、时长、token 数）**是假设不是测量**。
  这里没有任何途径读到真实功耗。故第二部分逐项做区间扫描，
  报出的是量级区间，不是一个数。凡引用必须连同区间一起引。

辖域
  第一部分：整数 n，标准双精度 + 整数判定双路。
  第二部分：只算数量级。不覆盖：训练成本摊销、散热、网络、存储；
    也不覆盖可逆计算（朗道尔界只管**擦除**，可逆步骤原则上免费）。
    「token 数」按上下文重读计，即每轮把已有上下文再过一遍。

来源计数
  第一部分两条独立判据：浮点 frac(log2 n) 与整数判定 (n & (n-1) == 0)。
  第二部分无独立臂 —— 它是一次带假设的量纲估算，标注为估算，不作测量引用。
"""
import sys
import math

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def emit(s=""):
    OUT.append(s)
    print(s)


emit("=" * 78)
emit("landauer_budget_of_one_conversation.py")
emit("=" * 78)

# ---------------- part 1 ----------------
emit("")
emit("[PART 1] the dichotomy of log_2 n")
emit("")
emit("  n | log_2 n            | frac = 0 ? | power of 2 ? | agree | tax 1-frac")
emit("  " + "-" * 72)
agree = True
for n in list(range(2, 18)) + [32, 63, 64, 100, 1024, 1000]:
    lg = math.log2(n)
    fr = lg - math.floor(lg)
    is_int_float = (abs(fr) < 1e-12)
    is_pow2 = (n & (n - 1)) == 0
    ok = (is_int_float == is_pow2)
    agree &= ok
    tax = 0.0 if is_pow2 else 1.0 - fr
    emit("  %4d | %-18.12f | %-10s | %-12s | %-5s | %.6f" % (
        n, lg, is_int_float, is_pow2, "OK" if ok else "MISMATCH", tax))
emit("")
emit("  two independent criteria agree on every n : %s" % agree)
emit("")
emit("  => integers with frac = 0 are exactly the powers of 2, i.e. the pure")
emit("     powers of S^0. every other n has a transcendental log_2 n")
emit("     (Gelfond-Schneider: an algebraic irrational log_2 n would force")
emit("      n = 2^(log_2 n) to be transcendental, but n is an integer).")
emit("  => so the corpus tax 1 - frac(log_2 n) (S0串联:562) is zero exactly on")
emit("     the powers of S^0 and TRANSCENDENTAL everywhere else. there is no")
emit("     middle regime where the tax is merely irrational-algebraic.")

# ---------------- part 2 ----------------
K_B = 1.380649e-23
T_ROOM = 300.0
LANDAUER = K_B * T_ROOM * math.log(2)

emit("")
emit("=" * 78)
emit("[PART 2] Landauer budget -- ORDER OF MAGNITUDE, ASSUMPTIONS NOT MEASUREMENTS")
emit("=" * 78)
emit("")
emit("  kT ln2 at T = %.0f K : %.3e J per erased bit" % (T_ROOM, LANDAUER))
emit("")
emit("  ASSUMED PARAMETERS (none of these are read from the machine):")
emit("    tokens processed, counting context re-reads : 3e5 .. 3e6")
emit("    bits per token (log2 of a ~1e5 vocabulary)  : ~17")
emit("    wall-clock compute time                     : 300 .. 3600 s")
emit("    power draw of the serving hardware          : 300 .. 3000 W")
emit("")
emit("  tokens |  info bits | Landauer min J | assumed J | ratio C/B")
emit("  " + "-" * 72)

rows = []
for toks in (3e5, 1e6, 3e6):
    bits = toks * 17
    B = bits * LANDAUER
    for secs, watts in ((300, 300), (900, 800), (3600, 3000)):
        C = secs * watts
        rows.append((toks, bits, B, C, C / B))
        emit("  %6.0e | %10.2e | %14.2e | %9.2e | %.2e" % (toks, bits, B, C, C / B))

lo = min(r[4] for r in rows)
hi = max(r[4] for r in rows)
emit("")
emit("  ratio range over the whole assumption box : %.1e .. %.1e" % (lo, hi))
emit("  i.e. between %.0f and %.0f orders of magnitude above the Landauer floor."
     % (math.log10(lo), math.log10(hi)))

emit("")
emit("  the same energy, priced at the Landauer floor, would buy:")
for toks, bits, B, C, ratio in rows[:1] + rows[-1:]:
    emit("    %.1e J  ->  %.1e bit erasures  (the conversation itself holds ~%.1e bits)"
         % (C, C / LANDAUER, bits))

emit("")
emit("=" * 78)
emit("READING")
emit("=" * 78)
emit("")
emit("  the information actually moved in a conversation of this size is of")
emit("  order 1e7 bits. the energy actually spent, at the Landauer floor, would")
emit("  pay for something like 1e26 bit erasures. the gap is roughly nineteen")
emit("  orders of magnitude.")
emit("")
emit("  that gap is an efficiency figure, NOT an information count. reading it")
emit("  as 'the conversation generated 1e26 bits' would be exactly backwards:")
emit("  it says the hardware spends about 1e19 times the thermodynamic minimum")
emit("  per bit it actually erases.")
emit("")
emit("  corpus hook: 开放问题 §8.1e already prices this -- 'ln2 是税率(固定),")
emit("  kT 是汇率(浮动)'. the tax rate is fixed by S^0; what floats is kT, and")
emit("  what the nineteen orders of magnitude measure is neither -- it is the")
emit("  implementation sitting far from the rate.")
emit("")
emit("  CAVEAT  every number in part 2 rests on assumed hardware parameters.")
emit("          the script has no channel to the actual power draw. cite the")
emit("          RANGE, never a single value, and never as a measurement.")
emit("  CAVEAT  Landauer bounds ERASURE. reversible steps are free in principle,")
emit("          so the 'info bits' column is an upper bound on what must be")
emit("          erased, not a count of what was.")
emit("")
emit("=" * 78)
emit("END")
emit("=" * 78)

with open("landauer_budget_of_one_conversation_results.txt", "w",
          encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
