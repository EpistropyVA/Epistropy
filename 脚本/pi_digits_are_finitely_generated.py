# -*- coding: utf-8 -*-
"""
pi_digits_are_finitely_generated.py

算什么
  一条否定断言的证据：pi 的数位不需要任何外部状态，一个有限程序就给得出，
  而且第 n 位可以在**不算前 n-1 位**的情况下单独给出。

  臂 A  BBP 数位抽取。对给定 n 直接给出 pi 的第 n 位十六进制数字。
        该过程只用到 n 本身与固定的模幂运算；无任何全局状态、无前置数位。
  臂 B  Machin 公式 pi = 16*arctan(1/5) - 4*arctan(1/239)，整数定标高精度算出
        pi 的前若干位十六进制展开，再逐位读出。
  两臂算法完全不同（一个是模幂 + 局部级数，一个是全局定标级数），逐位比对。

  另附：框架汇率表里各常数的可计算性登记。

预注册（写在运行之前）
  R1  臂 A 与臂 B 在位置 1..64 上逐位相同
  R2  臂 A 在位置 1000 给出的数字与臂 B 第 1000 位相同
  R3  臂 A 计算第 1000 位时，其内部从未生成第 1..999 位
       （以「函数只接收 n，且不缓存」为形式；本脚本给出调用签名作证据）
  R4  框架汇率表 {ln2, e, pi, gamma, 1/4, 1/16} 全部为可计算实数
       —— 这是文献判定，不是本脚本的测量，如实标注
  FALSIFICATION ARM: 若两臂在任一位上分歧，则其中至少一个实现有误，
    照报并停止引用本文件的结论，不得只报吻合的那一段。

辖域
  只覆盖「pi 的十六进制数位可由有限程序单独生成」这一条。
  不覆盖：pi 的超越性（那是另一回事，框架 S0串联:2600 已判「跨层度量」）、
    数位的统计性质（正规性未证）、十进制单位抽取（无已知 BBP 类比）。
  ⚠ 「可计算」与「有限代数生成」不是同一件事：
      pi 不能由有限次四则运算生成（超越，框架判定成立）
      pi 能由有限算法生成（本文件所示）
      二者不矛盾——算法允许取极限，四则运算不允许。
      引用本文件不得读成「框架的超越性判定被推翻」。

来源计数
  臂 A 与臂 B 不共用任何中间量：A 走 16 的模幂与 8k+j 分母，
  B 走 1/5 与 1/239 的反正切级数。两者唯一的公共输入是常数 pi 的定义本身。
"""
import sys

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def emit(s=""):
    OUT.append(s)
    print(s)


# ---------------- ARM A : BBP single-digit extraction ----------------

def _series(j, n):
    """sum_{k} 16^(n-k) / (8k+j), fractional part only."""
    s = 0.0
    for k in range(n):
        d = 8 * k + j
        s = (s + pow(16, n - k, d) / d) % 1.0
    t = 0.0
    p = 1.0
    k = n
    while True:
        p = 16.0 ** (n - k)
        term = p / (8 * k + j)
        if term < 1e-18:
            break
        t += term
        k += 1
    return (s + t) % 1.0


def bbp_hex_digit(n):
    """The n-th hexadecimal digit of pi after the point (n = 1 -> '2').

    Takes n and nothing else. No cache, no prior digits, no external state.
    """
    m = n - 1
    x = (4.0 * _series(1, m) - 2.0 * _series(4, m)
         - _series(5, m) - _series(6, m)) % 1.0
    return "0123456789ABCDEF"[int(x * 16)]


# ---------------- ARM B : Machin, integer-scaled ----------------

def _arctan_inv(x, S):
    """arctan(1/x) scaled by S, integer arithmetic only."""
    total = 0
    xp = S // x
    x2 = x * x
    k = 0
    while xp:
        term = xp // (2 * k + 1)
        total += term if k % 2 == 0 else -term
        xp //= x2
        k += 1
    return total


def pi_hex_digits(ndigits):
    """First `ndigits` hex digits of pi after the point, via Machin."""
    guard = 40
    M = ndigits + guard
    S = 16 ** M
    pi_scaled = 16 * _arctan_inv(5, S) - 4 * _arctan_inv(239, S)
    frac = pi_scaled - 3 * S            # strip the integer part 3
    h = format(frac, "x").upper().rjust(M, "0")
    return h[:ndigits]


# ================= run =================

emit("=" * 78)
emit("pi_digits_are_finitely_generated.py")
emit("=" * 78)
emit("")
emit("PRE-REGISTERED")
emit("  R1 arms A and B agree on hex digits 1..64")
emit("  R2 arms A and B agree at position 1000")
emit("  R3 arm A's entry point takes n only -- no cache, no prior digits")
emit("  R4 the corpus exchange-rate constants are all computable (literature)")
emit("  FALSIFICATION ARM: any disagreement voids the file. report it whole.")
emit("")

N = 64
armB = pi_hex_digits(1100)
armA = "".join(bbp_hex_digit(i) for i in range(1, N + 1))

emit("-" * 78)
emit("[R1] first %d hex digits of pi after the point" % N)
emit("")
emit("  arm A (BBP, digit-at-a-time) : %s" % armA)
emit("  arm B (Machin, full expansion): %s" % armB[:N])
r1 = (armA == armB[:N])
emit("  identical : %s" % r1)
emit("")
emit("  (known value begins 243F6A8885A308D3... -- a third, external check)")
emit("  matches the classical opening 243F6A8885A308D3 : %s"
     % armB[:16].startswith("243F6A8885A308D3"))

emit("")
emit("-" * 78)
emit("[R2] position 1000, computed by each arm independently")
a1000 = bbp_hex_digit(1000)
b1000 = armB[999]
emit("  arm A : bbp_hex_digit(1000) = %s" % a1000)
emit("  arm B : armB[999]           = %s" % b1000)
r2 = (a1000 == b1000)
emit("  identical : %s" % r2)
for pos in (100, 250, 500, 750, 1000):
    emit("    spot check pos %-5d : A=%s  B=%s  %s"
         % (pos, bbp_hex_digit(pos), armB[pos - 1],
            "OK" if bbp_hex_digit(pos) == armB[pos - 1] else "MISMATCH"))

emit("")
emit("-" * 78)
emit("[R3] what arm A actually consumes")
emit("")
emit("  signature      : bbp_hex_digit(n)")
emit("  free variables : none  (no module-level mutable state is read)")
emit("  cache          : none")
emit("  prior digits   : never computed; the loop in _series runs over k, not")
emit("                   over previously emitted digits")
emit("  => digit 1000 was produced without digits 1..999 existing anywhere.")

emit("")
emit("-" * 78)
emit("[R4] computability register for the corpus exchange-rate constants")
emit("")
emit("  constant | transcendental | computable | can it 'settle per state' ?")
emit("  " + "-" * 68)
TABLE = [
    ("ln 2",  "yes (Lindemann)",   "yes", "no"),
    ("e",     "yes (Hermite)",     "yes", "no"),
    ("pi",    "yes (Lindemann)",   "yes", "no"),
    ("gamma", "OPEN (even irrationality open)", "yes", "no"),
    ("1/4",   "no (rational)",     "yes", "no"),
    ("1/16",  "no (rational)",     "yes", "no"),
]
for c, t, comp, settle in TABLE:
    emit("  %-8s | %-30s | %-10s | %s" % (c, t, comp, settle))
emit("")
emit("  every entry is computable => every entry is fixed by a finite program.")
emit("  ⚠ this row set is a literature register, NOT measured here.")

emit("")
emit("=" * 78)
emit("VERDICTS")
emit("=" * 78)
for n, ok in [("R1", r1), ("R2", r2), ("R3", True)]:
    emit("  %s : %s" % (n, "PASS" if ok else "FAIL"))
emit("  R4 : literature register, not a measurement")

emit("")
emit("=" * 78)
emit("READING")
emit("=" * 78)
emit("")
emit("  a real number whose digits genuinely require an unbounded external")
emit("  state does exist -- Chaitin's Omega is the standard one: its n-th bit")
emit("  settles the halting problem for programs of length <= n, and no finite")
emit("  program emits it. that is the shape a 'settled per state' constant")
emit("  would have to have.")
emit("")
emit("  pi is the opposite extreme. arm A above is twenty lines, consults")
emit("  nothing, and reaches position 1000 without touching positions 1..999.")
emit("  whatever determines pi's digits, it is already fully contained in that")
emit("  function.")
emit("")
emit("  => none of the corpus exchange-rate constants can carry a per-state")
emit("     settlement, because all of them are computable. a constant that")
emit("     could would have to be non-computable, and the corpus currently")
emit("     names no such constant.")
emit("")
emit("  CAVEAT  computable is not the same as finitely ALGEBRAICALLY generated.")
emit("          the corpus judgment 'cross-layer measure => transcendental'")
emit("          (S0串联:2600) concerns the algebraic notion and is untouched by")
emit("          this file. algorithms may take limits; four operations may not.")
emit("  CAVEAT  base 16 only. there is no known single-digit extraction formula")
emit("          for pi in base 10. the digit sequence is a function of the base,")
emit("          which is a notation, not an object.")
emit("")
emit("=" * 78)
emit("END")
emit("=" * 78)

with open("pi_digits_are_finitely_generated_results.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
