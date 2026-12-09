r"""Object x ruler: when is the doubling measure additive on the forced chain?

Follow-up to `what_survives_the_q3_split_base_or_shape.py`, prompted by the observation that the letter q was
carrying two roles at once.  On the OBJECT side q is the field order -- the forced chain is
the stabiliser chain of GL(n, q), factors q^n - q^i.  On the RULER side the framework's
k is base 2 (= S⁰).  Setting the two equal is what produced the reading「q 由 S⁰ 搭成」,
and setting base = 2 always is what produced「q = 2^e 才满分」.  Neither is a property of one
side alone.  This script decouples them into two free parameters and asks for the shape.

  object  : forced chain of |GL(n,q)| = prod_{i=0..n-1} (q^n - q^i),  q a prime power
  ruler   : k_b(x) = least t with b^t >= x,  b >= 2, independent of q
  image   : "b-additive at (q,n)"  <=>  sum_i k_b(factor_i) = k_b(product)

⚠ Previous wording to be corrected by this run if the hypothesis holds: v531 wrote
「把尺子的性质说成了对象的性质」.  If additivity is governed by a RELATION between q and b,
that wording is one-sided too and must be replaced by the relation.

Predictions registered BEFORE the run (named FAIL cells).
  L1 THE shape: over q in the prime powers up to 27 and b = 2..12, n = 2..7, the forced chain
     is b-additive at EVERY n  <=>  q is a power of b (q = b^e, e >= 1).
     FAIL cell (either direction): a pair with q not a power of b that is additive at all
     tested n, or a pair with q = b^e that fails at some n.
  L2 closed form when q = b^e:  sum_i k_b(factor_i) = e*n^2 - [e == 1 and b == 2].
     Mechanism: q^i(q^m - 1) = b^{ei}(b^{em} - 1) and tax_b(b^{em} - 1) = 1, so
     k_b = e(i+m) = e*n, except the last factor at e = 1, b = 2 where 2^1 - 1 = 1 has k = 0.
     FAIL cell: one (q,b,n) where the sum differs from the formula.
  L3 THE discriminator for "object + action", registered as the substantive one: once the
     ruler is right (b = q), does FORCING still do work?  Compare the forced chain against
     the unforced falling factorial prod_{i=0..n-1}(q^n - i) under the SAME base q.
     Prediction: the unforced chain is NOT additive everywhere even in base q ==> forcing is
     load-bearing and the reading needs both sides.
     FAIL cell: the unforced chain is also additive at every (q,n) ==> the ruler alone
     explains everything and「强制」carries nothing, which would retire the whole item.
  L4 measured, no prediction: for pairs where q is NOT a power of b, the additive rate over
     n = 2..7 -- to see whether non-compatible pairs are near-zero or merely noisy (v531
     measured q=5,b=2 giving the erratic F,T,F,F,T).
  L5 falsification arm that must react: a deliberately compatible pair (q = b^e) with the
     factors RANDOMLY perturbed (one factor multiplied by 2) must break additivity at some n.
     FAIL cell: perturbation changes nothing, i.e. the test is insensitive.

Exact integer arithmetic; full enumeration over the stated ranges.
"""
import sys
import io
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS, MEASURED = [], []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def measured(name, detail):
    MEASURED.append(name)
    print(f"  [MEASURED] {name} -- {detail}")


def k_base(x, b):
    t, v = 0, 1
    while v < x:
        v *= b
        t += 1
    return t


def is_prime_power(x):
    if x < 2:
        return False
    p = 2
    while p * p <= x:
        if x % p == 0:
            while x % p == 0:
                x //= p
            return x == 1
        p += 1
    return True


def power_exponent(q, b):
    """e with q == b**e, else None."""
    if b < 2:
        return None
    e, v = 0, 1
    while v < q:
        v *= b
        e += 1
    return e if v == q else None


def forced(q, n):
    return [q ** n - q ** i for i in range(n)]


def unforced(q, n):
    return [q ** n - i for i in range(n)]


def additive(factors, b):
    p = 1
    for f in factors:
        p *= f
    return sum(k_base(f, b) for f in factors) == k_base(p, b)


QS = [q for q in range(2, 28) if is_prime_power(q)]
BS = list(range(2, 13))
NS = list(range(2, 8))

print("\n[L1] 两个自由参数：可加 ⟺ q 是 b 的幂？")
viol = []
table = {}
for q in QS:
    for b in BS:
        allo = all(additive(forced(q, n), b) for n in NS)
        table[(q, b)] = allo
        ispow = power_exponent(q, b) is not None
        if allo != ispow:
            viol.append((q, b, allo, ispow))
gate("L1 全部 (q, b)：可加(全 n) ⟺ q = b^e", not viol, f"例外 {viol[:8]}")
compat = sorted(k for k, v in table.items() if v)
measured("L1 全 n 可加的 (q, b) 对", str(compat))

print("\n[L2] 相容时的闭式 Σ k_b = e·n² − [e=1 且 b=2]")
badf = []
for (q, b), ok in table.items():
    e = power_exponent(q, b)
    if e is None:
        continue
    for n in NS:
        pred = e * n * n - (1 if (e == 1 and b == 2) else 0)
        got = sum(k_base(f, b) for f in forced(q, n))
        if got != pred:
            badf.append((q, b, n, got, pred))
gate("L2 闭式逐格成立", not badf, f"例外 {badf[:5]}")
measured("L2 抽样 (q,b,e) → Σk_b 在 n=2..5",
         "; ".join(f"({q},{b},e={power_exponent(q,b)}): "
                   + ",".join(str(sum(k_base(f, b) for f in forced(q, n))) for n in range(2, 6))
                   for q, b in [(2, 2), (4, 2), (8, 2), (3, 3), (9, 3), (5, 5)]))

print("\n[L3] 尺子对了之后，强制还在做工吗")
uf_bad = []
for q in QS:
    for n in NS:
        if not additive(unforced(q, n), q):
            uf_bad.append((q, n))
gate("L3 尺子取 b=q 时，未强制链**并非**处处可加 ⟹ 强制在做工",
     len(uf_bad) > 0, f"未强制链失败 {len(uf_bad)} 格 / {len(QS)*len(NS)}；例 {uf_bad[:6]}")
f_bad = [(q, n) for q in QS for n in NS if not additive(forced(q, n), q)]
gate("L3 对照：同一 b=q 下强制链零失败", not f_bad, f"{f_bad[:5]}")
rate_u = 1 - len(uf_bad) / (len(QS) * len(NS))
measured("L3 b=q 下：强制链可加率 / 未强制链可加率",
         f"{1.0:.3f} / {rate_u:.3f}（{len(QS)*len(NS)} 格）")

print("\n[L4] 不相容对的可加率：接近零还是噪声")
rates = {}
for q in QS:
    for b in BS:
        if power_exponent(q, b) is not None:
            continue
        hits = sum(1 for n in NS if additive(forced(q, n), b))
        rates[(q, b)] = hits
dist = Counter(rates.values())
measured("L4 不相容对中「六个 n 里命中几个」的分布", str(dict(sorted(dist.items()))))
measured("L4 命中最多的几对", str(sorted(rates.items(), key=lambda kv: -kv[1])[:6]))
gate("L4 不相容对里无一全中（与 L1 同向，独立计数）",
     max(rates.values()) < len(NS), f"最高命中 {max(rates.values())}/{len(NS)}")

print("\n[L5] 证伪臂：把相容对的某个因子乘 2，可加性必须破")
broke = []
for q, b in [(4, 2), (8, 2), (9, 3), (3, 3)]:
    hit = False
    for n in NS:
        fs = forced(q, n)
        fs[0] *= 2
        if not additive(fs, b):
            hit = True
    broke.append((q, b, hit))
gate("L5 四个相容对扰动后都至少在一个 n 上破", all(h for _, _, h in broke), str(broke))

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} "
      f"| MEASURED (no prediction): {len(MEASURED)}")
