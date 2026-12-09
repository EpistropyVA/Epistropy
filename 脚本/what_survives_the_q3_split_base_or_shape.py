r"""At q = 3 forcing and k-additivity part company. What does forcing still keep?

Taskboard item「原生账的余下四格」, second ⬜, verbatim:
  ⬜ **$q=3$ 上强制与可加分家的那一格** —— $q=2,4$ 各 5/5 而 $q=3$ 得 1/5。
     **缺的判断**：分家处剩下的是什么（梅森形状没了之后，强制还保住什么）

Source machine, already on disk: `does_forcing_preserve_additivity.py` (+ `_results.txt`),
GATE G5.  Its readings are quoted in `S⁰串联:1129` and `同名登记:535` as
「$q=2,4$ 各 5/5；$q=3$ 得 1/5、$q=5$ 得 2/5」.

⚠ Two corrections to how that line reads, established here rather than assumed:
  (i) the "5 格" are FIVE VALUES OF n (n = 2..6), not five different criteria; G5 prints
      only the first three rows per q, so which n survive at q = 3 is not visible in the
      results file and is recomputed here.
  (ii) `S⁰串联:1127` points at `§1b.32` for 「强制链保 k-可加」, but §1b.32 is the stabiliser
      lattice section -- the pointer does not resolve; the actual home of the reading is this
      script.  Recorded, not fixed here.

Definitions (integers only, no continuous logarithm), matching the source machine:
  k_b(x)  = least t with b^t >= x        (doublings in base b; b = 2 is the S⁰ reading)
  tax_b(x) = b^{k_b(x)} - x
  forced factorisation of |GL(n,q)| = prod_{i=0..n-1} (q^n - q^i)
  unforced comparison = falling factorial prod_{i=0..n-1} (q^n - i)
  "b-additive" at (q,n)  <=>  sum_i k_b(factor_i) = k_b(product)

CLAIM under test.  The q = 2 exceptionalism is an artefact of measuring in base 2.  Each
forced factor is q^i (q^m - 1) with i + m = n, and q^m - 1 has tax exactly 1 IN BASE q for
every q and every m >= 1 -- the "Mersenne shape" is not lost at q = 3, it is being read with
the wrong ruler.  So the forced chain should be k_q-additive for EVERY prime power q, with
  sum_i k_q(factor_i) = n^2 - [q = 2]
(the subtraction only at q = 2, where the last factor 2^1 - 1 = 1 has k = 0).

Predictions registered BEFORE the run (named FAIL cells).
  K1 reproduction: in base 2 over n = 2..6 the additive counts are q=2: 5/5, q=3: 1/5,
     q=4: 5/5, q=5: 2/5, matching the quoted line.  FAIL cell: any count differing.
  K2 measured: WHICH n survive at q = 3 and q = 5 (not visible in the source results file).
  K3 THE substantive one: under base q, the forced chain is additive at EVERY (q, n) tested
     (q in {2,3,4,5,7,8,9,11,13}, n = 2..8).  FAIL cell: one non-additive pair -- the claim
     "only the ruler changed" would then be wrong and something really is lost at q = 3.
  K4 mechanism: tax_q(q^m - 1) = 1 for every q >= 2 and m >= 1, and
     sum_i k_q(q^i(q^m-1)) = n^2 - [q = 2].  FAIL cell: any tax != 1, or the sum formula off.
  K5 what forcing keeps IN BASE 2 even where additivity dies: the defect
     D = sum_i k_2(factor_i) - k_2(product) is >= 0 always (k is subadditive), and the forced
     chain's defect is <= the unforced chain's defect at every (q, n).
     FAIL cell: a pair where the forced defect exceeds the unforced defect.
  K6 falsification arm that must react: random factorisations of the SAME product into n
     factors must be base-q additive at a rate well below 1; if they were always additive,
     K3 would be measuring nothing.  FAIL cell: the random rate is 1.

Exact integer arithmetic; full enumeration over the stated ranges, random arm seeded.
"""
import sys
import io
import random
from sympy import divisors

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


def tax(x, b):
    return b ** k_base(x, b) - x


def forced(q, n):
    return [q ** n - q ** i for i in range(n)]


def unforced(q, n):
    return [q ** n - i for i in range(n)]


def additive(factors, b):
    p = 1
    for f in factors:
        p *= f
    return sum(k_base(f, b) for f in factors) == k_base(p, b), p


print("\n[K1/K2] 基 2 复现 · 那「五格」是 n = 2..6")
NS = range(2, 7)
rows2 = {}
for q in (2, 3, 4, 5):
    hits = []
    for n in NS:
        ok, _ = additive(forced(q, n), 2)
        hits.append((n, ok))
    rows2[q] = hits
    measured(f"K2 q={q} 基 2 逐 n", " ".join(f"n={n}:{'T' if ok else 'F'}" for n, ok in hits))
counts = {q: sum(1 for _, ok in v if ok) for q, v in rows2.items()}
gate("K1 基 2 计数复现 q=2:5/5 · q=3:1/5 · q=4:5/5 · q=5:2/5",
     counts == {2: 5, 3: 1, 4: 5, 5: 2}, str(counts))
measured("K2 q=3 存活的那一格 / q=5 存活的两格",
         f"q=3 → n∈{[n for n, ok in rows2[3] if ok]} · q=5 → n∈{[n for n, ok in rows2[5] if ok]}")

print("\n[K3] 换尺子：基 q 下强制链还加不加")
QS = [2, 3, 4, 5, 7, 8, 9, 11, 13]
bad = []
for q in QS:
    for n in range(2, 9):
        ok, p = additive(forced(q, n), q)
        if not ok:
            bad.append((q, n))
gate("K3 基 q 下强制链在全部 (q, n) 上可加", not bad, f"例外 {bad}")
for q in (2, 3, 5):
    measured(f"K3 q={q} 基 q 下 Σk 与 n²−[q=2]",
             " ".join(f"n={n}:{sum(k_base(f, q) for f in forced(q, n))}vs{n*n - (1 if q == 2 else 0)}"
                      for n in range(2, 7)))

print("\n[K4] 机制：q^m − 1 在基 q 下税恒 1")
badtax = [(q, m) for q in range(2, 20) for m in range(1, 12) if tax(q ** m - 1, q) != 1]
gate("K4 tax_q(q^m − 1) = 1，q=2..19 × m=1..11 全过", not badtax, f"例外 {badtax[:5]}")
badsum = []
for q in QS:
    for n in range(2, 9):
        if sum(k_base(f, q) for f in forced(q, n)) != n * n - (1 if q == 2 else 0):
            badsum.append((q, n))
gate("K4 Σ k_q = n² − [q=2] 逐格成立", not badsum, f"例外 {badsum[:5]}")

print("\n[K5] 基 2 下强制还保住什么：亏损不增")
worse, dtab = [], {}
for q in (2, 3, 4, 5, 7, 9):
    for n in range(2, 8):
        fa, pf = additive(forced(q, n), 2)
        ua, pu = additive(unforced(q, n), 2)
        df = sum(k_base(f, 2) for f in forced(q, n)) - k_base(pf, 2)
        du = sum(k_base(f, 2) for f in unforced(q, n)) - k_base(pu, 2)
        dtab[(q, n)] = (df, du)
        if df < 0 or du < 0:
            worse.append(('negative', q, n))
        if df > du:
            worse.append(('forced>unforced', q, n))
gate("K5 亏损非负，且强制链亏损 ≤ 未强制链亏损（逐格）", not worse, f"例外 {worse[:5]}")
for q in (3, 5, 7, 9):
    measured(f"K5 q={q} 亏损 (强制, 未强制) 逐 n",
             " ".join(f"n={n}:{dtab[(q, n)]}" for n in range(2, 8)))

print("\n[K6] 证伪臂：把同一个乘积随机拆成 n 个因子，可加率必须远低于 1")
rng = random.Random(20260921)
rate = {}
for q in (3, 5):
    for n in (3, 4):
        p = 1
        for f in forced(q, n):
            p *= f
        divs = [d for d in divisors(p) if 1 < d < p]
        ok_n, tot = 0, 0
        for _ in range(300):
            rem, fs, good = p, [], True
            for _ in range(n - 1):
                cand = [d for d in divs if rem % d == 0 and d < rem]
                if not cand:
                    good = False
                    break
                d = rng.choice(cand)
                fs.append(d)
                rem //= d
            if not good or rem <= 1:
                continue
            fs.append(rem)
            tot += 1
            ok_n += additive(fs, q)[0]
        rate[(q, n)] = (ok_n, tot)
gate("K6 随机拆分的基 q 可加率 < 1（例程有分辨力）",
     all(o < t for o, t in rate.values() if t), str(rate))

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} "
      f"| MEASURED (no prediction): {len(MEASURED)}")
