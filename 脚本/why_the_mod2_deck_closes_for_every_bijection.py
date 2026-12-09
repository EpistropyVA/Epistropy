r"""Why does the Z2^3 deck close the handshake for EVERY one of the 8! bijections?

Companion to `which_classical_gluings_close_the_handshake.py`, whose measured row
  Z2^3: closing bijections 40320/40320, n_O = (2,...,2) always
was not predicted there (the other four order-8 deck groups close on 27%-67% of bijections).
An unconditional reading needs a mechanism, not just a count.

Setting (same machine).  Faces T = FANO (7 Fano lines) + TWIN (their multiplicative twins),
all 14 living on the 7 nonzero labels; deck group Z2^3 acting on locations by translation.
Orbit invariant of a triple {p,q,r} under translation: its DIFFERENCE SET
    L(t) = {p+q, p+r, q+r},   closed under addition (p+q) + (p+r) = q+r,
so L(t) is one of the 7 lines of F2^3, and the 7 lines index the 7 orbits.
Closure <=> each line is hit an even number of times by the 14 image triples.

PROPOSED MECHANISM (proved below, tested exhaustively here).
  Lemma A. Two DISTINCT triples with the same difference set L meet in 0 or 2 points.
    They are translates inside the coset structure of the subgroup H = L u {0} (|H| = 4):
    same coset of H -> they are H\{0} shifted by h != 0, meeting in |H| - 2 = 2 points;
    different cosets -> disjoint.
  Lemma B. Two distinct blocks of a Steiner triple system S(2,3,7) meet in exactly 1 point.
  ==> the map block -> difference set is INJECTIVE on any STS(7), hence (7 blocks, 7 lines)
      BIJECTIVE, hence each line is hit exactly once.
  ==> FANO gives n_O = (1,...,1) and TWIN gives (1,...,1) under ANY injection of the 7 points
      into F2^3, so T gives (2,...,2) and closes.  No condition on the bijection, and in
      particular no deck condition: the framework's ③ (the eight antipodal maps assembling
      into one involution) is NOT what makes the mod-2 gluing close.

Predictions registered BEFORE the run (named FAIL cells).
  M1 Lemma A, exhaustive: over all 7 lines L and all pairs of distinct triples sharing L,
     |intersection| in {0, 2}, never 1.  FAIL cell: one pair meeting in exactly 1 point.
  M2 TWIN is itself an STS(7) on the 7 nonzero labels (not merely 7 triples).
     FAIL cell: some pair of twin blocks meets in != 1 point.
  M3 FANO and TWIN each give n_O = (1,...,1) for all 40320 bijections; T gives (2,...,2).
     FAIL cell: any bijection with a repeated or missing line.
  M4 the property characterises STS-ness, not "7 triples": of all 30 STS(7) on 7 points each
     gives (1,...,1) for every bijection, while a deterministic sample of 3000 non-STS
     7-triple systems gives 0 systems with (1,...,1) for all bijections.
     FAIL cell: a non-STS system that also works for every bijection (mechanism would be
     wider than STS), or an STS that fails (mechanism wrong).
  M5 falsification arm that must react: replace TWIN by a 7-triple system that is NOT an STS
     and re-run the closure test of the companion script's Z2^3 row -- the unconditional
     40320/40320 must break.  FAIL cell: it stays 40320/40320.
  M6 scope guard: this says nothing about the five in-tree non-group gluings (Z^3 translation
     / rigid / reflection / shared e7 / wedge), which live on different carriers with more
     than 8 locations.  Not tested here; stated so the reading is not over-read.

Exact arithmetic (integers, set operations).
"""
import sys
import io
import itertools
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS, MEASURED = [], []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def measured(name, detail):
    MEASURED.append(name)
    print(f"  [MEASURED] {name} -- {detail}")


def f8mul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1101 << (d - 3)
    return r


f8inv = lambda x: next(y for y in range(1, 8) if f8mul(x, y) == 1)
PTS = list(range(1, 8))
FANO = sorted({frozenset((x, y, x ^ y)) for x in PTS for y in PTS if x < y}, key=sorted)
TWIN = sorted({frozenset(f8inv(x) for x in L) for L in FANO}, key=sorted)
T = FANO + TWIN
assert len(FANO) == 7 and len(TWIN) == 7 and len(T) == 14, "块数闸 7/7/14"
LINES = FANO                                    # the 7 lines of F2^3 (as subsets of 1..7)
LID = {L: i for i, L in enumerate(LINES)}
TRIPLES = [frozenset(c) for c in itertools.combinations(range(8), 3)]


def diffset(t):
    p, q, r = sorted(t)
    return frozenset((p ^ q, p ^ r, q ^ r))


print("\n[M1] 引理A：同差集的两个三元组交 0 或 2 点，绝不交 1 点")
by_line = {}
for t in TRIPLES:
    by_line.setdefault(diffset(t), []).append(t)
sizes = sorted(len(v) for v in by_line.values())
inter = Counter()
for L, ts in by_line.items():
    for a, b in itertools.combinations(ts, 2):
        inter[len(a & b)] += 1
gate("M1 差集把 56 个三元组分成 7 类 × 8", sizes == [8] * 7 and set(by_line) == set(LINES))
gate("M1 同类两两交数 ∈ {0,2}", set(inter) <= {0, 2}, f"交数分布 {dict(inter)}")

print("\n[M2] TWIN 自身是一个 STS(7)")


def is_sts(blocks, pts=PTS):
    blocks = list(blocks)
    return (len(blocks) == 7 and all(len(b) == 3 and b <= set(pts) for b in blocks)
            and all(len(a & b) == 1 for a, b in itertools.combinations(blocks, 2))
            and all(sum(1 for b in blocks if {x, y} <= b) == 1
                    for x, y in itertools.combinations(pts, 2)))


gate("M2 FANO 是 STS(7)（正对照）", is_sts(FANO))
gate("M2 TWIN 是 STS(7)", is_sts(TWIN), f"与 FANO 共享块数 {len(set(FANO) & set(TWIN))}")

print("\n[M3] 全部 8! 双射：FANO/TWIN 各 (1,…,1)，T 给 (2,…,2)")
ALLPHI = [dict(zip(range(8), p)) for p in itertools.permutations(range(8))]


def hitvec(blocks, phi):
    c = Counter(LID[diffset(frozenset(phi[x] for x in b))] for b in blocks)
    return tuple(sorted(c.get(i, 0) for i in range(7)))


badF = sum(1 for phi in ALLPHI if hitvec(FANO, phi) != (1,) * 7)
badT = sum(1 for phi in ALLPHI if hitvec(TWIN, phi) != (1,) * 7)
badU = sum(1 for phi in ALLPHI if hitvec(T, phi) != (2,) * 7)
gate("M3 FANO 全 40320 个双射给 (1,…,1)", badF == 0, f"例外 {badF}")
gate("M3 TWIN 全 40320 个双射给 (1,…,1)", badT == 0, f"例外 {badT}")
gate("M3 T = FANO ⊎ TWIN 全给 (2,…,2) ⟹ mod-2 deck 无条件闭合", badU == 0, f"例外 {badU}")

print("\n[M4] 该性质刻画的是 STS，不是「7 个三元组」")
ALL7 = [frozenset(c) for c in itertools.combinations(PTS, 3)]
sts_all = [S for S in itertools.combinations(ALL7, 7) if is_sts(S)]
measured("M4 7 点上的 STS(7) 个数", f"{len(sts_all)}（文献值 30）")
ok_sts = all(hitvec(S, phi) == (1,) * 7 for S in sts_all for phi in ALLPHI[::811])
gate("M4 全部 STS(7) 在抽样双射上给 (1,…,1)", ok_sts and len(sts_all) == 30)
# deterministic non-STS sample: every 2521st 7-subset of the 35 triples
allsub = itertools.combinations(range(35), 7)
sample, k = [], 0
for idx, c in enumerate(allsub):
    if idx % 2521 == 0:
        S = [ALL7[i] for i in c]
        if not is_sts(S):
            sample.append(S)
    if len(sample) >= 3000:
        break
survive = [S for S in sample if all(hitvec(S, phi) == (1,) * 7 for phi in ALLPHI[::1439])]
gate("M4 非 STS 抽样中无一在全部抽样双射上给 (1,…,1)", not survive,
     f"样本 {len(sample)} 个非 STS，存活 {len(survive)}")

print("\n[M5] 证伪臂：把 TWIN 换成非 STS 的 7 块，无条件闭合必须破")
fake = list(FANO[:6]) + [next(t for t in ALL7 if t not in FANO and t not in TWIN)]
gate("M5 替换块集不是 STS（臂本身有效）", not is_sts(fake))
badFake = sum(1 for phi in ALLPHI if hitvec(FANO + fake, phi) != (2,) * 7)
gate("M5 FANO ⊎ 非STS 的无条件性破掉", badFake > 0,
     f"40320 个双射中 {badFake} 个不给 (2,…,2)")
closed_fake = sum(1 for phi in ALLPHI
                  if all(v % 2 == 0 for v in Counter(LID[diffset(frozenset(phi[x] for x in b))]
                                                     for b in FANO + fake).values()))
measured("M5 该替换下的闭合双射数 / 40320", str(closed_fake))

print("\n[M6] 辖域")
measured("M6 本脚本不涉及的对象",
         "五种非群粘法（ℤ³ 平移 / 刚性 / 反射共享角点 / 共享 e₇ / 楔和）住多于 8 个位置的载体，"
         "本脚本只管「8 位置 + 阶 8 deck 群」这一族；对它们不作任何判定")

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} "
      f"| MEASURED (no prediction): {len(MEASURED)}")
