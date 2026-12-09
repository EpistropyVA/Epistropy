r"""Every zero produced today, re-read as an occupancy: who fills it, and how many bits it carries.

V's principle (v531, framework-native): there is no empty / nothing / 0 as a primitive.
A 0 is either  1 - 1  (the base space is fully occupied, the two sides cancel)  or  log2(1)
(the outcome space is a single point, so the reading carries zero bits).  The tree already
uses the second form verbatim: `谱序列 §8.3` 控制臂「30 个 Steiner 系统的边集只有 1 个，每个都
用满全部 21 条边 ⟹ 边层携带关于面的信息为 0 位」.

This script applies that lens to the four zeros produced in v531 and measures, for each, the
capacity  log2(#distinct outcomes over the declared sweep)  and names the occupant.

Three types are kept apart (they are NOT the same zero):
  型A  log2(1): the sweep has one outcome.  The reading is incapable of varying.  0 bits.
  型B  1 - 1  : the count is zero because the base is exactly filled / things pair off.
                The occupant is whatever fills it.  Capacity may still be nonzero.
  型C  empty solution set inside a sweep that DOES vary.  This carries bits; the answer
                "none" is informative.  Not to be merged with 型A.

Zeros audited:
  Z1  「0/6561 扭转」            expected 型A -- one complex, occupant = each copy's face set
                                  being C3-invariant about its own body diagonal.
  Z2  「mod 2 的 2-胞层奇棱 0」   expected 型A over both sweeps (bijections, orientations),
                                  occupant = the face set filling all C(8,3) of the base.
  Z3  「刚性 0/720」              expected 型C -- the lock-compatible sweep must vary.
  Z4  「甲板不动面 0」            expected 型B -- the face set is a disjoint union of
                                  deck-pairs, so 0 = |F| - 2*(|F|/2).

Predictions registered BEFORE the run (named FAIL cells).
  J1 Z1 is 型A: over all 3^8 twists the number of DISTINCT face-multiplicity tables is 1
     ==> capacity log2(1) = 0 bits.  FAIL cell: more than one table.
  J2 Z2 is 型A on both sweeps: over all 8! bijections the mod-2 2-cell odd-edge count takes
     exactly one value (0), and over all 2^14 orientations the Z-boundary takes one value;
     occupant verified as |distinct faces| = C(8,3) = 56 for EVERY bijection.
     FAIL cell: more than one value, or some bijection whose face set is not all of C(8,3).
  J3 Z3 is 型C, not 型A: over the 720 angle-lock-compatible bijections the rigid 2-cell
     odd-edge count takes MORE than one value ==> capacity > 0 bits and "0 closures" is an
     informative answer.  FAIL cell: exactly one value (the 判死 would then carry 0 bits too).
  J4 Z4 is 型B: for all four placement x face-set combinations the distinct face set is a
     disjoint union of deck-pairs, i.e. 0 fixed faces = |F| - 2*(|F|/2) with |F| even.
     FAIL cell: an odd |F|, or a face set not partitioned by the deck.
  J5 measured: the full bit ledger (sweep, #outcomes, log2, occupant).
  J6 falsification arm that must react: a reading known to carry information -- the closing
     counts of the five order-8 deck groups -- must come out with capacity > 0 under the very
     same routine.  FAIL cell: it reports 0 bits.

Exact arithmetic; full enumeration where stated.
"""
import sys
import io
import math
import itertools
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS, MEASURED, LEDGER = [], [], []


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
beta = 0b010
nb = [beta, f8mul(beta, beta), f8mul(f8mul(beta, beta), f8mul(beta, beta))]
lab = {}
for c in itertools.product((0, 1), repeat=3):
    v = 0
    for ci, bb in zip(c, nb):
        if ci:
            v ^= bb
    lab[v] = c
wt = lambda x: sum(lab[x])
PTS = list(range(1, 8))
FANO = sorted({frozenset((x, y, x ^ y)) for x in PTS for y in PTS if x < y}, key=sorted)
TWIN = sorted({frozenset(f8inv(x) for x in L) for L in FANO}, key=sorted)
T = FANO + TWIN
sgn = lambda c: tuple(1 - 2 * ci for ci in c)


def loc_rigid(b, x):
    if wt(x) != 2:
        return ('d',) + tuple(s * t for s, t in zip(sgn(lab[x]), sgn(lab[b])))
    k = lab[x].index(0)
    sigma = tuple(-s for s in sgn(lab[b]))
    v = [0, 0, 0]
    v[k] = -sigma[k]
    return ('a',) + tuple(v)


def loc_mod2(b, x):
    return ('F2',) + lab[x ^ b]


def edge_incidence(faces):
    c = Counter()
    for f in faces:
        for p in itertools.combinations(sorted(f), 2):
            c[frozenset(p)] += 1
    return c


def cap(nout):
    return 0.0 if nout <= 1 else math.log2(nout)


def note(zero, typ, sweep, nout, occupant):
    LEDGER.append((zero, typ, sweep, nout, round(cap(nout), 3), occupant))


print("\n[J1] Z1「0/6561 扭转」")
flip0 = lambda b, L: (L[0],) + tuple(s * t for s, t in zip(sgn(lab[b]), L[1:]))
c3 = lambda L: (L[0], L[3], L[1], L[2])
rot_b = lambda b, L: flip0(b, c3(flip0(b, L)))
base_faces = {b: [frozenset(loc_rigid(b, x) for x in f) for f in FANO] for b in range(8)}
tables = set()
for combo in itertools.product(range(3), repeat=8):
    tab = Counter()
    for b in range(8):
        for f in base_faces[b]:
            g = f
            for _ in range(combo[b]):
                g = frozenset(rot_b(b, p) for p in g)
            tab[g] += 1
    tables.add(frozenset(tab.items()))
gate("J1 3⁸ 个扭转给出的互异面重数表只有 1 张 ⟹ 容量 log₂1 = 0 位", len(tables) == 1,
     f"{len(tables)} 张")
note("0/6561 扭转", "型A log₂1", "3⁸ = 6561 个扭转", len(tables),
     "每份拷贝的面集在自身体对角 C₃ 下不变 ⟹ 操作真实、像集为 1")

print("\n[J2] Z2「mod 2 的 2-胞层奇棱 0」")
ALLPHI = [list(p) for p in itertools.permutations(range(8))]
outs, full = set(), True
for ph in ALLPHI:
    F = {frozenset(loc_mod2(b, ph[x]) for x in f) for b in range(8) for f in FANO}
    full &= (len(F) == 56)
    outs.add(sum(1 for v in edge_incidence(F).values() if v % 2))
gate("J2 全部 8! 个双射下 2-胞层奇棱只取一个值", len(outs) == 1, f"取值 {sorted(outs)}")
gate("J2 占用者坐实：每个双射下互异面数都是 C(8,3) = 56（基空间被占满）", full)
note("mod2 2-胞层奇棱 0", "型A log₂1（其占用者是型B 的满）", "8! = 40320 个双射", len(outs),
     "面集 = 全部 C(8,3)=56 个三元组；完全 3-图每棱在 n−2=6 张面中，6 偶")

print("\n[J3] Z3「刚性 0/720」是不是型 A")
W2SET = frozenset(x for x in range(8) if wt(x) == 2)
typed = [ph for ph in ALLPHI if frozenset(ph[x] for x in W2SET) == W2SET]
outs3 = Counter()
for ph in typed:
    F = {frozenset(loc_rigid(b, ph[x]) for x in f) for b in range(8) for f in FANO}
    outs3[sum(1 for v in edge_incidence(F).values() if v % 2)] += 1
gate("J3 合角度锁的 720 个双射下奇棱取值多于一个 ⟹ 型 C，判死带信息",
     len(outs3) > 1, f"取值分布 {dict(sorted(outs3.items()))}")
note("刚性 0/720", "型C 真空解集", "720 个合锁双射", len(outs3),
     "阻碍 = 奇棱（odd₂）；自由面轨道的 n_Θ = 1 是 odd₃ 的奇，不是 odd₂ 的（W³ §1.6.8）；扫描确有方差 ⟹ 判死是一个回答")

print("\n[J4] Z4「甲板不动面 0」")
deck_m2 = lambda L: ('F2',) + tuple((u + 1) % 2 for u in L[1:])
deck_rg = lambda L: (L[0],) + tuple(-u for u in L[1:])
allok = True
for nm, place, fs, dk in (("mod2·FANO", loc_mod2, FANO, deck_m2),
                          ("mod2·T", loc_mod2, T, deck_m2),
                          ("刚性·FANO", loc_rigid, FANO, deck_rg),
                          ("刚性·T", loc_rigid, T, deck_rg)):
    F = {frozenset(place(b, x) for x in f) for b in range(8) for f in fs}
    pairs = {frozenset((f, frozenset(dk(p) for p in f))) for f in F}
    ok = len(F) % 2 == 0 and len(pairs) == len(F) // 2 and all(len(q) == 2 for q in pairs)
    allok &= ok
    measured(f"J4 {nm}", f"|F|={len(F)} · 甲板对 {len(pairs)} 对 · 0 = {len(F)} − 2×{len(F)//2}")
gate("J4 四种组合的面集都是甲板对的无交并 ⟹ 0 不动面是 1−1 型", allok)
note("甲板不动面 0", "型B 1−1", "四种摆法×面集", 1,
     "面集恰为甲板对的无交并 ⟹ 0 = |F| − 2·(|F|/2)；占用者是那些对本身")

print("\n[J5] 位账")
print("  零 | 型 | 扫描 | 结果个数 | 容量(位) | 占用者")
for row in LEDGER:
    print(f"  {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]}")

print("\n[J6] 证伪臂：一个已知带信息的读数必须被同一例程判为容量 > 0")


def tbl(kind):
    if kind == 'z2':
        return [[a ^ b for b in range(8)] for a in range(8)]
    if kind == 'z8':
        return [[(a + b) % 8 for b in range(8)] for a in range(8)]
    f = lambda i, j: 2 * (i % 4) + (j % 2)
    return [[f(a // 2 + b // 2, a % 2 + b % 2) for b in range(8)] for a in range(8)]


def closing_count(M):
    n = 0
    for ph in ALLPHI:
        c = Counter(frozenset(M[b][ph[x]] for x in f) for b in range(8) for f in T)
        n += all(v % 2 == 0 for v in c.values())
    return n


counts = {k: closing_count(tbl(k)) for k in ('z2', 'z8', 'z4z2')}
gate("J6 三个 deck 群的闭合数互不相同 ⟹ 该读数容量 > 0（例程有分辨力）",
     len(set(counts.values())) == 3, f"{counts} · 容量 ≥ log₂3 = {round(math.log2(3), 3)} 位")

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} "
      f"| MEASURED (no prediction): {len(MEASURED)}")
