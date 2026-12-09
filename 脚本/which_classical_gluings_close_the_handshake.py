"""Which CLASSICAL gluings close the 8-copy handshake, besides the mod-2 one?

Machine reused verbatim from `is_distinction_up_plus_identification_the_cause_of_closure.py`
and `6D_bott_echo/does_the_handshake_close_under_q8.py`:
  8 labels x in F2^3 (Fano points + 0), face set T = 7 Fano lines + 7 multiplicative twin
  lines (|T| = 14, disjoint), 8 copies, closure ④ <=> every image triple has EVEN multiplicity.

The framework has tested six in-tree gluings (Z^3 translation / rigid / reflection at a shared
corner / shared e7 / wedge / mod-2 image) plus Q8 left multiplication and a mixed linear twist
family.  This script asks the CLASSICAL question one level up:

  a regular 8-fold covering is exactly "8 copies permuted freely and transitively by a deck
  group of order 8".  There are exactly FIVE groups of order 8.  Z2^3 (the mod-2 gluing) and
  Q8 are done; Z8, Z4xZ2, D4 are not.  Mapping torus = the Z8 case; a Dehn-type twist = a
  change of the bijection phi: labels -> deck group, and all 8! phi are swept here.  So batch A
  below is the COMPLETE classical answer for regular coverings.

  Dropping freeness gives the other classical direction: G transitive on the 8 locations but
  with nontrivial point stabilisers (orbifold / non-regular covering).  Batch C.

GENERALISED CRITERION (proved here, extends the registered free-case one `⟦锚:护照球⟧`).
  Let G act on the location set, copies indexed by g in G, faces phi(T).  For a triple F,
      mult(F) = sum_{f in phi(T)} #{g : g.f = F} = |Stab_G(F)| * n_{O(F)},
  where n_O = number of faces of phi(T) lying in orbit O (|Stab| is constant on an orbit).
  ==> closure  <=>  for every orbit O:  |Stab_O| * n_O  is even.
  Free action (|Stab| = 1) recovers "every n_O even".

Predictions registered BEFORE the run (named FAIL cells).
  C1 liveness: five groups of order 8 built, pairwise non-isomorphic, separated by their
     element-order multiset.  FAIL cell: two multisets coincide, or a table is not a group.
  C2 all five act FREELY on 3-subsets => 7 orbits of size 8 each.  Mechanism: left
     multiplication is fixed-point-free on points, and an element fixing a 3-set setwise acts
     on 3 points without fixed points => order 3, which no group of order 8 has.
     FAIL cell: any orbit of size != 8.
  C3 positive control: Z2^3 with phi = identity reproduces n_O = (2,...,2) and closes -- the
     framework's own mod-2 reading.  FAIL cell: anything other than (2,)*7.
  C4 mechanism check: the generalised criterion agrees with the direct multiplicity count on
     every configuration where both are computed.  FAIL cell: one disagreement.
  C5 SUBSTANTIVE prediction: the number of closing bijections DIFFERS across the five groups.
     Falsification (informative the other way): all five give the same count, i.e. closure
     depends only on "free action with 7 orbits of size 8", not on which group gets used.
  C6 parity theorem: |faces| odd => sum_O n_O odd => some n_O odd => NEVER closes, for every
     group and every bijection.  (Connected-sum / puncture arm: T minus one face, 13 faces.)
     FAIL cell: any closing configuration on 13 faces.
  C7 batch C prediction: AGL(1,8) (order 56), PSL(2,7) and PGL(2,7) on P^1(F7) (168 / 336) are
     transitive on the 56 triples => ONE orbit, n_O = |T| = 14 even => closure holds for EVERY
     bijection.  ==> closure is vacuous whenever G is transitive on triples; it discriminates
     only when the action on triples has >= 2 orbits.  FAIL cell: any non-closing bijection
     for these three, or more than one triple-orbit.
  Falsification arms that must react: C6 (13 faces) must give 0 closing everywhere; the
  criterion checker must be exercised against the direct count on both free and non-free rows.

Exact arithmetic throughout (integers, set multiplicities).  Direct multiplicity counting is
run on all admissible bijections plus a deterministic sample of the full 8!; the criterion is
run on all 8!.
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


# ---------------- face set T (copied construction)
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
FANO = {frozenset((x, y, x ^ y)) for x in PTS for y in PTS if x < y}
TWIN = {frozenset(f8inv(x) for x in L) for L in FANO}
T = sorted(FANO | TWIN, key=sorted)
E7 = 1
TRIPLES = [frozenset(c) for c in itertools.combinations(range(8), 3)]


# ---------------- the five groups of order 8, as multiplication tables on 0..7 (0 = identity)
def tbl_z2_3():
    return [[a ^ b for b in range(8)] for a in range(8)]


def tbl_z8():
    return [[(a + b) % 8 for b in range(8)] for a in range(8)]


def tbl_z4z2():                      # code a = 2*i + j, i in Z4, j in Z2
    f = lambda i, j: 2 * (i % 4) + (j % 2)
    return [[f(a // 2 + b // 2, a % 2 + b % 2) for b in range(8)] for a in range(8)]


def tbl_d4():                        # r^i s^j, code a = 2*i + j; s r s = r^-1
    def m(a, b):
        i1, j1, i2, j2 = a // 2, a % 2, b // 2, b % 2
        i = (i1 + (i2 if j1 == 0 else -i2)) % 4
        return 2 * i + (j1 + j2) % 2
    return [[m(a, b) for b in range(8)] for a in range(8)]


def tbl_q8():
    units = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
    Q = [tuple(s * c for c in u) for u in units for s in (1, -1)]
    Q = [Q[0]] + [q for q in Q if q != Q[0]]          # identity first

    def qm(p, q):
        a1, b1, c1, d1 = p
        a2, b2, c2, d2 = q
        return (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2, a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
                a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2, a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2)
    qi = {q: i for i, q in enumerate(Q)}
    return [[qi[qm(Q[a], Q[b])] for b in range(8)] for a in range(8)]


GROUPS = [("Z2^3 (mod-2 · 框架内 A)", tbl_z2_3()), ("Z4xZ2", tbl_z4z2()),
          ("Z8 (mapping torus)", tbl_z8()), ("D4 (二面体·阶8)", tbl_d4()), ("Q8", tbl_q8())]


def is_group(M):
    ok = all(sorted(M[a]) == list(range(8)) and sorted(M[r][a] for r in range(8)) == list(range(8))
             for a in range(8))
    ok &= all(M[0][a] == a and M[a][0] == a for a in range(8))
    ok &= all(M[M[a][b]][c] == M[a][M[b][c]] for a in range(8) for b in range(8) for c in range(8))
    return ok


def order_of(M, a):
    x, k = a, 1
    while x != 0:
        x, k = M[x][a], k + 1
    return k


print("\n[C1] 五个八阶群 · liveness")
omults = {}
for name, M in GROUPS:
    om = tuple(sorted(order_of(M, a) for a in range(8)))
    omults[name] = om
    gate(f"C1 {name}: 是群", is_group(M), f"元素阶 {om}")
gate("C1 五者两两不同构（元素阶重集互异）", len(set(omults.values())) == 5)


# ---------------- orbits of triples, generalised criterion
def orbits_and_stab(act, order):
    """act(g, x); returns (orbit id per triple, stabiliser size per orbit, orbit sizes)."""
    oid, sizes, stabs, k = {}, [], [], 0
    for t in TRIPLES:
        if t in oid:
            continue
        orb = {frozenset(act(g, x) for x in t) for g in range(order)}
        for u in orb:
            oid[u] = k
        sizes.append(len(orb))
        stabs.append(order // len(orb))
        k += 1
    return oid, stabs, sizes


def closes_by_criterion(faces, oid, stabs):
    c = Counter(oid[f] for f in faces)
    return all((stabs[i] * c.get(i, 0)) % 2 == 0 for i in range(len(stabs)))


def hits(faces, oid, n):
    c = Counter(oid[f] for f in faces)
    return tuple(sorted(c.get(i, 0) for i in range(n)))


def closes_direct(faces, act, order):
    m = Counter(frozenset(act(g, x) for x in f) for g in range(order) for f in faces)
    return all(v % 2 == 0 for v in m.values())


print("\n[C2] 自由性：三元组上 7 个大小 8 的轨道")
DATA = {}
for name, M in GROUPS:
    act = lambda g, x, M=M: M[g][x]
    oid, stabs, sizes = orbits_and_stab(act, 8)
    DATA[name] = (M, act, oid, stabs, sizes)
    gate(f"C2 {name}: 7 轨道 × 8", sorted(sizes) == [8] * 7, f"轨道大小 {sorted(sizes)}")

print("\n[C3] 正对照：Z2^3 + 恒等双射 = 框架的 mod-2 读数")
_, act0, oid0, stabs0, _ = DATA["Z2^3 (mod-2 · 框架内 A)"]
h0 = hits(T, oid0, 7)
gate("C3 n_O = (2,...,2) 且闭合", h0 == (2,) * 7 and closes_direct(T, act0, 8), str(h0))

# ---------------- batch A: all 8! bijections, per group
ALLPHI = [dict(zip(range(8), p)) for p in itertools.permutations(range(8))]
SAMPLE = list(range(0, 40320, 97))            # deterministic sample for the direct cross-check


def central_involutions(M):
    return [a for a in range(8) if a != 0 and M[a][a] == 0 and all(M[a][b] == M[b][a] for b in range(8))]


def admissible(M, iota):
    """phi with phi(x ^ E7) = iota * phi(x): the deck of one copy goes to the central involution."""
    pairsX = sorted({tuple(sorted((x, x ^ E7))) for x in range(8)})
    pairsG = sorted({tuple(sorted((q, M[iota][q]))) for q in range(8)})
    out = []
    for perm in itertools.permutations(range(4)):
        for flips in itertools.product((0, 1), repeat=4):
            phi = {}
            for (x, y), k, fl in zip(pairsX, perm, flips):
                q, nq = pairsG[k]
                phi[x], phi[y] = (nq, q) if fl else (q, nq)
            out.append(phi)
    return out


print("\n[C4/C5] 批 A · 五个八阶群 × 全部 8! 双射（判据算全量，直算抽核）")
closing_counts, agree_all = {}, True
for name, _ in GROUPS:
    M, act, oid, stabs, _ = DATA[name]
    n_closed, dist = 0, Counter()
    for phi in ALLPHI:
        img = [frozenset(phi[x] for x in f) for f in T]
        cl = closes_by_criterion(img, oid, stabs)
        n_closed += cl
        dist[hits(img, oid, 7)] += cl
    closing_counts[name] = n_closed
    # direct cross-check on the deterministic sample
    for idx in SAMPLE:
        phi = ALLPHI[idx]
        img = [frozenset(phi[x] for x in f) for f in T]
        agree_all &= closes_direct(img, act, 8) == closes_by_criterion(img, oid, stabs)
    ci = central_involutions(M)
    adm_line = []
    for iota in ci:
        adm = admissible(M, iota)
        na = 0
        for phi in adm:
            img = [frozenset(phi[x] for x in f) for f in T]
            cl = closes_by_criterion(img, oid, stabs)
            na += cl
            agree_all &= closes_direct(img, act, 8) == cl
        adm_line.append(f"iota={iota}: {na}/{len(adm)}")
    measured(f"C5 {name}: 闭合双射数 / 40320", f"{n_closed}  · 中心对合 {ci} · deck 可容双射 "
             + " ; ".join(adm_line))
    measured(f"C5 {name}: 闭合者的 n_O 谱", str(dict(dist.most_common(4))))

gate("C4 广义判据 ＝ 直接重数计数（全部抽核 ＋ 全部 deck 可容双射）", agree_all)
gate("C5 五个群的闭合数互不相同（预注册；若全相等则本格 FAIL，读作『闭合只依赖 7 自由轨道』）",
     len(set(closing_counts.values())) == 5, str(closing_counts))

# ---------------- C6: odd face count can never close
print("\n[C6] 证伪臂 · 去一面（13 张，奇数）⟹ 任何群任何双射都不闭合")
T13 = T[:-1]
bad = []
for name, _ in GROUPS:
    M, act, oid, stabs, _ = DATA[name]
    n_closed = sum(closes_by_criterion([frozenset(phi[x] for x in f) for f in T13], oid, stabs)
                   for phi in ALLPHI)
    if n_closed:
        bad.append((name, n_closed))
gate("C6 13 面：五个群 × 40320 双射，闭合数全为 0", not bad, str(bad))
gate("C6 直算复核（Z2^3，抽样）",
     not any(closes_direct([frozenset(ALLPHI[i][x] for x in f) for f in T13], act0, 8) for i in SAMPLE))

# ---------------- batch C: transitive but NOT free
print("\n[C7] 批 C · 传递但不自由（非正则覆叠 / orbifold 型）")


def perms_agl1_8():
    """x -> a*x + b over F8, a != 0: order 56.  Points ARE the labels (canonical bijection)."""
    return [tuple(f8mul(a, x) ^ b for x in range(8)) for a in range(1, 8) for b in range(8)]


def perms_agammal1_8():
    """AGL(1,8) extended by Frobenius x -> x^2: order 168."""
    frob = lambda x: f8mul(x, x)
    base = perms_agl1_8()
    out = set()
    for p in base:
        for k in range(3):
            q = list(range(8))
            for _ in range(k):
                q = [frob(v) for v in q]
            out.add(tuple(p[q[x]] for x in range(8)))
    return sorted(out)


def perms_pgl2_7(psl_only=False):
    """Mobius maps on P^1(F7) = {0..6, inf} coded as 0..6 and 7."""
    def apply(m, z):
        a, b, c, d = m
        if z == 7:
            return 7 if c % 7 == 0 else (a * pow(c, 5, 7)) % 7
        num, den = (a * z + b) % 7, (c * z + d) % 7
        return 7 if den == 0 else (num * pow(den, 5, 7)) % 7
    sq = {(x * x) % 7 for x in range(1, 7)}
    out = set()
    for a, b, c, d in itertools.product(range(7), repeat=4):
        det = (a * d - b * c) % 7
        if det == 0 or (psl_only and det not in sq):
            continue
        out.add(tuple(apply((a, b, c, d), z) for z in range(8)))
    return sorted(out)


BATCH_C = [("AGL(1,8) · 尖锐 2-传递", perms_agl1_8()),
           ("AGammaL(1,8)", perms_agammal1_8()),
           ("PSL(2,7) on P^1(F7)", perms_pgl2_7(psl_only=True)),
           ("PGL(2,7) · 尖锐 3-传递", perms_pgl2_7())]
for name, P in BATCH_C:
    order = len(P)
    act = lambda g, x, P=P: P[g][x]
    oid, stabs, sizes = orbits_and_stab(act, order)
    n_closed = sum(closes_by_criterion([frozenset(phi[x] for x in f) for f in T], oid, stabs)
                   for phi in ALLPHI)
    ag = all(closes_direct([frozenset(ALLPHI[i][x] for x in f) for f in T], act, order)
             == closes_by_criterion([frozenset(ALLPHI[i][x] for x in f) for f in T], oid, stabs)
             for i in SAMPLE[:40])
    measured(f"C7 {name}", f"|G|={order} · 三元组轨道大小 {sorted(sizes)} · 稳定子 {sorted(stabs)} "
             f"· 闭合双射 {n_closed}/40320")
    gate(f"C7 {name}: 广义判据 ＝ 直算（抽核 40）", ag)
    gate(f"C7 {name}: 单轨道 ⟹ 全部双射闭合（闭合读数在此为空转）",
         len(sizes) == 1 and n_closed == 40320, f"轨道数 {len(sizes)}, 闭合 {n_closed}")

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} "
      f"| MEASURED (no prediction): {len(MEASURED)}")
