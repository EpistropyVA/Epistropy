r"""Is associativity necessary for the 8-copy handshake to close?

Third script of the batch; machine identical to
`which_classical_gluings_close_the_handshake.py` (faces T = 7 Fano lines + 7 multiplicative
twin lines on the 7 nonzero labels, |T| = 14; closure <=> every image triple has EVEN
multiplicity over the 8 copies).

Generalisation being tested.  A regular covering needs a GROUP of order 8; drop associativity
and what remains of "8 copies, each location used once per copy" is exactly a LATIN SQUARE
L[b][x] of order 8 (a quasigroup).  Copies are the rows; the face set of copy b is
{ L[b][f] : f in T }.  The group family already measured is L[b][x] = b * phi(x), i.e. the
isotopy class of a group table.

SHARPENING of the hypothesis under test (V's proposal: "associativity should be necessary").
  Closure is invariant under row permutation (reorders the copies) and under relabelling the
  values (renames the locations), but NOT under column permutation (the columns carry the
  labels, on which T lives).  Associativity is not isotopy-invariant; its isotopy-invariant
  form is the QUADRANGLE CRITERION, which holds iff the Latin square is isotopic to a group.
  ==> the load-bearing statement is: closure => quadrangle criterion.

Predictions registered BEFORE the run (named FAIL cells).
  D1 liveness: every square produced (group tables, intercalate swaps, random walk) is a
     Latin square.  FAIL cell: a row or column that is not a permutation.
  D2 controls, both directions: the five order-8 group tables satisfy associativity AND the
     quadrangle criterion; a single intercalate swap of the Z2^3 table satisfies NEITHER.
     FAIL cell: a group table failing, or the perturbed table passing.
  D3 V's claim, exhaustive arm: for each of the five groups take a bijection phi under which
     the gluing CLOSES, then enumerate ALL single intercalate swaps of that square (exhaustive,
     not sampled) and re-test closure.  Prediction (V): closing count 0 -- the minimal
     non-associative perturbation destroys closure.  FAIL cell: any swapped square that closes.
  D4 V's claim, sample arm: random-walk sample of Latin squares that FAIL the quadrangle
     criterion (i.e. isotopic to no group).  Prediction (V): closing count 0.
     FAIL cell: any closing non-group square.  ⚠ a null result here bounds the rate, it does
     not prove necessity; the bound is reported as 0/N, not as "necessary".
  D5 converse direction (mine, measured): among squares that DO satisfy the quadrangle
     criterion but are reached by the walk (i.e. group-isotopic but with a scrambled column
     order), the closing fraction should be comparable to the 10752..40320 / 40320 range
     measured in the companion script -- otherwise "group-isotopic" is not the operative
     property either.
  D6 identity cross-tab (measured, no prediction): for the sampled squares record which
     classical identities hold -- has identity element (loop), associative, quadrangle,
     flexible, left Bol, right Bol, Moufang -- and cross-tabulate against closure.  This is
     the operational form of the question "which operation does closure actually use".
  Falsification arm that must react: the closing group squares themselves must be re-detected
     as closing by the same closure routine used on the perturbed ones (shared code path), and
     the intercalate-swap routine must be verified to return Latin squares different from the
     input.

Scope.  The random walk is NOT a uniform sample of Latin squares of order 8; it is a walk in
the intercalate-swap graph started at group tables.  Reported as such.  Exact arithmetic.
"""
import sys
import io
import random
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
assert len(T) == 14


# ---------------- group tables (same five as the companion script)
def tbl_z2_3():
    return [[a ^ b for b in range(8)] for a in range(8)]


def tbl_z8():
    return [[(a + b) % 8 for b in range(8)] for a in range(8)]


def tbl_z4z2():
    f = lambda i, j: 2 * (i % 4) + (j % 2)
    return [[f(a // 2 + b // 2, a % 2 + b % 2) for b in range(8)] for a in range(8)]


def tbl_d4():
    def m(a, b):
        i1, j1, i2, j2 = a // 2, a % 2, b // 2, b % 2
        i = (i1 + (i2 if j1 == 0 else -i2)) % 4
        return 2 * i + (j1 + j2) % 2
    return [[m(a, b) for b in range(8)] for a in range(8)]


def tbl_q8():
    units = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]
    Q = [tuple(s * c for c in u) for u in units for s in (1, -1)]
    Q = [Q[0]] + [q for q in Q if q != Q[0]]

    def qm(p, q):
        a1, b1, c1, d1 = p
        a2, b2, c2, d2 = q
        return (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2, a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
                a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2, a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2)
    qi = {q: i for i, q in enumerate(Q)}
    return [[qi[qm(Q[a], Q[b])] for b in range(8)] for a in range(8)]


GROUPS = [("Z2^3", tbl_z2_3()), ("Z4xZ2", tbl_z4z2()), ("Z8", tbl_z8()),
          ("二面体群(阶8)", tbl_d4()), ("Q8", tbl_q8())]


# ---------------- Latin square predicates
def is_latin(L):
    return (all(sorted(r) == list(range(8)) for r in L)
            and all(sorted(L[r][c] for r in range(8)) == list(range(8)) for c in range(8)))


def is_assoc(L):
    return all(L[L[a][b]][c] == L[a][L[b][c]] for a in range(8) for b in range(8) for c in range(8))


def quadrangle(L):
    """Latin square is isotopic to a group  <=>  quadrangle criterion (classical)."""
    col_of = [{L[r][c]: c for c in range(8)} for r in range(8)]
    for r1 in range(8):
        for r2 in range(8):
            for r3 in range(8):
                for r4 in range(8):
                    for c1 in range(8):
                        c3 = col_of[r3][L[r1][c1]]
                        for c2 in range(8):
                            c4 = col_of[r3][L[r1][c2]]
                            if L[r2][c1] == L[r4][c3] and L[r2][c2] != L[r4][c4]:
                                return False
    return True


def identity_elt(L):
    for e in range(8):
        if all(L[e][x] == x and L[x][e] == x for x in range(8)):
            return e
    return None


def flexible(L):
    return all(L[L[a][b]][a] == L[a][L[b][a]] for a in range(8) for b in range(8))


def left_bol(L):
    return all(L[a][L[b][L[a][c]]] == L[L[a][L[b][a]]][c]
               for a in range(8) for b in range(8) for c in range(8))


def right_bol(L):
    return all(L[L[L[c][a]][b]][a] == L[c][L[L[a][b]][a]]
               for a in range(8) for b in range(8) for c in range(8))


def moufang(L):
    return all(L[L[a][b]][L[c][a]] == L[a][L[L[b][c]][a]]
               for a in range(8) for b in range(8) for c in range(8))


def closes(L):
    m = Counter(frozenset(L[b][x] for x in f) for b in range(8) for f in T)
    return all(v % 2 == 0 for v in m.values())


def col_perm(L, phi):
    """apply bijection phi on labels (columns): new[b][x] = L[b][phi(x)] is NOT what we want;
    the gluing places label x of copy b at L[b][phi[x]] -- same thing, so permute columns."""
    return [[L[b][phi[x]] for x in range(8)] for b in range(8)]


def intercalates(L):
    out = []
    for r1, r2 in itertools.combinations(range(8), 2):
        for c1, c2 in itertools.combinations(range(8), 2):
            if L[r1][c1] == L[r2][c2] and L[r1][c2] == L[r2][c1]:
                out.append((r1, r2, c1, c2))
    return out


def swap(L, q):
    r1, r2, c1, c2 = q
    M = [row[:] for row in L]
    M[r1][c1], M[r1][c2] = M[r1][c2], M[r1][c1]
    M[r2][c1], M[r2][c2] = M[r2][c2], M[r2][c1]
    return M


print("\n[D1/D2] 对照：五个群表 · 一次交错换位")
base = {}
for name, M in GROUPS:
    gate(f"D2 {name}: 拉丁方 ＋ 结合 ＋ 四边形判据", is_latin(M) and is_assoc(M) and quadrangle(M))
    base[name] = M
pert = swap(tbl_z2_3(), intercalates(tbl_z2_3())[0])
gate("D2 反向对照：Z2^3 换一个交错后 非结合 且 四边形判据不成立",
     is_latin(pert) and not is_assoc(pert) and not quadrangle(pert))
gate("D1 换位臂有效：换位后的方与原方不同", pert != tbl_z2_3())

print("\n[D3] 穷举臂：每个群取一个闭合双射，枚举其全部交错换位")
ALLPHI = [list(p) for p in itertools.permutations(range(8))]
closing_base, swap_rows = {}, []
for name, M in GROUPS:
    phi = next(p for p in ALLPHI if closes(col_perm(M, p)))
    S = col_perm(M, phi)
    closing_base[name] = S
    gate(f"D3 {name}: 基方确实闭合（共享同一条闭合判定代码路径）", closes(S) and is_latin(S))
    qs = intercalates(S)
    hits = [q for q in qs if closes(swap(S, q))]
    stillgrp = sum(1 for q in qs if quadrangle(swap(S, q)))
    swap_rows.append((name, len(qs), len(hits), stillgrp))
    measured(f"D3 {name}: 交错数 / 换位后仍闭合 / 换位后仍过四边形判据",
             f"{len(qs)} / {len(hits)} / {stillgrp}")
gate("D3 V 的命题·穷举臂：一次交错换位后无一闭合",
     all(h == 0 for _, _, h, _ in swap_rows), str([(n, h) for n, _, h, _ in swap_rows]))

print("\n[D4/D5/D6] 随机游走样本（交错换位图上的游走，非均匀抽样）")
rng = random.Random(20260921)
N_WALK, BURN, STEP = 4000, 40, 8
stats = Counter()
cross = Counter()
nonvalid = 0
cur = {name: [row[:] for row in M] for name, M in GROUPS}
for name in cur:
    for _ in range(BURN):
        qs = intercalates(cur[name])
        cur[name] = swap(cur[name], rng.choice(qs))
for i in range(N_WALK):
    name = GROUPS[i % 5][0]
    for _ in range(STEP):
        qs = intercalates(cur[name])
        cur[name] = swap(cur[name], rng.choice(qs))
    L = cur[name]
    if not is_latin(L):
        nonvalid += 1
        continue
    # one random column permutation per sample, so the label order is not frozen
    L = col_perm(L, rng.sample(range(8), 8))
    q, cl = quadrangle(L), closes(L)
    stats[('quad', q)] += 1
    stats[('closed', cl)] += 1
    stats[(q, cl)] += 1
    if not q and cl:
        stats['counterexample'] += 1
    cross[(identity_elt(L) is not None, is_assoc(L), q, flexible(L),
           left_bol(L), right_bol(L), moufang(L), cl)] += 1
gate("D1 游走样本全部是拉丁方", nonvalid == 0, f"非法 {nonvalid}")
measured("D4 样本量 / 过四边形判据 / 不过",
         f"{N_WALK} / {stats[('quad', True)]} / {stats[('quad', False)]}")
measured("D4 闭合数（全样本）", str(stats[('closed', True)]))
measured("D5 过判据者中闭合 / 总",
         f"{stats[(True, True)]} / {stats[('quad', True)]}")
gate("D4 V 的命题·样本臂：不过四边形判据者无一闭合",
     stats[(False, True)] == 0,
     f"不过判据且闭合 {stats[(False, True)]} / {stats[('quad', False)]}（0/N 只给上界，不证必要性）")
print("\n  [D6] 恒等式 × 闭合 交叉表（有幺元, 结合, 四边形, 挠性, 左Bol, 右Bol, Moufang, 闭合）→ 计数")
for k, v in sorted(cross.items(), key=lambda kv: -kv[1])[:10]:
    print(f"    {k} -> {v}")

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} "
      f"| MEASURED (no prediction): {len(MEASURED)}")
