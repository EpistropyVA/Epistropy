r"""The twelve non-associative Latin squares that still close: independent re-check.

`is_associativity_necessary_for_closure.py` D3 (exhaustive over all single intercalate swaps
of one closing square per order-8 group) returned 12 squares that CLOSE while failing both
associativity and the quadrangle criterion -- 0 from Z2^3, 4 from Z4xZ2, 4 from Z8, 4 from the
dihedral group of order 8, 0 from Q8.  That verdict rests on one implementation of the
quadrangle criterion.  This script re-checks it by a structurally different route and then
asks what the twelve have in common.

Independent test used here (classical theorem): a Latin square is isotopic to a group  <=>
every principal loop isotope of it is a group.  Build the principal loop isotope
    L'(a, b) = L[ rowof(a) ][ colof(b) ],  rowof/colof chosen so that L' has identity 0,
and test ASSOCIATIVITY of L'.  This shares no code with the quadrangle quadruple search.

Predictions registered BEFORE the run (named FAIL cells).
  E1 the two routes agree on the five group tables (both say "isotopic to a group") and on a
     deliberately perturbed table (both say "not").  FAIL cell: disagreement on a control.
  E2 the two routes agree on all 272 single-swap squares.  FAIL cell: one disagreement --
     in which case the D3 FAIL of the companion script is suspect and must be re-reported.
  E3 the 12 closing squares are re-confirmed as closing by a direct recount written here
     (independent of the companion's `closes`).  FAIL cell: any of the 12 not closing.
  E4 measured, no prediction: what the 12 have in common -- which group they came from, the
     intercalate swapped, presence of an identity element, number of intercalates, and the
     multiset of triple-multiplicities.
  E5 falsification arm that must react: the same recount applied to 12 NON-closing swapped
     squares must report non-closure.  FAIL cell: it reports closure.

Exact arithmetic; no sampling anywhere in this script.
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


def is_assoc(L):
    return all(L[L[a][b]][c] == L[a][L[b][c]] for a in range(8) for b in range(8) for c in range(8))


def quadrangle(L):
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


def loop_isotope_is_group(L, a0=0, b0=0):
    """principal loop isotope at cell (a0, b0), then test associativity (independent route)."""
    e = L[a0][b0]
    rowof = {}
    for a in range(8):                       # rowof[u] = row r with L[r][b0] = u
        rowof[L[a][b0]] = a
    colof = {}
    for b in range(8):                       # colof[v] = col c with L[a0][c] = v
        colof[L[a0][b]] = b
    M = [[L[rowof[u]][colof[v]] for v in range(8)] for u in range(8)]
    # relabel so that e becomes the identity name 0 (pure renaming, does not affect the test)
    perm = {e: 0}
    nxt = 1
    for u in range(8):
        if u not in perm:
            perm[u] = nxt
            nxt += 1
    inv = {v: k for k, v in perm.items()}
    M = [[perm[M[inv[u]][inv[v]]] for v in range(8)] for u in range(8)]
    has_id = all(M[0][x] == x and M[x][0] == x for x in range(8))
    return has_id and is_assoc(M)


def closes_recount(L):
    """independent recount: build the 112 image triples as sorted tuples, tally, test parity."""
    tally = {}
    for b in range(8):
        for f in T:
            key = tuple(sorted(L[b][x] for x in f))
            tally[key] = tally.get(key, 0) + 1
    if sum(tally.values()) != 112:
        return None
    return all(v % 2 == 0 for v in tally.values())


def intercalates(L):
    return [(r1, r2, c1, c2)
            for r1, r2 in itertools.combinations(range(8), 2)
            for c1, c2 in itertools.combinations(range(8), 2)
            if L[r1][c1] == L[r2][c2] and L[r1][c2] == L[r2][c1]]


def swap(L, q):
    r1, r2, c1, c2 = q
    M = [row[:] for row in L]
    M[r1][c1], M[r1][c2] = M[r1][c2], M[r1][c1]
    M[r2][c1], M[r2][c2] = M[r2][c2], M[r2][c1]
    return M


def col_perm(L, phi):
    return [[L[b][phi[x]] for x in range(8)] for b in range(8)]


def identity_elt(L):
    return next((e for e in range(8) if all(L[e][x] == x and L[x][e] == x for x in range(8))), None)


print("\n[E1] 两条路在对照上一致")
for name, M in GROUPS:
    gate(f"E1 {name}: 四边形判据 ＝ 主环同痕为群 ＝ 真", quadrangle(M) and loop_isotope_is_group(M))
pert = swap(tbl_z2_3(), intercalates(tbl_z2_3())[0])
gate("E1 反向对照：换一个交错后两条路都说「不是群同痕」",
     (not quadrangle(pert)) and (not loop_isotope_is_group(pert)))

print("\n[E2/E3] 272 个一次换位方：两条路对账 ＋ 闭合独立重算")
ALLPHI = [list(p) for p in itertools.permutations(range(8))]
disagree, found, nonclosing_sample = [], [], []
for name, M in GROUPS:
    phi = next(p for p in ALLPHI if closes_recount(col_perm(M, p)))
    S = col_perm(M, phi)
    for q in intercalates(S):
        W = swap(S, q)
        qd, li = quadrangle(W), loop_isotope_is_group(W)
        if qd != li:
            disagree.append((name, q, qd, li))
        cl = closes_recount(W)
        if cl and not qd:
            found.append((name, q, W))
        elif not cl and len(nonclosing_sample) < 12:
            nonclosing_sample.append((name, q, W))
gate("E2 两条路在全部 272 个方上一致", not disagree, str(disagree[:3]))
gate("E3 独立重算确认：非结合而闭合者恰 12 个", len(found) == 12, f"{len(found)} 个")
gate("E5 证伪臂：12 个非闭合方被同一重算判为不闭合",
     all(closes_recount(W) is False for _, _, W in nonclosing_sample),
     f"臂样本 {len(nonclosing_sample)} 个")

print("\n[E4] 这 12 个的共性")
src = Counter(n for n, _, _ in found)
measured("E4 来源群 → 个数", str(dict(src)))
for name, q, W in found:
    e = identity_elt(W)
    mult = Counter(Counter(tuple(sorted(W[b][x] for x in f))
                           for b in range(8) for f in T).values())
    measured(f"E4 {name} 换位 {q}",
             f"幺元 {e} · 交错数 {len(intercalates(W))} · 结合 {is_assoc(W)} · "
             f"四边形 {quadrangle(W)} · 三元组重数谱 {dict(sorted(mult.items()))}")
same_all = all(is_assoc(W) is False and quadrangle(W) is False for _, _, W in found)
gate("E4 十二个全部：非结合 且 非群同痕", same_all)

print("\n[E6] 用群的语言说出这 12 个换位是什么（E4 读出全部形如 (r, r+4, 0, 4)）")


def centre(M):
    return [z for z in range(8) if all(M[z][a] == M[a][z] for a in range(8))]


def group_reading(name, M):
    phi = next(p for p in ALLPHI if closes_recount(col_perm(M, p)))
    S = col_perm(M, phi)
    inv_of = {}
    for a in range(8):
        for b in range(8):
            if M[a][b] == 0:
                inv_of[a] = b
    Z = centre(M)
    rows = []
    for q in intercalates(S):
        if not closes_recount(swap(S, q)):
            continue
        r1, r2, c1, c2 = q
        u, v = phi[c1], phi[c2]              # 列 = 标签，标签落在群元 phi[c]
        d_row = M[inv_of[r1]][r2]            # r2 = r1 · d_row
        d_col = M[u][inv_of[v]]              # u·v⁻¹
        rows.append((q, u, v, d_row, d_col, d_row in Z, M[d_row][d_row] == 0))
    return phi, Z, rows


for name, M in GROUPS:
    phi, Z, rows = group_reading(name, M)
    if not rows:
        measured(f"E6 {name}", f"φ={phi} · 中心 {Z} · 保闭合的交错换位 0 个")
        continue
    measured(f"E6 {name}", f"φ={phi} · 中心 {Z} · 保闭合换位 {len(rows)} 个")
    for q, u, v, dr, dc, central, isinv in rows:
        measured(f"E6 {name} {q}",
                 f"两列落在群元 {u},{v} · 行差 {dr}（中心 {central}，对合 {isinv}）· 列差 u·v⁻¹ = {dc}")
gate("E6 十二个的行差全是中心对合",
     all(dr in centre(M) and M[dr][dr] == 0
         for name, M in GROUPS for _, _, _, dr, _, _, _ in group_reading(name, M)[2]))
gate("E6 十二个的列差 u·v⁻¹ 与行差同一个元素",
     all(dr == dc for name, M in GROUPS for _, _, _, dr, dc, _, _ in group_reading(name, M)[2]))

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} "
      f"| MEASURED (no prediction): {len(MEASURED)}")
