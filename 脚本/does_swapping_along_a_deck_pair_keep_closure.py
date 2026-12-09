r"""Does swapping along a deck pair keep closure?  Necessity versus sufficiency.

`W³ §1.6.5`: in the single-intercalate neighbourhood of one closing base square per order-8
group (lexicographically first closing column permutation phi), 12 of 272 swapped squares
still close, and all 12 are swaps along a deck pair: row difference = column difference =
a central involution iota, the two columns sitting on the group elements {e, iota}.
That shows "escapes => deck-pair swap" (necessity).  This script counts the converse:
of all deck-pair-shaped intercalates in the same base squares, how many keep closure?

Shape classes of an intercalate (r1, r2, c1, c2) of S = col_perm(M, phi), with u = phi[c1],
v = phi[c2] the group elements under the two columns:
  full  : r1^-1 r2 = u v^-1 = iota, iota a central involution, {u, v} = {e, iota}
  diag  : r1^-1 r2 = u v^-1 = iota, iota a central involution (columns unrestricted)
Closure = every image triple of the 8 rows x 14 faces (Fano lines ∪ multiplicative twin)
has even multiplicity -- the closed₃ of `W³ §1.6`.

Predictions registered before the run.
  Q1  reproduction: 272 intercalates in total; 12 swapped squares close (Z4xZ2 4 · Z8 4 ·
      dihedral 4 · Z2^3 0 · Q8 0); all 12 lie in the full class.
  Q2  main cell: full-class swaps that keep closure -- Q8 0, Z2^3 0 (the full class is
      non-empty in both).  FAIL cell: either count > 0, or either class empty.
  Q3  hence "deck-pair swap => closure" fails: some full-class swap breaks closure.
  Q4  measured, no prediction: per group the full / diag class sizes and keepers; for
      Z4xZ2 the keepers per central involution.
Falsification arm (must react): the same keeper counter must return 4 on Z8 and on the
dihedral group (full class).  FAIL cell: 0 there -- a counter that never says "closes"
would also give the Q2 zeros.
Exact arithmetic; no sampling.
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


def closes(L):
    tally = Counter(tuple(sorted(L[b][x] for x in f)) for b in range(8) for f in T)
    return sum(tally.values()) == 112 and all(v % 2 == 0 for v in tally.values())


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


ALLPHI = [list(p) for p in itertools.permutations(range(8))]
total_ic, total_keep = 0, 0
keep_by_group, full_by_group, diag_by_group, keep_outside_full = {}, {}, {}, 0
z4z2_per_iota = Counter()
for name, M in GROUPS:
    e = next(z for z in range(8) if all(M[z][a] == a for a in range(8)))
    invs = {a: next(b for b in range(8) if M[a][b] == e) for a in range(8)}
    Z = [z for z in range(8) if all(M[z][a] == M[a][z] for a in range(8))]
    central_inv = [z for z in Z if z != e and M[z][z] == e]
    phi = next(p for p in ALLPHI if closes(col_perm(M, p)))
    S = col_perm(M, phi)
    ics = intercalates(S)
    full_n = full_k = diag_n = diag_k = keep = 0
    for q in ics:
        r1, r2, c1, c2 = q
        u, v = phi[c1], phi[c2]
        d_row = M[invs[r1]][r2]
        d_col = M[u][invs[v]]
        kept = closes(swap(S, q))
        keep += kept
        in_diag = d_row == d_col and d_row in central_inv
        in_full = in_diag and {u, v} == {e, d_row}
        diag_n += in_diag
        diag_k += in_diag and kept
        full_n += in_full
        full_k += in_full and kept
        if kept and not in_full:
            keep_outside_full += 1
        if name == "Z4xZ2" and in_full:
            z4z2_per_iota[(d_row, kept)] += 1
    total_ic += len(ics)
    total_keep += keep
    keep_by_group[name] = keep
    full_by_group[name] = (full_n, full_k)
    diag_by_group[name] = (diag_n, diag_k)
    measured(f"{name}", f"phi={phi} · 中心对合 {central_inv} · 交错 {len(ics)} · 保闭合 {keep} · "
                        f"full 类 {full_n}（保 {full_k}） · diag 类 {diag_n}（保 {diag_k}）")

print("\n[Q1] reproduction")
gate("Q1 272 intercalates in total", total_ic == 272, str(total_ic))
gate("Q1 12 keep closure: Z4xZ2 4 · Z8 4 · dihedral 4 · Z2^3 0 · Q8 0",
     keep_by_group == {"Z2^3": 0, "Z4xZ2": 4, "Z8": 4, "二面体群(阶8)": 4, "Q8": 0}, str(keep_by_group))
gate("Q1 all 12 keepers lie in the full class", keep_outside_full == 0, f"outside {keep_outside_full}")

print("\n[Q2/Q3] converse: does a deck-pair swap keep closure?")
gate("Q2 Q8: full class non-empty, keepers 0", full_by_group["Q8"][0] > 0 and full_by_group["Q8"][1] == 0,
     str(full_by_group["Q8"]))
gate("Q2 Z2^3: full class non-empty, keepers 0", full_by_group["Z2^3"][0] > 0 and full_by_group["Z2^3"][1] == 0,
     str(full_by_group["Z2^3"]))
broken = sum(n - k for n, k in full_by_group.values())
gate("Q3 some full-class swap breaks closure", broken > 0, f"{broken} of {sum(n for n, _ in full_by_group.values())}")
measured("Q4 Z4xZ2 full class by central involution (iota, keeps) -> count", str(dict(sorted(z4z2_per_iota.items()))))

print("\n[falsification arm]")
gate("F1 keeper counter returns 4 on Z8 and on the dihedral group (full class)",
     full_by_group["Z8"][1] == 4 and full_by_group["二面体群(阶8)"][1] == 4,
     f"Z8 {full_by_group['Z8']} · 二面体 {full_by_group['二面体群(阶8)']}")

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} | MEASURED (no prediction): {len(MEASURED)}")
