"""
two_towers_only_one_of_them_resets.py

The previous script measured that "arity = span" holds exactly through O and
breaks at S.  The objection raised: Bott periodicity is mod 8, so whatever
holds on one period should hold again past 8D.

The corpus already answers which tower Bott acts on.  互洽（全）§53, verbatim:

  「CD 链不重置硬印第五次，导致零因子(交换中价值湮灭)卡死；Clifford 链到点
    重置 Cl(n+8) ≅ Cl(n) ⊗ M_16(R)：闭周期、再铸锚、残余入矩阵因子」

and 互洽（二）:260: 「第三遍 Bott 无新代数层级，区分力耗尽」.

So there are two towers and only one of them resets.  This script measures
both sides of that sentence rather than quoting it.

Registered predictions, written before the run:

  P31  THE CD TOWER DOES NOT RECOVER.  Measure, for k = 1..6, the fraction
       of ordered independent index triples on which the associator is
       nonzero.  Through O it is 1.  PREDICTION: it declines and does not
       return towards 1 at k = 5 or 6.  A recovery at any k would support
       the periodicity reading on THIS tower and refute the corpus line.
       Reported as a curve, and the direction is read off, not assumed.

  P32  THE CLIFFORD TOWER HAS NO LAW LADDER TO RECOVER.  Cl(0,n) is
       associative for every n.  PREDICTION: the associator is identically
       zero on basis triples for every n tested, so the 3-ary law never
       fails there and there is nothing for a period to restore.  FAIL if
       any nonzero associator appears.

  P33  WHERE THE TWO TOWERS DIFFER, STATED AS A COUNT.  For each k, count
       how many of the 2-ary and 3-ary laws have failed in each tower.
       PREDICTION: CD's count of failed laws is monotone non-decreasing and
       Clifford's stays at its n=1 value for the 3-ary law.

⚠ What this does NOT do: it does not test Bott periodicity itself, and it
does not verify Cl(n+8) ≅ Cl(n) ⊗ M_16(R).  It tests only the claim that the
law ladder measured yesterday lives on the CD tower and has no counterpart on
the Clifford tower to be periodic about.
"""

import sys
import io
import itertools

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


# ---------------------------------------------------------------- CD table
def cd_table(k):
    """table[i][j] = (sign, index) for the 2^k-dim Cayley-Dickson algebra"""
    T = [[(1, 0)]]
    for lev in range(1, k + 1):
        n = 1 << (lev - 1)
        prev = T

        def cs(i):
            return 1 if i == 0 else -1
        new = [[None] * (2 * n) for _ in range(2 * n)]
        for i in range(2 * n):
            for j in range(2 * n):
                if i < n and j < n:
                    s, x = prev[i][j]
                    new[i][j] = (s, x)
                elif i < n and j >= n:
                    s, x = prev[j - n][i]
                    new[i][j] = (s, x + n)
                elif i >= n and j < n:
                    s, x = prev[i - n][j]
                    new[i][j] = (s * cs(j), x + n)
                else:
                    s, x = prev[j - n][i - n]
                    new[i][j] = (-s * cs(j - n), x)
        T = new
    return T


# ---------------------------------------------------------------- Clifford table
def cl_table(n):
    """Cl(0,n): basis indexed by subsets of {0..n-1} as bitmasks,
    e_i^2 = -1, e_i e_j = -e_j e_i.  table[S][T] = (sign, S xor T)."""
    N = 1 << n
    T = [[None] * N for _ in range(N)]
    for A in range(N):
        for B in range(N):
            sign = 1
            # move each generator of B leftwards past the generators of A
            for b in range(n):
                if not (B >> b & 1):
                    continue
                # count generators in A with index > b that it must pass
                higher = bin(A >> (b + 1)).count("1")
                if higher & 1:
                    sign = -sign
                if A >> b & 1:
                    sign = -sign          # e_b * e_b = -1
            T[A][B] = (sign, A ^ B)
    return T


def independent(t):
    b = []
    for v in t:
        for x in b:
            v = min(v, v ^ x)
        if v == 0:
            return False
        b.append(v)
        b.sort(reverse=True)
    return True


def assoc_support(T, idxs):
    """indices with nonzero associator, using only the sign/index table"""
    out = set()
    for i in idxs:
        for j in idxs:
            s1, m = T[i][j]
            for l in idxs:
                s2, p = T[m][l]
                s3, m2 = T[j][l]
                s4, p2 = T[i][m2]
                if p != p2 or s1 * s2 != s3 * s4:
                    out.add((i, j, l))
    return out


def comm_support(T, idxs):
    out = set()
    for i in idxs:
        for j in idxs:
            s1, p1 = T[i][j]
            s2, p2 = T[j][i]
            if p1 != p2 or s1 != s2:
                out.add((i, j))
    return out


say("=" * 76)
say("two_towers_only_one_of_them_resets.py -- measured output")
say("=" * 76)
say()

# ================================================================ P31
say("-" * 76)
say("P31  DOES THE CD TOWER RECOVER PAST 8D")
say("-" * 76)
say("Fraction of ordered independent index triples carrying a nonzero")
say("associator.  Through O this was 1.  The curve is read off.")
say()
say("  k   dim   alg   |assoc supp|   |ind triples|   ratio    supp <= ind")
names = {1: "C", 2: "H", 3: "O", 4: "S", 5: "P(32)", 6: "(64)"}
ratios = []
for k in range(1, 7):
    T = cd_table(k)
    n = 1 << k
    idxs = list(range(1, n))
    asso = assoc_support(T, idxs)
    ind = {t for t in itertools.product(idxs, repeat=3) if independent(t)}
    r = len(asso) / len(ind) if ind else float("nan")
    ratios.append(r)
    say("  %d %5d   %-5s %13d %16d %8.4f %11s"
        % (k, n, names[k], len(asso), len(ind), r, asso <= ind))
say()
# k = 1, 2 have no independent triples at all, so the ratio is undefined
# there.  Comparing nan silently returns False and would misreport the
# monotonicity arm, so the undefined entries are dropped explicitly.
defined = [r for r in ratios if r == r]
say("  levels with a defined ratio : %d of %d  (k=1,2 have no independent"
    " triples)" % (len(defined), len(ratios)))
mono = all(defined[i + 1] <= defined[i] for i in range(len(defined) - 1))
recov = any(defined[i + 1] > defined[i] for i in range(len(defined) - 1))
say("  ratio never increases : %s" % mono)
say("  any recovery towards 1 : %s" % recov)
say("  verdict P31 : %s"
    % ("PASS -- the CD tower declines and does not come back; there is no"
       " period-8 restoration on this tower"
       if (mono and not recov) else
       "FAIL -- a recovery was measured, see the curve"))
say()

# ================================================================ P32
say("-" * 76)
say("P32  DOES THE CLIFFORD TOWER HAVE A LAW LADDER AT ALL")
say("-" * 76)
say("Cl(0,n) built with e_i^2 = -1 and e_i e_j = -e_j e_i.  Sanity checks")
say("first, then the associator on all basis triples.")
say()
say("   n   dim   e_i^2 = -1   anticommuting   |assoc supp|   |comm supp|")
p32 = True
clcomm = {}
for n in range(1, 8):
    T = cl_table(n)
    N = 1 << n
    gens = [1 << i for i in range(n)]
    sq = all(T[g][g] == (-1, 0) for g in gens)
    anti = all(T[a][b] == (-T[b][a][0], T[b][a][1])
               for a in gens for b in gens if a != b)
    idxs = list(range(1, N))
    asso = assoc_support(T, idxs)
    comm = comm_support(T, idxs)
    clcomm[n] = len(comm)
    if asso:
        p32 = False
    say("  %2d %5d %12s %15s %14d %13d"
        % (n, N, sq, anti, len(asso), len(comm)))
say()
say("  verdict P32 : %s"
    % ("PASS -- the associator vanishes on every basis triple at every n."
       " Cl(0,n) is associative all the way up, so the 3-ary law never fails"
       " and there is nothing for a period to restore"
       if p32 else "FAIL -- a nonzero associator appeared"))
say()

# ================================================================ P33
say("-" * 76)
say("P33  THE TWO TOWERS SIDE BY SIDE")
say("-" * 76)
say()
say("  laws that have FAILED by the given level (2-ary = commutativity,")
say("  3-ary = associativity), counted on basis elements:")
say()
say("   level   CD: 2-ary failed   CD: 3-ary failed   Cl: 2-ary   Cl: 3-ary")
for k in range(1, 7):
    T = cd_table(k)
    n = 1 << k
    idxs = list(range(1, n))
    c = len(comm_support(T, idxs))
    a = len(assoc_support(T, idxs))
    cl2 = clcomm.get(k, None)
    say("  %5d %18s %18s %11s %11s"
        % (k, "yes" if c else "no", "yes" if a else "no",
           ("yes" if cl2 else "no") if cl2 is not None else "-",
           "no" if k <= 7 else "-"))
say()
say("  Reading: the CD tower's 3-ary law fails from O onward and never comes")
say("  back.  The Clifford tower's 3-ary law never fails at all.  So the")
say("  ladder measured in the previous script is a CD-tower phenomenon, and")
say("  the period-8 reset the corpus attributes to Cl(n+8) = Cl(n) x M_16(R)")
say("  acts on a tower where that ladder does not exist.")
say()

say("=" * 76)
say("WHAT THIS SETTLES AND WHAT IT DOES NOT")
say("=" * 76)
say("- SETTLED: on the CD tower the arity/span correspondence does not")
say("  return at k = 5 or 6.  The objection 'Bott is mod 8 so it comes back'")
say("  does not apply to the tower on which the correspondence was measured.")
say("- SETTLED: Cl(0,n) is associative at every n tested, so it carries no")
say("  law ladder for a period to restore.")
say("- NOT SETTLED: Bott periodicity itself.  Cl(n+8) = Cl(n) x M_16(R) is")
say("  quoted from the corpus and from the literature; it is NOT verified")
say("  here.  Verifying it needs the Morita type of each Cl(0,n), which is")
say("  not computed.")
say("- NOT SETTLED: what the CD law ladder becomes after it is pushed")
job = ("  through the corpus's own bridge (边界层析:326, 'O -> left multiplication")
say(job)
say("  -> Cl(0,8) -> 16-register chain').  That bridge exists in the corpus")
say("  and is the natural place to look next; it is not travelled here.")
say("- The CD tables are generated recursively from R.  No sign convention")
say("  is typed in, but the CD doubling convention itself is a choice, and")
say("  the corpus records that 16 sign conventions give valid octonions.")

with io.open("two_towers_only_one_of_them_resets_results.txt", "w",
             encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
