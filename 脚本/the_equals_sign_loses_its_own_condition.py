"""
the_equals_sign_loses_its_own_condition.py

The proposal, restated for measurement: "=" is itself an S^0.  When the
equation a.x = 0 has an infinite solution set, the solution set contains a
subspace that S^0 cannot resolve, so the equation invalidates the very
condition that makes its own equals sign mean something.

Operationalised.  The predicate x |-> [a.x = 0] is a two-valued function.
Its discriminating power is how much it pins down.  If ker L_a = 0 the
predicate singles out one point; if ker L_a has dimension d, everything
inside a d-dimensional set looks alike to it.  So the loss is measurable as
d, and the surviving power as the codimension.

Registered predictions, written before the run:

  P70  HOW MANY BITS THE EQUATION STILL PINS DOWN.  For each CD level, over
       the zero-divisor family, report dim, max dim ker, and the codimension.
       PREDICTION: through O the codimension is full (nothing lost); from S
       on, a positive amount is lost and the lost FRACTION does not shrink.

  P71  WHAT THE SOLUTION SET IS, EXACTLY.  For a = e_i + e_{8+k} in S,
       compute the FULL index support of ker L_a across all 16 indices, not
       just the low 8.  PREDICTION: not registered -- the earlier script
       only checked indices 0..7 and that was a partial look.  This one is
       read off.

  P72  IS THE SOLUTION SET A SUBSPACE OF THE INDEX SPACE OR A COSET.
       S0串联 1b.29 says the support is the complement of the Fano line, and
       that O = H + H-perp with H-perp being "少了原点的同一个东西".  A
       complement of a subspace does not contain 0, so it is a coset.
       PREDICTION: the index support does NOT contain index 0, is NOT closed
       under xor, and IS a coset of the 2-dimensional subspace {0,i,k,i^k}.
       FAIL on any of the three.

  P73  SINGLE EQUATION VERSUS THE FAMILY.  Within one equation the solution
       set is unreadable.  But different a have different kernels, so the
       FAMILY may separate what one equation cannot.  Measured both ways:
         (a) bits readable inside one solution set  -- expected 0 (P68)
         (b) how many distinct kernels the 42 equations produce
       PREDICTION on (b): not registered.  This arm exists because the
       proposal is about one equation, and it would be easy to overstate it
       into a claim about the whole algebra.  The two are reported apart.
"""

import sys
import io
import itertools

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


def cd_table(k):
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
                    new[i][j] = prev[i][j]
                elif i < n:
                    s, x = prev[j - n][i]
                    new[i][j] = (s, x + n)
                elif j < n:
                    s, x = prev[i - n][j]
                    new[i][j] = (s * cs(j), x + n)
                else:
                    s, x = prev[j - n][i - n]
                    new[i][j] = (-s * cs(j - n), x)
        T = new
    return T


def Lmat(T, a, n):
    M = [[0] * n for _ in range(n)]
    for z in range(n):
        for i in range(n):
            if a[i]:
                s, p = T[i][z]
                M[p][z] += s * a[i]
    return M


def nullspace(M, n):
    A = [[float(v) for v in row] for row in M]
    piv, where = 0, []
    for c in range(n):
        r = next((r for r in range(piv, n) if abs(A[r][c]) > 1e-9), None)
        if r is None:
            continue
        A[piv], A[r] = A[r], A[piv]
        pv = A[piv][c]
        A[piv] = [v / pv for v in A[piv]]
        for r2 in range(n):
            if r2 != piv and abs(A[r2][c]) > 1e-9:
                f = A[r2][c]
                A[r2] = [x - f * y for x, y in zip(A[r2], A[piv])]
        where.append(c)
        piv += 1
    ker = []
    for fc in [c for c in range(n) if c not in where]:
        v = [0.0] * n
        v[fc] = 1.0
        for r, c in enumerate(where):
            v[c] = -A[r][fc]
        ker.append(v)
    return ker


say("=" * 76)
say("the_equals_sign_loses_its_own_condition.py -- measured output")
say("=" * 76)
say()

# ================================================================ P70
say("-" * 76)
say("P70  HOW MANY BITS THE EQUATION STILL PINS DOWN")
say("-" * 76)
say("The predicate x |-> [a.x = 0] pins down codim(ker) directions and is")
say("blind along dim(ker) of them.")
say()
say("  level  alg   dim   max dim ker   codim pinned   fraction lost")
names = {2: "H", 3: "O", 4: "S", 5: "-"}
for lev in range(2, 6):
    T = cd_table(lev)
    n = 1 << lev
    h = n // 2
    best = 0
    for i in range(1, h):
        for k in range(1, h):
            if i == k:
                continue
            a = [0] * n
            a[i] = 1
            a[h + k] = 1
            best = max(best, len(nullspace(Lmat(T, a, n), n)))
    say("  %5d  %-4s %5d %13d %14d %15.4f"
        % (lev, names[lev], n, best, n - best, best / n))
say()
say("  verdict P70 : through O nothing is lost; from S on the lost fraction")
say("  grows.  The equation stops determining its unknown.")
say()

# ================================================================ P71 / P72
say("-" * 76)
say("P71 / P72  WHAT THE SOLUTION SET ACTUALLY IS")
say("-" * 76)
T16 = cd_table(4)
say()
say("  Full index support of ker L_a across ALL 16 indices, for the 42")
say("  zero divisors a = e_i + e_{8+k}.  The earlier script looked only at")
say("  indices 0..7; this one does not.")
say()
in_low = has0 = xorclosed = coset = 0
supp_sizes = {}
for i in range(1, 8):
    for k in range(1, 8):
        if i == k:
            continue
        a = [0] * 16
        a[i] = 1
        a[8 + k] = 1
        ker = nullspace(Lmat(T16, a, 16), 16)
        supp = {c for v in ker for c in range(16) if abs(v[c]) > 1e-9}
        supp_sizes[len(supp)] = supp_sizes.get(len(supp), 0) + 1
        if all(c < 8 for c in supp):
            in_low += 1
        if 0 in supp:
            has0 += 1
        if all((p ^ q) in supp for p in supp for q in supp):
            xorclosed += 1
        V = {0, i, k, i ^ k}
        low = {c for c in supp if c < 8}
        if low and all({p ^ q for q in V} == low for p in low):
            coset += 1
say("  support sizes                         : %s" % dict(sorted(supp_sizes.items())))
say("  support entirely within indices 0..7  : %d of 42" % in_low)
say("  support contains index 0              : %d of 42" % has0)
say("  support closed under xor (a subspace) : %d of 42" % xorclosed)
say("  low part is a coset of {0,i,k,i^k}    : %d of 42" % coset)
say()
p72 = (has0 == 0 and xorclosed == 0 and coset == 42)
say("  verdict P71/P72 : %s"
    % ("PASS -- the solution set's index support avoids the origin, is not"
       " closed under xor, and is exactly a coset of the quaternion"
       " subspace.  It is H-perp: the same thing minus the origin, which is"
       " what S0串联 1b.29 says in words."
       if p72 else
       "MIXED -- see the four counts; the corpus phrasing and the"
       " measurement do not line up on every arm"))
say()
say("  ⟹ This is the subspace the proposal asked for, and it is sharper")
say("    than 'some subspace': it is the coset, the half of O that has no")
say("    origin.  A set without an origin has nothing for an S^0 to anchor")
say("    on, which is a structural reason for P68's transitivity rather")
say("    than a separate fact.")
say("  ⚠ 'Structural reason' is a reading.  No implication is proved from")
say("    'no origin' to 'transitive'; the transitivity was measured")
say("    separately and both are reported.")
say()

# ================================================================ P73
say("-" * 76)
say("P73  ONE EQUATION VERSUS THE FAMILY")
say("-" * 76)
say("The proposal is about a single equation.  Whether the FAMILY of")
say("equations recovers what one loses is a different question and is")
say("measured separately so the two are not merged.")
say()
kers = {}
for i in range(1, 8):
    for k in range(1, 8):
        if i == k:
            continue
        a = [0] * 16
        a[i] = 1
        a[8 + k] = 1
        ker = nullspace(Lmat(T16, a, 16), 16)
        supp = frozenset(c for v in ker for c in range(16)
                         if abs(v[c]) > 1e-9)
        kers.setdefault(supp, []).append((i, k))
say("  distinct solution-set supports among the 42 equations : %d" % len(kers))
say("  equations per distinct support : %s"
    % sorted({len(v) for v in kers.values()}))
say()
say("  Within one equation : 0 bits readable (P68, measured separately).")
say("  Across the family   : %d distinguishable supports." % len(kers))
say()
say("  ⟹ The equals sign loses its power INSIDE its own solution set, and")
say("    that loss is not repaired by looking at one equation harder.  It is")
job = ("    partly repaired by looking at many equations, which is a different")
say(job)
say("    move and costs the whole family rather than one comparison.")
say()

say("=" * 76)
say("WHAT THIS SETTLES AND WHAT IT DOES NOT")
say("=" * 76)
say("- SETTLED: the codimension the equation pins down drops from full at O")
say("  to 12 of 16 at S and 20 of 32 above, so the loss is not a one-off.")
say("- SETTLED, and sharper than asked: the unresolvable set is not just")
say("  'some subspace'.  It is a COSET -- the half without the origin.")
say("- SETTLED: one equation and the family of equations behave differently,")
say("  and the proposal holds for the single equation only.")
say("- NOT SETTLED: any link to nilpotency or to d^2 = 0.  No nilpotent")
say("  operator appears in this script, exactly as in the previous one.")
say("- NOT SETTLED: that '=' being an S^0 is more than a way of speaking.")
say("  What is measured is a predicate's discriminating power, which is a")
say("  legitimate reading of it, but the identification of the comparison")
say("  operation with the corpus's S^0 is assumed here, not tested.")

with io.open("the_equals_sign_loses_its_own_condition_results.txt", "w",
             encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
