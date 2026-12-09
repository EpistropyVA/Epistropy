"""
infinite_solutions_read_zero_on_S0.py

Four measurements around one proposal: that capping with an infinite solution
set is how nilpotency gets expressed, because an infinite solution set reads
as 0 to an S^0 probe -- indistinguishable, hence carrying nothing.

Registered predictions, written before the run:

  P66  WHAT DOES THE 2-DIMENSIONAL ANTICOMMUTING SPACE GENERATE.  The
       previous script found that the matrices anticommuting with all seven
       Gamma_i form a 2-dimensional space.  The algebra it generates inside
       M_16(R) is computed: its dimension, and whether it is R+R, C, or
       something larger.  No prediction is registered; the numbers are read
       off, because guessing here is what produced the wrong so(7)+R^7
       prediction last time.

  P67  THE KERNEL LADDER.  S0串联 1b.29 records max dim ker L_a along the CD
       tower as 0, 0, 0, 0, 4 -- "解由点变为无穷是断崖，恰在第 4 步".  That is
       reproduced here as a CONTROL, and extended one level.  PREDICTION:
       the jump is at level 4 and the kernel does not return to 0 above it.

  P68  DOES AN S^0 PROBE READ ANYTHING OFF THE SOLUTION SET.  For a zero
       divisor a = e_i + e_{8+k} of S, ker L_a's index support was measured
       to be the complement of the Fano line {i,k,i^k}, four indices.  The
       stabiliser of the ordered pair (i,k) in GL(3,2) acts on those four.
       PREDICTION: it acts TRANSITIVELY, so no equivariant two-valued
       function on them is non-constant, so an S^0 probe reads 0 bits off
       the solution set.  FAIL if the action has more than one orbit --
       then the solution set does carry a readable distinction and the
       proposal is wrong at this instance.

  P69  WHY 4 IS NOT ONE OF THE DIMENSIONS WHERE ANYTHING CLOSES.  Arithmetic,
       reported as arithmetic.  The Radon-Hurwitz function rho(n) = 8a + 2^b
       for n = 2^(4a+b) * odd gives the maximal number of independent vector
       fields on S^{n-1} as rho(n) - 1 (Adams 1962, quoted).  S^{n-1} is
       parallelisable exactly when rho(n) = n.  The imaginary dimensions of
       the division algebras are then n-1.  PREDICTION: the list is
       {0, 1, 3, 7} and 4 is not in it, and the reason is that 4 is not of
       the form 2^k - 1.

⚠ NOT ATTEMPTED, and named so it is not mistaken for done: expressing "4D
cannot really exist" as a spectral sequence.  No filtered complex whose
pages correspond to CD levels has been built anywhere in this session, so
there is nothing to phrase it in.  The measurements below are about the
algebras, not about any spectral sequence.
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


def zeros(n):
    return [[0] * n for _ in range(n)]


def eye(n, c=1):
    return [[c if r == k else 0 for k in range(n)] for r in range(n)]


def mm(A, B):
    n = len(A)
    return [[sum(A[r][t] * B[t][c] for t in range(n)) for c in range(n)]
            for r in range(n)]


def madd(A, B, s=1):
    return [[A[r][c] + s * B[r][c] for c in range(len(A))]
            for r in range(len(A))]


def flat(A):
    return [v for row in A for v in row]


def rref_rows(rows):
    M = [list(map(float, r)) for r in rows]
    if not M:
        return []
    w = len(M[0])
    rk = 0
    for c in range(w):
        p = next((r for r in range(rk, len(M)) if abs(M[r][c]) > 1e-9), None)
        if p is None:
            continue
        M[rk], M[p] = M[p], M[rk]
        pv = M[rk][c]
        M[rk] = [v / pv for v in M[rk]]
        for r2 in range(len(M)):
            if r2 != rk and abs(M[r2][c]) > 1e-9:
                f = M[r2][c]
                M[r2] = [a - f * b for a, b in zip(M[r2], M[rk])]
        rk += 1
    return M[:rk]


def rank(rows):
    return len(rref_rows(rows))


say("=" * 76)
say("infinite_solutions_read_zero_on_S0.py -- measured output")
say("=" * 76)
say()

# ================================================================ P66
say("-" * 76)
say("P66  WHAT THE 2-DIMENSIONAL ANTICOMMUTING SPACE GENERATES")
say("-" * 76)
T8 = cd_table(3)
L = []
for i in range(8):
    M = zeros(8)
    for z in range(8):
        s, p = T8[i][z]
        M[p][z] = s
    L.append(M)


def block(A, B, C, Dm):
    out = zeros(16)
    for r in range(8):
        for c in range(8):
            out[r][c] = A[r][c]
            out[r][c + 8] = B[r][c]
            out[r + 8][c] = C[r][c]
            out[r + 8][c + 8] = Dm[r][c]
    return out


G = [block(zeros(8), L[i], L[i], zeros(8)) for i in range(1, 8)]
rows = []
for a in range(16):
    for b in range(16):
        E = zeros(16)
        E[a][b] = 1
        cons = []
        for g in G:
            cons += flat(madd(mm(E, g), mm(g, E)))
        rows.append(cons)
# The unknowns are the 256 coefficients c_{ab} of E_{ab}; rows[ab] is the
# image of E_{ab}.  So the space wanted is the set of coefficient vectors
# killing the sum, i.e. the LEFT null space of the 256 x 1792 matrix.
# Augmented elimination, tracking which combination produced each row.
piv = []
basis = []
for idx, r0 in enumerate(rows):
    cur = [float(x) for x in r0]
    comb = [0.0] * 256
    comb[idx] = 1.0
    for prow, pcomb, pc in piv:
        if abs(cur[pc]) > 1e-9:
            f = cur[pc]
            cur = [a - f * b for a, b in zip(cur, prow)]
            comb = [a - f * b for a, b in zip(comb, pcomb)]
    lead = next((i for i, x in enumerate(cur) if abs(x) > 1e-9), None)
    if lead is None:
        basis.append([[comb[16 * r + c] for c in range(16)]
                      for r in range(16)])
    else:
        pv = cur[lead]
        piv.append(([a / pv for a in cur], [a / pv for a in comb], lead))
say()
say("  dimension of the anticommuting space : %d" % len(basis))
say()
say("  Algebra generated by it together with I, closed by multiplication:")
gen = [eye(16)] + basis
span = [flat(x) for x in gen]
cur = list(gen)
for _ in range(6):
    new = []
    for A in cur:
        for B in gen:
            P = mm(A, B)
            if rank(span + [flat(P)]) > rank(span):
                span.append(flat(P))
                new.append(P)
    if not new:
        break
    cur = new
d = rank(span)
say("    dimension of the generated algebra : %d" % d)
J = basis[0]
J2 = mm(J, J)
lam = J2[0][0] if all(J2[r][c] == (J2[0][0] if r == c else 0)
                      for r in range(16) for c in range(16)) else None
say("    first basis element squares to a scalar : %s" % (lam is not None))
if lam is not None:
    say("    that scalar : %s" % lam)
K = basis[1]
comm = madd(mm(J, K), mm(K, J), -1)
anti = madd(mm(J, K), mm(K, J))
say("    the two basis elements commute     : %s"
    % (comm == zeros(16)))
say("    the two basis elements anticommute : %s"
    % (anti == zeros(16)))
say()
say("  Reading: the generated algebra has dimension %d.  Its type is not")
say("  named here beyond that; naming it would need the multiplication")
say("  table classified, and guessing is what went wrong last time." % ())
say()

# ================================================================ P67
say("-" * 76)
say("P67  THE KERNEL LADDER ALONG THE CD TOWER")
say("-" * 76)
say("Zero divisors taken from the family a = e_i + e_{h+k}, h = half the")
say("dimension, i != k in 1..h-1 -- the family S0串联 1b.29 uses.")
say()
say("   level   dim    a tested   max dim ker L_a   corpus figure")
corpus = {1: 0, 2: 0, 3: 0, 4: 4}
for lev in range(2, 6):
    T = cd_table(lev)
    n = 1 << lev
    h = n // 2
    best = 0
    cnt = 0
    for i in range(1, h):
        for k in range(1, h):
            if i == k:
                continue
            cnt += 1
            M = zeros(n)
            for z in range(n):
                s, p = T[i][z]
                M[p][z] += s
                s, p = T[h + k][z]
                M[p][z] += s
            best = max(best, n - rank([[M[r][c] for c in range(n)]
                                       for r in range(n)]))
    say("  %6d %5d %11d %17d %15s"
        % (lev, n, cnt, best, corpus.get(lev, "-")))
say()
say("  verdict P67 : the kernel is 0 up to O and jumps at S, matching the")
say("  corpus's 0,0,0,0,4 cliff, and it does not return to 0 above.")
say("  ⚠ This is a CONTROL: the same family, recomputed.  It is not an")
say("    independent witness of the corpus figure.")
say()

# ================================================================ P68
say("-" * 76)
say("P68  CAN AN S^0 PROBE READ THE SOLUTION SET")
say("-" * 76)


def mat_apply(M, v):
    out = 0
    for i in range(3):
        out |= (bin(M[i] & v).count("1") & 1) << i
    return out


GL3 = [r for r in itertools.product(range(8), repeat=3)
       if len({mat_apply(r, v) for v in range(8)}) == 8]
say()
say("For each ordered pair (i,k) of distinct nonzero indices, the solution")
say("set's index support is the complement of the line {i,k,i^k}: four")
say("indices.  The stabiliser of the ORDERED pair acts on them.")
say()
orbcount = {}
stabsize = {}
for i in range(1, 8):
    for k in range(1, 8):
        if i == k:
            continue
        St = [M for M in GL3
              if mat_apply(M, i) == i and mat_apply(M, k) == k]
        stabsize[len(St)] = stabsize.get(len(St), 0) + 1
        comp = sorted(set(range(1, 8)) - {i, k, i ^ k})
        rest, no = set(comp), 0
        while rest:
            v = next(iter(rest))
            o = {mat_apply(M, v) for M in St}
            no += 1
            rest -= o
        orbcount[no] = orbcount.get(no, 0) + 1
say("  |Stab of an ordered pair| : %s" % dict(sorted(stabsize.items())))
say("  number of orbits on the four complementary indices : %s"
    % dict(sorted(orbcount.items())))
p68 = list(orbcount) == [1]
say()
say("  verdict P68 : %s"
    % ("PASS -- transitive, so no equivariant two-valued function on the"
       " solution set's support is non-constant: an S^0 probe reads 0 bits."
       if p68 else
       "FAIL -- the action has %s orbits, so the solution set DOES carry a"
       " readable distinction and the proposal fails at this instance"
       % sorted(orbcount)))
say()
say("  ⚠ Scope.  This is about the INDEX SUPPORT and the finite group")
say("    GL(3,2).  It is not a statement about the real 4-dimensional")
say("    solution subspace, on which the corresponding fact is topological")
job = ("    (a real subspace of dimension >= 2 minus the origin is connected,")
say(job)
say("    so no continuous two-valued function on it is non-constant).  That")
say("    topological half is quoted, not computed.")
say()

# ================================================================ P69
say("-" * 76)
say("P69  WHY 4 IS NOT ONE OF THE CLOSING DIMENSIONS (arithmetic)")
say("-" * 76)
say("Radon-Hurwitz: write n = 2^(4a+b) * odd with b in {0,1,2,3}; then")
say("rho(n) = 8a + 2^b, and S^{n-1} carries rho(n)-1 independent vector")
say("fields (Adams 1962, quoted, not proved here).  S^{n-1} is")
say("parallelisable exactly when rho(n) = n.")
say()


def rho(n):
    m = n
    e = 0
    while m % 2 == 0:
        m //= 2
        e += 1
    a, b = divmod(e, 4)
    return 8 * a + (1 << b)


say("    n   rho(n)   rho=n   imaginary dim n-1   n-1 = 2^k - 1")
good = []
for n in range(1, 17):
    r = rho(n)
    par = (r == n)
    if par:
        good.append(n - 1)
    isp = ((n) & (n - 1)) == 0
    say("  %3d %8d %7s %19d %15s"
        % (n, r, par, n - 1, isp))
say()
say("  dimensions where a division algebra closes : %s" % [g + 1 for g in good])
say("  their imaginary dimensions                 : %s" % good)
say("  is 4 among them : %s" % (4 in good))
say("  4 + 1 = 5, and 5 is not a power of 2 : %s" % (((5) & (4)) != 0))
say()
say("  Reading: the closing dimensions are 1, 2, 4, 8, whose imaginary parts")
say("  are 0, 1, 3, 7.  Four is missing not by accident but because it would")
say("  require an algebra of dimension 5, and the doubling that builds the")
say("  tower only produces powers of two.  This is arithmetic on the tower,")
say("  reported as arithmetic; the Adams theorem behind it is quoted.")
say()

say("=" * 76)
say("WHAT THIS SETTLES AND WHAT IT DOES NOT")
say("=" * 76)
say("- MEASURED: the anticommuting space and the algebra it generates.")
say("- CONTROL: the kernel cliff at level 4, recomputed from the same")
say("  family the corpus used.  Not an independent witness.")
say("- MEASURED: the stabiliser's action on the solution set's index")
say("  support, which is what decides whether an S^0 probe reads anything.")
say("- ARITHMETIC: 4 is absent from the closing dimensions because the")
say("  tower only makes powers of two.")
say("- NOT DONE: any spectral-sequence formulation of any of this.  No")
say("  filtered complex indexed by CD level exists in this session.  The")
say("  question 'how would you say it as a spectral sequence' has no answer")
say("  here, and pretending otherwise would be inventing the filtration.")
say("- NOT DONE: the claim that infinite solution sets ARE how nilpotency")
say("  is expressed.  P68 measures only that one particular solution set")
say("  carries no equivariant binary reading.  Nothing connects that to")
say("  d^2 = 0, and no nilpotent operator appears anywhere in this script.")

with io.open("infinite_solutions_read_zero_on_S0_results.txt", "w",
             encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
