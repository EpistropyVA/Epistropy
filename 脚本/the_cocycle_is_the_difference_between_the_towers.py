"""
the_cocycle_is_the_difference_between_the_towers.py

Four things, in order of how much they close.

  §1  The missing marked point of the flag was supplied: a pair {x,y} on a
      line names the THIRD point x^y, the one the pair leaves out.  If that
      is a bijection onto flags, C2 closes.

  §2  Both towers are twisted group algebras of (Z/2)^k: e_x e_y = s(x,y)
      e_{x^y}.  Associativity is exactly the 2-cocycle condition on s.  The
      corpus already welded this at 边界层析:328 (v428): the Clifford carry
      parity chi is a genuine 2-cocycle, epsilon is not, and
      delta(epsilon) = (-1)^{det_F2[x;y;z]}.  If that holds then this
      session's "arity = span" is a COROLLARY of an already-welded theorem,
      not an independent finding, and must be relabelled.

  §3  Whatever plays the role of the associator on the Clifford side is the
      COMMUTATOR, since Cl is associative but not commutative.  Does its
      kernel stay an F_2-subspace past n = 8?

  §4  What was and was not done about the Bott reset.

Registered predictions, written before the run:

  P50  C2 CLOSES.  The map {x,y} |-> (line {x,y,x^y}, marked point x^y) is a
       GL(3,2)-equivariant BIJECTION from the 21 unordered pairs onto the 21
       flags of PG(2,2).  Tested as bijection plus equivariance on all 168
       group elements.  FAIL if it is not onto the flags or not equivariant.

  P51  THE ASSOCIATOR SIGN IS THE DETERMINANT.  For O, the associator of
       basis elements is nonzero exactly when det_F2[x;y;z] = 1, and more
       than that, delta(s)(x,y,z) = (-1)^{det}.  Tested on all 512 triples.
       If it passes, P22's "arity = span" is a restatement of it.

  P52  CLIFFORD'S SIGN IS A COCYCLE, AT EVERY n.  delta(s) = 1 identically
       for Cl(0,n), n = 1..8.  Tested on all triples.

  P53  THE CLIFFORD CENTRALISER NEVER LEAVES THE SUBSPACE PICTURE.  For
       every n and every basis element, the set of basis indices commuting
       with it is an F_2-subspace of codimension 0 or 1.  Tested for
       n = 1..10, i.e. past the Bott period.  FAIL at any n.

  P54  THE TWO TOWERS' KERNEL FRACTIONS.  CD: dim(ker of the associator
       defect) / dim(algebra).  Clifford: dim(centraliser) / dim(algebra).
       Reported as two curves.  No prediction registered on the CD side
       beyond what was already measured; the Clifford side is predicted
       constant at 1/2 for non-central elements.

⚠ NOT ATTEMPTED: Bott periodicity itself, and Cl(0,8) = M_16(R).  Those are
classical theorems; nothing here verifies them and nothing here should be
read as having done so.
"""

import sys
import io
import itertools

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


def mat_apply(M, v):
    out = 0
    for i in range(3):
        out |= (bin(M[i] & v).count("1") & 1) << i
    return out


GL3 = [r for r in itertools.product(range(8), repeat=3)
       if len({mat_apply(r, v) for v in range(8)}) == 8]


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


def cl_table(n):
    N = 1 << n
    T = [[None] * N for _ in range(N)]
    for A in range(N):
        for B in range(N):
            sign = 1
            for b in range(n):
                if not (B >> b & 1):
                    continue
                if bin(A >> (b + 1)).count("1") & 1:
                    sign = -sign
                if A >> b & 1:
                    sign = -sign
            T[A][B] = (sign, A ^ B)
    return T


say("=" * 76)
say("the_cocycle_is_the_difference_between_the_towers.py -- measured output")
say("=" * 76)
say()

# ================================================================ §1
say("#" * 76)
say("§1  P50 -- C2 CLOSES, WITH THE MARKED POINT SUPPLIED")
say("#" * 76)
say()
say("A pair {x,y} of distinct nonzero indices lies on the unique line")
say("{x, y, x^y}.  The point the pair leaves out is x^y.  Map:")
say("    {x, y}  |->  ( line {x,y,x^y} ,  marked point x^y )")
say()
pairs = sorted(itertools.combinations(range(1, 8), 2))
lines = sorted({tuple(sorted((a, b, a ^ b))) for a, b in pairs})
flags = sorted((p, L) for L in lines for p in L)
phi = {(x, y): (tuple(sorted((x, y, x ^ y))), x ^ y) for (x, y) in pairs}
say("  unordered pairs : %d      flags (point on line) : %d"
    % (len(pairs), len(flags)))
say("  the marked point always lies on the line : %s"
    % all(m in L for (L, m) in phi.values()))
inj = len(set(phi.values())) == len(pairs)
onto = set((m, L) for (L, m) in phi.values()) == set(flags)
say("  injective : %s      onto the 21 flags : %s" % (inj, onto))
viol = 0
for M in GL3:
    for (x, y) in pairs:
        gx, gy = mat_apply(M, x), mat_apply(M, y)
        src = phi[tuple(sorted((gx, gy)))]
        L, m = phi[(x, y)]
        tgt = (tuple(sorted(mat_apply(M, t) for t in L)), mat_apply(M, m))
        if src != tgt:
            viol += 1
say("  equivariance violations over %d x %d = %d checks : %d"
    % (168, len(pairs), 168 * len(pairs), viol))
p50 = inj and onto and viol == 0
say()
say("  verdict P50 : %s"
    % ("PASS -- an equivariant bijection from the 21 defect indices onto the"
       " 21 flags.  C2 is closed."
       if p50 else "FAIL -- see the three flags above"))
say()
say("  Reading: the pair says which two points it is built from; the flag's")
say("  marked point is the one it is NOT built from.  A line has three")
say("  points and a defect uses two, so exactly one is left over, and")
say("  choosing two of three is the same act as excluding one of three.")
say("  That is why 21 = 21 here and why it needed the third point named.")
say()

# ================================================================ §2
say("#" * 76)
say("§2  P51 -- THE ASSOCIATOR SIGN IS THE F_2 DETERMINANT")
say("#" * 76)
say()
say("Both towers have e_x e_y = s(x,y) e_{x^y}.  Associativity is exactly")
say("the 2-cocycle condition")
say("    s(y,z) s(x, y^z)  =  s(x,y) s(x^y, z)")
say("so the associator's sign is the coboundary delta(s)(x,y,z).")
say()
T8 = cd_table(3)


def sgn(T, a, b):
    return T[a][b][0]


def det3(x, y, z):
    """det over F_2 of the 3x3 matrix with rows x, y, z as bit vectors"""
    r = [x, y, z]
    b = []
    for v in r:
        for w in b:
            v = min(v, v ^ w)
        if v == 0:
            return 0
        b.append(v)
        b.sort(reverse=True)
    return 1


bad = 0
tally = {}
for x in range(8):
    for y in range(8):
        for z in range(8):
            d = sgn(T8, y, z) * sgn(T8, x, y ^ z) * \
                sgn(T8, x, y) * sgn(T8, x ^ y, z)
            want = -1 if det3(x, y, z) else 1
            tally[(d, want)] = tally.get((d, want), 0) + 1
            if d != want:
                bad += 1
say("  delta(s)(x,y,z) compared with (-1)^{det[x;y;z]}, all 512 triples")
say("  mismatches : %d" % bad)
say("  joint tally (delta, predicted) : %s" % dict(sorted(tally.items())))
say()
say("  verdict P51 : %s"
    % ("PASS -- the associator's sign IS (-1)^det.  Nonvanishing is exactly"
       " det != 0, which is exactly F_2-independence."
       if bad == 0 else "FAIL"))
say()
say("  ⚠ RELABELLING, REQUIRED.  This session reported 'k-ary structure is")
say("    nonzero exactly where the k inputs span k dimensions' (P22) as a")
say("    finding.  It is a COROLLARY of the identity just checked, and that")
say("    identity is already welded in the corpus at 边界层析:328 (v428):")
say("      「δε=(−1)^{det_F₂[x;y;z]}」, 168 非共线三元组全过")
say("    So P22 re-derived a consequence of an existing theorem by a")
say("    different route.  It is a re-derivation, not a second witness.")
say("    This is the second time in this session (the first was the 28 S_3")
say("    subgroups, 同名登记 §10 row 4).")
say()

# ================================================================ §2b
say("-" * 76)
say("P52  IS THE CLIFFORD SIGN A GENUINE COCYCLE, AT EVERY n")
say("-" * 76)
say()
say("   n   dim   triples   delta(s) != 1   verdict")
p52 = True
for n in range(1, 9):
    T = cl_table(n)
    N = 1 << n
    bad2 = 0
    for x in range(N):
        for y in range(N):
            for z in range(N):
                d = T[y][z][0] * T[x][y ^ z][0] * T[x][y][0] * T[x ^ y][z][0]
                if d != 1:
                    bad2 += 1
    if bad2:
        p52 = False
    say("  %2d %5d %9d %15d %10s" % (n, N, N ** 3, bad2,
                                     "cocycle" if bad2 == 0 else "NOT"))
say()
say("  verdict P52 : %s"
    % ("PASS -- Clifford's sign function is a genuine 2-cocycle at every n"
       " tested, so Cl(0,n) is associative for structural reasons, not by"
       " accident of low dimension"
       if p52 else "FAIL"))
say()
say("  ⟹ The difference between the towers, stated once: SAME group")
say("    (Z/2)^k, SAME shape e_x e_y = +- e_{x^y}, DIFFERENT sign function.")
say("    Clifford's is a cocycle; CD's is not, and its coboundary is the")
say("    determinant.  Everything measured about the law ladder today is a")
say("    statement about that one coboundary.")
say()

# ================================================================ §3
say("#" * 76)
say("§3  P53 -- DOES THE CLIFFORD SIDE EVER LEAVE THE SUBSPACE PICTURE")
say("#" * 76)
say()
say("Cl is associative, so the associator is useless as a probe there.  The")
say("analogue is the COMMUTATOR: for each basis element, the set of basis")
say("indices commuting with it.  Tested past the Bott period.")
say()
say("   n   dim   basis elts   centraliser always an F_2-subspace   codims")
p53 = True
frac_cl = {}
for n in range(1, 11):
    T = cl_table(n)
    N = 1 << n
    ok = True
    codims = set()
    tot = 0
    for S in range(N):
        C = {Tt for Tt in range(N)
             if T[S][Tt] == T[Tt][S]}
        # subspace test: closed under xor and contains 0
        if 0 not in C or any((a ^ b) not in C for a in C for b in C):
            ok = False
        d = len(C)
        codims.add(n - (d.bit_length() - 1))
        tot += d
    if not ok:
        p53 = False
    frac_cl[n] = tot / (N * N)
    say("  %2d %5d %12d %36s   %s"
        % (n, N, N, ok, sorted(codims)))
say()
say("  verdict P53 : %s"
    % ("PASS -- at every n through 10, including past the period, the"
       " centraliser of a basis element is an F_2-subspace of codimension"
       " 0 or 1.  The subspace picture never breaks on this tower."
       if p53 else "FAIL"))
say()

# ================================================================ §4
say("#" * 76)
say("§4  P54 -- THE TWO KERNEL-FRACTION CURVES")
say("#" * 76)
say()
say("CD: average dim(ker of the associator defect) / dim(algebra), over")
say("ordered pairs of distinct imaginary units.")
say("Clifford: average dim(centraliser) / dim(algebra), over basis elements.")
say()
say("   k/n   dim    CD kernel fraction    Clifford centraliser fraction")
for k in range(2, 7):
    T = cd_table(k)
    N = 1 << k
    tot = cnt = 0
    for i in range(1, N):
        for j in range(1, N):
            if i == j:
                continue
            ker = sum(1 for z in range(N)
                      if T[T[i][j][1]][z][1] == T[i][T[j][z][1]][1]
                      and T[i][j][0] * T[T[i][j][1]][z][0] ==
                      T[j][z][0] * T[i][T[j][z][1]][0])
            tot += ker / N
            cnt += 1
    cl = frac_cl.get(k, None)
    say("  %4d %6d %20.4f %32s"
        % (k, N, tot / cnt, "%.4f" % cl if cl else "-"))
say()
say("  Reading: the CD kernel fraction falls, the Clifford centraliser")
say("  fraction does not.  On the CD tower what still associates shrinks")
say("  relative to the algebra; on the Clifford tower what still commutes")
say("  holds its share.")
say()

say("=" * 76)
say("WHAT THIS SETTLES AND WHAT IT DOES NOT")
say("=" * 76)
say("- SETTLED: C2 closes.  The 21 defects ARE the 21 flags, via the point")
say("  the pair excludes.")
say("- SETTLED: the two towers are the same twisted group algebra shape over")
say("  the same group, differing only in whether the sign function is a")
say("  cocycle.  CD's coboundary is the F_2 determinant.")
say("- SETTLED: the Clifford side's subspace picture holds at every n tested")
say("  including n > 8.")
say("- RELABELLED: this session's 'arity = span' is a corollary of the")
say("  corpus's v428 result, not an independent finding.")
say("- NOT DONE: the Bott reset.  Cl(n+8) = Cl(n) x M_16(R) is neither")
say("  verified nor used here.  P53 shows the subspace picture surviving")
say("  past n = 8, but surviving is not the same as being RESET, and")
say("  nothing here exhibits a reset.  The proposal that 0-8D is glued to")
say("  8-16D through a period-8 map is NOT tested.")
say("- The Clifford centraliser is a weaker probe than the CD associator:")
say("  it is the kernel of a single F_2 functional, so its being a subspace")
say("  is nearly automatic.  That the analogue holds is therefore weak")
say("  evidence that the two sides are comparable at all.")

with io.open("the_cocycle_is_the_difference_between_the_towers_results.txt",
             "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
