"""
Cartan-Leray spectral sequence of arm 4:  (S^2 x S^2) / diagonal antipodal.

QUESTION ASKED
  The framework registered "d_2 must supply some amount, and both ends are
  known, so the amount is solvable".  This script solves for it.

SETUP (all inputs are either measured elsewhere or forced)
  Covering: S^2 x S^2  ->  X = (S^2 x S^2)/Z_2,  the deck transformation
  being the diagonal antipodal map (x,y) -> (-x,-y), which is fixed-point
  free (verified in quotient_resolution_axis.py).

  E_2^{p,q} = H^p(Z_2 ; H^q(S^2 x S^2 ; F_2))  ==>  H^{p+q}(X ; F_2)

  Coefficient action is TRIVIAL, and this is forced, not assumed:
    H^0 and H^4 of S^2 x S^2 are 1-dimensional over F_2, and the only
    automorphism of a 1-dimensional F_2-vector space is the identity.
    H^2 is 2-dimensional, spanned by the two factor pullbacks; the diagonal
    antipodal map does not exchange the factors, so it preserves each
    1-dimensional summand, hence acts as the identity on each.
    (Over F_2 the degree -1 of the antipodal map reduces to +1.)

  Hence H^p(Z_2 ; F_2) = F_2 for every p >= 0, and

    E_2^{p,q} = F_2^{b_q}   for every p >= 0,   b = [1, 0, 2, 0, 1]

  Target, measured in run_arm4_with_validated_code_results.txt:
    dim H^n(X ; F_2) = [1, 1, 2, 1, 1],  and 0 for n > 4.

WHAT IS SOLVED
  Every differential rank is treated as an unknown and the full space of
  assignments is searched under: non-negativity of every page entry, rank
  bounds, E_infinity vanishing above total degree 4, and E_infinity totals
  matching the measured Betti numbers.  The output is the solution set, not
  a single guessed solution.

CONTROL
  The same solver is run against a deliberately wrong target ([1,0,2,0,1],
  the cohomology of the total space rather than the quotient).  A solver
  that returns the same answer regardless of target would be worthless; the
  control must come out different or empty.

SCOPE (the solution count is a function of NMAX)
  Constraints are imposed only on total degrees n = p + q <= NMAX (= 9 below),
  columns p <= PMAX (= 7).  Rank slots fed by row q into n = p + q are
  constrained only while p + q <= NMAX, so the q = 4 row leaves p = 6, 7 free
  and the solution set has 2^2 = 4 members at NMAX = 9 (64 at NMAX = 7).
  Read every count in the results file as "at NMAX = 9", not as a property of
  the spectral sequence.  The window cannot be pushed out: the search is
  brute force over 2^(3(PMAX+1)) assignments.
"""

from itertools import product

B = [1, 0, 2, 0, 1]          # H^q(S^2 x S^2 ; F_2)
TARGET = [1, 1, 2, 1, 1]     # H^n(X ; F_2), measured
PMAX = 7                     # columns searched explicitly
NMAX = 9                     # total degrees on which constraints are imposed
                             # scope: the number of solutions is a function of NMAX (7 -> 64, 9 -> 4);
                             # any citation of a solution count must state NMAX in the same sentence


def rows():
    return [q for q in range(5) if B[q] > 0]


def e2(p, q):
    if p < 0 or q < 0 or q > 4:
        return 0
    return B[q]


def sep(t):
    print()
    print("=" * 70)
    print(t)
    print("=" * 70)


sep("1. Which differentials can be nonzero at all")
print("  nonzero rows of E_2 : q =", rows())
print()
for r in range(2, 8):
    # d_r : E^{p,q} -> E^{p+r, q-r+1}
    hits = [(q, q - r + 1) for q in rows() if (q - r + 1) in rows()]
    print(f"  d_{r}: q -> q-{r-1}   possible row pairs {hits}"
          f"{'   <-- structurally ZERO' if not hits else ''}")
print()
print("  READING: the nonzero rows are q = 0, 2, 4 (all even).  d_2 shifts q")
print("  by -1, so its target row is always an odd row, which is zero.")
print("  => EVERY d_2 vanishes.  This is forced by the shape of E_2 alone,")
print("     before any counting.  The registered question 'how much must d_2")
print("     supply' has the answer ZERO, and was mis-posed: the first")
print("     possibly-nonzero differential is d_3.")


sep("2. Solving for the d_3 and d_5 ranks")
# unknowns:
#   r_p = rank d_3 : (p,2) -> (p+3,0)
#   s_p = rank d_3 : (p,4) -> (p+3,2)
#   t_p = rank d_5 : (p,4) -> (p+5,0)     (d_4 is structurally zero, see above)


def solve(target, pmax=PMAX, nmax=NMAX, verbose=False):
    sols = []
    rng = range(pmax + 1)
    for R in product((0, 1), repeat=pmax + 1):
        for S in product((0, 1), repeat=pmax + 1):
            def g(A, i):
                return A[i] if 0 <= i <= pmax else 0
            # page 4
            E4 = {}
            ok = True
            for p in rng:
                E4[(p, 0)] = e2(p, 0) - g(R, p - 3)
                E4[(p, 2)] = e2(p, 2) - g(R, p) - g(S, p - 3)
                E4[(p, 4)] = e2(p, 4) - g(S, p)
                if min(E4[(p, 0)], E4[(p, 2)], E4[(p, 4)]) < 0:
                    ok = False
                    break
            if not ok:
                continue
            # rank bounds for d_3 on page 3 ( = page 2 here )
            if any(R[p] > min(e2(p, 2), e2(p + 3, 0)) for p in rng):
                continue
            if any(S[p] > min(e2(p, 4), e2(p + 3, 2)) for p in rng):
                continue
            for T in product((0, 1), repeat=pmax + 1):
                bad = False
                Ei = {}
                for p in rng:
                    Ei[(p, 0)] = E4[(p, 0)] - g(T, p - 5)
                    Ei[(p, 2)] = E4[(p, 2)]
                    Ei[(p, 4)] = E4[(p, 4)] - g(T, p)
                    if min(Ei[(p, 0)], Ei[(p, 2)], Ei[(p, 4)]) < 0:
                        bad = True
                        break
                    if T[p] > min(E4[(p, 4)],
                                  E4[(p + 5, 0)] if p + 5 <= pmax else 0):
                        bad = True
                        break
                if bad:
                    continue
                # totals
                for n in range(nmax + 1):
                    tot = 0
                    for q in (0, 2, 4):
                        p = n - q
                        if 0 <= p <= pmax:
                            tot += Ei[(p, q)]
                    want = target[n] if n < len(target) else 0
                    if tot != want:
                        bad = True
                        break
                if not bad:
                    sols.append((R, S, T))
    return sols


sols = solve(TARGET)
print(f"  solutions found : {len(sols)}")
for R, S, T in sols[:4]:
    print(f"    r_p (d_3 : (p,2)->(p+3,0)) = {list(R)}")
    print(f"    s_p (d_3 : (p,4)->(p+3,2)) = {list(S)}")
    print(f"    t_p (d_5 : (p,4)->(p+5,0)) = {list(T)}")
    print()
if len(sols) > 4:
    print(f"    ... and {len(sols)-4} more")

if sols:
    allR = {tuple(x[0]) for x in sols}
    allS = {tuple(x[1]) for x in sols}
    allT = {tuple(x[2]) for x in sols}
    print(f"  distinct r-vectors : {len(allR)}")
    print(f"  distinct s-vectors : {len(allS)}")
    print(f"  distinct t-vectors : {len(allT)}")


sep("3. CONTROL -- same solver, deliberately wrong target")
ctrl = solve([1, 0, 2, 0, 1])
print(f"  target [1,0,2,0,1] (total space, not the quotient)")
print(f"  solutions found : {len(ctrl)}")
same = set(map(lambda x: (x[0], x[1], x[2]), ctrl)) == \
    set(map(lambda x: (x[0], x[1], x[2]), sols))
print(f"  identical to the real answer : {same}   (must be False)")
print("  a solver returning the same thing for any target would be useless")


sep("4. Result")
print("  d_2  : zero on every entry, forced by the shape of E_2")
print("  d_3  : the differential that actually carries the collapse")
print("  d_4  : zero (target row is odd)")
print("  d_5  : rank read off above")
print()
print("  The framework entry 'd_2 must supply how much' is answered: nothing.")
print("  The entry should be re-registered against d_3.")
print()
print("  SCOPE: this computation fixes the RANKS the differentials must have")
print("  for the spectral sequence to converge to the measured cohomology.")
print("  It does NOT construct the differentials, and it does NOT verify")
print("  convergence independently -- the measured H^*(X) is an input here,")
print("  taken from run_arm4_with_validated_code_results.txt.")
