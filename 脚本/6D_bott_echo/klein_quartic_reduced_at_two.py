"""Where the Klein quartic meets the cube: reduction at a prime above 2.

Question.  The Klein curve lives in P^2(C) (characteristic 0); the cube is F2^3
(characteristic 2).  They are not in one space.  The standard bridge is arithmetic:
the curve's coordinates live in Z[zeta_7], 2 splits in Q(zeta_7) into two primes of
residue degree 3 (2 has order 3 mod 7), and reducing modulo one of them sends
zeta_7 -> alpha, a primitive element of F8 = the cube multiplying itself.

Predictions registered before the run.
  R1  the 168 Klein matrices (generators from are_the_klein_faces_a_transitive_56.py:
      diag(z^4,z^2,z), the 3-cycle, the involution with entries z^k - z^-k) reduce to
      168 distinct matrices over F8 (faithful; PSL(2,7) is simple and the reduction of
      the diagonal generator is not the identity).
  R2  the reduced group is conjugate over F8 to GL(3,2) acting on F2^3 -- tested by
      the invariant: its character (trace) values all lie in F2 = {0,1}.  (Weaker
      than conjugacy; it is what is cheap.  Registered as the weaker claim.)
  R3  the reduced curve x^3y+y^3z+z^3x meets the Fano plane P^2(F2) in exactly the 3
      coordinate points, which are the 3 vertices fixed by the Singer generator.
  R4  the reduced curve has 24 points over F8 (Serre bound 8+1+3*floor(2*sqrt 8) = 24,
      recalled, not derived here), and they are one orbit of the reduced group = the
      reductions of the 24 vertices.  Failure mode: fewer points, or several orbits.
  R5  the 3-cycle normalises the Singer generator D and acts on it by a Frobenius
      power:  P D P^-1 = D^4, P^-1 D P = D^2.  (In char 0 this is the Galois map
      zeta -> zeta^2 restricted to mu_7; in F8 it is x -> x^2.)
  R6  squaring is additive on F8 ((x+y)^2 = x^2+y^2 for all 64 pairs) and NOT additive
      on Z[zeta_7] mod 43 (control, must break: cross term 2xy survives).

Scope.  One prime above 2 (the one with zeta -> root of t^3+t+1).  Exact bit arithmetic.
"""
import itertools
import sys
import io
from collections import deque

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS = []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


# F8 = F2[t]/(t^3+t+1), elements 0..7 as bit polynomials
def fmul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1011 << (d - 3)
    return r


def fpow(a, n):
    r = 1
    for _ in range(n):
        r = fmul(r, a)
    return r


def finv(a):
    return next(b for b in range(1, 8) if fmul(a, b) == 1)


alpha = 0b010
z = lambda k: fpow(alpha, k % 7)
print("F8 = F2[t]/(t^3+t+1), alpha = t")
gate("alpha has order 7", fpow(alpha, 7) == 1 and all(fpow(alpha, k) != 1 for k in range(1, 7)))


def mm(A, B):
    return tuple(fmul(A[3 * i], B[j]) ^ fmul(A[3 * i + 1], B[3 + j]) ^ fmul(A[3 * i + 2], B[6 + j])
                 for i in range(3) for j in range(3))


def det(A):
    a, b, c, d, e, f, g, h, i = A
    return fmul(a, fmul(e, i) ^ fmul(f, h)) ^ fmul(b, fmul(d, i) ^ fmul(f, g)) ^ fmul(c, fmul(d, h) ^ fmul(e, g))


def ap(M, v):
    return tuple(fmul(M[3 * i], v[0]) ^ fmul(M[3 * i + 1], v[1]) ^ fmul(M[3 * i + 2], v[2]) for i in range(3))


def norm(v):
    for c in v:
        if c:
            s = finv(c)
            return tuple(fmul(x, s) for x in v)


def Fv(v):
    x, y, w = v
    return fmul(fpow(x, 3), y) ^ fmul(fpow(y, 3), w) ^ fmul(fpow(w, 3), x)


I3 = (1, 0, 0, 0, 1, 0, 0, 0, 1)
D = (z(4), 0, 0, 0, z(2), 0, 0, 0, z(1))
Pm = (0, 1, 0, 0, 0, 1, 1, 0, 0)
a = {k: z(k) ^ z(-k) for k in (1, 2, 4)}          # z^k - z^-k, and minus = plus here
A0 = tuple(a[(1, 2, 4)[(i + j) % 3]] for i in range(3) for j in range(3))
A2 = mm(A0, A0)
c = A2[0]
gate("involution squares to a scalar in F8", A2 == tuple(c if i in (0, 4, 8) else 0 for i in range(9)),
     f"c = {c}")
s = next(s for s in range(1, 8) if fmul(fmul(s, s), c) == 1)
Ainv = tuple(fmul(s, x) for x in A0)
if det(Ainv) != 1:
    t = next(t for t in range(1, 8) if fmul(fpow(t, 3), det(Ainv)) == 1)
    Ainv = tuple(fmul(t, x) for x in Ainv)
gate("involution: order 2 and det 1", mm(Ainv, Ainv) == I3 and det(Ainv) == 1)

G = {I3}
q = deque([I3])
while q:
    A = q.popleft()
    for g in (D, Pm, Ainv):
        B = mm(A, g)
        if B not in G:
            G.add(B)
            q.append(B)
gate("R1 reduced group has 168 elements (faithful)", len(G) == 168, f"|G| = {len(G)}")
traces = {A[0] ^ A[4] ^ A[8] for A in G}
gate("R2 all traces lie in F2 (character realisable over F2)", traces <= {0, 1}, f"traces = {sorted(traces)}")

fano = [v for v in itertools.product((0, 1), repeat=3) if any(v)]
on_fano = [v for v in fano if Fv(v) == 0]
gate("R3 reduced curve meets the Fano plane in the 3 coordinate points",
     sorted(on_fano) == sorted([(1, 0, 0), (0, 1, 0), (0, 0, 1)]), f"{on_fano}")
fixD = [v for v in fano if norm(ap(D, v)) == v]
gate("R3 those 3 points are exactly the points fixed by the Singer generator D",
     sorted(fixD) == sorted(on_fano), f"fixed by D: {fixD}")

P2F8 = {norm(v) for v in itertools.product(range(8), repeat=3) if any(v)}
curve8 = {v for v in P2F8 if Fv(v) == 0}
gate("R4 reduced curve has 24 points over F8", len(curve8) == 24, f"#X(F8) = {len(curve8)}")
orb = {(1, 0, 0)}
q = deque([(1, 0, 0)])
while q:
    v = q.popleft()
    for g in G:
        w = norm(ap(g, v))
        if w not in orb:
            orb.add(w)
            q.append(w)
gate("R4 the orbit of a vertex (1,0,0) under the reduced group is the whole of X(F8)",
     orb == curve8, f"orbit size {len(orb)}, equal to X(F8): {orb == curve8}")
stab = sum(1 for g in G if norm(ap(g, (1, 0, 0))) == (1, 0, 0))
gate("R4 vertex stabiliser in the reduced group has order 7", stab == 7, f"|Stab| = {stab}")
all_orbits, left = [], set(P2F8)
while left:
    v0 = next(iter(left))
    o = {norm(ap(g, v0)) for g in G}
    all_orbits.append(len(o))
    left -= o
print(f"  orbit sizes of the reduced group on all of P^2(F8) (73 points): {sorted(all_orbits)}")

Pinv = mm(Pm, Pm)
D2, D4 = mm(D, D), mm(mm(D, D), mm(D, D))
gate("R5 P D P^-1 = D^4 and P^-1 D P = D^2 (3-cycle acts on Singer by Frobenius)",
     mm(mm(Pm, D), Pinv) == D4 and mm(mm(Pinv, D), Pm) == D2)

gate("R6 squaring is additive on F8 (64/64 pairs)",
     all(fmul(x ^ y, x ^ y) == fmul(x, x) ^ fmul(y, y) for x in range(8) for y in range(8)))
p = 43
bad = sum(1 for x in range(p) for y in range(p) if (x + y) ** 2 % p != (x * x + y * y) % p)
gate("R6 control: squaring is NOT additive mod 43 (must break)", bad > 0,
     f"{bad}/{p * p} pairs fail, exactly those with 2xy != 0")

# ---- added after the first run (NOT preregistered): the 7 + 24 + 42 split of P^2(F8).
# Reading tested: the 7-orbit is the cube's own Fano plane (the G-invariant F2-form),
# the 42 are the extra F8-points on its 7 lines, the curve is everything off those lines.
print("\n  post-hoc (registered after seeing 7+24+42):")
orbs = []
left = set(P2F8)
while left:
    v0 = next(iter(left))
    o = {norm(ap(g, v0)) for g in G}
    orbs.append(o)
    left -= o
O7 = next(o for o in orbs if len(o) == 7)
O42 = next(o for o in orbs if len(o) == 42)


def span_line(u, v):
    return {norm(tuple(fmul(s, u[i]) ^ fmul(t, v[i]) for i in range(3)))
            for s in range(8) for t in range(8) if s or t}


lines7 = {frozenset(span_line(u, v)) for u, v in itertools.combinations(sorted(O7), 2)}
triples = {frozenset(L & O7) for L in lines7}
gate("post-hoc: the 7-orbit is a Fano subplane (7 lines, each through exactly 3 of the 7)",
     len(lines7) == 7 and all(len(t) == 3 for t in triples), f"{len(lines7)} lines, |L∩O7| = {sorted(len(t) for t in triples)}")
gate("post-hoc: the 7-orbit is disjoint from the curve", not (O7 & curve8))
union_lines = set().union(*lines7)
gate("post-hoc: the 42-orbit = the F8-points of the 7 Fano lines outside the subplane",
     O42 == union_lines - O7, f"|union of lines| = {len(union_lines)}")
gate("post-hoc: the curve = every point of P^2(F8) on none of the cube's 7 lines",
     curve8 == P2F8 - union_lines)
stab42 = [g for g in G if norm(ap(g, next(iter(O42)))) == next(iter(O42))]
from collections import Counter as _C
def gord(M):
    A_, k = M, 1
    while A_ != I3:
        A_, k = mm(A_, M), k + 1
    return k
print(f"  42-orbit point stabiliser: order {len(stab42)}, element orders {sorted(_C(gord(g) for g in stab42).items())}")

n = sum(ok for _, ok in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)}")
