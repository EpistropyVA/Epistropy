# -*- coding: utf-8 -*-
"""
Two 28s in the framework: are they the same GL(3,2)-set?

  28_A = orbit of nondegenerate quadratic forms on F_2^3 under GL(3,2)
         (维度树 H.10, orbit 3, representative Q = xy+yz+zx, |zero set| = 4)
  28_B = antiflags (p, L), p a point and L a line of the Fano plane, p not in L
         (S^0串联 §1b.30, 旗/反旗二分, 49 = 21 + 28)

Both are transitive with point stabilizer of order 168/28 = 6. Equal stabilizer
order does not imply isomorphic G-sets: transitive G-sets are isomorphic iff the
point stabilizers are conjugate. This script settles it two ways.

  Test 1 (decisive, non-constructive): orbits of the diagonal action on
          28_A x 28_B. An orbit of size 28 is the graph of an equivariant
          bijection; no such orbit means the two G-sets are not isomorphic.
  Test 2 (constructive): the candidate canonical chain
          Q  |-->  {nonzero isotropic vectors of Q}  =  a frame {a,b,c}
             |-->  (a+b+c, {a+b, b+c, c+a})
          checked for well-definedness, bijectivity and equivariance on all
          168 group elements.

The two tests are NOT independent: test 2 exhibits one of the bijections whose
existence test 1 counts. Test 1 is the load-bearing one (it also rules out the
negative); test 2 says which bijection, and that it is basis-free.

Scope: q = 2, GL(3,2) enumerated exhaustively (168 elements), pure index
permutation, no floating point.

Not covered: q > 2, and any claim beyond G-set structure -- in particular
whether the framework's two uses of "28" carry the same reading downstream.
"""
import sys
import itertools
sys.stdout.reconfigure(encoding='utf-8')

out = []


def say(s=""):
    out.append(s)
    print(s)


# ---------- F_2^3 ----------
VECS = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
NZ = [v for v in VECS if any(v)]          # 7 points


def add(u, v):
    return tuple((x + y) % 2 for x, y in zip(u, v))


LINES = []
for a, b in itertools.combinations(NZ, 2):
    L = frozenset([a, b, add(a, b)])
    if L not in LINES:
        LINES.append(L)
assert len(LINES) == 7


# ---------- GL(3,2) ----------
def apply(M, v):
    return tuple(sum(M[i][j] * v[j] for j in range(3)) % 2 for i in range(3))


G = []
for cols in itertools.product(VECS, repeat=3):
    M = tuple(tuple(cols[j][i] for j in range(3)) for i in range(3))
    if len({apply(M, v) for v in NZ}) == 7:
        G.append(M)
assert len(G) == 168, len(G)
say("[setup] |GL(3,2)| = %d, points = %d, lines = %d" % (len(G), len(NZ), len(LINES)))

INV = {}
for M in G:
    INV[M] = next(N for N in G if all(apply(N, apply(M, v)) == v for v in NZ))

# ---------- 28_A : nondegenerate quadratic forms ----------
# Q(x) = sum_{i<=j} c_ij x_i x_j, stored as the 6-tuple of coefficients.
MONO = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


def qval(c, v):
    return sum(c[k] * v[i] * v[j] for k, (i, j) in enumerate(MONO)) % 2


def qvec(c):
    return tuple(qval(c, v) for v in VECS)


FUNC2COEF = {}
for cc in itertools.product((0, 1), repeat=6):
    FUNC2COEF[qvec(cc)] = cc
assert len(FUNC2COEF) == 64      # coefficients <-> functions, 1:1


def qact(M, c):
    # left action: (M.Q)(v) = Q(M^{-1} v)
    Minv = INV[M]
    return FUNC2COEF[tuple(qval(c, apply(Minv, v)) for v in VECS)]


ALLQ = list(itertools.product((0, 1), repeat=6))

# orbit decomposition, reproducing H.10's table before relying on it
seen, orbits = set(), []
for c in ALLQ:
    if c in seen:
        continue
    orb, frontier = {c}, [c]
    while frontier:
        x = frontier.pop()
        for M in G:
            y = qact(M, x)
            if y not in orb:
                orb.add(y)
                frontier.append(y)
    seen |= orb
    orbits.append(sorted(orb))
sizes = sorted(len(o) for o in orbits)
say("[H.10 check] quadratic-form orbit sizes = %s  (sum %d)" % (sizes, sum(sizes)))
assert sizes == [1, 7, 7, 21, 28], sizes

A = next(o for o in orbits if len(o) == 28)
rep = FUNC2COEF[qvec((0, 0, 0, 1, 1, 1))]        # xy + xz + yz
say("[28_A] rep xy+xz+yz in the 28-orbit: %s ; |zero set| = %d  (H.10 says 4)"
    % (rep in A, sum(1 for v in VECS if qval(rep, v) == 0)))

# ---------- 28_B : antiflags ----------
B = [(p, L) for p in NZ for L in LINES if p not in L]
say("[28_B] antiflags = %d   flags = %d   sum = %d"
    % (len(B), sum(1 for p in NZ for L in LINES if p in L), 7 * 7))
assert len(B) == 28


def bact(M, b):
    p, L = b
    return (apply(M, p), frozenset(apply(M, x) for x in L))


# ---------- transitivity + stabilizer orders ----------
say("[stab] |Stab(28_A pt)| = %d   |Stab(28_B pt)| = %d"
    % (sum(1 for M in G if qact(M, rep) == rep),
       sum(1 for M in G if bact(M, B[0]) == B[0])))

# ---------- Test 1: diagonal orbits on the product ----------
prod_seen, prod_sizes = set(), []
for a in A:
    for b in B:
        if (a, b) in prod_seen:
            continue
        orb, frontier = {(a, b)}, [(a, b)]
        while frontier:
            x, y = frontier.pop()
            for M in G:
                z = (qact(M, x), bact(M, y))
                if z not in orb:
                    orb.add(z)
                    frontier.append(z)
        prod_seen |= orb
        prod_sizes.append(len(orb))
prod_sizes.sort()
say("[test 1] diagonal orbit sizes on 28_A x 28_B = %s  (sum %d, should be 784)"
    % (prod_sizes, sum(prod_sizes)))
graphs = [s for s in prod_sizes if s == 28]
say("[test 1] orbits of size 28 (= graphs of equivariant bijections): %d" % len(graphs))
say("[test 1] VERDICT: %s" % ("ISOMORPHIC" if graphs else "NOT isomorphic"))


# ---------- Test 2: the candidate canonical map ----------
def canon(c):
    iso = [v for v in NZ if qval(c, v) == 0]
    if len(iso) != 3:
        return None, "isotropic count != 3"
    a, b, d = iso
    p = add(add(a, b), d)
    if p == (0, 0, 0):
        return None, "the three isotropic points sum to zero (a line, not a frame)"
    L = frozenset([add(a, b), add(b, d), add(a, d)])
    if L not in LINES:
        return None, "pairwise sums do not form a line"
    if p in L:
        return None, "p lies on L (flag, not antiflag)"
    return (p, L), None


bad = [why for c in A for _, why in [canon(c)] if why]
images = [canon(c)[0] for c in A]
viol = sum(1 for c in A for M in G
           if canon(qact(M, c))[0] != bact(M, canon(c)[0]))
say("[test 2] well-definedness failures over all 28 forms: %d" % len(bad))
say("[test 2] distinct images: %d / 28    onto 28_B: %s"
    % (len(set(images)), set(images) == set(B)))
say("[test 2] equivariance violations over %d checks: %d" % (28 * 168, viol))
ok2 = (not bad) and viol == 0 and set(images) == set(B)
say("[test 2] VERDICT: %s"
    % ("canonical equivariant bijection CONFIRMED" if ok2 else "FAILED"))


# ---------- stabilizer isomorphism type ----------
def elt_order(M):
    I = tuple(tuple(1 if i == j else 0 for j in range(3)) for i in range(3))
    n, N = 1, M
    while N != I:
        N = tuple(tuple(sum(N[i][k] * M[k][j] for k in range(3)) % 2
                        for j in range(3)) for i in range(3))
        n += 1
    return n


SA = sorted(elt_order(M) for M in G if qact(M, rep) == rep)
SB = sorted(elt_order(M) for M in G if bact(M, B[0]) == B[0])
say("[stab type] 28_A stabilizer element orders = %s" % SA)
say("[stab type] 28_B stabilizer element orders = %s" % SB)
say("[stab type] GL(3,2) has no element of order 6, so both stabilizers are S_3."
    " Isomorphism type alone proves nothing -- conjugacy is what test 1 decides.")

# ---------- how much does the isomorphism actually say? ----------
# Transitive G-sets of the same size are isomorphic iff their point stabilizers
# are conjugate. So the real question is: how many conjugacy classes of order-6
# subgroups does GL(3,2) have? One class => EVERY transitive 28-set is
# isomorphic to every other, and the verdict above is forced by group theory
# before either 28 is looked at. More than one class => the verdict carries
# information about these two specific 28s.
say()


def inv(M):
    return INV[M]


def mul(M, N):
    return tuple(tuple(sum(M[i][k] * N[k][j] for k in range(3)) % 2
                       for j in range(3)) for i in range(3))


IDM = tuple(tuple(1 if i == j else 0 for j in range(3)) for i in range(3))
subs = set()
for a, b in itertools.combinations(G, 2):
    S = {IDM, a, b}
    while True:
        new = {mul(x, y) for x in S for y in S} - S
        if not new or len(S) + len(new) > 6:
            S |= new
            break
        S |= new
    if len(S) == 6 and all(mul(x, y) in S for x in S for y in S):
        subs.add(frozenset(S))
classes, seen_s = [], set()
for S in subs:
    if S in seen_s:
        continue
    cl = {frozenset(mul(mul(g, x), inv(g)) for x in S) for g in G}
    seen_s |= cl
    classes.append(len(cl))
say("[strength] order-6 subgroups of GL(3,2): %d, in %d conjugacy class(es) %s"
    % (len(subs), len(classes), sorted(classes)))
if len(classes) == 1:
    say("[strength] ONE class => any transitive GL(3,2)-set of size 28 is isomorphic")
    say("[strength]   to any other. Test 1's verdict is FORCED, not discovered:")
    say("[strength]   transitive + |stab| = 6 already settles it. The content is")
    say("[strength]   NOT 'they match' -- it is test 2: the matching bijection is")
    say("[strength]   UNIQUE (exactly one size-28 orbit above) and basis-free, so")
    say("[strength]   the identification carries no residual choice.")
    say("[strength] Same for the other half of 49: 21 = 168/8, and the order-8")
    say("[strength]   subgroups are Sylow 2-subgroups, hence a single class too.")
else:
    say("[strength] %d classes => the verdict does discriminate between these two"
        % len(classes))
say("[strength] CAVEAT: isomorphic as G-sets does NOT mean the framework's two")
say("[strength]   uses of 28 carry the same reading. Same object, same symmetry;")
say("[strength]   what each 28 is being used to count is a separate question.")

# ---------- the instance the framework already recorded ----------
say()
say("[sample] recorded instance: frame {1,3,5} |-> (e7, L_infty)")
e = {1: (1, 0, 0), 2: (0, 1, 0), 3: (1, 1, 0), 4: (0, 0, 1),
     5: (1, 0, 1), 6: (0, 1, 1), 7: (1, 1, 1)}
lab = {v: k for k, v in e.items()}
for name, frame in [("{1,3,5}", [e[1], e[3], e[5]]),
                    ("{1,2,4}", [e[1], e[2], e[4]])]:
    a, b, d = frame
    p = add(add(a, b), d)
    L = sorted(lab[x] for x in [add(a, b), add(b, d), add(a, d)])
    q = FUNC2COEF[tuple(0 if v in ([(0, 0, 0)] + frame) else 1 for v in VECS)]
    say("  frame %s -> hub e%d, line %s ; is it the zero set of a 28_A form? %s"
        % (name, lab[p], L, q in A))

with open("two_28_gsets_isomorphism_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
