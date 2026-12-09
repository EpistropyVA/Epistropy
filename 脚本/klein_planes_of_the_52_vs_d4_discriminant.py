"""
m=4 cube-embedding fake-half sets with exactly 3 put-in vectors (52 sets): their Klein planes P = {0,w1,w2,w3}
versus the Klein group D4*/D4 = {0,v,s,c} with Aut(D4) triality.  Is there a map that does not depend on a choice?

Definitions (exact arithmetic, Fractions):
  F2^4 = Z^4/2Z^4 (the cube's own coordinates).  D4 = even-sum sublattice.  D4* = Z^4 u (Z^4 + 1/2*1).
  E := 1^perp in F2^4 = even-weight vectors = D4 mod 2Z^4.   rho : D4/2D4 -> Z^4/2Z^4 (reduction).
  cube B4 (perm p, complement c) <-> signed permutation about the center 1/2*1:  M[i][p[i]] = (-1)^{c_i}.

Candidate maps
  M1  halving  h(w) = [1/2 * w_hat] in D4*/D4, lift w_hat in {0,1}^4 ; defined iff 1/2*w_hat in D4*.
  M2  integer  iota(w) = [w_hat] in Z^4/D4 subset D4*/D4 (homomorphism F2^4 -> D4*/D4, lift-independent).
  M3  rho o (x2) : D4*/D4 -> 2D4*/2D4 subset D4/2D4 -> Z^4/2Z^4 (the '2D4* mod 2Z^4' candidate).
  M4  Phi on planes {0, e_i, 1+e_i, 1}: Phi(1)=h(1), Phi(e_i)=iota(e_i), extended additively.
  M5  phi_R : D4*/D4 --R--> D4/2D4* --mod 2--> E/<1>  (R a similarity with R D4* = D4), then
      plane {0, ij, kl, 1} <-> pair-partition {ij|kl} in E/<1>.

Pre-registered (each can FAIL):
  P1  the planes used by the 52 sets are exactly the S4-invariant 2-planes                (expect FAIL: there are none)
  P2  some used plane admits a bijection P\\0 -> {v,s,c} equivariant under Stab_B4(P)    (expect FAIL)
  P3  every set's B4-stabiliser induces on its three w's a group of order <= 2           (expect PASS; S3 = report)
  P4  B4 acting on D4*/D4 has image of order 2                                           (expect PASS)
  P5  M3 is injective                                                                    (expect FAIL: kills v)
  P6  M5's induced bijection {v,s,c} -> partitions is the same for all 1152 R            (expect FAIL)
  P7  Aut(D4)-kernels on D4*/D4 and on D4/2D4* coincide                                  (expect FAIL)
"""
from fractions import Fraction as Fr
from itertools import combinations, product, permutations
from collections import Counter, defaultdict

out = []
def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s); out.append(s)

m = 4
pts = list(product([0, 1], repeat=m))
nz = [a for a in pts if any(a)]
ONE = (1, 1, 1, 1)
coord = [tuple(1 if j == i else 0 for j in range(m)) for i in range(m)]
def dot(a, v): return sum(x * y for x, y in zip(a, v)) % 2
def add(u, v): return tuple((x + y) % 2 for x, y in zip(u, v))
def bs(w): return ''.join(map(str, w))
def wt(w): return sum(w)
def is_affine(S):
    Ss = set(S)
    return len(S) & (len(S) - 1) == 0 and all(add(add(x, y), z) in Ss for x in S for y in S for z in S)
def half_ok(S, fs):
    return all(Fr(sum(dot(a, v) for v in S), len(S)).denominator in (1, 2) for a in fs)
def putin(S):
    E = [a for a in nz if not half_ok(S, [a])]
    return frozenset(w for w in nz if all(dot(a, w) == 0 for a in E))

# ---------------- Part 1: the 52 sets and their planes ----------------
sets52 = {}
for k in range(1, 17):
    for S in combinations(pts, k):
        if not half_ok(S, coord) or is_affine(S):
            continue
        ws = putin(S)
        if len(ws) == 3:
            sets52[frozenset(S)] = ws
assert len(sets52) == 52
G = [(p, c) for p in permutations(range(m)) for c in pts]          # cube B4, 384
def act(g, v):
    p, c = g
    return tuple((v[p[i]] + c[i]) % 2 for i in range(m))
def actw(g, w):                                                     # linear part only
    p, _ = g
    return tuple(w[p[i]] for i in range(m))
def orbit(S): return frozenset(frozenset(act(g, v) for v in S) for g in G)

# all 35 2-dim subspaces
planes = set()
for a, b in combinations(nz, 2):
    planes.add(frozenset([a, b, add(a, b)]))
planes = sorted(planes, key=lambda Q: sorted(bs(w) for w in Q))
assert len(planes) == 35
def ptype(Q):
    return (tuple(sorted(wt(w) for w in Q)), ONE in Q, all(wt(w) % 2 == 0 for w in Q))
use = Counter(sets52.values())
P("== Part 1: Klein planes of the 52 sets ==")
seen, orbs = set(), []
for S in sets52:
    if S in seen: continue
    o = orbit(S); seen |= o
    pc = Counter(sets52[T] for T in o)
    orbs.append((len(o), sorted(set(ptype(Q) for Q in pc)), len(pc), sorted(set(pc.values()))))
for o in sorted(orbs):
    P(f"  B4-orbit size {o[0]}: plane type(s) {o[1]} | #planes {o[2]} | sets per plane {o[3]}")
P("  plane type = (weights of the 3 w's, contains 1111, all even (inside E))")
bytype = defaultdict(lambda: [0, 0])
for Q in planes:
    bytype[ptype(Q)][0] += 1
    if Q in use: bytype[ptype(Q)][1] += 1
P("  35 planes by S4-type: type -> (#planes, #used by the 52)")
for t in sorted(bytype): P(f"    {t}: {tuple(bytype[t])}")
P("  used planes:", ' '.join('{' + ','.join(sorted(bs(w) for w in Q)) + '}x' + str(use[Q]) for Q in planes if Q in use))
S4 = [(p, (0,) * 4) for p in permutations(range(m))]
inv_planes = [Q for Q in planes if all(frozenset(actw(g, w) for w in Q) == Q for g in S4)]
P1 = set(use) == set(inv_planes)
P(f"  S4-invariant 2-planes: {len(inv_planes)} ; P1 (used == invariant): {'PASS' if P1 else 'FAIL'}")
P(f"  all 7 planes through 1111 used: {sum(1 for Q in planes if ONE in Q and Q in use)}/{sum(1 for Q in planes if ONE in Q)}")

# ---------------- Part 2: B4 action on the w's ----------------
P("\n== Part 2: B4 on the w's ==")
trans_ok = all(putin(frozenset(act(g, v) for v in S)) == frozenset(actw(g, w) for w in ws)
               for S, ws in sets52.items() for g in G)
P(f"  ws(gS) == lin(g) ws(S) for all 52 x 384 (translations act trivially on w): {trans_ok}")
def perm_image(stab, elems, f):
    imgs = set()
    for g in stab:
        imgs.add(tuple(elems.index(f(g, x)) for x in elems))
    return imgs
img_orders = Counter()
for S, ws in sets52.items():
    stab = [g for g in G if frozenset(act(g, v) for v in S) == S]
    el = sorted(ws)
    img = perm_image(stab, el, actw)
    img_orders[(len(orbit(S)), len(stab), len(img))] += 1
P("  per set: (orbit, |Stab_B4(S)|, |image on its 3 w's|) -> #sets:", dict(img_orders))
P3 = all(k[2] <= 2 for k in img_orders)
P(f"  P3 (image order <= 2 everywhere): {'PASS' if P3 else 'FAIL'}")
pl_img = Counter()
for Q in use:
    stab = [g for g in G if frozenset(actw(g, w) for w in Q) == Q]
    pl_img[(ptype(Q), len(stab), len(perm_image(stab, sorted(Q), actw)))] += 1
P("  per plane: (type, |Stab_B4(P)|, |image on P\\0|) -> #planes:", dict(pl_img))
t224 = [Q for Q in use if ptype(Q)[0] == (2, 2, 4)]
img = perm_image(G, t224, lambda g, Q: frozenset(actw(g, w) for w in Q))
P(f"  B4 on the set of three (2,2,4)-planes: image order {len(img)}")
t233 = [Q for Q in use if ptype(Q)[0] == (2, 3, 3)]
t134 = [Q for Q in use if ptype(Q)[0] == (1, 3, 4)]
P(f"  B4 on six (2,3,3)-planes: image order {len(perm_image(G, t233, lambda g, Q: frozenset(actw(g, w) for w in Q)))}"
  f" ; on four (1,3,4)-planes: {len(perm_image(G, t134, lambda g, Q: frozenset(actw(g, w) for w in Q)))}")

# ---------------- Part 3: lattice side ----------------
half = Fr(1, 2)
I4 = tuple(tuple(Fr(int(i == j)) for j in range(4)) for i in range(4))
T = tuple(tuple(x) for x in [[half, half, half, half], [half, half, -half, -half],
                             [half, -half, half, -half], [half, -half, -half, half]])
def mmul(A, B): return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)) for i in range(4))
def app(M, v): return tuple(sum(M[i][j] * Fr(v[j]) for j in range(4)) for i in range(4))
def integral(v): return all(Fr(x).denominator == 1 for x in v)
def in_D4(v): return integral(v) and sum(Fr(x) for x in v) % 2 == 0
def in_D4s(v): return integral(v) or integral(tuple(Fr(x) - half for x in v))
REPS = {'v': (1, 0, 0, 0), 's': (half,) * 4, 'c': (-half, half, half, half)}
def cls(v):
    if in_D4(v): return '0'
    for k, r in REPS.items():
        if in_D4(tuple(Fr(a) - Fr(b) for a, b in zip(v, r))): return k
    return None
def spmat(p, sg):
    M = [[Fr(0)] * 4 for _ in range(4)]
    for i in range(4): M[i][p[i]] = Fr(sg[i])
    return tuple(tuple(r) for r in M)
SP = [spmat(p, sg) for p in permutations(range(4)) for sg in product((1, -1), repeat=4)]
def closure(gens):
    Gs, fr = {I4}, [I4]
    while fr:
        nf = []
        for X in fr:
            for g in gens:
                Y = mmul(X, g)
                if Y not in Gs: Gs.add(Y); nf.append(Y)
        fr = nf
    return Gs
AUT = closure([T] + SP)
assert len(AUT) == 1152
def part_of(x):          # x in D4 -> class in D4/2D4* = E/<1>, as a pair-partition label
    r = tuple(int(Fr(a)) % 2 for a in x)
    r2 = add(r, ONE)
    return min(bs(r), bs(r2))
PARTS = ['0011', '0101', '0110']     # {12|34}, {13|24}, {14|23}  (canonical rep: min of x, x+1111)
def act_disc(M): return tuple(cls(app(M, REPS[n])) for n in 'vsc')
def act_part(M):
    reps = {'0011': (0, 0, 1, 1), '0101': (0, 1, 0, 1), '0110': (0, 1, 1, 0)}
    return tuple(part_of(app(M, reps[k])) for k in PARTS)
P("\n== Part 3: Aut(D4) on D4*/D4 and on D4/2D4* (= E/<1>) ==")
k1 = {M for M in AUT if act_disc(M) == ('v', 's', 'c')}
k2 = {M for M in AUT if act_part(M) == tuple(PARTS)}
P(f"  |Aut(D4)| = {len(AUT)} ; image on D4*/D4: {len({act_disc(M) for M in AUT})} ; kernel {len(k1)}")
P(f"  image on D4/2D4*: {len({act_part(M) for M in AUT})} ; kernel {len(k2)} ; |kernel1 cap kernel2| = {len(k1 & k2)}")
P7 = (k1 == k2)
P(f"  P7 (kernels coincide): {'PASS' if P7 else 'FAIL'}")
SPset = set(SP)
P(f"  W(B4)=signed perms (384) image on D4*/D4: {len({act_disc(M) for M in SP})} ; on D4/2D4*: {len({act_part(M) for M in SP})}")
P4 = len({act_disc(M) for M in SP}) == 2
P(f"  P4 (B4 image on D4*/D4 has order 2): {'PASS' if P4 else 'FAIL'}")
# 2D4*/2D4 inside D4/2D4 carries the same action as D4*/D4 (x2 is equivariant): check
def cls2(x):  # x in 2D4* -> class of x/2
    return cls(tuple(Fr(a) / 2 for a in x))
eqx2 = all(cls2(app(M, tuple(2 * Fr(a) for a in REPS[n]))) == act_disc(M)['vsc'.index(n)] for M in AUT for n in 'vsc')
P(f"  x2 : D4*/D4 -> 2D4*/2D4 (a Klein plane inside the F2^4 = D4/2D4) is Aut(D4)-equivariant: {eqx2}")

# ---------------- Part 4: maps ----------------
P("\n== Part 4: candidate maps ==")
def h(w, lift=None):
    wh = lift if lift is not None else w
    x = tuple(half * a for a in wh)
    return cls(x) if in_D4s(x) else None
def iota(w): return cls(tuple(Fr(a) for a in w))
def lbl(Q): return '{' + ','.join(sorted(bs(w) for w in Q)) + '}'
P("  M1 halving h (lift {0,1}^4) and M2 integer class iota, per used plane:")
for Q in sorted(use, key=lambda Q: (ptype(Q), lbl(Q))):
    el = sorted(Q, key=lambda w: (wt(w), bs(w)))
    P(f"    {ptype(Q)[0]} {lbl(Q)}:  h = {[h(w) for w in el]}   iota = {[iota(w) for w in el]}")
m1_def = Counter(sum(h(w) is not None for w in Q) for Q in use)
P(f"  M1: #w landing in D4* per plane -> #planes: {dict(m1_def)} ; M1 is a bijection on 0 planes")
P(f"  M2: iota is a homomorphism F2^4 -> D4*/D4 with image {sorted({iota(w) for w in pts})} ; kernel = E")
img3 = {}
for n in 'vsc':
    x = tuple(2 * Fr(a) for a in REPS[n])
    img3[n] = bs(tuple(int(a) % 2 for a in x))
P(f"  M3 rho o x2 : v->{img3['v']}  s->{img3['s']}  c->{img3['c']} ; image {{0000,1111}}")
P5 = len(set(img3.values()) | {'0000'}) == 4
P(f"  P5 (M3 injective): {'PASS' if P5 else 'FAIL'}  -- kernel {{0,v}} = Z^4/D4 = 2Z^4/2D4 dies under reduction mod 2Z^4")
P(f"  planes containing M3's image line: used {sum(1 for Q in use if ONE in Q)} of {sum(1 for Q in planes if ONE in Q)}")
# M4
P("  M4 Phi on (1,3,4)-planes: Phi(1)=h(1), Phi(e_i)=iota(e_i), Phi(1+e_i)=sum")
def dsum(a, b):
    tab = {('0', x): x for x in 'vsc0'}
    if a == '0': return b
    if b == '0': return a
    if a == b: return '0'
    return ({'v', 's', 'c'} - {a, b}).pop()
for Q in sorted(t134, key=lbl):
    ei = [w for w in Q if wt(w) == 1][0]
    P(f"    {lbl(Q)}: e_i->{iota(ei)}  1111->{h(ONE)}  1+e_i->{dsum(iota(ei), h(ONE))}")

# Equivariance P2: Stab_B4(P) acting on P (linear part) and on D4*/D4 via the signed-perm identification
def g2M(g):
    p, c = g
    return spmat(p, tuple(-1 if ci else 1 for ci in c))
P2_planes = 0
detail = Counter()
for Q in use:
    stab = [g for g in G if frozenset(actw(g, w) for w in Q) == Q]
    el = sorted(Q)
    good = 0
    for perm in permutations('vsc'):
        beta = dict(zip(el, perm))
        if all(beta[actw(g, w)] == act_disc(g2M(g))['vsc'.index(beta[w])] for g in stab for w in el):
            good += 1
    detail[(ptype(Q)[0], good)] += 1
    if good: P2_planes += 1
P(f"  equivariant bijections per plane: (type, #equivariant of 6) -> #planes: {dict(detail)}")
P(f"  P2 (some used plane has a Stab_B4-equivariant bijection to D4*/D4\\0): {'PASS' if P2_planes else 'FAIL'}")
# where the obstruction sits: translations
def obstr(Q):
    stab = [g for g in G if frozenset(actw(g, w) for w in Q) == Q]
    tr = [g for g in stab if g[0] == (0, 1, 2, 3)]
    oddtr = [g for g in tr if sum(g[1]) % 2]
    perm_nontriv = [g for g in stab if any(actw(g, w) != w for w in Q)]
    return len(tr), len(oddtr), len(perm_nontriv)
P("  obstruction (per type: #pure translations in stab, #odd ones (swap s<->c on D-side, trivial on P), "
  "#stab elements moving P):", {ptype(Q)[0]: obstr(Q) for Q in use})

# M5 over all R
R0 = tuple(tuple(Fr(x) for x in r) for r in [[1, 1, 0, 0], [1, -1, 0, 0], [0, 0, 1, 1], [0, 0, 1, -1]])
basis_D4s = [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (half,) * 4]
basis_D4 = [(1, 1, 0, 0), (1, -1, 0, 0), (0, 1, -1, 0), (0, 0, 1, -1)]
assert all(in_D4(app(R0, b)) for b in basis_D4s)
assert all(in_D4s(tuple(Fr(a) / 2 for a in app(R0, b))) for b in basis_D4)
bij = Counter()
for g in AUT:
    R = mmul(R0, g)
    bij[tuple(part_of(app(R, REPS[n])) for n in 'vsc')] += 1
P(f"  M5 phi_R (v,s,c) -> partitions, over all 1152 R = R0*Aut(D4): {len(bij)} distinct bijections, counts {sorted(set(bij.values()))}")
P(f"     R0 gives {tuple(part_of(app(R0, REPS[n])) for n in 'vsc')}  (partition 0011={{12|34}} <-> plane {{0011,1100,1111}})")
P6 = len(bij) == 1
P(f"  P6 (phi_R independent of R): {'PASS' if P6 else 'FAIL'}")
P("  M5 per used plane: P cap E mod <1> ->", {lbl(Q): (part_of([w for w in Q if wt(w) % 2 == 0 and w != ONE][0]) if any(wt(w) % 2 == 0 and w != ONE for w in Q) else '0')
                                            for Q in sorted(use, key=lbl)})

# ---------------- Part 5: re-representation ----------------
P("\n== Part 5: change of representation ==")
lifts = Counter(h(ONE, lift=tuple(s for s in sg)) for sg in product((1, -1), repeat=4))
P(f"  M1/M4 value at w=1111 over the 16 sign lifts of 1111: {dict(lifts)}  (s <-> parity of minus signs)")
alt = {'v': (0, -1, 0, 0), 's': (-half,) * 4, 'c': (half, half, -half, half)}
same = all(cls(alt[n]) == n for n in 'vsc')
P(f"  class labels with other representatives (-e2, -1/2*1, ...) unchanged: {same}")
# recompute Part-1 planes under a different coordinate labelling: relabel by g in B4 and check type census invariant
cen0 = Counter(ptype(Q) for Q in use)
stable = all(Counter(ptype(frozenset(actw(g, w) for w in Q)) for Q in use for _ in range(use[Q])) ==
             Counter(ptype(Q) for Q in use for _ in range(use[Q])) for g in G)
P(f"  plane-type census invariant under all 384 relabellings of the cube: {stable}")

P("\n== Pre-registered ==")
for k, v in [("P1", P1), ("P2", bool(P2_planes)), ("P3", P3), ("P4", P4), ("P5", P5), ("P6", P6), ("P7", P7)]:
    P(f"  {k}: {'PASS' if v else 'FAIL'}")

with open(__file__.replace('.py', '_results.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(out) + '\n')
