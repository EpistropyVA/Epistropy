# -*- coding: utf-8 -*-
"""
Every subgroup order of GL(3,2), read as a configuration in the Fano plane.

Question: the subgroup-class poset gives orders 1,2,3,4,4,4,6,7,8,12,12,21,
24,24,168. Each is the stabiliser of SOMETHING. What is that something, said
in Fano-plane language (points, lines, triangles, flags) rather than in group
language?

Method: for each class representative, compute its orbits on the 7 points and
on the 7 lines, its fixed points and fixed lines, and then look for a
configuration whose full stabiliser it is -- "full" being the load-bearing
word, since a subgroup stabilises many things but is the FULL stabiliser of
comparatively few. The script searches candidate configurations
(points, lines, flags, antiflags, triangles, oriented triangles, point-pairs,
line-pairs, Singer structures) and reports which ones have exactly this
subgroup as their full stabiliser.

A subgroup that is the full stabiliser of nothing on the candidate list is
reported as such rather than assigned a name -- an unnamed row is an honest
output, a forced name is not.

Scope: q = 2, GL(3,2) exhaustive (168 elements), pure index permutation.

Not covered: configurations outside the candidate list. A row reading "none
on list" means the list did not reach it, NOT that no geometric object exists.
"""
import sys
import itertools
sys.stdout.reconfigure(encoding='utf-8')

out = []


def say(s=""):
    out.append(s)
    print(s)


VECS = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
NZ = [v for v in VECS if any(v)]
LBL = {(1, 0, 0): 1, (0, 1, 0): 2, (1, 1, 0): 3, (0, 0, 1): 4,
       (1, 0, 1): 5, (0, 1, 1): 6, (1, 1, 1): 7}


def addv(*vs):
    r = (0, 0, 0)
    for v in vs:
        r = tuple((x + y) % 2 for x, y in zip(r, v))
    return r


def apply(M, v):
    return tuple(sum(M[i][j] * v[j] for j in range(3)) % 2 for i in range(3))


def mulm(M, N):
    return tuple(tuple(sum(M[i][k] * N[k][j] for k in range(3)) % 2
                       for j in range(3)) for i in range(3))


G = []
for cols in itertools.product(VECS, repeat=3):
    M = tuple(tuple(cols[j][i] for j in range(3)) for i in range(3))
    if len({apply(M, v) for v in NZ}) == 7:
        G.append(M)
IDM = tuple(tuple(1 if i == j else 0 for j in range(3)) for i in range(3))
IX = {M: i for i, M in enumerate(G)}
MT = [[IX[mulm(G[i], G[j])] for j in range(168)] for i in range(168)]
IDI = IX[IDM]
INVI = [next(j for j in range(168) if MT[j][i] == IDI) for i in range(168)]

LINES = []
for a, b in itertools.combinations(NZ, 2):
    L = frozenset([a, b, addv(a, b)])
    if L not in LINES:
        LINES.append(L)
TRI = [frozenset(t) for t in itertools.combinations(NZ, 3)
       if addv(*t) != (0, 0, 0)]          # 28 triangles = frames


def close(gens):
    S, fr = {IDI}, [IDI]
    for g in gens:
        if g not in S:
            S.add(g)
            fr.append(g)
    while fr:
        x = fr.pop()
        for y in list(S):
            for z in (MT[x][y], MT[y][x]):
                if z not in S:
                    S.add(z)
                    fr.append(z)
    return frozenset(S)


def conj(g, S):
    return frozenset(MT[MT[g][x]][INVI[g]] for x in S)


def eord(i):
    n, x = 1, i
    while x != IDI:
        x = MT[x][i]
        n += 1
    return n


subs = {frozenset([IDI])}
for i in range(168):
    subs.add(close([i]))
for i, j in itertools.combinations(range(168), 2):
    subs.add(close([i, j]))
classes, seen = [], set()
for S in sorted(subs, key=len):
    if S in seen:
        continue
    cl = {conj(g, S) for g in range(168)}
    seen |= cl
    classes.append((len(S), len(cl), S))
say("[setup] %d subgroups, %d conjugacy classes, %d triangles"
    % (len(subs), len(classes), len(TRI)))


# ---------- candidate configurations, each with its own action ----------
def act_pt(i, p):
    return apply(G[i], p)


def act_ln(i, L):
    return frozenset(apply(G[i], x) for x in L)


def act_set(act):
    return lambda i, S: frozenset(act(i, x) for x in S)


def act_pair(a1, a2):
    return lambda i, t: (a1(i, t[0]), a2(i, t[1]))


def act_cyc(i, t):
    """ordered triangle up to cyclic rotation"""
    img = tuple(apply(G[i], v) for v in t)
    rots = [img[k:] + img[:k] for k in range(3)]
    return min(rots)


def cyc_norm(t):
    return min([tuple(t)[k:] + tuple(t)[:k] for k in range(3)])


CANDS = []
CANDS.append(("point", NZ, act_pt))
CANDS.append(("line", LINES, act_ln))
CANDS.append(("flag (p in L)", [(p, L) for p in NZ for L in LINES if p in L],
              act_pair(act_pt, act_ln)))
CANDS.append(("antiflag (p not in L)",
              [(p, L) for p in NZ for L in LINES if p not in L],
              act_pair(act_pt, act_ln)))
CANDS.append(("triangle (frame)", TRI, act_set(act_pt)))
CANDS.append(("oriented triangle",
              sorted({cyc_norm(t) for t in itertools.permutations(NZ, 3)
                      if addv(*t) != (0, 0, 0)}), act_cyc))
CANDS.append(("point pair", [frozenset(x) for x in itertools.combinations(NZ, 2)],
              act_set(act_pt)))
CANDS.append(("line pair", [frozenset(x) for x in itertools.combinations(LINES, 2)],
              act_set(act_ln)))
CANDS.append(("point triple on a line", [L for L in LINES], act_ln))
CANDS.append(("Singer structure (order-7 subgroup)",
              [S for S in subs if len(S) == 7], lambda i, S: conj(i, S)))
CANDS.append(("pair {point, line} disjoint roles",
              [(p, L) for p in NZ for L in LINES], act_pair(act_pt, act_ln)))
# second pass: configurations added after the first run left six rows unnamed
CANDS.append(("pointed triangle (triangle, one vertex)",
              [(T, v) for T in TRI for v in T],
              lambda i, t: (frozenset(apply(G[i], x) for x in t[0]),
                            apply(G[i], t[1]))))
CANDS.append(("ordered point pair",
              [(p, q) for p in NZ for q in NZ if p != q],
              act_pair(act_pt, act_pt)))
CANDS.append(("ordered line pair",
              [(L, M) for L in LINES for M in LINES if L != M],
              act_pair(act_ln, act_ln)))
CANDS.append(("pointed line (line, one of its points)",
              [(L, p) for L in LINES for p in L],
              lambda i, t: (act_ln(i, t[0]), apply(G[i], t[1]))))


def _even_class(tup):
    """orderings of a 4-set, modulo even permutations: 2 classes.
    Represented by the lexicographically smallest ordering in the class."""
    base = sorted(tup)
    reps = []
    for perm in itertools.permutations(range(4)):
        sgn = 0
        for a, b in itertools.combinations(range(4), 2):
            if perm[a] > perm[b]:
                sgn ^= 1
        if sgn == 0:
            reps.append(tuple(tup[k] for k in perm))
    return (frozenset(base), min(reps))


ORI4 = []
for L in LINES:
    ext = sorted(set(NZ) - set(L))
    for perm in itertools.permutations(ext):
        ORI4.append(_even_class(perm))
ORI4 = sorted(set(ORI4))


def act_ori4(i, o):
    _, rep = o
    return _even_class(tuple(apply(G[i], x) for x in rep))


CANDS.append(("line + orientation class of its 4 external points",
              ORI4, act_ori4))


# an order-7 element IS a cyclic ordering of the seven points; conjugation is
# the action, and its stabiliser is the centraliser.
CANDS.append(("7-cycle on the points (order-7 element)",
              [i for i in range(168) if eord(i) == 7],
              lambda i, y: MT[MT[i][y]][INVI[i]]))
# an involution is likewise a configuration: centre + axis with centre on axis
CANDS.append(("involution (transvection: centre on axis)",
              [i for i in range(168) if eord(i) == 2],
              lambda i, y: MT[MT[i][y]][INVI[i]]))
CANDS.append(("order-4 element (4+2+1 motion of the points)",
              [i for i in range(168) if eord(i) == 4],
              lambda i, y: MT[MT[i][y]][INVI[i]]))
# A line is represented by the sorted tuple of its three point-labels, so that
# sorting is a total order. (frozensets compare by SUBSET, a partial order --
# using them as sort keys silently produces a wrong orientation class, which
# is what an earlier version of this candidate did.)
def lkey(L):
    return tuple(sorted(LBL[x] for x in L))


ORI4D = sorted({(p, _even_class(tuple(pm))[1])
                for p in NZ
                for pm in itertools.permutations(
                    sorted((lkey(L) for L in LINES if p not in L)))})
KEY2LINE = {lkey(L): L for L in LINES}


def act_ori4d(i, o):
    p, rep = o
    return (apply(G[i], p),
            _even_class(tuple(lkey(act_ln(i, KEY2LINE[k])) for k in rep))[1])


CANDS.append(("point + orientation class of the 4 lines missing it",
              ORI4D, act_ori4d))
CANDS.append(("ordered basis (frame with an order)",
              [t for t in itertools.permutations(NZ, 3)
               if addv(*t) != (0, 0, 0)],
              lambda i, t: tuple(apply(G[i], v) for v in t)))
CANDS.append(("the plane itself (all 7 points)",
              [frozenset(NZ)], act_set(act_pt)))


def full_stab_names(S):
    """configurations whose FULL stabiliser is exactly S"""
    hits = []
    for name, objs, act in CANDS:
        for o in objs:
            st = frozenset(i for i in range(168) if act(i, o) == o)
            if st == S:
                hits.append(name)
                break
    return hits


say()
say("[table] each subgroup class, its Fano orbit shape, and what it is the")
say("        FULL stabiliser of")
say()
say("  %-6s %-6s %-14s %-14s %-5s %-5s %s"
    % ("order", "index", "pt orbits", "ln orbits", "fix p", "fix L", "full stabiliser of"))
rows = []
for o, n, S in classes:
    pt_orb, ln_orb = [], []
    remaining = set(NZ)
    while remaining:
        v = next(iter(remaining))
        orb = {apply(G[i], v) for i in S}
        pt_orb.append(len(orb))
        remaining -= orb
    remaining = set(LINES)
    while remaining:
        L = next(iter(remaining))
        orb = {act_ln(i, L) for i in S}
        ln_orb.append(len(orb))
        remaining -= orb
    fp = sum(1 for p in NZ if all(apply(G[i], p) == p for i in S))
    fl = sum(1 for L in LINES if all(act_ln(i, L) == L for i in S))
    names = full_stab_names(S)
    rows.append((o, n, sorted(pt_orb, reverse=True), sorted(ln_orb, reverse=True),
                 fp, fl, names))
    say("  %-6d %-6d %-14s %-14s %-5d %-5d %s"
        % (o, 168 // o, "+".join(map(str, sorted(pt_orb, reverse=True))),
           "+".join(map(str, sorted(ln_orb, reverse=True))), fp, fl,
           " | ".join(names) if names else "-- none on candidate list --"))

# ---------- the order-3 row, in detail, since it was asked about ----------
say()
say("[order 3] the row asked about")
C3 = next(S for o, n, S in classes if o == 3)
p_fix = [p for p in NZ if all(apply(G[i], p) == p for i in C3)]
l_fix = [L for L in LINES if all(act_ln(i, L) == L for i in C3)]
say("  point orbits 1+3+3, line orbits 1+3+3 -- the framework's 1+3+3")
say("  fixed point  = e%d" % LBL[p_fix[0]])
say("  fixed line   = {%s}" % ",".join(str(LBL[x]) for x in sorted(l_fix[0], key=LBL.get)))
say("  fixed point on fixed line? %s  => the pair is an ANTIFLAG"
    % (p_fix[0] in l_fix[0]))
say("  the two 3-orbits on points: %s"
    % [sorted(LBL[x] for x in orb) for orb in
       ({frozenset(apply(G[i], v) for i in C3) for v in NZ})
       if len(orb) == 3])
say("  |Stab(triangle)| = 6 = S_3 ; C_3 is its index-2 subgroup")
say("  => 3 = the stabiliser of an ORIENTED triangle. 6 = unoriented triangle.")
say("     The 2 between them is the orientation, i.e. which cyclic order.")

# boundary of a triangle: does it give the line?
say()
say("[boundary] V's reading, tested: is the 'boundary' of a triangle a line?")
bad = 0
for T in TRI:
    a, b, c = sorted(T)
    sides = frozenset([addv(a, b), addv(b, c), addv(a, c)])
    if sides not in LINES:
        bad += 1
say("  for all %d triangles, the three pairwise sums form a LINE: %s"
    % (len(TRI), bad == 0))
say("  and the triangle's own sum a+b+c is a POINT off that line (antiflag).")
say("  => d(triangle) = line, and the triangle's 'centre' a+b+c is the point")
say("     the line misses. Vertices 3, sides 3, centre 1 -> 3+3+1 = 7.")
say("  This is the same 1+3+3 the order-3 subgroup shows, from the other side:")
say("     fixed point = the centre, fixed line = the sides, 3-orbits = the")
say("     vertices and one more triple.")

say()
say("[caution] 'full stabiliser of' is not unique: a subgroup can be the full")
say("  stabiliser of several configurations at once (see rows with '|').")
say("  Those are genuinely the same subgroup wearing several geometric names,")
say("  which is the same situation as the two 28s -- one object, several")
say("  presentations. It is NOT evidence that the configurations are 'the")
say("  same thing' in any reading beyond having equal symmetry.")

with open("stabilizer_orders_as_fano_configurations_results.txt", "w",
          encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
