# -*- coding: utf-8 -*-
"""
Why one subgroup carries several Fano names -- and why that is not a finding.

The configuration table gave the Borel (order 8) six names and the S_3 (order 6)
three names. Two readings are on the table:

  (a) it is a coincidence worth chasing;
  (b) at q = 2 these configurations DETERMINE ONE ANOTHER, so equal stabilisers
      are forced and there is nothing to chase.

This script tests (b) by exhibiting the determinations explicitly and checking
they are equivariant bijections, not just equinumerous sets.

  21-family: flag (p, L) <-> point pair {a,b} <-> line pair {L, M}
  28-family: triangle {a,b,c} <-> antiflag (p, L)   [already checked elsewhere,
             re-run here so the two families sit in one output]

It also records the reason the NUMBER of names is not an invariant: the count
depends on the candidate list, which the operator extends by hand. A quantity
that moves when the observer adds a row to a list is not a property of the
object. This is the load-bearing point -- not the bijections, which are easy.

Scope: q = 2, GL(3,2) exhaustive (168 elements).

Not covered: q > 2, where the determinations are expected to break (a point
pair no longer spans a 3-point line). That break is the real question in the
neighbourhood and is NOT tested here.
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


def addv(*vs):
    r = (0, 0, 0)
    for v in vs:
        r = tuple((x + y) % 2 for x, y in zip(r, v))
    return r


def apply(M, v):
    return tuple(sum(M[i][j] * v[j] for j in range(3)) % 2 for i in range(3))


G = []
for cols in itertools.product(VECS, repeat=3):
    M = tuple(tuple(cols[j][i] for j in range(3)) for i in range(3))
    if len({apply(M, v) for v in NZ}) == 7:
        G.append(M)
LINES = []
for a, b in itertools.combinations(NZ, 2):
    L = frozenset([a, b, addv(a, b)])
    if L not in LINES:
        LINES.append(L)


def act_ln(M, L):
    return frozenset(apply(M, x) for x in L)


# ---------- 21-family ----------
FLAGS = [(p, L) for p in NZ for L in LINES if p in L]
PPAIR = [frozenset(x) for x in itertools.combinations(NZ, 2)]
LPAIR = [frozenset(x) for x in itertools.combinations(LINES, 2)]
say("[21] sizes: flags %d, point pairs %d, line pairs %d"
    % (len(FLAGS), len(PPAIR), len(LPAIR)))


def ppair_to_flag(pr):
    a, b = sorted(pr)
    return (addv(a, b), frozenset([a, b, addv(a, b)]))


def flag_to_ppair(f):
    p, L = f
    return frozenset(L - {p})


def lpair_to_flag(pr):
    L, M = sorted(pr, key=lambda S: sorted(S))
    p = next(iter(L & M))
    return (p, frozenset(sorted(L ^ M)[:0]) or
            next(N for N in LINES if p in N and N != L and N != M))


def flag_to_lpair(f):
    p, L = f
    others = [N for N in LINES if p in N and N != L]
    return frozenset(others)


checks = []
checks.append(("point pair -> flag",
               PPAIR, ppair_to_flag,
               lambda M, x: frozenset(apply(M, t) for t in x),
               lambda M, y: (apply(M, y[0]), act_ln(M, y[1]))))
checks.append(("flag -> point pair",
               FLAGS, flag_to_ppair,
               lambda M, y: (apply(M, y[0]), act_ln(M, y[1])),
               lambda M, x: frozenset(apply(M, t) for t in x)))
checks.append(("flag -> line pair",
               FLAGS, flag_to_lpair,
               lambda M, y: (apply(M, y[0]), act_ln(M, y[1])),
               lambda M, x: frozenset(act_ln(M, t) for t in x)))
say()
for name, dom, f, act_in, act_out in checks:
    imgs = [f(x) for x in dom]
    bij = len(set(imgs)) == len(dom)
    viol = sum(1 for x in dom for M in G if f(act_in(M, x)) != act_out(M, f(x)))
    say("[21] %-22s bijective: %-5s   equivariance violations / %d: %d"
        % (name, bij, len(dom) * 168, viol))

# round trip
rt = all(ppair_to_flag(flag_to_ppair(f)) == f for f in FLAGS)
say("[21] round trip flag -> point pair -> flag is the identity: %s" % rt)

# ---------- 28-family ----------
TRI = [frozenset(t) for t in itertools.combinations(NZ, 3)
       if addv(*t) != (0, 0, 0)]
AF = [(p, L) for p in NZ for L in LINES if p not in L]
say()
say("[28] sizes: triangles %d, antiflags %d" % (len(TRI), len(AF)))


def tri_to_af(T):
    a, b, c = sorted(T)
    return (addv(a, b, c), frozenset([addv(a, b), addv(b, c), addv(a, c)]))


imgs = [tri_to_af(T) for T in TRI]
viol = sum(1 for T in TRI for M in G
           if tri_to_af(frozenset(apply(M, x) for x in T))
           != (apply(M, tri_to_af(T)[0]), act_ln(M, tri_to_af(T)[1])))
say("[28] triangle -> antiflag  bijective: %s   equivariance violations / %d: %d"
    % (set(imgs) == set(AF), len(TRI) * 168, viol))

# ---------- the point that actually decides the question ----------
say()
say("[decide] The bijections above are the whole explanation: at q = 2 a point")
say("  pair {a,b} already determines its line (the third point is a+b) and the")
say("  flag (a+b, {a,b,a+b}). Nothing is coinciding by accident -- the")
say("  configurations are the SAME DATA written three ways, so of course the")
say("  stabilisers agree.")
say()
say("[decide] And the reason the multi-name count should not be chased:")
say("  it is not an invariant of the object. The count is the number of rows")
say("  in the operator's candidate list that happen to hit. Adding a row can")
say("  raise it; that already happened in this session (the Borel went from 4")
say("  names to 6 when two candidates were appended). A quantity that moves")
say("  when the observer edits a list is a property of the list.")
say("  => 'how many names' carries no weight. 'which determinations hold' does,")
say("     and those are now written down, above, in full.")
say()
say("[open] The live question next door, NOT answered here: at q > 2 a point")
say("  pair no longer determines a line's third point (lines have q+1 points),")
say("  so the 21-family should SPLIT. Which of these determinations survive")
say("  q > 2 is the same q-sweep already parked earlier in the session. That")
say("  one is worth doing; enumerating more q = 2 names is not.")

with open("why_one_subgroup_has_many_names_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
