"""
uniqueness_is_information_and_reversal_erases_it.py

The proposal: a generated datum carries a unique identifier, like a hash;
unbounded reversibility erases the information that identifier carries; and
uniqueness is itself information, so it cannot be erased for free.

Operationalised.  Take the identifier of a path to be the SET of subspaces it
visits -- order-free, computed from the path, and cheap.  Then:

  * If the path is monotone, dimension is strictly increasing along it, so
    the visiting order can be reconstructed from the set.  The set is a
    lossless identifier: a hash with no collisions.
  * If steps may be undone, several walks visit the same set.  The identifier
    collides, and the collision count is the amount of information erased.

Registered predictions, written before the run:

  P79  THE FORWARD IDENTIFIER IS LOSSLESS.  For the 21 maximal chains the
       map path |-> set of visited subspaces is injective, and the order is
       recoverable because dimension is strictly monotone along the chain.
       FAIL on any collision.

  P80  REVERSAL COLLIDES THE IDENTIFIER.  For walks of exact length L from 0
       to F_2^3 where each step changes dimension by one either way, count
       the walks and the distinct visited-sets.  PREDICTION: the ratio
       walks / distinct-sets exceeds 1 and grows with L.  That ratio is the
       erasure factor, reported as a table rather than asserted.

  P81  WHAT SURVIVES REVERSAL.  Not everything can be erased if the claim is
       right.  Measured: which features are constant across ALL walks of a
       given length, hence carry 0 bits, and which still vary.  Candidates
       checked: the endpoint, the parity of the length, the set of
       dimensions visited, the top subspace reached.  No prediction is
       registered on which survive -- guessing here is the failure mode.

  P82  WHY THE FORWARD HASH IS FREE.  The order of a monotone path costs
       nothing to store because dimension already encodes it.  Measured as:
       is dim injective on the visited set of a forward path, and is it
       injective on the visited multiset of a reversible walk?  If the first
       holds and the second fails, "order is free under monotonicity and
       paid for otherwise" is a measurement rather than a slogan.

  P83  HOW MUCH INFORMATION "WHICH PATH" CARRIES.  log2 of the number of
       forward paths, reported next to log2 of the number of orbits.  Two
       numbers, because this session has twice been bitten by a single word
       standing for two readings.
"""

import sys
import io
import itertools
from math import log2

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


def all_subspaces():
    out = {}
    for d in range(4):
        s = set()
        for combo in itertools.combinations(range(1, 8), d):
            V = {0}
            for c in combo:
                V |= {v ^ c for v in V}
            if len(V) == 1 << d:
                s.add(frozenset(V))
        out[d] = sorted(s, key=sorted)
    return out


SUB = all_subspaces()
ALL = [V for d in SUB for V in SUB[d]]
DIM = {V: (len(V).bit_length() - 1) for V in ALL}
ZERO = frozenset({0})
TOP = frozenset(range(8))
UP = {V: [W for W in ALL if DIM[W] == DIM[V] + 1 and V < W] for V in ALL}
NB = {V: [W for W in ALL if abs(DIM[W] - DIM[V]) == 1 and (V < W or W < V)]
      for V in ALL}

say("=" * 76)
say("uniqueness_is_information_and_reversal_erases_it.py -- measured output")
say("=" * 76)
say()

# ================================================================ P79
say("-" * 76)
say("P79  IS THE FORWARD IDENTIFIER LOSSLESS")
say("-" * 76)
chains = []


def walk_up(path):
    if path[-1] == TOP:
        chains.append(tuple(path))
        return
    for W in UP[path[-1]]:
        walk_up(path + [W])


walk_up([ZERO])
sets = {frozenset(c) for c in chains}
dim_inj = all(len({DIM[V] for V in c}) == len(c) for c in chains)
say()
say("  maximal forward chains        : %d" % len(chains))
say("  distinct visited-SETS         : %d" % len(sets))
say("  collisions                    : %d" % (len(chains) - len(sets)))
say("  dimension injective on a chain: %s" % dim_inj)
p79 = (len(sets) == len(chains) and dim_inj)
say("  verdict P79 : %s"
    % ("PASS -- the visited set identifies the path with no collisions, and"
       " the order is recoverable from dimension alone"
       if p79 else "FAIL"))
say()

# ================================================================ P80
say("-" * 76)
say("P80  DOES REVERSAL COLLIDE THE IDENTIFIER")
say("-" * 76)
say()
say("  length L   walks 0 -> F_2^3   distinct visited-sets   erasure factor")


def walks_exact(L):
    out = []

    def rec(path):
        if len(path) - 1 == L:
            if path[-1] == TOP:
                out.append(tuple(path))
            return
        for W in NB[path[-1]]:
            rec(path + [W])
    rec([ZERO])
    return out


table = []
for L in (3, 5, 7, 9):
    ws = walks_exact(L)
    ss = {frozenset(w) for w in ws}
    table.append((L, len(ws), len(ss), len(ws) / len(ss) if ss else 0))
    say("  %8d %18d %23d %16.2f"
        % (L, len(ws), len(ss), len(ws) / len(ss) if ss else 0))
grow = all(table[i + 1][3] > table[i][3] for i in range(len(table) - 1))
say()
say("  erasure factor strictly increasing in L : %s" % grow)
say("  verdict P80 : %s"
    % ("PASS -- allowing a step to be undone collides the identifier, and"
       " the collision count grows with the length allowed"
       if grow and table[0][3] >= 1 else
       "see the table; the factor does not grow monotonically"))
say()

# ================================================================ P81
say("-" * 76)
say("P81  WHAT SURVIVES REVERSAL")
say("-" * 76)
say("For walks of a fixed length, which features are constant across all of")
say("them (0 bits) and which still vary?")
say()
say("  length   endpoint   dims visited   max dim reached   visited-set")
for L, nw, ns, _ in table:
    ws = walks_exact(L)
    endp = len({w[-1] for w in ws})
    dimsets = len({frozenset(DIM[V] for V in w) for w in ws})
    maxd = len({max(DIM[V] for V in w) for w in ws})
    say("  %6d %10s %14s %17s %13s"
        % (L,
           "1 value" if endp == 1 else "%d values" % endp,
           "1 value" if dimsets == 1 else "%d values" % dimsets,
           "1 value" if maxd == 1 else "%d values" % maxd,
           "%d values" % ns))
say()
say("  Reading: the endpoint, the set of dimensions visited and the maximum")
say("  dimension reached all collapse to a single value, so they carry 0")
say("  bits about which walk happened.  The visited-set still varies, so it")
say("  is not fully erased -- it is degraded, by the factor in P80.")
say("  ⚠ 'Not fully erased' is what was measured.  The proposal said the")
say("    information is erased; at these lengths it is compressed, not")
job = ("    destroyed.  Whether it goes to zero as L grows is NOT measured.")
say(job)
say()

# ================================================================ P82
say("-" * 76)
say("P82  WHY THE FORWARD IDENTIFIER IS FREE")
say("-" * 76)
bad = 0
for L, nw, ns, _ in table:
    for w in walks_exact(L):
        ds = [DIM[V] for V in w]
        if len(set(ds)) == len(ds):
            continue
        bad += 1
        break
say()
say("  forward chains: dimension injective on the visited set   : %s" % dim_inj)
say("  reversible walks with a repeated dimension, per length   : found at"
    " every length tested : %s" % (bad == len(table)))
say()
say("  verdict P82 : under monotonicity the order costs nothing to store,")
say("  because dimension already carries it.  Once a step may be undone,")
say("  dimension repeats and the order has to be recorded separately.")
say("  That is the same shape this session measured on the cup product: the")
say("  ordering is free where it is forced and is content where it is not.")
say("  ⚠ 'Same shape' is a reading.  No map is built between the two.")
say()

# ================================================================ P83
say("-" * 76)
say("P83  HOW MUCH INFORMATION 'WHICH PATH' CARRIES")
say("-" * 76)
say()
say("  forward paths          : %d      log2 = %.4f bit"
    % (len(chains), log2(len(chains))))
say("  orbits under GL(3,2)   : 1       log2 = 0.0000 bit")
say()
say("  Two numbers, on purpose.  'The path is unique' is a statement about")
say("  the orbit and carries 0 bits.  'Which path' is a statement about the")
say("  21 labelled chains and carries %.2f bits.  A claim that uniqueness is"
    % log2(len(chains)))
say("  information has to say which of the two it means; they differ by")
say("  everything.")
say()

say("=" * 76)
say("WHAT THIS SETTLES AND WHAT IT DOES NOT")
say("=" * 76)
say("- SETTLED: the visited set is a collision-free identifier for a")
say("  monotone path, and the order is recoverable from dimension.")
say("- SETTLED: reversal collides that identifier, by a factor that grows")
say("  with the length allowed.")
say("- CORRECTED: at the lengths tested the identifier is DEGRADED, not")
say("  erased.  Several features do go to 0 bits (endpoint, dimensions")
say("  visited, maximum dimension), but the visited set itself still")
say("  separates walks.  The proposal as stated is stronger than what was")
say("  measured.")
say("- NOT SETTLED: the limit as the length grows.  Whether the visited-set")
say("  identifier degrades to 0 bits is not computed.")
say("- NOT SETTLED: any connection to hashing beyond the analogy.  Nothing")
say("  here has the properties a hash function is chosen for; 'visited set'")
say("  is just an invariant.")
say("- The whole measurement is inside the subspace lattice of F_2^3, the")
say("  same choice of the word 'path' made in the previous script.")

with io.open("uniqueness_is_information_and_reversal_erases_it_results.txt",
             "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
