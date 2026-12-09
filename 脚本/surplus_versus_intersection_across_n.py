# -*- coding: utf-8 -*-
"""
The identity dim(cap) = codim(span) is special to n = 4. Here is the general law.

Previous script (intersection_bit_carries_a_unit.py) found, for pairs of lines
in PG(3,2) = pairs of 2-dimensional subspaces of F_2^4:

    dim(L cap M) = codim<L, M>      (both 1 when they meet, both 0 when skew)

and read that as "the meet/skew sign carries a unit of intersection". This
script asks whether that identity is general or is an artefact of n = 4,
because the framework's own Whitney table (互洽（二）§7) is indexed by exactly
the quantity that would spoil it:

    n <= 3 : low-dimensional tools suffice, Whitney trick not needed
    n  = 4 : 2 + 2 = 4, 同维卡死, Whitney trick FAILS
    n >= 5 : 2 + 2 < 5, 富余空间, Whitney trick succeeds

By Grassmann, for two 2-dimensional subspaces of F_2^n,

    dim(span) = 4 - dim(cap)   =>   codim(span) = n - 4 + dim(cap)

so the framework's surplus column is literally (n - 4), and the intersection
bit rides on top of it. The two readings coincide iff n = 4.

Script tabulates dim(cap) against codim(span) for n = 3,4,5,6 by direct
enumeration of 2-dimensional subspaces, and records where the coincidence
holds and where it fails.

Scope: q = 2, n <= 6 (F_2^6 has 651 two-dimensional subspaces; the pair count
at n = 6 is ~212k, which is why n stops at 6). Exact integer arithmetic.

Not covered: q > 2 (the Grassmann identity is characteristic-free, so the
arithmetic carries, but nothing else here is claimed for q > 2), and any claim
that the framework's i/j/k absorption IS this surplus -- see the closing note.
"""
import sys
import itertools
sys.stdout.reconfigure(encoding='utf-8')

out = []


def say(s=""):
    out.append(s)
    print(s)


def vecs(n):
    return [tuple((i >> b) & 1 for b in range(n)) for i in range(2 ** n)]


def addv(u, v):
    return tuple((a + b) % 2 for a, b in zip(u, v))


def planes(n):
    """all 2-dimensional subspaces of F_2^n, as frozensets of their 4 vectors"""
    nz = [v for v in vecs(n) if any(v)]
    S = set()
    for a, b in itertools.combinations(nz, 2):
        S.add(frozenset([tuple([0] * n), a, b, addv(a, b)]))
    return sorted(S, key=lambda P: sorted(P))


def sub_dim(vs, n):
    basis = []
    for v in vs:
        w = v
        for bvec in basis:
            lead = next(i for i, x in enumerate(bvec) if x)
            if w[lead]:
                w = addv(w, bvec)
        if any(w):
            basis.append(w)
            basis.sort(key=lambda u: next(i for i, x in enumerate(u) if x))
    return len(basis)


def gauss(n, k, q=2):
    num = den = 1
    for i in range(k):
        num *= q ** (n - i) - 1
        den *= q ** (k - i) - 1
    return num // den


say("[law] Grassmann: dim(cap) + dim(span) = 2 + 2 = 4")
say("      => codim(span) = n - dim(span) = n - 4 + dim(cap)")
say("      => dim(cap) = codim(span)  iff  n = 4")
say()
say("  %-4s %-10s %-12s %-30s %s"
    % ("n", "#2-subsp", "surplus n-4", "(dim cap, codim span) seen", "coincide?"))

for n in (3, 4, 5, 6):
    P = planes(n)
    assert len(P) == gauss(n, 2), (n, len(P), gauss(n, 2))
    seen = set()
    coincide = True
    pairs = 0
    for A, B in itertools.combinations(P, 2):
        dc = sub_dim([v for v in (A & B) if any(v)], n)
        ds = sub_dim([v for v in (A | B) if any(v)], n)
        assert dc + ds == 4, (n, dc, ds)
        seen.add((dc, n - ds))
        if dc != n - ds:
            coincide = False
        pairs += 1
    say("  %-4d %-10d %-12d %-30s %s"
        % (n, len(P), n - 4, sorted(seen), coincide))
say()
say("[verdict] the coincidence dim(cap) = codim(span) holds at n = 4 ONLY.")
say("  n = 3: the two readings differ by -1. Two distinct 2-subspaces of F_2^3")
say("         always meet in a line AND span everything: dim(cap)=1,")
say("         codim(span)=0. There is no leftover axis even though they meet.")
say("  n = 4: surplus 0, so the intersection bit IS the whole codimension.")
say("  n = 5: surplus 1, so there is a leftover axis even when skew.")
say()
say("[correction] So the earlier reading -- 'the sign carries a unit of")
say("  intersection, and the recording axis exists iff the lines meet' -- is")
say("  correct at n = 4 and FALSE in general. What is general is:")
say("      codim(span) = (n - 4) + dim(cap)")
say("  a baseline surplus plus the intersection bit. The framework's Whitney")
say("  column IS that baseline: '2+2 = 4 同维卡死' is surplus 0, '2+2 < 5")
say("  富余空间' is surplus >= 1. At n = 4 the baseline vanishes and the bit")
say("  is left alone -- which is exactly why n = 4 is the stuck dimension.")

say()
say("[note] the framework absorbs i at 4D, j at 5D, k at 6D (互洽（二）序轴")
say("  层级: i = 一阶·元素间, j = 二阶·关系间, k := ij = 复合·强制, i 与 j 的")
say("  跨层析出物). The surplus n-4 runs 0, 1, 2 over exactly those three")
say("  dimensions. That is a SHAPE ALIGNMENT of two integer sequences, both")
say("  of length 3, both starting at 0. It is not evidence: no map has been")
say("  exhibited from 'surplus dimensions available for a Whitney disk' to")
say("  'which imaginary unit is absorbed'. Registered, 按住不焊.")
say("  What WOULD be evidence: a construction taking a pair of 2-subspaces")
say("  with surplus s and producing the s-th imaginary unit, natural in the")
say("  pair. Not attempted here.")

say()
say("[independent] one thing that IS confirmed rather than aligned: the")
say("  framework says k := ij is 复合·强制, 'i 与 j 的跨层析出物' -- not an")
say("  independent third choice. The recording axis computed at n = 4 has the")
say("  same character: it is the quotient F_2^4/<L,M>, determined by L and M,")
say("  not selected. Both are 'forced, not chosen'. That much is a genuine")
say("  match of mechanism, though the objects still differ.")

with open("surplus_versus_intersection_across_n_results.txt", "w",
          encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
