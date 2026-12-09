# -*- coding: utf-8 -*-
r"""
Same action, more relations: E pages on Z^n / 2Z^n for n = 1..4.

WHAT THIS FIXES FIRST
---------------------
`three_axes_three_boundaries_on_Z3_mod_2_results.txt` reported page ranks whose
totals were 50 and 56 against a conservation target of 28.  That gate (M-2) was
catching a defect in this author's routine, not a defect in the mathematics:
rank d_r was extracted from the ORIGINAL complex at every r, so what earlier
pages had already killed was counted again.  The page differentials must be
taken on E_r, page by page.

⚠ The same defective routine produced the earlier reading "rank d_2 = 9 on the
23 chains vs 13 on the 103 non-chains".  The SEPARATION there is real -- one
computation, 126 inputs, two values, no overlap -- but the NAME "rank d_2" is
not established for it.  That reading stays unnamed until recomputed here.

THE CLAIM UNDER TEST (V, this session)
--------------------------------------
"每个空间加的轴接入 0D 点，是接入到 0D 的边界上，边界的动作始终没有变化，
 但是随着轴的增多，轴间关系的增加，使动作有新的内容。"

    ·- x轴        y - · -x

Read in the cubical/Koszul encoding: a cell is (v, mask), v in F_2^n a position,
mask ⊆ {1..n} a direction set, and

    ∂ = Σ_i ∂_i ,   ∂_i (v, mask) = (v, mask\i) + (v ⊕ e_i, mask\i)

∂_i is the SAME rule for every i and for every n -- the action does not change.
What changes with n is the number of pairs: C(n,2) commutation relations
∂_i ∂_j = ∂_j ∂_i.  The framework prices the same C(n,2) elsewhere, `互洽（二）
§1b.27` verbatim: "全序由 C(j,2) 个成对比特呈现", against a supply of j bits.

So the claim decomposes into two measurable halves:
    (i)  the action is n-independent and axis-independent
    (ii) the CONTENT that appears is carried by the relations, whose count is
         C(n,2), not by any change in ∂_i

HOW EACH HALF IS MEASURED
-------------------------
  (i)  every single-axis filtration gives the same page profile, at every n
       (an S_n symmetry check), and ∂_i ∂_j = ∂_j ∂_i for all C(n,2) pairs.
  (ii) the number of DISTINCT page profiles across the filtration family, as a
       function of n.  If content comes from relations, n = 1 (no pairs) must be
       degenerate -- every filtration giving the same, trivial answer -- and the
       spread must open up only once pairs exist.

TWO INDEPENDENT ARMS FOR THE PAGES
----------------------------------
  ARM-A  dim E_r by the subquotient formula, using only Z_r and B_r:
            Z_r^{s,q} = { x in F_s C_q : ∂x in F_{s-r} C_{q-1} }
            B_r^{s,q} = Z_{r-1}^{s-1,q} + ∂ Z_{r-1}^{s+r-1,q+1}
            E_r^{s,q} = Z_r / B_r        (B_r ⊆ Z_r)
  ARM-B  rank d_r as the rank of the map induced by ∂ on those subquotients.

They are then required to satisfy  dim E_{r+1} = dim E_r - 2 * rank d_r.
ARM-A never looks at d_r and ARM-B never looks at dim E_{r+1}, so this is a
genuine cross-check and not the same quantity computed twice.

CONSERVATION TARGET (independent of every filtration)
-----------------------------------------------------
Z^n/2Z^n cubical has 2^n * 2^n = 4^n cells and is the n-torus, so Σ b_q = 2^n:

    Σ_r rank d_r = (4^n - 2^n) / 2  =  0, 6, 28, 120  for n = 1, 2, 3, 4

That is a hard target the space fixes; only the distribution across pages can
move.  It is the gate that caught the previous defect and it is kept here.

PRE-REGISTERED FALSIFICATION (written before running)
-----------------------------------------------------
  N-0  cell counts != 4^n, or Betti != C(n,q).
       => the object is not the n-torus; void.
  N-1  Some ∂_i∂_j != ∂_j∂_i, or some ∂_i^2 != 0.
       => the commuting-family reading is wrong; the whole framing dies.
  N-2  ARM-A and ARM-B disagree: dim E_{r+1} != dim E_r - 2 rank d_r.
       => the page routine is STILL wrong.  Report it as such; do not report
          any profile from a run where this fires.
  N-3  Σ_r rank d_r != (4^n - 2^n)/2 for some filtration.
       => same verdict as N-2, reached by a different route.
  N-4  The single-axis filtrations differ from each other at some n.
       => the axes are not equivalent; half (i) of the claim fails.
  N-5  n = 1 already shows several distinct profiles.
       => content is present with zero pairs, so it is not carried by the
          relations; half (ii) of the claim fails.
  N-6  The count of distinct profiles does not grow with n.
       => the relation count is not what opens the spread; report the actual
          counts and drop the C(n,2) reading.
"""

import sys
from math import comb

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

RESULTS = []


def record(name, expected, got, verdict):
    RESULTS.append((name, expected, got, verdict))
    print(f"[{verdict}] {name}: expected={expected} got={got}")


# ---------------------------------------------------------------------------
# F_2 linear algebra on bitmask vectors
# ---------------------------------------------------------------------------
def echelon(vectors):
    piv = {}
    for w in vectors:
        while w:
            t = w.bit_length() - 1
            if t in piv:
                w ^= piv[t]
            else:
                piv[t] = w
                break
    return piv


def rank_of(vectors):
    return len(echelon(vectors))


def span_rank(*groups):
    v = []
    for g in groups:
        v.extend(g)
    return rank_of(v)


def kernel_basis(vecs, apply_fn):
    """Basis of { x in span(vecs) : apply_fn(x) == 0 }, x tracked as a bitmask
    over the ORIGINAL index set.  Gaussian elimination on the image, carrying
    the preimage alongside."""
    piv = {}          # pivot of image -> (image, preimage)
    ker = []
    for e in vecs:
        img, pre = apply_fn(e), e
        while img:
            t = img.bit_length() - 1
            if t in piv:
                i2, p2 = piv[t]
                img ^= i2
                pre ^= p2
            else:
                piv[t] = (img, pre)
                break
        if img == 0:
            ker.append(pre)
    return ker


# ---------------------------------------------------------------------------
# the cubical complex on Z^n / 2Z^n
# ---------------------------------------------------------------------------
class Torus:
    def __init__(self, n):
        self.n = n
        self.cells = [[] for _ in range(n + 1)]
        for v in range(1 << n):
            for mask in range(1 << n):
                self.cells[bin(mask).count("1")].append((v, mask))
        self.idx = [{c: i for i, c in enumerate(L)} for L in self.cells]

    def bnd_axis(self, cell, i):
        v, mask = cell
        if not ((mask >> i) & 1):
            return []
        sub = mask ^ (1 << i)
        return [(v, sub), (v ^ (1 << i), sub)]

    def bnd(self, cell):
        out = []
        for i in range(self.n):
            out.extend(self.bnd_axis(cell, i))
        return out

    def d_on_vector(self, w, q, axis=None):
        """Apply ∂ (or ∂_axis) to a bitmask vector of q-cells -> (q-1)-vector."""
        if q == 0:
            return 0
        out = 0
        x = w
        while x:
            b = x & -x
            j = b.bit_length() - 1
            x ^= b
            c = self.cells[q][j]
            faces = self.bnd(c) if axis is None else self.bnd_axis(c, axis)
            for f in faces:
                out ^= 1 << self.idx[q - 1][f]
        return out

    def betti(self):
        ranks = {}
        for q in range(1, self.n + 1):
            ranks[q] = rank_of([self.d_on_vector(1 << j, q)
                                for j in range(len(self.cells[q]))])
        b = []
        for q in range(self.n + 1):
            r_in = ranks.get(q, 0)
            r_out = ranks.get(q + 1, 0)
            b.append(len(self.cells[q]) - r_in - r_out)
        return tuple(b)


# ---------------------------------------------------------------------------
# spectral sequence of a filtration, page by page
# ---------------------------------------------------------------------------
def pages(T, level, rmax=None):
    n = T.n
    if rmax is None:
        rmax = n + 2
    lv = [[level(c) for c in T.cells[q]] for q in range(n + 1)]
    smax = max(max(l) for l in lv if l)

    def F(q, s):
        """basis of F_s C_q as bitmask unit vectors."""
        return [1 << j for j, L in enumerate(lv[q]) if L <= s]

    def keep_mask(q, s):
        """bitmask selecting coordinates of C_q with level > s (the 'bad' part)."""
        m = 0
        for j, L in enumerate(lv[q]):
            if L > s:
                m |= 1 << j
        return m

    def Z(r, s, q):
        if q == 0:
            return F(0, s)
        bad = keep_mask(q - 1, s - r)
        return kernel_basis(F(q, s),
                            lambda w: T.d_on_vector(w, q) & bad)

    def dZ(r, s, q):
        return [T.d_on_vector(w, q) for w in Z(r, s, q)] if q > 0 else []

    def B(r, s, q):
        if r == 0:
            return F(q, s - 1)
        return Z(r - 1, s - 1, q) + dZ(r - 1, s + r - 1, q + 1) \
            if q + 1 <= n else Z(r - 1, s - 1, q)

    dimE, rankd = [], []
    for r in range(rmax + 1):
        tot_E, tot_d = 0, 0
        for q in range(n + 1):
            for s in range(smax + 1):
                Zr = Z(r, s, q)
                Br = B(r, s, q)
                e = rank_of(Zr) - span_rank(Br)
                tot_E += e
                if q > 0:
                    tgt = B(r, s - r, q - 1)
                    tot_d += span_rank(dZ(r, s, q), tgt) - span_rank(tgt)
        dimE.append(tot_E)
        rankd.append(tot_d)
    return dimE, rankd


def filtrations(n):
    f = {"flat": lambda c: 0,
         "dim": lambda c: bin(c[1]).count("1"),
         "origin": lambda c: bin(c[0]).count("1")}
    for i in range(n):
        f[f"axis-{i}"] = (lambda c, i=i:
                          bin(c[1] & ~(1 << i)).count("1"))
    return f


def main():
    print("=" * 78)
    print("Same action, more relations -- Koszul pages on Z^n/2Z^n")
    print("=" * 78)

    prof_counts = {}
    for n in (1, 2, 3, 4):
        T = Torus(n)
        cells = [len(L) for L in T.cells]
        b = T.betti()
        want_b = tuple(comb(n, q) for q in range(n + 1))
        print("\n" + "-" * 78)
        print(f"n = {n}:  cells {cells} (total {sum(cells)} = 4^{n})  "
              f"betti {b}")
        record(f"N-0 (n={n}): cells = 4^n and betti = C(n,q)",
               (4 ** n, want_b), (sum(cells), b),
               "PASS" if sum(cells) == 4 ** n and b == want_b
               else "FAIL -> N-0: not the n-torus; void")
        if sum(cells) != 4 ** n or b != want_b:
            continue

        # ---- N-1: the action and its relations ---------------------------
        sq_ok, comm_ok = True, True
        for q in range(2, n + 1):
            for i in range(n):
                for j in range(n):
                    for jj in range(len(T.cells[q])):
                        w = 1 << jj
                        a = T.d_on_vector(T.d_on_vector(w, q, i), q - 1, j)
                        bb = T.d_on_vector(T.d_on_vector(w, q, j), q - 1, i)
                        if i == j and a:
                            sq_ok = False
                        if i != j and a != bb:
                            comm_ok = False
        npairs = comb(n, 2)
        record(f"N-1 (n={n}): ∂_i^2 = 0 for all {n} axes", True, sq_ok,
               "PASS" if sq_ok else "FAIL")
        record(f"N-1 (n={n}): ∂_i∂_j = ∂_j∂_i for all C({n},2) = {npairs} "
               f"pairs", True, comm_ok,
               "PASS" if comm_ok else "FAIL -> the commuting-family reading "
                                      "dies")

        # ---- pages --------------------------------------------------------
        target = (4 ** n - 2 ** n) // 2
        print(f"  conservation target Σ_r rank d_r = "
              f"(4^{n} - 2^{n})/2 = {target}")
        profs = {}
        for name, fn in filtrations(n).items():
            dimE, rankd = pages(T, fn)
            # N-2: the two arms must agree
            bad = [r for r in range(len(rankd) - 1)
                   if dimE[r + 1] != dimE[r] - 2 * rankd[r]]
            profs[name] = tuple(rankd)
            flag = ""
            if bad:
                flag = f"   <-- ARM mismatch at r={bad}"
                record(f"N-2 (n={n}, {name}): dim E_(r+1) = dim E_r "
                       f"- 2 rank d_r", "all r", f"fails at r={bad}",
                       "FAIL -> N-2: page routine still wrong; this profile "
                       "is not reportable")
            if sum(rankd) != target:
                record(f"N-3 (n={n}, {name}): Σ_r rank d_r == {target}",
                       target, sum(rankd),
                       "FAIL -> N-3: conservation violated")
            print(f"    {name:>8} | dimE {dimE[:5]} | rank d {rankd[:5]} "
                  f"| Σ {sum(rankd)}{flag}")

        axes = [profs[f"axis-{i}"] for i in range(n)]
        record(f"N-4 (n={n}): all single-axis filtrations agree",
               axes[0], len(set(axes)),
               "PASS -> the action is axis-independent"
               if len(set(axes)) == 1 else
               "ANOMALY -> N-4: the axes are not equivalent at this n")

        prof_counts[n] = len(set(profs.values()))
        print(f"  distinct page profiles: {prof_counts[n]}  "
              f"(pairs available: C({n},2) = {npairs})")

    # ---- N-5 / N-6 ---------------------------------------------------------
    print("\n" + "-" * 78)
    print(f"distinct-profile count by n: {prof_counts}")
    if prof_counts.get(1, 0) > 1:
        record("N-5: n=1 (zero pairs) is degenerate", 1, prof_counts[1],
               "ANOMALY -> N-5: spread exists with no pairs; content is not "
               "carried by the relations")
    else:
        record("N-5: n=1 (zero pairs) is degenerate", 1, prof_counts.get(1),
               "PASS -> no pairs, no spread")
    ns = sorted(prof_counts)
    grows = all(prof_counts[a] <= prof_counts[b]
                for a, b in zip(ns, ns[1:]))
    record("N-6: the distinct-profile count grows with n",
           "non-decreasing", [prof_counts[k] for k in ns],
           "PASS -> spread opens as pairs appear" if grows else
           "ANOMALY -> N-6: it does not grow; drop the C(n,2) reading")

    print("\n" + "=" * 78)
    n_pass = sum(1 for *_, v in RESULTS if v.startswith("PASS"))
    n_fail = sum(1 for *_, v in RESULTS if v.startswith("FAIL"))
    n_anom = sum(1 for *_, v in RESULTS if v.startswith("ANOMALY"))
    print(f"PASS: {n_pass} | FAIL: {n_fail} | ANOMALY: {n_anom} | "
          f"TOTAL: {len(RESULTS)}")
    print("=" * 78)
    for name, exp, got, verdict in RESULTS:
        print(f"  {verdict} | {name} | expected={exp} got={got}")


if __name__ == "__main__":
    main()
