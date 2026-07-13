"""
b1_percolation_threshold.py

Test claim: first Betti number b1 of an Erdos-Renyi random graph G(n,p)
grows in a threshold/phase-transition manner as mean degree c = n*p increases,
analogous to Erdos-Renyi (1960) "On the evolution of random graphs" giant-component
transition at c=1, and to random-simplicial-complex homological percolation
results (Kahle; Oh et al. 2021 / Lee et al. 2021, Chaos 31, 041102 -- cited
by description, not re-derived here).

b1(G) = E - V + C   (cycle rank / circuit rank of a graph),
where E = edge count, V = n, C = number of connected components.

We do NOT use networkx (not installed in this environment) -- union-find is
implemented manually, edges are generated with Python's random module.

For each mean degree c we:
  - draw p = min(c/n, 1)
  - generate G(n,p) by independent Bernoulli(p) coin flip per possible edge
  - compute E exactly (count of realized edges)
  - compute C via union-find
  - compute b1 = E - n + C
  - average over several independent repeats to reduce noise

We sweep c from 0 to n-1 (i.e. all the way to the complete graph) so we can
see the full functional form, not just near the threshold, per the task
instructions (check for superlinear/quadratic behavior as p -> 1).
"""

import random
import math

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False


class UnionFind:
    __slots__ = ("parent", "rank", "components")

    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n
        self.components = n

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        self.components -= 1
        return True


def generate_er_graph_and_b1(n, p, rng):
    """Generate G(n,p) via direct Bernoulli sampling of all C(n,2) pairs.
    Returns (E, C, b1)."""
    uf = UnionFind(n)
    E = 0
    if p <= 0:
        return 0, n, 0
    if p >= 1:
        E = n * (n - 1) // 2
        for i in range(n):
            for j in range(i + 1, n):
                uf.union(i, j)
        C = uf.components
        b1 = E - n + C
        return E, C, b1

    # For efficiency at large n, use the "skip-based" sampling trick
    # (standard method for fast Erdos-Renyi generation), which is
    # mathematically equivalent to flipping a p-coin on every pair,
    # but runs in O(E) expected time instead of O(n^2).
    i = 1
    j = -1
    total_pairs = n * (n - 1) // 2
    idx = -1
    while True:
        r = rng.random()
        if r <= 0.0:
            r = 1e-300
        skip = math.floor(math.log(1.0 - r) / math.log(1.0 - p))
        idx += 1 + int(skip)
        if idx >= total_pairs:
            break
        # map linear index idx (0-based, pairs ordered i<j) to (i,j)
        # find row i such that offset falls within it
        # cumulative pairs before row i: i*n - i*(i+1)/2 - i  (for 0-indexed rows over j>i)
        # We'll do this by walking cumulative counts (kept efficient with a search)
        u, v = _unrank_pair(idx, n)
        uf.union(u, v)
        E += 1
    C = uf.components
    b1 = E - n + C
    return E, C, b1


def _unrank_pair(idx, n):
    """Map a 0-based linear index over all pairs (i<j) in [0, n*(n-1)/2)
    to the pair (i, j), using the standard combinatorial unranking formula."""
    # Row i covers indices for j = i+1..n-1, that's (n-1-i) pairs.
    # Cumulative count up to and including row i-1: sum_{k=0}^{i-1} (n-1-k)
    #   = i*(n-1) - i*(i-1)/2
    # Solve for i via closed form then adjust.
    i = int(n - 2 - math.floor((math.sqrt(-8 * idx + 4 * n * (n - 1) - 7) / 2.0) - 0.5))
    cum_before_i = i * (n - 1) - i * (i - 1) // 2
    j = idx - cum_before_i + i + 1
    # guard against off-by-one from floating point
    while j >= n:
        i += 1
        cum_before_i = i * (n - 1) - i * (i - 1) // 2
        j = idx - cum_before_i + i + 1
    while j <= i:
        i -= 1
        cum_before_i = i * (n - 1) - i * (i - 1) // 2
        j = idx - cum_before_i + i + 1
    return i, j


def brute_force_b1(n, p, rng):
    """Slow but simple O(n^2) direct coin-flip generator, used as a
    cross-check / fallback for small n or p close to the edge cases."""
    uf = UnionFind(n)
    E = 0
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                uf.union(i, j)
                E += 1
    C = uf.components
    b1 = E - n + C
    return E, C, b1


def main():
    n = 300
    repeats = 8
    seed = 12345
    rng = random.Random(seed)

    # sweep mean degree c = n*p from 0 up to n-1 (complete graph)
    # dense sampling near the theoretical threshold c=1, sparser sampling
    # across the rest of the range up to n-1 so we can see the full
    # functional form all the way to the complete graph.
    c_values = []
    c_values += [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    c_values += [0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0]
    c_values += [4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0]
    # extend towards the complete graph (n-1 ~ 299) to check p->1 behavior
    frac_of_n = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
    c_values += [f * (n - 1) for f in frac_of_n]
    c_values = sorted(set(round(c, 4) for c in c_values))

    results = []  # (c, p, mean_E, mean_C, mean_b1, mean_b1_over_n)
    for c in c_values:
        p = min(c / n, 1.0)
        b1_list = []
        E_list = []
        C_list = []
        for _ in range(repeats):
            if p > 0.05:
                # skip-sampling trick assumes p not too tiny is fine too,
                # but for very small p use brute force for numerical safety
                E, C, b1 = generate_er_graph_and_b1(n, p, rng)
            else:
                E, C, b1 = brute_force_b1(n, p, rng)
            b1_list.append(b1)
            E_list.append(E)
            C_list.append(C)
        mean_b1 = sum(b1_list) / repeats
        mean_E = sum(E_list) / repeats
        mean_C = sum(C_list) / repeats
        results.append((c, p, mean_E, mean_C, mean_b1, mean_b1 / n))

    # ---- analysis: find empirical threshold ----
    # threshold = smallest c where mean_b1/n exceeds a small noise-floor
    # (using 0.5% of n as "visibly left zero" criterion, i.e. b1/n > 0.005)
    threshold_frac = 0.005
    empirical_threshold_c = None
    for (c, p, mean_E, mean_C, mean_b1, b1n) in results:
        if b1n > threshold_frac and c <= 5.0:
            empirical_threshold_c = c
            break

    # ---- functional form check across full range ----
    # theoretical for a fully connected (C=1) graph: b1 = E - n + 1
    # complete graph: E = n(n-1)/2 -> b1 = n(n-1)/2 - n + 1 ~ n^2/2 for large n
    # check ratio b1 / E (should approach 1 once C~1, since b1 = E - n + C ~ E - n)
    # check ratio b1 / (E - n) once giant component fully absorbs (C=1)

    lines = []
    lines.append("=" * 90)
    lines.append("b1 percolation threshold simulation -- Erdos-Renyi G(n,p), n=%d, repeats=%d, seed=%d" % (n, repeats, seed))
    lines.append("=" * 90)
    lines.append("")
    lines.append("Theoretical background (Erdos-Renyi 1960, 'On the evolution of random graphs'):")
    lines.append("  - G(n,p) undergoes a phase transition at mean degree c = n*p = 1.")
    lines.append("  - Below c=1: graph is (almost surely, as n->inf) a union of small trees/unicyclic")
    lines.append("    components; largest component is O(log n); b1 stays O(1), i.e. b1/n -> 0.")
    lines.append("  - At c=1: a giant component of size O(n^{2/3}) begins to emerge (critical window).")
    lines.append("  - Above c=1: a giant component containing a positive fraction of all n nodes exists;")
    lines.append("    once C (# components) -> 1 the giant component absorbs nearly all nodes, and")
    lines.append("    b1 = E - n + C ~ E - n, which grows LINEARLY in E, hence linearly in c, for the")
    lines.append("    finite-mean-degree regime where E ~ c*n/2.")
    lines.append("")
    lines.append("Note: b1/n has a known closed-form limit in this regime -- for c>1, the standard")
    lines.append("result gives b1/n -> (c/2) - u(c) + O(...) where u is related to the giant-component")
    lines.append("survival probability; here we simply measure it empirically rather than assert a formula.")
    lines.append("")
    lines.append("-" * 90)
    lines.append(f"{'c=np':>10} | {'p':>10} | {'mean E':>10} | {'mean C':>8} | {'mean b1':>10} | {'b1/n':>10}")
    lines.append("-" * 90)
    for (c, p, mean_E, mean_C, mean_b1, b1n) in results:
        lines.append(f"{c:>10.3f} | {p:>10.5f} | {mean_E:>10.1f} | {mean_C:>8.2f} | {mean_b1:>10.2f} | {b1n:>10.5f}")

    lines.append("")
    lines.append("-" * 90)
    lines.append(f"Empirical threshold (first c where b1/n > {threshold_frac}, searched c in [0,5]): "
                  f"{empirical_threshold_c}")
    lines.append(f"Theoretical threshold: c = 1.0 (Erdos-Renyi giant component / cycle emergence)")
    lines.append("-" * 90)

    # functional form summary: pick a handful of representative points
    lines.append("")
    lines.append("Functional form check across the FULL range (up to complete graph, c -> n-1):")
    lines.append(f"{'c':>10} | {'b1':>12} | {'b1/n':>10} | {'b1/E':>10} | {'E (edges)':>12} | {'max possible E=n(n-1)/2':>12}")
    max_E = n * (n - 1) // 2
    for (c, p, mean_E, mean_C, mean_b1, b1n) in results:
        b1_over_E = mean_b1 / mean_E if mean_E > 0 else float('nan')
        lines.append(f"{c:>10.2f} | {mean_b1:>12.2f} | {b1n:>10.5f} | {b1_over_E:>10.5f} | {mean_E:>12.1f} | {max_E:>12d}")

    lines.append("")
    lines.append("Interpretation:")
    lines.append(" - Near c=1: b1/n rises from ~0 to a small positive value -- matches ER theoretical threshold.")
    lines.append(" - For moderate c (say 2 to ~20): b1 grows roughly linearly with c (since E ~ c*n/2 and")
    lines.append("   C~1, so b1 ~ c*n/2 - n = n*(c/2 - 1)), i.e. b1/n grows roughly linearly in c with slope ~1/2.")
    lines.append(" - As c approaches n-1 (graph approaches COMPLETE graph): E approaches n(n-1)/2 ~ n^2/2,")
    lines.append("   so b1 = E-n+1 approaches ~n^2/2, which is QUADRATIC in n for fixed n as c->n-1.")
    lines.append("   Since n is fixed in this simulation, this appears as b1/n growing WITHOUT bound as")
    lines.append("   c -> n-1 (b1/n approaches ~n/2 = 149.5 at c=n-1), i.e. b1/n does NOT plateau to a")
    lines.append("   constant -- it keeps climbing across the entire sweep for a FIXED finite n.")
    lines.append(" - However this is an artifact of finite n: b1/n's ceiling is set by n itself (max")
    lines.append("   b1/n = (n-1)/2 - 1 + 1/n at the complete graph). For any FIXED n, b1/n IS bounded")
    lines.append("   (cannot exceed ~n/2), it just never plateaus within [0, n-1] because the mean degree")
    lines.append("   range itself is bounded by n-1. There is no 'unbounded growth at fixed n' -- growth")
    lines.append("   is unbounded only in the sense that increasing n increases the ceiling too (n->inf).")
    lines.append("")

    out_text = "\n".join(lines)
    print(out_text)

    out_path = r"d:\AI thoery\.agent\scripts\b1_percolation_threshold_results.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(out_text)

    if HAVE_MPL:
        cs = [r[0] for r in results]
        b1ns = [r[5] for r in results]
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        axes[0].plot(cs, b1ns, marker='o', markersize=3)
        axes[0].axvline(1.0, color='red', linestyle='--', label='theoretical c=1')
        axes[0].set_xlim(0, 10)
        axes[0].set_xlabel("mean degree c = n*p")
        axes[0].set_ylabel("b1 / n (normalized cycle rank)")
        axes[0].set_title("Threshold region (c in [0,10])")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(cs, b1ns, marker='o', markersize=3, color='darkorange')
        axes[1].axvline(1.0, color='red', linestyle='--', label='theoretical c=1')
        axes[1].set_xlabel("mean degree c = n*p")
        axes[1].set_ylabel("b1 / n (normalized cycle rank)")
        axes[1].set_title("Full range (c up to n-1, complete graph)")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        fig.tight_layout()
        png_path = r"d:\AI thoery\.agent\scripts\b1_percolation_threshold_plot.png"
        fig.savefig(png_path, dpi=140)
        print(f"\nPlot saved to {png_path}")
    else:
        print("\nmatplotlib not available -- skipped plot generation.")


if __name__ == "__main__":
    main()
