"""Numbering vs address: Z/p^k (carries mix degrees) vs its associated graded F_p[t]/t^k (no carries).

Framework: `谱序列 ⟦锚:地址是编号的相伴分次⟧` (numbering = address + torsion + affine face),
`同名登记` torsion = extension class = carry.
Pre-registered:
    G1  both rings: #elements of valuation v is the same for every v (same address)
    G2  1-units U1 = {x ≡ 1 mod p}: max element order = |U1| (cyclic) in Z/p^k, p odd;
        in F_p[t]/t^k max order = p^ceil(log_p k) < |U1| for k >= 3  (degrees do not chain)
    G3  equals-kernel law D1 (group strata + overflow) holds in both rings,
        while |P| for x^a = y^b differs between them for some (a, b)  -> the law ignores carries,
        the count does not
    X1  falsification of G2: p = 2, Z/2^k (k >= 3) is NOT cyclic on U1 -> the cyclic claim must FAIL there
Scope: p in {2, 3, 5, 7}, k in 2..5, p^k <= 3125, a, b in 1..p+1.
"""
import itertools
from math import ceil, log


class Ring:
    def __init__(self, p, k, graded):
        self.p, self.k, self.graded = p, k, graded
        self.n = p ** k
        if graded:
            self.elems = list(itertools.product(range(p), repeat=k))  # coeffs of 1, t, ..., t^(k-1)
        else:
            self.elems = list(range(self.n))
        self.one = (1,) + (0,) * (k - 1) if graded else 1 % self.n
        self.zero = (0,) * k if graded else 0

    def mul(self, x, y):
        if not self.graded:
            return x * y % self.n
        p, k = self.p, self.k
        out = [0] * k
        for i, a in enumerate(x):
            if a:
                for j in range(k - i):
                    out[i + j] = (out[i + j] + a * y[j]) % p
        return tuple(out)

    def pw(self, x, e):
        r = self.one
        for _ in range(e):
            r = self.mul(r, x)
        return r

    def val(self, x):
        if self.graded:
            for i, a in enumerate(x):
                if a:
                    return i
            return self.k
        if x == 0:
            return self.k
        v = 0
        while x % self.p == 0:
            x //= self.p
            v += 1
        return v

    def is_one_unit(self, x):
        return (x[0] == 1) if self.graded else (x % self.p == 1)

    def order(self, x):
        y, m = x, 1
        while y != self.one:
            y = self.mul(y, x)
            m += 1
        return m


def P_count(R, a, b):
    fx = [R.pw(x, a) for x in R.elems]
    gy = [R.pw(y, b) for y in R.elems]
    from collections import Counter
    cf, cg = Counter(fx), Counter(gy)
    return sum(cf[t] * cg[t] for t in cf)


def D1_predicted(R, a, b):
    """group strata + overflow, computed inside R from valuation classes and unit-group fibres."""
    k = R.k
    by_v = {}
    for x in R.elems:
        by_v.setdefault(R.val(x), []).append(x)
    tot = 0
    for v in range(k):
        for w in range(k):
            s = a * v
            if s != b * w or s >= k:
                continue
            fx = [R.pw(x, a) for x in by_v[v]]
            gy = [R.pw(y, b) for y in by_v[w]]
            # both land in valuation-s class; group law on the s-class read through fibres:
            # pairs with equal value = sum over common values of fibre products
            from collections import Counter
            cf, cg = Counter(fx), Counter(gy)
            sizes_f, sizes_g = set(cf.values()), set(cg.values())
            if len(sizes_f) != 1 or len(sizes_g) != 1:
                return None  # fibres not uniform -> not a torsor, law cannot even be stated
            tot += sizes_f.pop() * sizes_g.pop() * len(set(cf) & set(cg))
    Na = sum(1 for x in R.elems if a * R.val(x) >= k)
    Nb = sum(1 for y in R.elems if b * R.val(y) >= k)
    return tot + Na * Nb


if __name__ == "__main__":
    g1 = g1t = 0
    g2_rows = []
    g3_hold = g3_t = 0
    g3_differ = 0
    for p in (2, 3, 5, 7):
        for k in range(2, 6):
            if p ** k > 3125:
                continue
            Z, G = Ring(p, k, False), Ring(p, k, True)
            for v in range(k + 1):
                g1t += 1
                g1 += sum(Z.val(x) == v for x in Z.elems) == sum(G.val(x) == v for x in G.elems)
            U1z = [x for x in Z.elems if Z.is_one_unit(x)]
            U1g = [x for x in G.elems if G.is_one_unit(x)]
            mz = max(Z.order(x) for x in U1z)
            mg = max(G.order(x) for x in U1g)
            g2_rows.append((p, k, len(U1z), mz, mg, p ** ceil(log(k, p) - 1e-12) if k > 1 else 1))
            for a in range(1, p + 2):
                for b in range(1, p + 2):
                    pz, pg = P_count(Z, a, b), P_count(G, a, b)
                    dz, dg = D1_predicted(Z, a, b), D1_predicted(G, a, b)
                    g3_t += 1
                    g3_hold += (dz == pz) and (dg == pg)
                    g3_differ += pz != pg
    print(f"G1 same #elements per valuation      {g1}/{g1t}")
    print("G2  p k |U1| | max order Z/p^k | max order gr | predicted gr p^ceil(log_p k)")
    g2_ok = x1_fired = True
    for p, k, u, mz, mg, pred in g2_rows:
        cyc = mz == u
        print(f"    {p} {k} {u:4d} | {mz:4d} {'cyclic' if cyc else 'NOT cyclic'} | {mg:4d} | {pred}")
        if p > 2 and not cyc:
            g2_ok = False
        if p > 2 and k >= 3 and mg >= u:
            g2_ok = False
        if mg != pred:
            g2_ok = False
    x1 = [(p, k) for p, k, u, mz, mg, pred in g2_rows if p == 2 and k >= 3 and mz != u]
    print(f"G2 overall {'PASS' if g2_ok else 'FAIL'}")
    print(f"X1 p=2, k>=3: Z/2^k U1 not cyclic at {x1}")
    print(f"G3 D1 law holds in both rings   {g3_hold}/{g3_t}")
    print(f"G3 |P| differs between Z/p^k and gr   {g3_differ}/{g3_t}")
