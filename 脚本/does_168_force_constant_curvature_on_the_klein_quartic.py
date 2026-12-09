# one-off: is GL(3,2) (2,3,7)-generated? curvature of (2,3,r) triangle groups; kappa on Klein {3,7} map
import itertools
from fractions import Fraction as F

def mul(a, b):  # 3x3 over F2, tuples of row bitmasks
    out = []
    for r in a:
        v = 0
        for j in range(3):
            if (r >> (2 - j)) & 1:
                v ^= b[j]
        out.append(v)
    return tuple(out)

I = (4, 2, 1)
G = []
for rows in itertools.product(range(1, 8), repeat=3):
    # invertible iff rows independent over F2
    s = {0}
    ok = True
    for r in rows:
        if r in s:
            ok = False; break
        s |= {x ^ r for x in s}
    if ok:
        G.append(tuple(rows))
assert len(G) == 168, len(G)

def order(g):
    x, n = g, 1
    while x != I:
        x, n = mul(x, g), n + 1
    return n

def gen_size(gens):
    seen = {I}; frontier = [I]
    while frontier:
        nxt = []
        for x in frontier:
            for g in gens:
                y = mul(x, g)
                if y not in seen:
                    seen.add(y); nxt.append(y)
        frontier = nxt
    return len(seen)

ords = {}
for g in G:
    ords.setdefault(order(g), []).append(g)
print("element orders:", {k: len(v) for k, v in sorted(ords.items())})

hits = 0; gen_full = 0
for a in ords[2]:
    for b in ords[3]:
        if order(mul(a, b)) == 7:
            hits += 1
            if gen_size([a, b]) == 168:
                gen_full += 1
print("(2,3,7) pairs:", hits, " generating all 168:", gen_full)
# falsification arm: (2,3,6) / (2,3,5) / (2,3,4) pairs in GL(3,2)
for r in (4, 5, 6):
    ps = [(a, b) for a in ords[2] for b in ords[3] if order(mul(a, b)) == r]
    sizes = sorted({gen_size([a, b]) for a, b in ps})
    print(f"(2,3,{r}) pairs:", len(ps), " generated subgroup sizes:", sizes)

print("1 - (1/2+1/3+1/r):", {r: str(1 - (F(1, 2) + F(1, 3) + F(1, r))) for r in (3, 4, 5, 6, 7)})
kappa = 1 - F(7, 2) + 7 * F(1, 3)
print("kappa at Klein {3,7} vertex:", kappa, " x24 =", 24 * kappa, " chi =", 24 - 84 + 56)
