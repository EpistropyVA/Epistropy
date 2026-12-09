from itertools import combinations, permutations, product
V = list(product((0, 1), repeat=3))
add = lambda a, b: tuple((x + y) % 2 for x, y in zip(a, b))
def det3(u, v, w):
    return u[0]*(v[1]*w[2]-v[2]*w[1]) - u[1]*(v[0]*w[2]-v[2]*w[0]) + u[2]*(v[0]*w[1]-v[1]*w[0])
def vol(p):
    o = p[0]; d = [tuple(x - y for x, y in zip(q, o)) for q in p[1:]]
    return abs(det3(*d))
def dists(p):
    return tuple(sorted(sum((x - y) ** 2 for x, y in zip(a, b)) for a, b in combinations(p, 2)))
def f2plane(p):
    a, b, c, d = p
    return add(add(a, b), c) == d
G = [lambda x, P=P, f=f: tuple(x[P[k]] ^ f[k] for k in range(3)) for P in permutations(range(3)) for f in V]
subs = [tuple(s) for s in combinations(V, 4)]
seen, rows = set(), []
for s in subs:
    k = frozenset(s)
    if k in seen:
        continue
    orb = {frozenset(g(v) for v in s) for g in G}
    seen |= orb
    rows.append((len(orb), vol(s), dists(s), f2plane(s)))
rows.sort(key=lambda r: (r[1] > 0, r[0]))
tot = {"coplanar": 0, "solid": 0}
for n, v, d, f in rows:
    tot["solid" if v else "coplanar"] += n
    print(f"orbit {n:<2} 6*vol={v} dist2={d} F2-plane={f} regular={len(set(d)) == 1}")
print("total", sum(r[0] for r in rows), tot)
