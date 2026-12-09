# Framework verdict on the capacity 1/4 (区分的常性「1/4 的死因」): 1/n legal iff n = order of a freely acting group
# (边界层析 ⟦1/n合法性⟧; non-free: legal denominator = orbit length ⟦中线分母即轨道长⟧); "2D 层无 4 阶自由作用".
# Open item (开放问题 I): "缺的对象 = 一个 4 阶自由作用". Test where a free order-4 action on a vertex star exists.
import itertools

def stab_report(name, group, apply_v, apply_f, faces, v):
    star = [f for f in faces if v in f]
    stab = [g for g in group if apply_v(g, v) == v]
    # orbits of the stabilizer on incident faces
    seen, orbs = set(), []
    for f in star:
        if f in seen: continue
        o = {apply_f(g, f) for g in stab}; seen |= o; orbs.append(len(o))
    # free order-4 subgroups acting on the star: cyclic <g> with g^4 = id, g^2 != id, no star face fixed by g or g^2
    def power(g, n, x, ap):
        for _ in range(n): x = ap(g, x)
        return x
    free4 = 0
    for g in stab:
        if all(power(g, 4, f, apply_f) == f for f in star) and any(power(g, 2, f, apply_f) != f for f in star):
            if all(apply_f(g, f) != f and power(g, 2, f, apply_f) != f for f in star):
                free4 += 1
    print(f"{name}: deg={len(star)} |stab|={len(stab)} orbit lengths on star={sorted(orbs)} "
          f"elements generating a free C4 on the star={free4}")

# T1: Fano torus (two Fano classes on Z7) -- automorphisms by brute force over S7
tri = {frozenset(((i) % 7, (i + 1) % 7, (i + 3) % 7)) for i in range(7)} | {frozenset(((i) % 7, (i + 2) % 7, (i + 3) % 7)) for i in range(7)}
aut = [p for p in itertools.permutations(range(7)) if {frozenset(p[x] for x in t) for t in tri} == tri]
print("Fano torus automorphisms:", len(aut))
stab_report("T1 Fano torus vertex 0", aut, lambda g, v: g[v], lambda g, f: frozenset(g[x] for x in f), list(tri), 0)
print("   (any free action of a group of order 4 needs 4 | deg; Fano torus deg 6, Klein {3,7} deg 7 -> impossible)")

# O_h as signed permutations
Oh = [(p, s) for p in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)]
def act(g, x):
    p, s = g; return tuple(s[i] * x[p[i]] for i in range(3))
actf = lambda g, f: frozenset(act(g, x) for x in f)

# T2/T3: rhombic dodecahedron shell
st = list(itertools.product((1, -1), repeat=3))
ax = [tuple(2 * s if i == k else 0 for i in range(3)) for k in range(3) for s in (1, -1)]
rh = []
for a, b in itertools.combinations(ax, 2):
    ia = next(i for i in range(3) if a[i]); ib = next(i for i in range(3) if b[i])
    if ia == ib: continue
    ss = [s for s in st if s[ia] * a[ia] > 0 and s[ib] * b[ib] > 0]
    rh.append(frozenset((a, b, ss[0], ss[1])))
stab_report("T2 rhombic dodecahedron, axis vertex (2,0,0)", Oh, act, actf, rh, (2, 0, 0))
stab_report("T3 rhombic dodecahedron, station (1,1,1)  ", Oh, act, actf, rh, (1, 1, 1))

# T2'/T3': cube shell of a 2x2x2 block centred at origin (coords -2,0,2): face-centre vertex and corner
sq = []
for axis in range(3):
    for side in (-2, 2):
        for a, b in itertools.product((-2, 0), repeat=2):
            o = [i for i in range(3) if i != axis]; q = []
            for da, db in ((0, 0), (2, 0), (2, 2), (0, 2)):
                c = [0, 0, 0]; c[axis] = side; c[o[0]] = a + da; c[o[1]] = b + db; q.append(tuple(c))
            sq.append(frozenset(q))
stab_report("T2' cube shell, face-centre vertex (2,0,0) ", Oh, act, actf, sq, (2, 0, 0))
stab_report("T3' cube shell, corner (2,2,2)              ", Oh, act, actf, sq, (2, 2, 2))
