"""B's V₄-obstruction W (2-dim, C₃ cycles its 3 classes, sum 0: `does_c3_cycle_the_klein_four_obstruction_results.txt`).
Is the class ↔ π-turn correspondence pinned by a dual partner? For each π-turn x and each class e, test whether e lifts under
U_x = ⟨x, −I⟩ = {I, x, −I, −x} and T_x = ⟨x, −y⟩ = {I, x, −y, −z}: lift ⟺ rep ∈ B + Z^{V₄} + Z^{K} (rep ranges over the class).
Pre-registered: pinned ⟺ for one family, the 3×3 table (class × x) is a permutation matrix. Otherwise only up to C₃
(`Fano机制 ⟦锚:先整体后代表点⟧`: the whole is canonical, picking representatives costs a choice)."""
import contextlib, io
SRC = "does_the_carry_refuse_a_symmetric_complement.py"
code = open(SRC, encoding="utf-8").read().replace('OUT = BASE + "/does_the_carry_refuse_a_symmetric_complement_results.txt"',
                                                  'OUT = BASE + "/../../data/scratch/_carry_copy_results.txt"')
g = {"__name__": "carry_copy"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(code, SRC, "exec"), g)
ALL, gi, Zb, Bb = g["ALL"], g["gi"], g["Zb"], g["Bb"]
adapted, make_act, rank = g["adapted"], g["make_act"], g["rank_bitmask"]
faceset = set(ALL)
def act_of(perm, signs):
    mv = lambda p: tuple(signs[i] * p[perm[i]] for i in range(3))
    img = [frozenset(mv(p) for p in f) for f in ALL]
    assert set(img) == faceset, (perm, signs)
    return make_act([gi[f] for f in img])
I3 = (0, 1, 2)
pi = {"x": act_of(I3, (1, -1, -1)), "y": act_of(I3, (-1, 1, -1)), "z": act_of(I3, (-1, -1, 1))}
mirror = {"x": act_of(I3, (-1, 1, 1)), "y": act_of(I3, (1, -1, 1)), "z": act_of(I3, (1, 1, -1))}   # mirror ⊥ axis
mI = act_of(I3, (-1, -1, -1))
rk = lambda vs: rank(list(vs)) if vs else 0
inB = lambda v: rk(Bb + [v]) == len(Bb)
Q = adapted(Bb, Zb)[len(Bb):]
def span(vs):
    out = [0]
    for v in vs: out += [x ^ v for x in out]
    return out
def fixed(gens, basis):
    piv, ker = {}, []
    for i, v in enumerate(basis):
        r = 0
        for k, gg in enumerate(gens): r |= (gg(v) ^ v) << (k * len(ALL))
        tag = 1 << i
        while r:
            h = r.bit_length() - 1
            if h in piv: pr, pt = piv[h]; r ^= pr; tag ^= pt
            else: piv[h] = (r, tag); break
        if not r: ker.append(tag)
    out = []
    for t in ker:
        x = 0
        for i in range(len(basis)):
            if (t >> i) & 1: x ^= basis[i]
        out.append(x)
    return out
V4 = [pi["x"], pi["y"]]
ZV = fixed(V4, Zb)
im = Bb + ZV
qf = [x for x in span(Q) if all(inB(h(x) ^ x) for h in V4)]
inim = lambda x, base: rk(base + [x]) == rk(base)
classes = []
for x in qf:
    if inim(x, im): continue
    if not any(inim(x ^ C, im) for C in classes): classes.append(x)
assert len(classes) == 3
r3 = act_of((1, 2, 0), (1, 1, 1))
order = [0]
while len(order) < 3:
    nxt = r3(classes[order[-1]])
    order.append(next(i for i, C in enumerate(classes) if inim(nxt ^ C, im)))
print("classes in C3 order (x→y→z rotation):", order)
for fam, mk in (("U_x=<x,-I>", lambda a: [pi[a], mI]), ("T_x=<x,-y>", lambda a: [pi[a], mirror[{"x": "y", "y": "z", "z": "x"}[a]]])):
    table = []
    for ci in order:
        row = []
        for a in "xyz":
            K = mk(a)
            row.append(int(inim(classes[ci], im + fixed(K, Zb))))
        table.append(row)
    perm = all(sum(r) == 1 for r in table) and all(sum(col) == 1 for col in zip(*table))
    print(f"{fam}: rows = classes (C3 order), cols = x,y,z : {table} · permutation matrix {perm}")
