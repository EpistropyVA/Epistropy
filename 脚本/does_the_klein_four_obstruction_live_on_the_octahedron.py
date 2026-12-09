"""W³ ⟦锚:闭链两种分法交叉⟧: B (22) has a K-invariant complement in Z (29) ⟺ K does not contain all three π-turns.
π-turns a, b, c satisfy abc = I (Klein four V₄ ≅ 𝔽₂², a+b+c = 0) ⟹ any two generate the third: 'all three' ⟺ 'two'.
Per K ∈ {⟨a⟩, ⟨b⟩, ⟨c⟩, V₄, ⟨−I⟩, ⟨mirror⟩, ⟨−I, a⟩}: (a) B complement · (c) Z^K → (Z/B)^K surjective [dims] ·
(o) octahedron class [O] is K-fixed in Z/B and has a K-fixed lift in Z.
Pre-registered: '[O] carries the V₄ obstruction' fails if [O] has a V₄-fixed lift, or lacks a fixed lift under some single π-turn.
Source of `does_the_carry_refuse_a_symmetric_complement.py` executed with output redirected (originals untouched)."""
import contextlib, io, itertools
SRC = "does_the_carry_refuse_a_symmetric_complement.py"
code = open(SRC, encoding="utf-8").read().replace('OUT = BASE + "/does_the_carry_refuse_a_symmetric_complement_results.txt"',
                                                  'OUT = BASE + "/../../data/scratch/_carry_copy_results.txt"')
g = {"__name__": "carry_copy"}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(code, SRC, "exec"), g)
assert "读数器两个方向都响 : PASS" in buf.getvalue()
ALL, gi, Zb, Bb, O = g["ALL"], g["gi"], g["Zb"], g["Bb"], g["O"]
has_complement, adapted, make_act, rank = g["has_complement"], g["adapted"], g["make_act"], g["rank_bitmask"]
faceset = set(ALL)
def act_of(signs):
    mv = lambda p: tuple(signs[i] * p[i] for i in range(3))
    img = [frozenset(mv(p) for p in f) for f in ALL]
    assert set(img) == faceset
    return make_act([gi[f] for f in img])
a, b, c = act_of((1, -1, -1)), act_of((-1, 1, -1)), act_of((-1, -1, 1))
mI, mz = act_of((-1, -1, -1)), act_of((1, 1, -1))
rk = lambda vs: rank(list(vs)) if vs else 0
inB = lambda v: rk(Bb + [v]) == len(Bb)
Q = adapted(Bb, Zb)[len(Bb):]
def span(vs):
    out = [0]
    for v in vs:
        out += [x ^ v for x in out]
    return out
Zspan = span(Zb)                                  # 2^29 too big — use fixed-space linear algebra instead
del Zspan
def fixed_space(gens, basis):
    rows, n = [], len(basis)
    piv, ker = {}, []
    for i, v in enumerate(basis):
        r = 0
        for k, gg in enumerate(gens):
            r |= (gg(v) ^ v) << (k * len(ALL))
        tag = 1 << i
        while r:
            h = r.bit_length() - 1
            if h in piv:
                pr, pt = piv[h]; r ^= pr; tag ^= pt
            else:
                piv[h] = (r, tag); break
        if not r: ker.append(tag)
    return [ _comb(t, basis) for t in ker]
def _comb(tag, basis):
    x = 0
    for i in range(len(basis)):
        if (tag >> i) & 1: x ^= basis[i]
    return x
def report(name, gens):
    comp = has_complement(adapted(Bb, Zb), len(Bb), gens)
    Zg = fixed_space(gens, Zb)
    img = rk(Bb + Zg) - len(Bb)
    qf = [x for x in span(Q) if all(inB(gg(x) ^ x) for gg in gens)]
    qdim = len(qf).bit_length() - 1
    o_fixed = all(inB(gg(O) ^ O) for gg in gens)
    o_lift = rk(Bb + Zg + [O]) == rk(Bb + Zg)        # O ≡ some K-fixed z (mod B)
    print(f"{name:12s}: B complement {comp!s:5} · Z^K→(Z/B)^K {img}/{qdim} surj {img == qdim!s:5} · [O] fixed {o_fixed} · [O] fixed lift {o_lift}")
    return comp, o_lift
r = {}
for name, gens in [("<a>", [a]), ("<b>", [b]), ("<c>", [c]), ("V4=<a,b>", [a, b]), ("<-I>", [mI]), ("<mirror z>", [mz]), ("<-I,a>", [mI, a])]:
    r[name] = report(name, gens)
ok = all(r[n][1] for n in ("<a>", "<b>", "<c>")) and not r["V4=<a,b>"][1]
print("pre-registered '[O] carries the V4 obstruction':", "PASS" if ok else "FAIL")
