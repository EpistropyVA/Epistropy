"""Follow-up of `does_the_klein_four_obstruction_live_on_the_octahedron` (its hypothesis FAILED: O is G-invariant, lifts trivially).
Reading: under V₄ the fixed quotient (Z/B)^{V₄} is 3-dim, image of Z^{V₄} 1-dim (= [O]) ⟹ obstruction space W = (Z/B)^{V₄} / im is 2-dim.
Does the body-diagonal C₃ (x→y→z) cyclically permute the 3 nonzero classes of W (⟹ W ≅ 𝔽₄ as 𝔽₂[C₃]-module, e_a + e_b + e_c = 0
with e_x labelled by the π-turns), or act trivially? Pre-registered FAIL cell for the 'A+B+C=0' reading: C₃ acts trivially on W."""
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
a, b = act_of((0, 1, 2), (1, -1, -1)), act_of((0, 1, 2), (-1, 1, -1))
r3 = act_of((1, 2, 0), (1, 1, 1))
rk = lambda vs: rank(list(vs)) if vs else 0
inB = lambda v: rk(Bb + [v]) == len(Bb)
Q = adapted(Bb, Zb)[len(Bb):]
def span(vs):
    out = [0]
    for v in vs: out += [x ^ v for x in out]
    return out
# V4-fixed space of Z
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
Zg = fixed([a, b], Zb)
im_base = Bb + Zg                                   # B + Z^{V4}
qf = [x for x in span(Q) if inB(a(x) ^ x) and inB(b(x) ^ x)]   # reps of (Z/B)^{V4} (with 0)
# W = (Z/B)^{V4} / im : classes of qf modulo span(B + Z^{V4})
def cls(x):
    return rk(im_base + [x]) == rk(im_base)         # True ⟺ x in im (zero class)
nonzero = [x for x in qf if not cls(x)]
# group nonzero reps into W-classes
classes = []
for x in nonzero:
    for C in classes:
        if cls(x ^ C[0]): C.append(x); break
    else: classes.append([x])
print(f"(Z/B)^V4 dim {len(qf).bit_length()-1} · W nonzero classes {len(classes)} (expect 3 for a 2-dim W)")
# check r3 preserves V4-fixed quotient and permutes W classes
def which(x):
    for i, C in enumerate(classes):
        if cls(x ^ C[0]): return i
    return None if not cls(x) else "zero"
perm = [which(r3(C[0])) for C in classes]
print("C3 sends W-classes 0,1,2 to:", perm)
sumzero = cls(classes[0][0] ^ classes[1][0] ^ classes[2][0])
print("e0 + e1 + e2 = 0 in W:", sumzero)
cyc = sorted(perm) == [0, 1, 2] and all(perm[i] != i for i in range(3))
print("pre-registered 'A+B+C=0' reading (C3 cycles the three classes):", "PASS" if cyc and sumzero else "FAIL")
# label: which pi-turn fixes a lift of each class? (each single pi lifts everything — so instead report: class fixed by r3·? none)
