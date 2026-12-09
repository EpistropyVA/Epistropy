"""W³ ⟦锚:闭链两种分法交叉⟧: P (planar cycles, 17) has a K-invariant complement in Z (29) ⟺ K has no coordinate π-turn.
Candidate mechanism: only involutions can obstruct (C₃ odd ⟹ Maschke; Gaschütz ⟹ Sylow-2 decides); among the 7 involutions of
G ≅ A₄×C₂ only the π-turns fix a through-origin face (HSMASK) — the face shared by the pair of copies they swap — so in 𝔽₂
the norm v + gv cancels that face and lands in P while v does not.
Per involution g read: (a) P has a ⟨g⟩-invariant complement · (b) g fixes some through-origin face · (c) Z^g → (Z/P)^g surjective.
Pre-registered FAIL cell for the mechanism: some g with (b) ≠ not (a), or (c) ≠ (a). Reader controls K1/K2 of the source must PASS.
Runs the source of `does_the_carry_refuse_a_symmetric_complement.py` with its output redirected (source file and its results untouched)."""
import contextlib, io, itertools
SRC = "does_the_carry_refuse_a_symmetric_complement.py"
code = open(SRC, encoding="utf-8").read().replace('OUT = BASE + "/does_the_carry_refuse_a_symmetric_complement_results.txt"',
                                                  'OUT = BASE + "/../../data/scratch/_carry_copy_results.txt"')
g = {"__name__": "carry_copy"}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(code, SRC, "exec"), g)
assert "读数器两个方向都响 : PASS" in buf.getvalue(), "reader controls failed"
ALL, gi, HS, Zb, Pb, Bb = g["ALL"], g["gi"], g["HSMASK"], g["Zb"], g["Pb"], g["Bb"]
has_complement, adapted, make_act, rank = g["has_complement"], g["adapted"], g["make_act"], g["rank_bitmask"]
faceset = set(ALL)
invs = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        mv = lambda p, perm=perm, signs=signs: tuple(signs[i] * p[perm[i]] for i in range(3))
        img = [frozenset(mv(p) for p in f) for f in ALL]
        if set(img) != faceset: continue
        fp = [gi[f] for f in img]
        if all(fp[fp[i]] == i for i in range(len(fp))) and fp != list(range(len(fp))):
            name = f"perm{perm} signs{signs}"
            invs.append((name, fp))
print(f"involutions in G: {len(invs)}")
def fixed_basis(act, basis):
    # solve x in span(basis) with act(x) = x : kernel of (act - id) restricted to span
    n = len(basis); vecs = []
    for mask in range(1 << n) if n <= 20 else []:
        pass
    rows = [(act(v) ^ v, 1 << i) for i, v in enumerate(basis)]
    piv, ker = {}, []
    for r, tag in rows:
        while r:
            h = r.bit_length() - 1
            if h in piv:
                pr, pt = piv[h]; r ^= pr; tag ^= pt
            else:
                piv[h] = (r, tag); break
        if not r: ker.append(tag)
    out = []
    for tag in ker:
        x = 0
        for i in range(n):
            if (tag >> i) & 1: x ^= basis[i]
        out.append(x)
    return out
rk = lambda vs: rank(list(vs)) if vs else 0
ok = True
for name, fp in invs:
    act = make_act(fp)
    a = has_complement(adapted(Pb, Zb), len(Pb), [act])
    b = any(fp[i] == i and (HS >> i) & 1 for i in range(len(ALL)))
    Zg = fixed_basis(act, Zb)
    img_dim = rk(Pb + Zg) - len(Pb)                      # dim of image of Z^g in Z/P
    Q = adapted(Pb, Zb)[len(Pb):]                         # coset reps of Z/P
    # (Z/P)^g : classes [q] with act(q)+q in P
    qg = fixed_basis(lambda v: v if rk(Pb + [act(v) ^ v]) == len(Pb) else v ^ (1 << 200), Q)  # placeholder, replaced below
    rows = []
    for i, q in enumerate(Q):
        rows.append(q)
    # brute: dimension of {x in span(Q): act(x)+x in P}
    n = len(Q); cnt = 0
    for m in range(1 << n):
        x = 0
        for i in range(n):
            if (m >> i) & 1: x ^= Q[i]
        if rk(Pb + [act(x) ^ x]) == len(Pb): cnt += 1
    quot_fixed_dim = cnt.bit_length() - 1
    c = img_dim == quot_fixed_dim
    agree = (b == (not a)) and (c == a)
    ok &= agree
    print(f"{name}: (a) P complement {a} · (b) fixes a through-origin face {b} · (c) Z^g->(Z/P)^g surjective {c} "
          f"[{img_dim}/{quot_fixed_dim}] · {'aligned' if agree else 'MISALIGNED'}")
print("mechanism alignment over all involutions:", "PASS" if ok else "FAIL")
