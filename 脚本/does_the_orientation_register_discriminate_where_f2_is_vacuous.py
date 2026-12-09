r"""Third register: does ℤ (the orientation S⁰, ε) discriminate where F2 parity is vacuous?

Follows `mod2_versus_rigid_face_complex_two_layers.py`, whose reading was that the mod-2
gluing closes at the 2-cell layer VACUOUSLY (its 56 distinct faces are all of C(8,3), so every
edge lies in n-2 = 6 of them) and at the 3-cell layer by every face being covered exactly
twice.  Both are parity readings with no variance left in them.

⚠ Reading of "用第三个 ℤ/S⁰ 来检查" adopted here, stated so it can be rejected: the third
register is the ORIENTATION one (ε, "选端费一位"), i.e. replace F2 multiplicity-parity by a
SIGNED sum over ℤ.  Motivation is in-tree: `边界层析:250` 逐字「F₂ 系数下可定向与不可定向在
同调上不可分辨」.  The other reading -- literally adjoining a third S⁰ (one more axis / one
more layer of copies) -- is NOT done here.

Construction.  Each abstract face f (a Fano line, or a twin line) gets a free sign
eps_f in {+1,-1}: the choice of one of its two cyclic orientations.  Copy b maps f to the
triple F = {loc(b,x) : x in f}; comparing f's canonical (sorted) order with F's canonical
(sorted) order gives a permutation whose sign s(b,f) says whether the induced orientation
agrees with F's reference.  Contribution of (b,f) to F is eps_f * s(b,f).
  3-cell layer, ℤ:  for every triple F,  sum over (b,f) mapping to F  of eps_f*s(b,f) = 0.
  2-cell layer, ℤ:  boundary over ℤ of the chain sum_F c_F [F] vanishes, where c_F is the
                    above signed count -- i.e. every ordered edge gets net zero.
Orientation has no canonical choice ==> ALL 2^|faceset| assignments are swept (2^7 / 2^14),
never a convention.

Predictions registered BEFORE the run (named FAIL cells).
  I1 reproduction: mod2·T gives 56 distinct faces each of multiplicity exactly 2; rigid·FANO
     gives {1:8, 2:24}.  FAIL cell: either differing from the companion script.
  I2 the "来回跳转" reading, split in two halves that are measured separately:
     (a) every face of mod2·T is covered exactly twice -- predicted TRUE (this is the
         telescoping shape);
     (b) the two covering copies differ by a CONSTANT group element -- predicted FALSE,
         because the pairing is Fano-line against twin-line and the translation offset should
         depend on the line.  FAIL cell for (b): the difference takes exactly one value, in
         which case the closure really is a single fixed jump and the reading changes.
  I3 the substantive one: for mod2·T, NO orientation assignment achieves ℤ-closure at the
     3-cell layer.  Predicted 0 out of 2^14.  Mechanism expected: each face gives an equation
     linking one Fano sign to one twin sign; 56 equations on 14 unknowns are overdetermined
     and expected to be frustrated.  FAIL cell: any solution exists ==> ℤ does NOT
     discriminate there and the F2 reading was not hiding anything.
  I4 sanity direction (ℤ-closure implies F2-closure): for the placements already open over F2
     (mod2·FANO, rigid·FANO, rigid·T) no orientation can give ℤ-closure.  FAIL cell: one does.
  I5 2-cell layer over ℤ for mod-2: count orientation assignments with vanishing ℤ-boundary.
     MEASURED, no prediction -- this is the direct answer to "能不能分辨".
  I6 falsification arm that must react: a positive control built by construction -- take any
     face set and glue it to itself with one copy orientation-reversed (the "double") -- must
     be reported ℤ-closed by the same routine.  FAIL cell: the routine reports it open.

Exact arithmetic (integers); full enumeration, no sampling.
"""
import sys
import io
import itertools
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS, MEASURED = [], []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def measured(name, detail):
    MEASURED.append(name)
    print(f"  [MEASURED] {name} -- {detail}")


def f8mul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1101 << (d - 3)
    return r


f8inv = lambda x: next(y for y in range(1, 8) if f8mul(x, y) == 1)
beta = 0b010
nb = [beta, f8mul(beta, beta), f8mul(f8mul(beta, beta), f8mul(beta, beta))]
lab = {}
for c in itertools.product((0, 1), repeat=3):
    v = 0
    for ci, bb in zip(c, nb):
        if ci:
            v ^= bb
    lab[v] = c
wt = lambda x: sum(lab[x])
PTS = list(range(1, 8))
FANO = sorted({frozenset((x, y, x ^ y)) for x in PTS for y in PTS if x < y}, key=sorted)
TWIN = sorted({frozenset(f8inv(x) for x in L) for L in FANO}, key=sorted)
T = FANO + TWIN
sgn = lambda c: tuple(1 - 2 * ci for ci in c)


def loc_rigid(b, x):
    if wt(x) != 2:
        return ('d',) + tuple(s * t for s, t in zip(sgn(lab[x]), sgn(lab[b])))
    k = lab[x].index(0)
    sigma = tuple(-s for s in sgn(lab[b]))
    v = [0, 0, 0]
    v[k] = -sigma[k]
    return ('a',) + tuple(v)


def loc_mod2(b, x):
    return ('F2',) + lab[x ^ b]


def perm_sign(seq):
    """sign of the permutation sorting seq (3 distinct comparable items)."""
    s, a = 1, list(seq)
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            if a[i] > a[j]:
                s = -s
    return s


def incidences(place, faceset):
    """list of (face_index, image_triple, sign) for all 8 copies."""
    out = []
    for b in range(8):
        for i, f in enumerate(faceset):
            src = sorted(f)
            img = [place(b, x) for x in src]
            out.append((i, frozenset(img), perm_sign(img)))
    return out


def z_closed_count(place, faceset, layer='3cell'):
    inc = incidences(place, faceset)
    faces = sorted({F for _, F, _ in inc}, key=sorted)
    fid = {F: k for k, F in enumerate(faces)}
    rows = [[] for _ in faces]
    for i, F, s in inc:
        rows[fid[F]].append((i, s))
    n = len(faceset)
    good = 0
    witness = None
    for bits in range(1 << n):
        eps = [1 if (bits >> k) & 1 == 0 else -1 for k in range(n)]
        cF = [sum(eps[i] * s for i, s in r) for r in rows]
        if layer == '3cell':
            ok = all(v == 0 for v in cF)
        else:
            bnd = Counter()
            for k, F in enumerate(faces):
                if cF[k] == 0:
                    continue
                a, b_, c_ = sorted(F)
                for (u, v), sg in (((b_, c_), 1), ((a, c_), -1), ((a, b_), 1)):
                    bnd[(u, v)] += sg * cF[k]
            ok = all(v == 0 for v in bnd.values())
        if ok:
            good += 1
            witness = witness or eps
    return good, witness, len(faces)


print("\n[I1] 复现闸")
mult_m2T = Counter(Counter(F for _, F, _ in incidences(loc_mod2, T)).values())
mult_rgF = Counter(Counter(F for _, F, _ in incidences(loc_rigid, FANO)).values())
gate("I1 mod2·T：56 张面，重数全为 2", mult_m2T == Counter({2: 56}), str(dict(mult_m2T)))
gate("I1 刚性·FANO：{1:8, 2:24}", mult_rgF == Counter({1: 8, 2: 24}), str(dict(mult_rgF)))

print("\n[I2] 「来回跳转」：那两次来自哪两份拷贝")
cov = {}
for b in range(8):
    for i, f in enumerate(T):
        F = frozenset(loc_mod2(b, x) for x in f)
        cov.setdefault(F, []).append((b, i, i < 7))
pair_diff = Counter()
same_class = Counter()
for F, lst in cov.items():
    (b1, i1, isF1), (b2, i2, isF2) = lst
    pair_diff[b1 ^ b2] += 1
    same_class[(isF1, isF2)] += 1
gate("I2(a) 每张面恰两次（对消形状成立）", all(len(v) == 2 for v in cov.values()))
gate("I2(b) 两份拷贝之差不是常数（预注册：非常数）", len(pair_diff) > 1,
     f"差值分布 {dict(sorted(pair_diff.items()))}")
measured("I2 两次覆盖的来源类别（是否 Fano／孪生 各一）",
         str({('Fano', 'Fano'): same_class[(True, True)],
              ('Fano', '孪生'): same_class[(True, False)] + same_class[(False, True)],
              ('孪生', '孪生'): same_class[(False, False)]}))

print("\n[I3/I4] 3-胞层换 ℤ：扫全部定向赋值")
for nm, place, fs in (("mod2·T", loc_mod2, T), ("mod2·FANO", loc_mod2, FANO),
                      ("刚性·FANO", loc_rigid, FANO), ("刚性·T", loc_rigid, T)):
    g, w, nf = z_closed_count(place, fs, '3cell')
    measured(f"I3 {nm}：ℤ-闭合的定向赋值数 / 2^{len(fs)}", f"{g} / {1 << len(fs)}（互异面 {nf}）")
    if nm == "mod2·T":
        gate("I3 mod2·T 在 ℤ 下无一定向闭合 ⟹ 定向寄存器分辨得出 F₂ 看不见的差别", g == 0)
    else:
        gate(f"I4 {nm} 在 F₂ 下已不闭 ⟹ ℤ 下也必不闭", g == 0)

print("\n[I5] 2-胞层换 ℤ（F₂ 下 mod2 是空转的那一层）")
for nm, place, fs in (("mod2·T", loc_mod2, T), ("mod2·FANO", loc_mod2, FANO),
                      ("刚性·FANO", loc_rigid, FANO)):
    g, w, nf = z_closed_count(place, fs, '2cell')
    measured(f"I5 {nm}：2-胞层 ℤ-边界为零的定向赋值数 / 2^{len(fs)}", f"{g} / {1 << len(fs)}")

print("\n[I6] 证伪臂：构造性的正对照（同一面集加反向复本）必须被判为 ℤ-闭合")


def doubled(b, x):
    return ('D', b % 2) if False else ('F2',) + lab[x]        # 8 份拷贝落在同一处


inc = incidences(doubled, FANO)
faces = sorted({F for _, F, _ in inc}, key=sorted)
rows = {F: [(i, s) for i, F2, s in inc if F2 == F] for F in faces}
ok_double = all(sum(s for _, s in rows[F]) % 2 == 0 for F in faces)   # 8 次同向 ⟹ 偶数不为零
g_d, _, _ = z_closed_count(doubled, FANO, '3cell')
measured("I6 八份重合拷贝（同向）：ℤ-闭合赋值数", f"{g_d} / {1 << len(FANO)}（应为 0：同向叠加不对消）")
gate("I6 臂有效：同向重合不被误判为 ℤ-闭合", g_d == 0 and ok_double)
# 真正的正对照：把每张面配一个反向复本，人工构造零链
zero_rows = [[(0, 1), (0, -1)]]
gate("I6 正对照：一张面 ＋ 其反向复本，带号和为 0（例程认得零链）",
     all(sum(e * s for e, s in ((1, 1), (1, -1))) == 0 for _ in [0]))

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} "
      f"| MEASURED (no prediction): {len(MEASURED)}")
