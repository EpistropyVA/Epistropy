r"""The mod-2 image as a face complex: the same two-layer machine, side by side with the rigid shell.

Taskboard item "换粘法：走 W³ 的 mod 2 像那条 —— 缺的是把「甲板共享」翻成面复形上的可数构造".
`why_the_rigid_shell_cannot_close_orbit_reading.py` built that machine for `W³ §1.6`'s rigid
placement (14 locations, non-free F2^3 action) and reproduced its six recorded readings.  This
script runs the identical machine on the mod-2 placement and puts the two side by side.

Placements (both copied from the tree, not re-derived):
  RIGID  loc_B of `6D_bott_echo/glue_at_e7_and_the_two_fanos_of_the_rigid_shell.py`
         = `W² §4.5a` as placed by `W³ §1.6`; 14 locations = 8 body diagonals + 6 face axes.
  MOD2   loc_A of `is_distinction_up_plus_identification_the_cause_of_closure.py`
         = x -> x xor b on F2^3; 8 locations; deck x -> x + 111 shared by all copies.

⚠ TWO DIFFERENT "closures", kept apart, exactly as in the companion script:
  2-cell layer = every EDGE lies in an even number of DISTINCT faces (∂₂ = 0 over F2);
  3-cell layer = every FACE has even multiplicity ACROSS THE 8 COPIES.
`W³ §1.6` reports the first for the rigid shell (48 odd edges); `互洽（二） §1b.27`'s table reports
the second for all six gluings (mod-2 with T: 0 odd faces).

Face sets per copy, both run for each placement:
  FANO  the 7 Fano lines            (what `W³ §1.6`'s 32 distinct faces are built from)
  T     Fano + multiplicative twin  (what the closure table of `互洽（二） §1b.27` uses)

Predictions registered BEFORE the run (named FAIL cells).
  H1 reproduction gate (rigid, FANO): V=14, F=32, E=72, chi=-26, edge multiplicities
     {1:48, 2:24}, 2-cell odd edges 48.  FAIL cell: any number differing from the companion.
  H2 reproduction gate (mod-2, T): 3-cell layer closes, 0 odd faces; (mod-2, FANO): 56 odd
     faces -- both recorded in the `互洽（二） §1b.27` table.  FAIL cell: either differing.
  H3 prediction: mod-2 closes at the 2-CELL layer as well, for BOTH face sets, because all 8
     locations form ONE free orbit, so every edge orbit has even incidence.  Counting: with
     FANO the 8 copies give 56 distinct faces, 56*3 = 168 incidences over the 28 pairs of
     F2^3 = 6 each.  FAIL cell: any odd edge.
  H4 the structural contrast, prediction: the rigid shell's obstruction is its NON-FREE part.
     Operational form -- the rigid shell has an orbit of faces with |Stab|*n odd (the 8
     exclusive faces), the mod-2 gluing has none.  FAIL cell: mod-2 also has an odd orbit,
     or the rigid shell does not.
  H5 the countable form of "sharing one deck" on the face complex, MEASURED (no prediction):
     for each placement, does the deck involution (mod-2: x -> x+111; rigid: the antipodal
     map on locations) act on the DISTINCT face set, and is the face set a union of deck
     orbits?  If it is, the deck is visible at the 2-cell layer; if the rigid shell's face
     set is not deck-stable, that is where "甲板共享" fails to reach the face complex.
  H6 falsification arm that must react: a placement made by composing mod-2 with a random
     non-group relabelling of ONE copy must break the 2-cell closure.  FAIL cell: it survives.

Exact arithmetic; full enumeration, no sampling.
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
E7 = 1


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


def edge_incidence(distinct_faces):
    c = Counter()
    for f in distinct_faces:
        for p in itertools.combinations(sorted(f), 2):
            c[frozenset(p)] += 1
    return c


def report(place, faceset):
    inst = [frozenset(place(b, x) for x in f) for b in range(8) for f in faceset]
    Fc = Counter(inst)
    Ec = edge_incidence(list(Fc))
    locs = sorted({place(b, x) for b in range(8) for x in range(8)})
    return {'V': len(locs), 'F': len(Fc), 'E': len(Ec), 'chi': len(locs) - len(Ec) + len(Fc),
            'emult': dict(sorted(Counter(Ec.values()).items())),
            'oddE': sum(1 for v in Ec.values() if v % 2),
            'oddF': sum(1 for v in Fc.values() if v % 2),
            'Fc': Fc, 'Ec': Ec, 'locs': locs}


print("\n[H1/H2] 两块复现闸")
R_f, R_t = report(loc_rigid, FANO), report(loc_rigid, T)
M_f, M_t = report(loc_mod2, FANO), report(loc_mod2, T)
gate("H1 刚性 · FANO：V=14 F=32 E=72 χ=−26 边重数{1:48,2:24} 奇棱48",
     (R_f['V'], R_f['F'], R_f['E'], R_f['chi'], R_f['emult'], R_f['oddE'])
     == (14, 32, 72, -26, {1: 48, 2: 24}, 48),
     f"{R_f['V']} {R_f['F']} {R_f['E']} {R_f['chi']} {R_f['emult']} {R_f['oddE']}")
gate("H2 mod2 · T：3-胞层闭合（奇面 0）", M_t['oddF'] == 0, str(M_t['oddF']))
gate("H2 mod2 · FANO：3-胞层奇面 56", M_f['oddF'] == 56, str(M_f['oddF']))
gate("H1 刚性 · T：3-胞层奇面 64", R_t['oddF'] == 64, str(R_t['oddF']))

print("\n[H3] mod 2 在 2-胞层闭不闭")
for nm, d in (("mod2 · FANO", M_f), ("mod2 · T", M_t)):
    measured(f"H3 {nm}", f"V={d['V']} F={d['F']} E={d['E']} χ={d['chi']} "
                         f"边重数={d['emult']} 奇棱={d['oddE']} 奇面={d['oddF']}")
gate("H3 mod 2 在 2-胞层对两种面集都闭合（奇棱 0）",
     M_f['oddE'] == 0 and M_t['oddE'] == 0, f"FANO {M_f['oddE']} · T {M_t['oddE']}")

print("\n[H4] 结构对照：阻碍住在非自由那一半")


def orbit_spectrum(place, faceset):
    def flip(b, L):
        if L[0] == 'F2':
            return ('F2',) + tuple((u + v) % 2 for u, v in zip(lab[b], L[1:]))
        return (L[0],) + tuple(s * t for s, t in zip(sgn(lab[b]), L[1:]))
    Fc = Counter(frozenset(place(b, x) for x in f) for b in range(8) for f in faceset)
    seen, orbs = set(), []
    for f in Fc:
        if f in seen:
            continue
        o = {frozenset(flip(b, p) for p in f) for b in range(8)}
        seen |= o
        orbs.append(o)
    n0 = Counter()
    oid = {f: i for i, o in enumerate(orbs) for f in o}
    for f in faceset:
        n0[oid[frozenset(place(0, x) for x in f)]] += 1
    spec = Counter((len(o), 8 // len(o), n0[i], (8 // len(o)) * n0[i])
                   for i, o in enumerate(orbs))
    odd = [i for i, o in enumerate(orbs) if ((8 // len(o)) * n0[i]) % 2]
    ok = all(Fc[f] == (8 // len(orbs[oid[f]])) * n0[oid[f]] for f in Fc)
    return spec, odd, ok, orbs


for nm, place, fs in (("刚性·FANO", loc_rigid, FANO), ("mod2·FANO", loc_mod2, FANO),
                      ("mod2·T", loc_mod2, T)):
    spec, odd, ok, orbs = orbit_spectrum(place, fs)
    gate(f"H4 {nm}：判据 |Stab|·n 逐个重现跨拷贝重数", ok)
    measured(f"H4 {nm} 轨道谱 (轨道大小,|Stab|,n_O,积) → 条数 · 奇轨道数",
             f"{dict(sorted(spec.items()))} · {len(odd)}")
gate("H4 刚性有奇轨道、mod2 无（两种面集）",
     len(orbit_spectrum(loc_rigid, FANO)[1]) > 0
     and len(orbit_spectrum(loc_mod2, FANO)[1]) == 0
     and len(orbit_spectrum(loc_mod2, T)[1]) == 0)

print("\n[H5] 「甲板共享」在面复形上的可数形式")


def deck_stable(place, faceset, deck):
    Fc = Counter(frozenset(place(b, x) for x in f) for b in range(8) for f in faceset)
    S = set(Fc)
    img = {frozenset(deck(p) for p in f) for f in S}
    fixed = sum(1 for f in S if frozenset(deck(p) for p in f) == f)
    return img == S, fixed, len(S)


deck_m2 = lambda L: ('F2',) + tuple((u + 1) % 2 for u in L[1:])
deck_rg = lambda L: (L[0],) + tuple(-u for u in L[1:])
for nm, place, fs, dk in (("mod2·FANO", loc_mod2, FANO, deck_m2),
                          ("mod2·T", loc_mod2, T, deck_m2),
                          ("刚性·FANO", loc_rigid, FANO, deck_rg),
                          ("刚性·T", loc_rigid, T, deck_rg)):
    st, fx, n = deck_stable(place, fs, dk)
    measured(f"H5 {nm}：互异面集在甲板对合下稳定？", f"{st} · 被甲板固定的面 {fx}/{n}")

print("\n[H6] 证伪臂：mod 2 上只打乱一份拷贝的标号")
perm1 = [0, 2, 1, 3, 4, 5, 6, 7]
brk = lambda b, x: loc_mod2(b, perm1[x] if b == 3 else x)
B_f = report(brk, FANO)
gate("H6 打乱一份后 2-胞层闭合被破", B_f['oddE'] != 0,
     f"奇棱 {B_f['oddE']}（原 {M_f['oddE']}）· 奇面 {B_f['oddF']}（原 {M_f['oddF']}）")

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} "
      f"| MEASURED (no prediction): {len(MEASURED)}")
