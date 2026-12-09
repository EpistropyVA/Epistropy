r"""W³ §1.6: is "0 / 6561" a search, and what forbids closure at the 2-cell layer?

`W³ §1.6` records two lines that sit in the same table:
    扭转 | 3⁸ = 6561 种组合**给出完全相同的复形** ⟹ 那个自由度是假的
    闭合：否。边重数 {1:48, 2:24}；穷举 6561 种扭转，闭合组合数 = 0
If the first line is right, the second one's denominator is not a search space: the same
complex was counted 6561 times (empty gate, the "enumeration set of size 1" special case).
This script settles that, then replaces the exhaustion by a mechanism.

Placement (copied verbatim from `6D_bott_echo/glue_at_e7_and_the_two_fanos_of_the_rigid_shell.py`
`loc_B`, which is `W² §4.5a` as placed by `W³ §1.6`; the same function is row "B 刚性" of
`is_distinction_up_plus_identification_the_cause_of_closure.py`):
  weight != 2 labels -> ('d', s ⊙ sgn(lab x))  : the 8 body diagonals
  weight == 2 labels -> ('a', ±e_k)            : the 6 face axes
Faces T = 7 Fano lines + 7 multiplicative twin lines, 14 per copy, 8 copies.

⚠ TWO DIFFERENT "closures", do not merge:
  2-cell layer closure  = every EDGE (pair of locations) has even multiplicity;
  3-cell layer closure  = every FACE (triple) has even multiplicity.
`W³ §1.6` reports the first (48 odd edges); the companion closure table reports the second
(64 odd faces).  Both are computed here, separately labelled.

GENERALISED CRITERION (proved in `which_classical_gluings_close_the_handshake.py`):
for a group G glueing by g . (placement of copy e),
    mult(X) = |Stab_G(X)| * n_{O(X)},   n_O = number of X in ONE copy lying in orbit O
==> closure <=> every orbit has |Stab_O| * n_O even.  Here G = F2^3 acting on the 14 locations
by coordinate sign flip -- NOT free: the 8 body diagonals form one free orbit, the 6 face axes
form 3 orbits of size 2 (stabiliser of order 4).

Predictions registered BEFORE the run (named FAIL cells).
  G1 reproduction gate: rebuilding from `loc_B` gives the recorded `W³ §1.6` readings --
     V = 14 = 8 + 6, distinct faces 32, edges 72, chi = -26, edge multiplicities {1:48, 2:24},
     odd faces at the 3-cell layer 64.  FAIL cell: any of the six numbers differing.
  G2 V's claim (twist is not re-gluing; the two ends are pinned): each copy's face set is
     invariant under the C3 rotation about that copy's own body diagonal (cyclic shift of the
     three coordinates), hence all 3^8 = 6561 twists give literally the SAME complex and the
     denominator is fake.  FAIL cell: one copy whose face set is not C3-invariant.
  G3 group reading: loc_B(b, x) = sigma_b . loc_B(0, x) for all 64 pairs (b, x), sigma_b the
     coordinate sign flip; orbit structure on the 14 locations = one free orbit of 8 plus
     three orbits of 2 (stabiliser 4).  FAIL cell: the identity failing for some (b, x).
  G4 criterion check: |Stab_O| * n_O reproduces the direct multiplicity on every edge and on
     every face.  FAIL cell: one mismatch.
  G5 mechanism replacing the exhaustion: the odd edges are exactly the union of the orbits
     with |Stab_O| * n_O odd, and their sizes sum to 48.  FAIL cell: sum != 48.
  G6 same at the face layer: the odd faces are the union of odd orbits, summing to 64.
     FAIL cell: sum != 64.
  G7 falsification arm that must react: permute the labels of ONE copy only (breaking the
     group structure) -- the criterion no longer applies and the direct odd counts must
     change.  FAIL cell: odd counts unchanged (the readings would not be measuring the
     placement at all).
  G8 measured, no prediction: whether any relabelling phi of the 8 labels makes the rigid
     shell close at either layer (all 8! swept, direct count) -- i.e. whether the obstruction
     is the placement or the face set.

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
FANO = {frozenset((x, y, x ^ y)) for x in PTS for y in PTS if x < y}
TWIN = {frozenset(f8inv(x) for x in L) for L in FANO}
T = sorted(FANO | TWIN, key=sorted)
assert len(T) == 14
sgn = lambda c: tuple(1 - 2 * ci for ci in c)


def loc_B(b, x):
    if wt(x) != 2:
        return ('d',) + tuple(s * t for s, t in zip(sgn(lab[x]), sgn(lab[b])))
    k = lab[x].index(0)
    sigma = tuple(-s for s in sgn(lab[b]))
    v = [0, 0, 0]
    v[k] = -sigma[k]
    return ('a',) + tuple(v)


FANO_S = sorted(FANO, key=sorted)


def faces_of(b, place, phi=None, faceset=None):
    ph = phi or list(range(8))
    return [frozenset(place(b, ph[x]) for x in f) for f in (faceset or FANO_S)]


def edge_incidence(distinct_faces):
    """W³ §1.6 的「边重数」＝ 含该边的**互异面**数（32 张面 × 3 = 96 个关联）。"""
    c = Counter()
    for f in distinct_faces:
        for p in itertools.combinations(sorted(f), 2):
            c[frozenset(p)] += 1
    return c


print("\n[G1] 复现 W³ §1.6 的六个读数")
LOCS = sorted({loc_B(b, x) for b in range(8) for x in range(8)})
diag = [L for L in LOCS if L[0] == 'd']
axis = [L for L in LOCS if L[0] == 'a']
allF = [f for b in range(8) for f in faces_of(b, loc_B)]          # 每份 7 条 Fano 线
Fc = Counter(allF)                                                 # 互异面 ＋ 跨拷贝重数
Ec = edge_incidence(list(Fc))                                      # 边重数 ＝ 关联的互异面数
V, Fd, Ed = len(LOCS), len(Fc), len(Ec)
chi = V - Ed + Fd
emult = Counter(Ec.values())
oddE = sum(1 for v in Ec.values() if v % 2)
FcT = Counter(f for b in range(8) for f in faces_of(b, loc_B, faceset=T))   # 加乘法孪生
oddF = sum(1 for v in FcT.values() if v % 2)
gate("G1 V = 14 = 8 体对角 + 6 面轴", V == 14 and len(diag) == 8 and len(axis) == 6,
     f"V={V}, 体对角={len(diag)}, 面轴={len(axis)}")
gate("G1 互异面 32 · 棱 72 · χ = −26", Fd == 32 and Ed == 72 and chi == -26,
     f"F={Fd}, E={Ed}, χ={chi}")
gate("G1 边重数 {1:48, 2:24}", dict(emult) == {1: 48, 2: 24}, str(dict(sorted(emult.items()))))
gate("G1 3-胞层奇重数面 64", oddF == 64, str(oddF))
measured("G1 2-胞层奇重数棱", str(oddE))

print("\n[G2] V 的判断：扭转不是扭接 ⟹ 6561 是假分母")


def c3(L):
    """rotation by 2pi/3 about (1,1,1) = cyclic shift of the three coordinates."""
    return (L[0], L[3], L[1], L[2])


def rot_b(b, L):
    """rotation about the body diagonal of octant b: D_sigma . cyc . D_sigma."""
    return flip0(b, c3(flip0(b, L)))


flip0 = lambda b, L: (L[0],) + tuple(s * t for s, t in zip(sgn(lab[b]), L[1:]))

inv_per_copy = []
for b in range(8):
    S = set(faces_of(b, loc_B))
    S1 = {frozenset(rot_b(b, p) for p in f) for f in S}
    inv_per_copy.append(S1 == S)
gate("G2 每份拷贝的面集在自身 C₃ 下不变 ⟹ 3⁸ 个扭转给同一个复形",
     all(inv_per_copy), f"不变的份数 {sum(inv_per_copy)}/8")
# 直接验证：任取若干扭转组合，复形逐字相同
same = True
for combo in [(0,) * 8, (1,) * 8, (0, 1, 2, 0, 1, 2, 0, 1), (2, 2, 1, 0, 0, 1, 2, 1)]:
    Fc2 = Counter()
    for b in range(8):
        for f in faces_of(b, loc_B):
            g = f
            for _ in range(combo[b]):
                g = frozenset(rot_b(b, p) for p in g)
            Fc2[g] += 1
    same &= (Fc2 == Fc)
gate("G2 抽查四组扭转组合：面重数表逐字相同", same)
measured("G2 读作", "「穷举 6561 种扭转，闭合组合数 = 0」的枚举集大小实为 1，"
                    "分母是假的（R5 空闸·单路径冒充结构）；判决「不闭合」存活，"
                    "但它是一个复形的读数，不是一次搜索的结果")

print("\n[G3] 刚性摆法本身是 𝔽₂³ 群粘法（作用在 14 个位置上，非自由）")
flip = lambda b, L: (L[0],) + tuple(s * t for s, t in zip(sgn(lab[b]), L[1:]))
gate("G3 loc_B(b,x) = σ_b · loc_B(0,x)，64 对全过",
     all(loc_B(b, x) == flip(b, loc_B(0, x)) for b in range(8) for x in range(8)))


def orbits_of(items, act):
    seen, out = set(), []
    for it in items:
        if it in seen:
            continue
        o = {act(b, it) for b in range(8)}
        seen |= o
        out.append(o)
    return out


orbL = orbits_of(LOCS, flip)
gate("G3 14 个位置分 1 个自由轨道(8) ＋ 3 个大小 2 的轨道",
     sorted(len(o) for o in orbL) == [2, 2, 2, 8],
     str(sorted(len(o) for o in orbL)))

print("\n[G4/G5/G6] 用广义判据替掉穷举")
fact = lambda b, X: frozenset(flip(b, p) for p in X)
orbF = orbits_of(list(Fc), fact)
oidF = {f: i for i, o in enumerate(orbF) for f in o}
n_F = Counter(oidF[f] for f in faces_of(0, loc_B))
stabF = [8 // len(o) for o in orbF]
okF = all(Fc[f] == stabF[oidF[f]] * n_F[oidF[f]] for f in Fc)
gate("G4 判据 mult = |Stab_O|·n_O 逐个重现 32 张互异面的跨拷贝重数", okF)
measured("G4 面轨道谱（轨道大小, |Stab|, n_O, |Stab|·n_O）→ 轨道数",
         str(sorted(Counter((len(orbF[i]), stabF[i], n_F[i], stabF[i] * n_F[i])
                            for i in range(len(orbF))).items())))
# 2-胞层：32 张面的 F2-链其边界 ＝ 奇关联的棱；该链 G-不变 ⟹ 奇棱集必为轨道之并
orbEdge = orbits_of(list(Ec), fact)
oddE_set = {e for e, v in Ec.items() if v % 2}
union_ok = all(o <= oddE_set or not (o & oddE_set) for o in orbEdge)
gate("G5 奇棱集是 G-轨道之并，且大小 48",
     union_ok and len(oddE_set) == 48, f"{len(oddE_set)} 条，轨道之并 {union_ok}")
measured("G5 棱轨道谱（轨道大小, 关联互异面数）→ 轨道数",
         str(sorted(Counter((len(o), Ec[next(iter(o))]) for o in orbEdge).items())))
FcT_orb = orbits_of(list(FcT), fact)
oidT = {f: i for i, o in enumerate(FcT_orb) for f in o}
n_T = Counter(oidT[f] for f in faces_of(0, loc_B, faceset=T))
stabT = [8 // len(o) for o in FcT_orb]
okT = all(FcT[f] == stabT[oidT[f]] * n_T[oidT[f]] for f in FcT)
oddorbT = [i for i in range(len(FcT_orb)) if (stabT[i] * n_T[i]) % 2]
sT = sum(len(FcT_orb[i]) for i in oddorbT)
gate("G6 加乘法孪生（3-胞层）：判据重现重数，且奇面 ＝ 奇轨道之并、和为 64",
     okT and sT == 64, f"{sT}（奇轨道 {len(oddorbT)} 条 / 共 {len(FcT_orb)} 条）")

print("\n[G7] 证伪臂：只打乱一份拷贝的标号，读数必须变")
perm1 = [0, 2, 1, 3, 4, 5, 6, 7]


def place_broken(b, x):
    return loc_B(b, perm1[x] if b == 3 else x)


Fb = Counter(f for b in range(8) for f in faces_of(b, place_broken))
Eb = edge_incidence(list(Fb))
oddEb = sum(1 for v in Eb.values() if v % 2)
oddFb = sum(1 for v in Counter(f for b in range(8)
                               for f in faces_of(b, place_broken, faceset=T)).values() if v % 2)
gate("G7 打乱一份后奇棱／奇面数发生变化", (oddEb, oddFb) != (oddE, oddF),
     f"原 ({oddE}, {oddF}) → 破坏后 ({oddEb}, {oddFb})")

print("\n[G8] 换标号能救吗：全部 8! 个 φ 直算")
best = {}
for p in itertools.permutations(range(8)):
    ph = list(p)
    Fc3 = Counter(f for b in range(8) for f in faces_of(b, loc_B, ph))
    oE = sum(1 for v in edge_incidence(list(Fc3)).values() if v % 2)
    oF = sum(1 for v in Counter(f for b in range(8)
                                for f in faces_of(b, loc_B, ph, faceset=T)).values() if v % 2)
    best[(oE, oF)] = best.get((oE, oF), 0) + 1
measured("G8 (2-胞层奇棱, 3-胞层奇面) → 双射个数（全部 40320，仅列前八档）",
         str(dict(sorted(best.items())[:8])))
gate("G8 无一双射使刚性摆法在任一层闭合",
     not any(k[0] == 0 or k[1] == 0 for k in best))

print("\n[G9] G8 的辖域：那些闭合的 φ 合不合 W³ §1.6 的角度锁")
# 角度锁按权类给出位置类型：wt=2 的三个标号去面轴，其余五个去体对角；0 号是缺席点。
W2SET = frozenset(x for x in range(8) if wt(x) == 2)
closing, closing_type_ok, closing_fix0 = [], [], []
for p in itertools.permutations(range(8)):
    ph = list(p)
    Fc4 = Counter(f for b in range(8) for f in faces_of(b, loc_B, ph))
    if any(v % 2 for v in edge_incidence(list(Fc4)).values()):
        continue
    closing.append(ph)
    if frozenset(ph[x] for x in W2SET) == W2SET:
        closing_type_ok.append(ph)
        if ph[0] == 0:
            closing_fix0.append(ph)
measured("G9 2-胞层闭合的 φ 总数 / 保权类的 / 并且固定缺席点 0 的",
         f"{len(closing)} / {len(closing_type_ok)} / {len(closing_fix0)}")
typed = [list(p) for p in itertools.permutations(range(8))
         if frozenset(p[x] for x in W2SET) == W2SET]
measured("G9 保权类的 φ 共多少个（3!·5! = 720）", str(len(typed)))
gate("G9 「2-胞层判死」在角度锁辖域内是否仍成立（保权类的 φ 中零闭合）",
     len(closing_type_ok) == 0,
     f"保权类且闭合 {len(closing_type_ok)} 个 ⟹ 若 >0，则原「判死」的辖域写窄了")

n = sum(v for _, v in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)} "
      f"| MEASURED (no prediction): {len(MEASURED)}")
