"""
is_the_336_eight_the_handshake_partner_eight.py

算什么：W³ 刚性摆法下，全 8! 换标号 φ 中共享签名为 (退化 12, 穿原点 12, 真面 0) 的 φ 共 336 个
        （`canonical_is_zero_full_and_one_full_over_8factorial_results.txt`），它们不成群。
        本脚本问这 336 与 `同名登记 §25.1` #2「与 F 无公共块的 8 个 STS（八个握手解，B-挠子）」的关系：
          ① 7 个非零标号上的全部 STS(7)，与 FANO 无公共块者几个，是否恰为这 336 把孪生/FANO 送去的那 8 个；
          ② 共享签名是否只依赖 φ(T) 这个线集，且 336 ＝ {φ : FANO ⊂ φ(T)}；
          ③ 336 按 φ(T) ＝ FANO ∪ X 分成 8 块，每块 42 个 ＝ Stab(T) 的一个右陪集；
          ④ FANO 的稳定子（168）在这 8 个 X 上传递、稳定子阶 21；
          ⑤ 每个 FANO ∪ X 是 K₇ 的环面（χ=0、每棱 2 面）。
辖域：典范标号、正规基；构造取自源脚本；只作标号层（线集）读数。
预注册（运行前写）：
  U1 与 FANO 无公共块的 STS(7) 恰 8 个，且等于 336 中出现的 8 个 X。
  U2 签名 (12,12,0) ⟺ FANO ⊂ φ(T)（全 8! 逐个核）。
  U3 8 块 × 42，每块是 Stab(T) 的右陪集。
  U4 168 在 8 个 X 上传递，稳定子 21。
  U5 8/8 为环面。
  FAIL 格：U2 若存在签名 (12,12,0) 而 FANO ⊄ φ(T)，或反之。
证伪臂：U2 的反方向（FANO ⊄ φ(T) ⟹ 签名非 (12,12,0)）逐个核；并取「任一非 FANO 的 STS 代替 FANO」作条件，签名全满者应为 0。
"""
import io
import itertools
import runpy
import contextlib
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/is_the_336_eight_the_handshake_partner_eight_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


with contextlib.redirect_stdout(io.StringIO()):
    s = runpy.run_path(BASE + "/is_sharing_only_through_the_origin_for_every_phi.py")
    h = runpy.run_path(BASE + "/does_the_handshake_live_in_no_single_copy.py")
LOC, kind, Lt = s["LOC"], s["kind"], h["LINES"]
FANO = frozenset(frozenset(L) for L in s["FANO_S"])
T = frozenset(frozenset(L) for L in Lt)
TWIN = T - FANO
PTS = range(1, 8)


def img(p, Ls):
    return frozenset(frozenset(p[x] for x in L) for L in Ls)


def sig(p):
    fc = Counter()
    for b in range(8):
        for L in Lt:
            fc[frozenset(LOC[b][p[x]] for x in L)] += 1
    k = Counter(kind(f) for f, m in fc.items() if m >= 2)
    return (k["deg"], k["org"], k["real"])


# ① 全部 STS(7)
triples = [frozenset(t) for t in itertools.combinations(PTS, 3)]
pairs = list(itertools.combinations(PTS, 2))
STS = set()
def extend(chosen, covered):
    if len(chosen) == 7:
        STS.add(frozenset(chosen))
        return
    first = next(p for p in pairs if frozenset(p) not in covered)
    for t in triples:
        if set(first) <= t and not any(frozenset(q) in covered for q in itertools.combinations(sorted(t), 2)):
            extend(chosen + [t], covered | {frozenset(q) for q in itertools.combinations(sorted(t), 2)})
extend([], set())
DISJ = {X for X in STS if not (X & FANO)}
log(f"STS(7) 总数 {len(STS)} · 与 FANO 无公共块 {len(DISJ)} · 孪生在其中 {TWIN in DISJ}")

# ② 全 8! 逐个
G336 = []
viol = 0
for p in itertools.permutations(range(8)):
    full = sig(p) == (12, 12, 0)
    cond = FANO <= img(p, T)
    viol += full != cond
    if full:
        G336.append(p)
log(f"签名全满 {len(G336)} · 与「FANO ⊂ φ(T)」不一致的 φ 数 {viol}")
U2 = viol == 0

Xs = Counter(img(p, T) - FANO for p in G336)
U1 = set(Xs) == DISJ and len(DISJ) == 8
log(f"U1 336 中出现的 X 种数 {len(Xs)} · 等于全部无公共块 STS : {'PASS' if U1 else 'FAIL'}")
log(f"U2 签名全满 ⟺ FANO ⊂ φ(T)（全 8!）: {'PASS' if U2 else 'FAIL'}")

# ③
stabT = [p for p in itertools.permutations(range(8)) if img(p, T) == T]
comp = lambda a, b: tuple(a[b[x]] for x in range(8))
blocks = {}
for p in G336:
    blocks.setdefault(img(p, T) - FANO, set()).add(p)
U3 = len(stabT) == 42 and all(len(B) == 42 and {comp(next(iter(B)), h_) for h_ in stabT} == B for B in blocks.values())
log(f"U3 |Stab(T)| = {len(stabT)} · 块大小 {sorted(len(B) for B in blocks.values())} · 每块为右陪集 : {'PASS' if U3 else 'FAIL'}")

# ④
G168 = [p for p in itertools.permutations(range(8)) if p[0] == 0 and img(p, FANO) == FANO]
orb = Counter(img(g, TWIN) for g in G168)
U4 = len(G168) == 168 and set(orb) == DISJ and set(orb.values()) == {21}
log(f"U4 |Stab(FANO)| = {len(G168)} · 孪生的轨道大小 {len(orb)} · 稳定子 {set(orb.values())} : {'PASS' if U4 else 'FAIL'}")

# ⑤
def torus(Ls):
    E = Counter(frozenset(e) for L in Ls for e in itertools.combinations(sorted(L), 2))
    V = {v for L in Ls for v in L}
    return len(V) - len(E) + len(Ls) == 0 and set(E.values()) == {2}
U5 = all(torus(FANO | X) for X in DISJ)
log(f"U5 FANO ∪ X 全为环面（χ=0，每棱 2 面）: {'PASS' if U5 else 'FAIL'}")

# 证伪臂
other = [X for X in STS if X != FANO]
bad = 0
for X in other[:5]:
    cnt = sum(1 for p in G336 if X <= img(p, T) and X not in DISJ)
    bad += cnt
log(f"证伪臂：以非 FANO 且与 FANO 共块的 STS 代替 FANO 作条件，签名全满者 {bad}（预期 0）")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
