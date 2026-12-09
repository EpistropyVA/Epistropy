"""
how_much_symmetry_must_break_to_write_the_record.py

算什么：`does_the_carry_refuse_a_symmetric_complement.py` 的 E1／E2 在全对称群 G（阶 24）下为「无不变补」。
        本件对 G 的**每一个子群 K** 重判：B ＝ Z₂(C₊)＋Z₂(C₋)（22 维）与平面部分 P（17 维）在 Z（29 维）中
        有没有 K-不变的补。K-不变补存在 ⟺ 存在与 K 交换的幂等投影 Z → B（或 P）。
        子群按元素型归类：元素 ＝ (坐标轮换的幂 c ∈ {0,1,2}, 变号的重量 w ∈ {0,1,2,3})。
辖域：同源脚本（典范标号、正规基、𝔽₂、几何对称）；子群取全部（由至多 3 个元素生成的闭包穷举，另核子群总数）。
预注册（运行前写）：
  R1 B 有 K-不变补 ⟺ |K| 为奇数。FAIL 格：某个偶数阶 K 有补，或某个奇数阶 K 无补（后者违反 Maschke，读数器坏）。
  R2 P 同上。
  读数：每个共轭型的 (阶, 元素型, 是否含 −I, 保不保同号类, B 有补, P 有补)。
"""
import io
import itertools
import runpy
import contextlib
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/how_much_symmetry_must_break_to_write_the_record_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(BASE + "/does_the_carry_refuse_a_symmetric_complement.py")
ALL, gi, faceset = g["ALL"], g["gi"], g["faceset"]
has_complement, adapted, make_act = g["has_complement"], g["adapted"], g["make_act"]
Zb, Bb, Pb, tori_p = g["Zb"], g["Bb"], g["Pb"], g["tori_p"]

ELEMS = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        mv = lambda p, perm=perm, signs=signs: tuple(signs[i] * p[perm[i]] for i in range(3))
        img = [frozenset(mv(p) for p in f) for f in ALL]
        if set(img) == faceset:
            c = {(0, 1, 2): 0, (1, 2, 0): 1, (2, 0, 1): 2}.get(perm, "奇置换")
            ELEMS.append((tuple(gi[f] for f in img), (c, sum(1 for s in signs if s < 0))))
assert len(ELEMS) == 24 and [list(e[0]) for e in ELEMS] == g["G"]
FP = [e[0] for e in ELEMS]
TYPE = [e[1] for e in ELEMS]
idx = {fp: i for i, fp in enumerate(FP)}
MUL = [[idx[tuple(FP[a][FP[b][i]] for i in range(len(ALL)))] for b in range(24)] for a in range(24)]
ACT = [make_act(list(fp)) for fp in FP]
IDENT = next(i for i in range(24) if TYPE[i] == (0, 0))
MINUS_I = next(i for i in range(24) if TYPE[i] == (0, 3))
keeps_class = [sorted(ACT[i](t) for t in tori_p) == sorted(tori_p) for i in range(24)]


def closure(gens):
    S = {IDENT} | set(gens)
    while True:
        new = {MUL[a][b] for a in S for b in S} - S
        if not new:
            return frozenset(S)
        S |= new


subgroups = set()
for r in range(0, 4):
    for gens in itertools.combinations(range(24), r):
        subgroups.add(closure(gens))
log(f"G 阶 24 · 元素型 (轮换幂, 变号重量) 分布 {dict(sorted(Counter(TYPE).items()))}")
log(f"子群总数 {len(subgroups)} · 阶分布 {dict(sorted(Counter(len(K) for K in subgroups).items()))}")

basB, basP = adapted(Bb, Zb), adapted(Pb, Zb)
rows = Counter()
bad1 = bad2 = 0
for K in subgroups:
    acts = [ACT[i] for i in K]
    cb = has_complement(basB, 22, acts)
    cp = has_complement(basP, 17, acts)
    odd = len(K) % 2 == 1
    bad1 += cb != odd
    bad2 += cp != odd
    sig = (len(K), tuple(sorted(Counter(TYPE[i] for i in K if i != IDENT).items())),
           MINUS_I in K, all(keeps_class[i] for i in K), cb, cp)
    rows[sig] += 1
log("\n(阶, 非单位元的元素型计数, 含 −I, 保同号类, B 有补, P 有补) × 个数")
for sig, n in sorted(rows.items()):
    log(f"  阶 {sig[0]:>2} · {dict(sig[1])} · 含−I {sig[2]} · 保类 {sig[3]} · B 补 {sig[4]} · P 补 {sig[5]}  ×{n}")
log(f"\nR1 B 有补 ⟺ |K| 奇 : {'PASS' if bad1 == 0 else 'FAIL'}（不符的子群 {bad1} 个）")
log(f"R2 P 有补 ⟺ |K| 奇 : {'PASS' if bad2 == 0 else 'FAIL'}（不符的子群 {bad2} 个）")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
