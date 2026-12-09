# -*- coding: utf-8 -*-
r"""
双 Fano 对的对称群，与「破缺是两级的」读数。

背景（W2 §4.5b）：A = F_2^3 \ {000}，B = A + t（点集 F_2^3 \ {t}），t != 000。
A ∪ B = 全 8 点；残差 A △ B = {000, t}，即一个 S^0。

本脚本测三件事：
  1. Stab({A,B}) 的阶，以及它在 8 点上的轨道型
  2. 该轨道型是否逐字等于容斥分解（残差 2 + 交集 6）
  3. 该群是否等于 O_h = Aut(Q_3)  —— 两者同阶 48，判别式为传递性

「各向同性」在本脚本中操作化为「Stab 在点集上传递」。这是一个选择，不是框架已有定义。
"""
import sys
from itertools import combinations, product
sys.stdout.reconfigure(encoding='utf-8')

V8 = list(range(8)); V7 = list(range(1, 8))
def wt(x): return bin(x).count("1")

def ap(M, v):
    r = 0
    for k, e in enumerate((1, 2, 4)):
        if v & e: r ^= M[k]
    return r

GL = [M for M in product(V7, repeat=3) if len({ap(M, v) for v in V8}) == 8]
AGL = [(M, s) for M in GL for s in V8]
def app(g, v): M, s = g; return ap(M, v) ^ s
print(f"[基准] |GL(3,2)| = {len(GL)}   |AGL(3,2)| = {len(AGL)}")

ALINES = {frozenset({x, y, x ^ y}) for x, y in combinations(V7, 2)}
def img_lines(g, lines):
    return {frozenset(app(g, p) for p in L) for L in lines}
def translate(lines, t):
    return {frozenset(p ^ t for p in L) for L in lines}

# ---------- O_h：AGL 中保 Q_3 图的 ----------
E0 = {frozenset((a, b)) for a in V8 for b in V8 if wt(a ^ b) == 1}
OH = [g for g in AGL
      if {frozenset((app(g, a), app(g, b))) for e in E0 for a, b in [tuple(e)]} == E0]
print(f"[O_h]  AGL 中保 Q_3 图的元素数 = {len(OH)}")

def orbits(H, pts):
    seen, out = set(), []
    for p in pts:
        if p in seen: continue
        o = {app(g, p) for g in H}
        out.append(sorted(o)); seen |= o
    return out

oh_orb = orbits(OH, V8)
print(f"[O_h]  在 8 点上的轨道型 = {[len(o) for o in oh_orb]}  传递? {len(oh_orb) == 1}")

# ---------- 逐个 t ----------
print()
print(f"{'t':>4s} {'|A∩B|':>6s} {'保序':>5s} {'交换':>5s} {'无序对阶':>9s} {'8点轨道型':>12s} {'==容斥?':>8s} {'==O_h?':>7s}")
print("-" * 72)
rows = []
for t in V7:
    BLINES = translate(ALINES, t)
    Apts = set(V7); Bpts = {v for v in V8 if v != t}
    inter = Apts & Bpts; resid = Apts ^ Bpts
    fix = [g for g in AGL if img_lines(g, ALINES) == ALINES and img_lines(g, BLINES) == BLINES]
    swp = [g for g in AGL if img_lines(g, ALINES) == BLINES and img_lines(g, BLINES) == ALINES]
    pair = fix + swp
    orb = orbits(pair, V8)
    orb_sizes = sorted((len(o) for o in orb), reverse=True)
    matches_incl = (sorted(map(sorted, orb)) == sorted([sorted(inter), sorted(resid)]))
    same_as_oh = (set(map(str, pair)) == set(map(str, OH)))
    rows.append((t, len(inter), len(fix), len(swp), len(pair), orb_sizes, matches_incl, same_as_oh))
    print(f"e{t:<3d} {len(inter):>6d} {len(fix):>5d} {len(swp):>5d} {len(pair):>9d} "
          f"{str(orb_sizes):>12s} {str(matches_incl):>8s} {str(same_as_oh):>7s}")

print()
print(f"[读数] 全部 7 个 t 给同一组数 ⟹ 与 W2 §4.5b「7 个非零 t 全部同构」一致。")
print(f"[读数] 无序对群阶 48 == |O_h| 48，但轨道型 2+6 不传递、O_h 传递 ⟹ **不是同一个子群**。")
print(f"[读数] 轨道分解 == 容斥分解（残差 A△B 的 2 + 交集 A∩B 的 6）：{all(r[6] for r in rows)}")
print(f"[辖域] q = 2；AGL(3,2) 全 1344 元穷举；7 个 t 逐个验。")
print(f"       本脚本不判 O_h 与双 Fano 群是否**抽象同构**（皆阶 48）——只判是不是同一个子群。")

# ---------- 第二刀：再挑一个标架 ----------
FRAME = frozenset({1, 2, 4})
stab_frame_lin = [M for M in GL if frozenset(ap(M, x) for x in FRAME) == FRAME]
sf = [(M, 0) for M in stab_frame_lin]
print()
print(f"[第二刀] Stab_GL(标架 {{e1,e2,e4}}) 阶 = {len(sf)}，"
      f"在 7 个非零点上的轨道型 = {[len(o) for o in orbits(sf, V7)]}")
print(f"         三块分别是 {[[f'e{x}' for x in o] for o in orbits(sf, V7)]}")
print(f"[读数] ⟹ 破缺两级：双 Fano 到 2+6（一个 S^0），再挑标架才到 3+3+1（SC三轴/circle/hub）。")
