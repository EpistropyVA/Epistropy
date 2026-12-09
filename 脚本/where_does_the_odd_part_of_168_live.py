"""
where_does_the_odd_part_of_168_live.py

算什么：今晚记账（`what_does_each_key_cost_on_the_diagonal_sixteen.py`）末级剩 GL(3,2)（阶 168 ＝ 2³·21），唯一含奇因子。
        读法：0.39 的余数与 1D 的底、2D 的表之间的关系。log₂168 ＝ 3 ＋ log₂21 ＝ 7.392。
        问：奇部分 21 住在哪个 G-集上，其稳定子是否为 2-群（整数位）。
辖域：GL(3,2) 作用于 Fano（𝔽₂³ 非零元，线 {a,b,a⊕b}）；全量。
预注册（运行前写）：
  F1 旗（点∈线）21 个，GL 可迁，稳定子阶 8。FAIL 格：不符。
  F2 无序点对 21 个，GL 可迁，稳定子阶 8；{p,q} ↦ (p⊕q, {p,q,p⊕q}) 等变双射。FAIL 格：非等变或非双射。
  F3 两个稳定子皆为 Sylow 2（阶 8）且互相共轭。FAIL 格：不共轭。
  F4 证伪臂：点（7 个）稳定子阶 24、线（7 条）稳定子阶 24 —— 非 2-群（含 3）⟹ 奇部分不能只住在点或线上：
     log₂7 与 log₂24 都非整数。FAIL 格：点或线的稳定子为 2-群。
  F5 读数：在点、线、旗、点对、有序标架这几个可迁 G-集里，稳定子为 2-群的最小轨道（报尺寸）。
"""
import itertools, math

OUT = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/where_does_the_odd_part_of_168_live_results.txt"
GL = [(a, b, c) for a, b, c in itertools.product(range(1, 8), repeat=3)
      if len({0, a, b, c, a ^ b, a ^ c, b ^ c, a ^ b ^ c}) == 8]
ap = lambda L, x: (L[0] if x & 1 else 0) ^ (L[1] if x & 2 else 0) ^ (L[2] if x & 4 else 0)
P = list(range(1, 8))
LINES = sorted({frozenset((a, b, a ^ b)) for a in P for b in P if a != b}, key=sorted)
FLAGS = [(p, l) for l in LINES for p in sorted(l)]
PAIRS = [frozenset(c) for c in itertools.combinations(P, 2)]
act_pt = lambda g, p: ap(g, p)
act_ln = lambda g, l: frozenset(ap(g, x) for x in l)
act_fl = lambda g, f: (ap(g, f[0]), act_ln(g, f[1]))
act_pr = act_ln

def orbit_stab(items, act, x0):
    return {act(g, x0) for g in GL}, [g for g in GL if act(g, x0) == x0]

def is2(n): return n & (n - 1) == 0

lines = []; log = lines.append; ok = {}
ofl, sfl = orbit_stab(FLAGS, act_fl, FLAGS[0])
ok["F1"] = len(FLAGS) == 21 and len(ofl) == 21 and len(sfl) == 8
log(f"F1 旗 {len(FLAGS)} · 轨道 {len(ofl)} · 稳定子 {len(sfl)}: {'PASS' if ok['F1'] else 'FAIL'}")
opr, spr = orbit_stab(PAIRS, act_pr, PAIRS[0])
f = lambda pr: (lambda p, q: (p ^ q, frozenset((p, q, p ^ q))))(*sorted(pr))
bij = len({f(pr) for pr in PAIRS}) == 21
equiv = all(f(act_pr(g, pr)) == act_fl(g, f(pr)) for g in GL for pr in PAIRS)
ok["F2"] = len(opr) == 21 and len(spr) == 8 and bij and equiv
log(f"F2 点对 轨道 {len(opr)} · 稳定子 {len(spr)} · 双射 {bij} · 等变 {equiv}: {'PASS' if ok['F2'] else 'FAIL'}")
mul = lambda g, h: tuple(ap(g, ap(h, 1 << i)) for i in range(3))
inv = {g: h for g in GL for h in GL if mul(g, h) == (1, 2, 4)}
sfl_s = set(sfl); conj = any({mul(mul(g, h), inv[g]) for h in spr} == sfl_s for g in GL)
ok["F3"] = conj
log(f"F3 旗稳定子与点对稳定子共轭: {'PASS' if conj else 'FAIL'}")
_, spt = orbit_stab(P, act_pt, 1); _, sln = orbit_stab(LINES, act_ln, LINES[0])
ok["F4"] = len(spt) == 24 and len(sln) == 24 and not is2(len(spt)) and not is2(len(sln))
log(f"F4 证伪臂 点稳定子 {len(spt)} · 线稳定子 {len(sln)}（皆非 2-群）: {'PASS' if ok['F4'] else 'FAIL'}")
cands = {"点": (7, len(spt)), "线": (7, len(sln)), "旗": (21, len(sfl)), "点对": (21, len(spr)), "有序标架": (168, 1)}
two = {k: v for k, v in cands.items() if is2(v[1])}
log(f"F5 稳定子为 2-群的可迁 G-集: {two} ⟹ 最小轨道 {min(v[0] for v in two.values())}")
log(f"   log₂168 ＝ {math.log2(168):.4f} ＝ log₂8 ＋ log₂21（{math.log2(21):.4f}）· 余数 log₂(21/16) ＝ {math.log2(21/16):.4f}")
log(f"总: {'ALL PASS' if all(ok.values()) else 'FAIL ' + str([k for k, v in ok.items() if not v])}")
if __name__ == "__main__":
    txt = "\n".join(lines); print(txt)
    open(OUT, "w", encoding="utf-8").write(txt + "\n")
