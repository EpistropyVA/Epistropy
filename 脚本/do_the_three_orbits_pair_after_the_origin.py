"""
do_the_three_orbits_pair_after_the_origin.py

算什么：上游 `does_the_origin_fix_its_partner_on_the_diagonal_sixteen.py`：O⊕O 对角 16 槽（(s,b)，s ＝ 手征方）上结构对称像阶 21504，
        选原点 o ＝ (0,0) 后稳定子 H（阶 1344，元 (L,v)：A 方 b ↦ Lb，B 方 b ↦ Lb ⊕ v）轨道 1＋7＋8。
        问：三层轨道会内部配对吗，如 (1＋7) 配 8？
        配对按三个层级判：
          点层  —— H-等变双射 A(8 槽) → B(8 槽) 的个数；
          二元关系层 —— H 在 A×B（64）上的轨道（非平凡不变关系 ⟺ 轨道数 > 2）；
          差层  —— 映射 δ: {B 的无序对，含对角} → A，{b,b′} ↦ (0, b⊕b′) 是否 H-等变；纤维尺寸。
        并报 H 在 136 ＝ Sym²(16 槽) 上的轨道，按块 AA／BB／AB 分列（`边界层析 §3` 块普查 136 ＝ 36＋36＋64）。
辖域：H 取上游 Q3 全量可解的 1344 个线性部分（剪切全可实现，上游 Q5 已带号实证）；此处只用其置换像；全量。
预注册（运行前写）：
  R1 点层等变双射 0 个（剪切在 A 上平凡、在 B 上可迁）。FAIL 格：> 0。
  R2 A×B 轨道恰 2 条（{o}×B 8 · (A∖o)×B 56）⟹ 无非平凡二元配对。FAIL 格：≠ 2 条。
  R3 δ 等变（1344/1344 元逐个核），纤维：o ← 8（对角自配对），每个 a≠o ← 4。FAIL 格：任一元不等变或纤维不符。
  R4 证伪臂：把 δ 换成 {b,b′} ↦ (0, b)（取一端）——须不等变。FAIL 格：等变 ⟹ R3 的判据空转。
  R5 136 上 H-轨道：AA 1+7+7+21 · BB 8+28 · AB 8+56。FAIL 格：不符照实报。
"""
import itertools

OUT = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/do_the_three_orbits_pair_after_the_origin_results.txt"


def gl32():
    out = []
    for a, b, c in itertools.product(range(1, 8), repeat=3):
        if len({0, a, b, c, a ^ b, a ^ c, b ^ c, a ^ b ^ c}) == 8:
            out.append((a, b, c))
    return out


def ap(L, b):
    return (L[0] if b & 1 else 0) ^ (L[1] if b & 2 else 0) ^ (L[2] if b & 4 else 0)


H = []
for L in gl32():
    for v in range(8):
        H.append(tuple(ap(L, j) if j < 8 else 8 + (ap(L, j - 8) ^ v) for j in range(16)))
assert len(set(H)) == 1344 and all(h[0] == 0 for h in H)

lines = []
log = lines.append
ok = {}
A = list(range(8))
B = list(range(8, 16))

# R1 点层：H-等变双射 f: A→B，f(h a) ＝ h f(a)
cnt = 0
for img in itertools.permutations(B):
    f = dict(zip(A, img))
    if all(h[f[a]] == f[h[a]] for h in H for a in A):
        cnt += 1
ok["R1"] = cnt == 0
log(f"R1 点层等变双射 A→B: {cnt} 个: {'PASS' if ok['R1'] else 'FAIL'}")


def orbits_on(items, act):
    seen, out = set(), []
    for it in items:
        if it in seen:
            continue
        o = {act(h, it) for h in H}
        seen |= o
        out.append(o)
    return out


AB = [(a, b) for a in A for b in B]
oAB = orbits_on(AB, lambda h, p: (h[p[0]], h[p[1]]))
ok["R2"] = sorted(len(o) for o in oAB) == [8, 56]
log(f"R2 A×B 轨道尺寸 {sorted(len(o) for o in oAB)}: {'PASS' if ok['R2'] else 'FAIL'}")

BBp = [frozenset((x, y)) for x, y in itertools.combinations_with_replacement(B, 2)]


def delta(p):
    t = tuple(p) if len(p) == 2 else (next(iter(p)),) * 2
    return (t[0] - 8) ^ (t[1] - 8)


def hp(h, p):
    return frozenset(h[x] for x in p)


equiv = all(delta(hp(h, p)) == h[delta(p)] for h in H for p in BBp)
fib = {a: sum(1 for p in BBp if delta(p) == a) for a in A}
ok["R3"] = equiv and fib[0] == 8 and all(fib[a] == 4 for a in A if a)
log(f"R3 δ 等变 {equiv} · 纤维 {fib}: {'PASS' if ok['R3'] else 'FAIL'}")


def delta_bad(p):
    return min(p) - 8


bad_equiv = all(delta_bad(hp(h, p)) == h[delta_bad(p)] for h in H for p in BBp)
ok["R4"] = not bad_equiv
log(f"R4 证伪臂 取一端映射等变? {bad_equiv}: {'PASS' if ok['R4'] else 'FAIL'}")

S136 = [frozenset((x, y)) for x, y in itertools.combinations_with_replacement(range(16), 2)]
assert len(S136) == 136
o136 = orbits_on(S136, hp)


def block(p):
    sides = sorted(0 if x < 8 else 1 for x in (p if len(p) == 2 else list(p) * 2))
    return {(0, 0): "AA", (1, 1): "BB", (0, 1): "AB"}[tuple(sides)]


byblk = {}
for o in o136:
    byblk.setdefault(block(next(iter(o))), []).append(len(o))
for k in byblk:
    byblk[k].sort()
ok["R5"] = byblk == {"AA": [1, 7, 7, 21], "BB": [8, 28], "AB": [8, 56]}
log(f"R5 136 上 H-轨道（按块）{byblk} · 共 {len(o136)} 条: {'PASS' if ok['R5'] else 'FAIL'}")
log("")
log("读数：点层无配对；二元关系层无配对；差层（三元：a 是 b、b′ 之差）有且典范——")
log("  A 的 1 ↔ B 的 8 个对角自配对，A 的 7 ↔ B 的 28 条非对角对按差向量分 7 类 × 4（AG(3,2) 的 7 个平行类）。")
log(f"总: {'ALL PASS' if all(ok.values()) else 'FAIL ' + str([k for k, v in ok.items() if not v])}")

if __name__ == "__main__":
    txt = "\n".join(lines)
    print(txt)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
