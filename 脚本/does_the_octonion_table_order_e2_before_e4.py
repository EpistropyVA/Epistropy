"""2D 内（第二支八元数表）能否分辨 e2 与 e4 哪个是较高位盘符。

对象：`Fano机制 ⟦锚:定向极性⟧` 第二支 = 文档三元组表反转 (1,2,3) 与 (2,5,7)
      （三元组表与 flips 约定取自 `orientation_repair_consequence_table.py`）。
      σ := 交换 e2↔e4（点置换 2↔4、3↔5，1、6、7 不动）＝ 两个存活编号 (e1,e2,e4) 与 (e1,e4,e2) 之差
      （`which_numberings_realise_the_gauge_choices.py` G1）。
问：
  A 纯置换自同构（基元符号固定）：群阶；是否含 σ。
  B 带号自同构 e_a ↦ s_a e_{π(a)}：群阶；σ 是否可提升（存在符号 s）。
  C 在 B 中再固定树的规范对象（L∞={2,4,6} 为集合、e7、circle={3,5,6}、e1 各自不动，符号不限）：σ 是否仍可提升。
     可提升 ⟹ 2D 内这一位是自由的（只能由上下游定）。
  D 编号相容的定向判据：盘符两两「低位 × 高位」的乘积符号，在两种编号下各几个为正（固定符号时的读数，
     只作描述，不作判据——它随 e_i ↦ -e_i 改变）。
阴性对照：文档表（flips=0，非八元数）同样跑 A/B。
读数写入同名 _results.txt。
"""
import itertools

LINES = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7), (1, 6, 7), (3, 4, 7), (3, 5, 6)]


def table(flips):
    tab = {}
    for a in range(8):
        tab[(0, a)] = (1, a)
        tab[(a, 0)] = (1, a)
    for a in range(1, 8):
        tab[(a, a)] = (-1, 0)
    for i, (a, b, c) in enumerate(LINES):
        x, y, z = (a, c, b) if flips[i] else (a, b, c)
        for p, q, r in [(x, y, z), (y, z, x), (z, x, y)]:
            tab[(p, q)] = (1, r)
            tab[(q, p)] = (-1, r)
    return tab


def is_signed_auto(tab, pi, s):
    for a in range(8):
        for b in range(8):
            sg, c = tab[(a, b)]
            sg2, c2 = tab[(pi[a], pi[b])]
            if c2 != pi[c] or s[a] * s[b] * sg2 != sg * s[c]:
                return False
    return True


def all_perms():
    for p in itertools.permutations(range(1, 8)):
        yield (0,) + p


SIGNS = [(1,) + t for t in itertools.product((1, -1), repeat=7)]
SIGMA = (0, 1, 4, 5, 2, 3, 6, 7)


def analyse(flips, name):
    tab = table(flips)
    pure = [p for p in all_perms() if is_signed_auto(tab, p, (1,) * 8)]
    signed = [(p, s) for p in all_perms() for s in SIGNS if is_signed_auto(tab, p, s)]
    lift = [s for s in SIGNS if is_signed_auto(tab, SIGMA, s)]
    L, C = {2, 4, 6}, {3, 5, 6}
    fixers = [(p, s) for p, s in signed
              if {p[x] for x in L} == L and {p[x] for x in C} == C and p[7] == 7 and p[1] == 1]
    lines = [f"[{name}] flips={flips}",
             f"  A 纯置换自同构 {len(pure)} 个 · 含 σ：{SIGMA in pure}",
             f"  B 带号自同构 {len(signed)} 个 · 像（置换部分）{len({p for p, _ in signed})} 个 · σ 可提升：{bool(lift)}（符号解 {len(lift)} 个）",
             f"  C 固定 L∞、circle、e7、e1 的带号自同构 {len(fixers)} 个 · 其置换部分 {sorted({p for p, _ in fixers})}"]
    for basis in ((1, 2, 4), (1, 4, 2)):
        pos = []
        for i, j in ((0, 1), (0, 2), (1, 2)):
            sg, c = tab[(basis[i], basis[j])]
            pos.append(f"e{basis[i]}·e{basis[j]}={'+' if sg > 0 else '-'}e{c}")
        lines.append(f"  D 编号 {basis}：{' · '.join(pos)}")
    return lines


out = analyse((1, 0, 0, 1, 0, 0, 0), "第二支") + analyse((0,) * 7, "文档表·阴性对照")
text = "\n".join(out)
print(text)
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write(text + "\n")
