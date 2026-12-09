"""地址 → 编号：F_2^3 的 168 种有序基（「有序盘符」）各给出一个编号映射，普查它们挑出的算术对象，
与树里的规范对象对账。

对象：点 = F_2^3 非零向量，按框架约定 e_i 的下标即二进制地址（`互洽（全）§40`「e_7 = (111)」）。
      有序基 (b1,b2,b3)：x = c1 b1 + c2 b2 + c3 b3  ↦  编号 N(x) = c1 + 2 c2 + 4 c3 ∈ Z/8。
      b1 = 最低位盘符（L1），b3 = 最高位（L3）。
每个编号读出：
  H   = 偶数编号的非零点（2-进滤过第一层 2Z/8，去 0）
  P7  = 编号 7（= -1 mod 8）的点
  C   = 全进位线：三对两两都进位（N(x) & N(y) != 0）的那条线
  F4  = 编号 4 的点（2-进第二层 4Z/8，去 0）
  U   = 奇数编号（(Z/8)^× ，单位）
树里的对象（`Fano机制 ⟦锚:定向极性⟧` 第二支 · `W²` L∞ 与 circle）：
  L∞ = {2,4,6} · 第二支 χ-独点 e7、triplet {1,3,5} · 文档表（修复前）独点 e1、triplet {3,5,7} · circle = {3,5,6}
闸：
  G0 空闸检查：满足关联条件（P ∉ H，P ∉ C，C ≠ H）的 (H,P,C) 三元组共几个、其中几个被某编号实现。
     全部实现 ⟹ 「树的三个选择与某个编号相容」零信息。
  G1 实现 (L∞, e7, circle) 的编号个数，及它们之间还剩什么没定。
  G2 x ↦ -x (mod 8) 在该编号下是否把修复前 (e1, {3,5,7}) 送到修复后 (e7, {1,3,5})；
     对照：同一编号下 Z/8 的其余单位乘法 ×3、×5 是否也做得到。
读数写入同名 _results.txt。
"""
import itertools

PTS = list(range(1, 8))
LINES = sorted({frozenset((a, b, a ^ b)) for a in PTS for b in PTS if a < b}, key=sorted)


def ordered_bases():
    for b1, b2, b3 in itertools.permutations(PTS, 3):
        if b3 not in (b1 ^ b2, b1, b2) and b2 != b1 and (b1 ^ b2) != 0:
            span2 = {0, b1, b2, b1 ^ b2}
            if b3 not in span2:
                yield (b1, b2, b3)


def numbering(basis):
    b1, b2, b3 = basis
    N = {}
    for c1, c2, c3 in itertools.product((0, 1), repeat=3):
        x = (b1 if c1 else 0) ^ (b2 if c2 else 0) ^ (b3 if c3 else 0)
        N[x] = c1 + 2 * c2 + 4 * c3
    return N


def read(basis):
    N = numbering(basis)
    inv = {v: k for k, v in N.items()}
    H = frozenset(x for x in PTS if N[x] % 2 == 0)
    C = [L for L in LINES if all(N[x] & N[y] for x, y in itertools.combinations(L, 2))]
    assert len(C) == 1
    return dict(N=N, H=H, P7=inv[7], C=C[0], F4=inv[4], U=frozenset(x for x in PTS if N[x] % 2), inv=inv)


bases = list(ordered_bases())
assert len(bases) == 168
reads = {b: read(b) for b in bases}

L_INF = frozenset({2, 4, 6})
CIRCLE = frozenset({3, 5, 6})
out = []

# G0
triples = [(H, P, C) for H in LINES for P in PTS for C in LINES if P not in H and P not in C and C != H]
realised = {(r["H"], r["P7"], r["C"]) for r in reads.values()}
out.append(f"G0 关联条件三元组 {len(triples)} 个，被编号实现 {len(realised & set(triples))} 个；编号 168 / 每三元组 {168 // max(1, len(realised))}")

# G1
hit = [b for b, r in reads.items() if r["H"] == L_INF and r["P7"] == 7 and r["C"] == CIRCLE]
out.append(f"G1 实现 (L∞={{2,4,6}}, P7=e7, C=circle{{3,5,6}}) 的有序基：{hit}")
for b in hit:
    r = reads[b]
    out.append(f"   基 {b}: F4(编号4)=e{r['F4']} · H∩C = e{next(iter(r['H'] & r['C']))} · 编号 1 = e{r['inv'][1]} · 单位 U = {sorted(r['U'])}")
only_H = [b for b, r in reads.items() if r["H"] == L_INF]
only_HP = [b for b in only_H if reads[b]["P7"] == 7]
out.append(f"   逐级：H=L∞ 的 {len(only_H)} · 再加 P7=e7 的 {len(only_HP)} · 再加 C=circle 的 {len(hit)}")

# G2
for b in hit:
    r = reads[b]
    N, inv = r["N"], r["inv"]
    for k in (7, 3, 5):
        img = lambda x: inv[(k * N[x]) % 8]
        s_ok = img(1) == 7
        t_ok = {img(x) for x in (3, 5, 7)} == {1, 3, 5}
        out.append(f"G2 基 {b} ×{k} mod 8：e1→e{img(1)} · {{3,5,7}}→{sorted(img(x) for x in (3,5,7))} · 送到修复后={s_ok and t_ok}")

text = "\n".join(out)
print(text)
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write(text + "\n")
