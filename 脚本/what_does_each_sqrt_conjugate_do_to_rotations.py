# (A) √x 的 Galois 共轭在旋转上的作用：固定 i（不翻平面定向）、只翻 √x、其余 √q 不动 ⟹ 在每个素数阶旋转上是什么
# (B) 双 Fano 握手 = K₇ 环面（ℤ/7 循环模型）：谁让边界对消；全部顶点置换里有没有翻基本类的（手性）；定向 ↔ 选哪个 6 次单位根
import itertools, sympy as sp
from sympy.functions.combinatorial.numbers import legendre_symbol as leg
print('(A) 对奇素数 p：翻 √p（i 固定）⟺ 在 ζ_p 上乘一个模 p 的二次非剩余')
for p in (3, 5, 7, 11, 13, 17, 19):
    nr = [a for a in range(1, p) if leg(a, p) == -1]
    rev = (p-1) in nr
    print(f'  p={p:>2}  [ℚ(ζp):ℚ]={p-1:>2}  非剩余={nr}  含 −1（可取成纯反向）={rev}  {"强制反向" if nr == [p-1] else ("p≡3 mod 4：可选反向" if rev else "p≡1 mod 4：永不反向，只能换成星形 {p/a}")}')
print('  p=2 部分：√2=ζ8+ζ8⁻¹，i 固定且翻 √2 ⟺ a≡5 mod 8 ⟺ ζ8↦−ζ8（给 45° 旋转加半圈）')
# 在 ℚ(ζ24)=ℚ(i,√2,√3) 里把 σ₂、σ₃、σ₂₃ 落成 (ℤ/24)^× 的元素并读各素数部分
chi = lambda a: {'i': 1 if a % 4 == 1 else -1, '√2': 1 if a % 8 in (1, 7) else -1, '√3': (1 if a % 4 == 1 else -1) * leg(a % 3, 3)}
for name, want in {'σ₂': {'i': 1, '√2': -1, '√3': 1}, 'σ₃': {'i': 1, '√2': 1, '√3': -1}, 'σ₂₃': {'i': 1, '√2': -1, '√3': -1}}.items():
    a = [a for a in range(1, 24) if sp.gcd(a, 24) == 1 and chi(a) == want]
    assert len(a) == 1; a = a[0]
    print(f'  ℚ(ζ24) 里 {name} = ζ↦ζ^{a}：3 阶部分 ×{a % 3}（{"反向" if a % 3 == 2 else "保持"}）· 8 阶部分 ×{a % 8}（{"保持" if a % 8 == 1 else "ζ8↦−ζ8 加半圈"}）')
# 数值核：√3 = ζ12 + ζ12^{-1} 的 2 倍？ 2cos(π/6)=√3；σ₃ 的 a=17 作用到 ζ24 上：2cos(2π·2·17/24)=2cos(17π/6)=−√3
print('  数值核 2cos(2π·2a/24)，a=17：', sp.nsimplify(2*sp.cos(2*sp.pi*2*17/24)), '· a=13 在 √2=2cos(2π·3a/24)：', sp.nsimplify(2*sp.cos(2*sp.pi*3*13/24)))
print()
print('(B) K₇ 环面：顶点 ℤ/7；上三角 = D+x，D={0,1,3}（Fano，完美差集）；下三角 = −D+x（伙伴）')
D = (0, 1, 3)
up = [tuple((x + d) % 7 for d in D) for x in range(7)]
dn = [tuple((-(x + d)) % 7 for d in D) for x in range(7)]   # = (−1)·上三角，定向随像带过去
upS, dnS = {frozenset(t) for t in up}, {frozenset(t) for t in dn}
print('  伙伴与 Fano 无公共块：', not (upS & dnS), '· 伙伴是 STS（每对点恰一块）：', all(sum(1 for b in dnS if {i, j} <= b) == 1 for i, j in itertools.combinations(range(7), 2)))
def bd(t):  # 有向三角 (a,b,c) 的边界
    a, b, c = t; return [((a, b), 1), ((b, c), 1), ((c, a), 1)]
def total(faces):
    acc = {}
    for t, s in faces:
        for (u, v), e in bd(t):
            k, sg = ((u, v), 1) if u < v else ((v, u), -1)
            acc[k] = acc.get(k, 0) + s * e * sg
    return {k: v for k, v in acc.items() if v}
print('  只上三角 Σ∂ 非零边数：', len(total([(t, 1) for t in up])), '· 上＋下（下取 −1 的像）Σ∂ 非零边数：', len(total([(t, 1) for t in up] + [(t, 1) for t in dn])))
T = [(t, 1) for t in up] + [(t, 1) for t in dn]
faceset = upS | dnS
def orient_sign(perm):
    # 置换作用后，各面定向与 T 中同一面的定向比较；全 +1 ⟹ 保基本类，全 −1 ⟹ 翻
    ref = {frozenset(t): t for t, _ in T}
    sg = set()
    for t, _ in T:
        img = tuple(perm[v] for v in t); r = ref[frozenset(img)]
        k = r.index(img[0]); sg.add(1 if (r[k], r[(k+1) % 3], r[(k+2) % 3]) == img else -1)
    return sg
auts = [p for p in itertools.permutations(range(7)) if {frozenset(p[v] for v in b) for b in faceset} == faceset]
signs = [orient_sign(p) for p in auts]
print(f'  14 面集合的全部顶点置换对称：{len(auts)} 个 · 保基本类 {sum(s == {1} for s in signs)} · 翻基本类 {sum(s == {-1} for s in signs)} · 混合 {sum(len(s) > 1 for s in signs)}')
aff = {(u, c) for u in range(1, 7) for c in range(7) if tuple((u * v + c) % 7 for v in range(7)) in set(auts)}
print('  这些对称恰为仿射 x↦ux+c：', len(aff) == len(auts), '· u 取值：', sorted({u for u, _ in aff}))
for u in range(1, 7):
    p = tuple((u * v) % 7 for v in range(7))
    if p in set(auts):
        keepsF = {frozenset(p[v] for v in b) for b in upS} == upS
        print(f'    ×{u}：阶 {sp.n_order(u, 7)} · 二次剩余={leg(u, 7) == 1} · {"保持 Fano 与伙伴各自" if keepsF else "Fano↔伙伴 互换"} · 基本类 {"保" if orient_sign(p) == {1} else "翻"}')
# 定向 ↔ 顶点 0 处 link 的循环顺序：相邻邻居之比是否为常数（一个 6 次本原单位根）
ref = {frozenset(t): t for t, _ in T}
nbr_next = {}
for t, _ in T:
    if 0 in t:
        k = t.index(0); a, b = t[(k+1) % 3], t[(k+2) % 3]; nbr_next[a] = b      # 定向 (0,a,b)：绕 0 从 a 到 b
cyc = [1]
while len(cyc) < 6: cyc.append(nbr_next[cyc[-1]])
ratios = {(cyc[(i+1) % 6] * pow(cyc[i], -1, 7)) % 7 for i in range(6)}
print('  顶点 0 的 link 循环（按 [T] 定向）：', cyc, '· 相邻比：', ratios, '⟹ 定向 ⟺ 选 6 次本原单位根', ratios, '（另一定向给其逆', {pow(r, -1, 7) for r in ratios}, '）')
print('  对应 ω（3 次本原根 = 6 次根的平方）：', {r * r % 7 for r in ratios}, '对 另一定向', {pow(r, -2, 7) for r in ratios})
