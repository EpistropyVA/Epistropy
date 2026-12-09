"""CD 倍增的那一位，用到的是 𝔽₂ 的哪几样运算？

问题：Fano机制 公理链节点 3.1 的 ◇「倍增那一位 ＝ 0D 的真值 𝔽₂」。
脚本只能查角色是否吻合（必要条件），不能查「是不是同一个对象」。

约定：CD 倍增 (a,b)(c,d) = (ac − d*b, da + bc*)，(a,b)* = (a*, −b)。
基 e_x，x ∈ 𝔽₂ⁿ 写成整数，最高位 = 本次倍增新加的那一位。
符号函数 f_n：e_x e_y = (−1)^{f_n(x,y)} e_{x⊕y}。

闸：
  G1  指标乘法 ＝ ⊕（𝔽₂ 的加法）           n = 1..4 全部 (x,y)
  G2  递推 f' = f(x,y) ⊕ b·(f(x,y)⊕f(y,x)) ⊕ a·[y≠0] ⊕ a·b   n = 0..3 → n+1
  G3  对角 f(x,x) = [x≠0]（各位的 OR）
  F1  证伪臂：分裂倍增 (ac + d*b, ...) ⟹ a·b 项消失，且 n = 1 已有零因子
  M1  变异臂：G2 去掉 a·b 项必 FAIL · 去掉 a·[y≠0] 项必 FAIL
读数（不是闸）：f_n 的代数正规型（ANF）次数
"""
import itertools

def mul(u, v, n, split=False):
    if n == 0:
        return [u[0] * v[0]]
    h = 1 << (n - 1)
    a, b, c, d = u[:h], u[h:], v[:h], v[h:]
    conj = lambda w, m: w[:] if m == 0 else [w[0]] + [-t for t in w[1:]]
    s = 1 if split else -1
    first = [p + s * q for p, q in zip(mul(a, c, n - 1, split), mul(conj(d, n - 1), b, n - 1, split))]
    second = [p + q for p, q in zip(mul(d, a, n - 1, split), mul(b, conj(c, n - 1), n - 1, split))]
    return first + second

def basis(x, n):
    v = [0] * (1 << n); v[x] = 1; return v

def sign_table(n, split=False):
    N = 1 << n; f = {}
    for x in range(N):
        for y in range(N):
            w = mul(basis(x, n), basis(y, n), n, split)
            nz = [(i, t) for i, t in enumerate(w) if t != 0]
            assert len(nz) == 1 and abs(nz[0][1]) == 1, (n, x, y, nz)
            idx, t = nz[0]
            f[(x, y)] = (idx, 0 if t == 1 else 1)
    return f

def recur(fn, n, drop_ab=False, drop_aY=False):
    """由 f_n 按 G2 公式造 f_{n+1}"""
    N = 1 << n; out = {}
    for x, a, y, b in itertools.product(range(N), (0, 1), range(N), (0, 1)):
        fxy, fyx = fn[(x, y)], fn[(y, x)]
        Y = 1 if y != 0 else 0
        val = fxy ^ (b & (fxy ^ fyx)) ^ (0 if drop_aY else a & Y) ^ (0 if drop_ab else a & b)
        out[(x | (a << n), y | (b << n))] = val
    return out

def anf_degree(g, nvars):
    """g: 2^nvars 长的 0/1 真值表 ⟹ ANF 最高次数"""
    c = g[:]
    for i in range(nvars):
        for m in range(1 << nvars):
            if m >> i & 1:
                c[m] ^= c[m ^ (1 << i)]
    return max((bin(m).count("1") for m in range(1 << nvars) if c[m]), default=-1)

results = []
def gate(name, ok, note=""):
    results.append(ok); print(f"{name:4s} {'PASS' if ok else 'FAIL'}  {note}")

tables = {n: sign_table(n) for n in range(0, 5)}
signs = {n: {k: s for k, (i, s) in t.items()} for n, t in tables.items()}

gate("G1", all(i == (x ^ y) for n in range(1, 5) for (x, y), (i, s) in tables[n].items()),
     "n=1..4 指标乘法 = XOR，共 " + str(sum(4 ** n for n in range(1, 5))) + " 对")
gate("G2", all(recur(signs[n], n) == signs[n + 1] for n in range(0, 4)),
     "f' = f ⊕ b(f⊕fᵀ) ⊕ a[y≠0] ⊕ ab，n=0..3→n+1")
gate("G3", all(signs[n][(x, x)] == (1 if x else 0) for n in range(1, 5) for x in range(1 << n)),
     "f(x,x) = OR(x)")

sp = {n: {k: s for k, (i, s) in sign_table(n, split=True).items()} for n in range(0, 3)}
f1a = all(recur(sp[n], n, drop_ab=True) == sp[n + 1] for n in range(0, 2))
f1b = all(recur(sp[n], n) != sp[n + 1] for n in range(0, 2))
one_plus_j = [1, 1]; one_minus_j = [1, -1]
zd = mul(one_plus_j, one_minus_j, 1, split=True) == [0, 0]
gate("F1", f1a and f1b and zd, "分裂倍增：去掉 ab 才吻合 · 带 ab 不吻合 · (1+j)(1−j)=0")

m1 = all(recur(signs[n], n, drop_ab=True) != signs[n + 1] for n in range(0, 4))
m2 = all(recur(signs[n], n, drop_aY=True) != signs[n + 1] for n in range(1, 4))
gate("M1", m1 and m2, "去 ab 项全 FAIL（n=0..3）· 去 a[y≠0] 项全 FAIL（n=1..3；n=0 时 y≠0 恒假）")

print("\n读数 · f_n 的 ANF 次数（变量 = x 的 n 位 ＋ y 的 n 位）")
for n in range(1, 5):
    N = 1 << n
    tt = [signs[n][(m & (N - 1), m >> n)] for m in range(N * N)]
    print(f"  n={n}  dim={N:2d}  deg f_n = {anf_degree(tt, 2 * n)}")

print("\n总判：", "ALL PASS" if all(results) else "有 FAIL")
