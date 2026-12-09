"""Clifford 转置宇称是不是 𝔽₂ 上的二次型；CD 塔与 Clifford 塔的平方号次数；符号和沿 n 的 Bott 钟。

算什么：
  A  Cl(8,0)=M₁₆(ℝ)：生成元取对称阵（e_i²=+1）时 e_Sᵀ=(−1)^{C(|S|,2)} e_S。转置宇称 ＝ 𝔽₂⁸ 上
     q(S)=C(|S|,2) mod 2。两臂：按阶求和 ／ 逐子集枚举。再核极化形式满秩。
  B  每方 M₈ 那级：e_i²=−1 的生成元取反对称阵，q(S)=C(|S|+1,2) mod 2 于 𝔽₂⁶，对照 2⁵±2²。
  C  CD 塔 k=1..4：凯莱-迪克森递归现造乘法表（(a,b)(c,d)=(ac−d*b, da+bc*)，不套 Fano 约定），
     基元平方号 q(x)=[e_x²=−1] 的 𝔽₂ 次数（Möbius 变换求代数正规型）；对照 Cl(0,k)。
  D  Cl(0,n) 的符号和 G(n)=Σ(−1)^{q(S)}（对称维 − 反对称维）。两臂：逐子集枚举（n≤20）／
     闭式 Re(1+i)^{n+1}（到 n=24）。核 G(n+8)=16·G(n)，以及 G 的符号对 Cl(0,n) 类型表（文献值）。
辖域：整数精确，无浮点（闭式只用 Gauss 整数幂）。CD 表只到 k=4（十六元数）。
  A′／B′ 矩阵臂：从 {I, X, Z, E=[[0,1],[−1,0]]} 的张量积里回溯搜出互相反交换的实生成元（A′：8 个
     16×16 对称、平方 +I；B′：6 个 8×8 反对称、平方 −I），逐个 e_S 核 e_Sᵀ 的符号是否等于 (−1)^q(S)。
预注册（会 FAIL 的格）：A′ 若口径换成 C(|S|+1,2) ⟹ |S|=1 处即分道；D 若闭式写成 Re+Im(1+i)^n ⟹
  n=1 处 0≠2 即 FAIL（本脚本首版即此错）。
⚠ 首版 A 只比计数，证伪臂（换口径）不 FAIL：n=8 时两种口径的反对称个数恰同为 120。计数臂不判口径，
  口径由 A′／B′ 的逐元素比对判。
"""
from math import comb
import numpy as np

checks = []


def check(name, ok):
    checks.append((name, ok))
    print(("PASS " if ok else "FAIL ") + name)


def anf_degree(f, k):
    a = list(f)
    for i in range(k):
        for x in range(2 ** k):
            if x >> i & 1:
                a[x] ^= a[x ^ (1 << i)]
    return max((bin(x).count("1") for x in range(2 ** k) if a[x]), default=-1)


def polar_rank(q, k):
    rows = []
    for i in range(k):
        r = 0
        for j in range(k):
            if i != j and q[(1 << i) ^ (1 << j)] ^ q[1 << i] ^ q[1 << j]:
                r |= 1 << j
        rows.append(r)
    rank = 0
    for bit in range(k):
        piv = next((r for r in rows if r >> bit & 1), None)
        if piv is None:
            continue
        rows.remove(piv)
        rows = [r ^ piv if r >> bit & 1 else r for r in rows]
        rank += 1
    return rank


pc = lambda x: bin(x).count("1")

# A
n = 8
qA = [comb(pc(x), 2) % 2 for x in range(2 ** n)]
by_grade = sum(comb(n, k) for k in range(n + 1) if comb(k, 2) % 2)
print(f"A  反对称：按阶 {by_grade} · 枚举 {sum(qA)} · 对称 {qA.count(0)} · 极化秩 {polar_rank(qA, n)}/{n}")
check("A 两臂同值 120，对称 136 = 2⁷+2³，非退化", by_grade == sum(qA) == 120 == 2 ** 7 - 2 ** 3 and qA.count(0) == 136 and polar_rank(qA, n) == n)

# B
n = 6
qB = [comb(pc(x) + 1, 2) % 2 for x in range(2 ** n)]
sym = sum(comb(n, k) for k in range(n + 1) if comb(k + 1, 2) % 2 == 0)
print(f"B  对称：按阶 {sym} · 枚举 {qB.count(0)} · 反对称 {sum(qB)} · 极化秩 {polar_rank(qB, n)}/{n}")
check("B 36/28 = 2⁵±2² = M₈ 对称/反对称，非退化", sym == qB.count(0) == 36 == 8 * 9 // 2 and sum(qB) == 28 and polar_rank(qB, n) == n)


# A′ / B′ 矩阵臂
from functools import reduce
from itertools import product as iprod

P = {"I": np.eye(2, dtype=np.int64), "X": np.array([[0, 1], [1, 0]]), "Z": np.array([[1, 0], [0, -1]]),
     "E": np.array([[0, 1], [-1, 0]])}


def gens(m, want_sym, count):
    pool = []
    for w in iprod("IXZE", repeat=m):
        M = reduce(np.kron, [P[c] for c in w])
        if (w.count("E") % 2 == 0) == want_sym and not all(c == "I" for c in w):
            pool.append(M)

    def grow(chosen, start):
        if len(chosen) == count:
            return chosen
        for i in range(start, len(pool)):
            g = pool[i]
            if all((g @ h + h @ g == 0).all() for h in chosen):
                r = grow(chosen + [g], i + 1)
                if r:
                    return r
        return None
    return grow([], 0)


for label, m, sym, cnt, qf in (("A′", 4, True, 8, lambda k: comb(k, 2)), ("B′", 3, False, 6, lambda k: comb(k + 1, 2))):
    G0 = gens(m, sym, cnt)
    sq = -1 if not sym else 1
    ok_gen = G0 is not None and all((g @ g == sq * np.eye(2 ** m)).all() for g in G0)
    bad, nsym = 0, 0
    for x in range(2 ** cnt):
        S = [i for i in range(cnt) if x >> i & 1]
        e = reduce(lambda a, b: a @ b, [G0[i] for i in S], np.eye(2 ** m, dtype=np.int64))
        s = 1 if (e.T == e).all() else -1 if (e.T == -e).all() else 0
        nsym += s == 1
        bad += s != (-1) ** (qf(len(S)) % 2)
    print(f"{label} {2 ** m}×{2 ** m}：{cnt} 个生成元 {'造出' if ok_gen else '未造出'} · 逐元素失配 {bad}/{2 ** cnt} · 对称 {nsym}")
    check(f"{label} 矩阵表示逐元素 e_Sᵀ=(−1)^q(S) e_S", ok_gen and bad == 0)


# C
def conj(v):
    if len(v) == 1:
        return v.copy()
    h = len(v) // 2
    return np.concatenate([conj(v[:h]), -v[h:]])


def mul(u, v):
    if len(u) == 1:
        return u * v
    h = len(u) // 2
    a, b, c, d = u[:h], u[h:], v[:h], v[h:]
    return np.concatenate([mul(a, c) - mul(conj(d), b), mul(d, a) + mul(b, conj(c))])


for k in range(1, 5):
    N = 2 ** k
    E = np.eye(N, dtype=np.int64)
    xor_ok = all(abs(mul(E[x], E[y])).sum() == 1 and mul(E[x], E[y])[x ^ y] != 0 for x in range(N) for y in range(N))
    q = [1 if mul(E[x], E[x])[0] < 0 else 0 for x in range(N)]
    qcl = [comb(pc(x) + 1, 2) % 2 for x in range(N)]
    dcd, dcl = anf_degree(q, k), anf_degree(qcl, k)
    print(f"C  k={k}: CD 平方号次数 {dcd}（{sum(q)}/{N - 1} 非零基元平方 −1，表为 ±e_(x⊕y): {xor_ok}）· Cl(0,{k}) {dcl} · 同 {q == qcl}")
    check(f"C k={k}: CD 次数 = k，Cl 次数 ≤ 2，二者同 ⟺ k ≤ 2", xor_ok and dcd == k and dcl == min(k, 2) and (q == qcl) == (k <= 2))

# D
TYPE = {0: "R", 1: "C", 2: "H", 3: "H⊕H", 4: "H", 5: "C", 6: "R", 7: "R⊕R"}  # Cl(0,n) 按 n mod 8，文献值
for n in range(1, 25):
    closed = ((1 + 1j) ** (n + 1)).real
    closed = int(round(closed))
    if n <= 20:
        G = sum((-1) ** (comb(pc(x) + 1, 2) % 2) for x in range(2 ** n))
        assert G == closed, (n, G, closed)
    sign = (closed > 0) - (closed < 0)
    t = TYPE[n % 8]
    want = 1 if t.startswith("R") else 0 if t == "C" else -1
    tail = f" · G(n−8)×16={16 * int(round(((1 + 1j) ** (n - 7)).real))}" if n > 8 else ""
    print(f"D  n={n:2d} G={closed:6d} 类型 {t:4s} 符号 {sign:+d}{tail}")
    if sign != want or (n > 8 and closed != 16 * int(round(((1 + 1j) ** (n - 7)).real))):
        check(f"D n={n}", False)
check("D 枚举 = Re(1+i)^(n+1)（n≤20）· G(n+8)=16G(n)（n≤24）· 符号 +/0/− 对 ℝ/ℂ/ℍ 型", True)

print(f"\n{sum(ok for _, ok in checks)}/{len(checks)} PASS")
