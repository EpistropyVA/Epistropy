r"""
算什么
    Bryant–Kusner（BK，W = 12π 极小 ℝP² 族 Γ 里唯一带 D3 的成员）整条产出链上的每个代数读数，
    在 2 上方素理想处的 2-进读数：所在数域 · 赋值 v · mod 2 剩余类（剩余域写明）· mod 4 多出的一位。
    对 Z2×Z2 成员 c = (√5/3, 0, 0) 同表一遍；三个参照构型（正四面体 −1/3 · 角点 (1,1,1) · 正交 0）只在有定义的级读。

记号（全脚本统一）
    v = v_𝔭，归一化 v(2) = 1（本脚本只用 2 不分歧的域：ℚ(w) 惰性 𝔽8 · ℚ(√5) 惰性 𝔽4 · ℚ(r0) 惰性 𝔽64 ·
        L = ℚ(r0, ζ3) 分裂成两个 f = 6 的素理想；ℚ(i) 分歧的量单列）。
    「mod 4 多出的一位」= Teichmüller 展开 α = [t0] + 2[t1] + 4[t2] + … 的 t1 ∈ 剩余域（与基的选取无关）；
        同时给 α mod 4 在整基下的系数。v(α) < 0 的量不约化，只报 v 与单位部分 2^{−v}α 的剩余。
    w：w³ + 3w − 1 = 0 的实根；w̄ 为其在 𝔽8 = 𝔽2[x]/(x³+x+1) 中的像（𝔽8* 的生成元）。φ̄：φ 在 𝔽4 中的像。

预注册（写于任何计算之前；下方代码自动判 PASS/FAIL，不手填）
  第一部分（主线程手推五条；预期 + 不中的含义）
    ①  预期 PASS。附注：「mod 2 不可约 ⟹ 惰性」还要 2 ∤ [O:ℤ[w]]，由判别式 −135 为奇数给出。
        不中 ⟹ 该域的 2-进结构读错，第二部分 BK 各行全部作废。
    ②  预期 PASS（c̄ = 1，d̄ = 1，v(c + 1/3) = 1）。不中 ⟹ 第二部分 (b) 的分离级要改写。
    ③  预期 PASS。
    ④  坐标读作 (1,0,0) 预期 PASS；但背景里「c = (√5/3,0,0)，G = (0, 7√5/27, 0)」预期是槽位错配：
        闭式 G_i 与 c_i 同槽，c = (√5/3,0,0) ⟹ G = (7√5/27, 0, 0) ≡ (1,0,0)；家族脚本用的是 c = (0,√5/3,0)。
        另预期：mod 2 的读数全落在 𝔽2 ⊂ 𝔽4，𝔽4 只在 mod 4 位出现（t1(√5/3) = φ̄）。
        不中（若闭式槽位确如背景所写）⟹ 本脚本对闭式的等变读法错。
    ⑤  同余预期 PASS。归因预期：两者都不是。不是域的性质（同一域里 w 的极小多项式 mod 2 不可约）；
        也不是「判别式里的 2^12 造成」——因果方向反了：元素 y 的剩余落在素域 𝔽2 ⊂ 𝔽8 ⟹ (·−ȳ)³；
        2^12 是同一件事的更细读数：[O_2 : ℤ_2[y]] = 2^{3k}，k = 「y ≡ 有理整数 mod 2^k 的最大 k」。
        预期 cos²θ：k = 2（2^12）；d：k = 1（判别式 2-部分 2^6）。不中（d 的判别式不是 2^6）⟹ 指数读法错。
  第二部分
    (a) 预期读数：r̄0 = 𝔽64 里的本原 9 次单位根；六极点 mod 2 = 全部六个本原 9 次单位根，两两不撞（D ≡ Φ9）；
        c̄ = 1，t1(c) = w̄³；d̄ = 1，t1(d) = w̄⁶ = t1(c)²；K–S 的 σ2 读作 𝔽8 \ 𝔽2 的元；
        G ≡ c (mod 2) 分量对分量；更强：G ≡ Frob(c) (mod 4)（Frob = 非分歧扩张的算术 Frobenius）；
        Γ 的 2-进重量：v(c_i²+3) = 2 各、v(1+c1c2c3) = 1，满足 Σv(c_i²+3) = 5 + v(1+P)；
        det G 的 v = 2；cos²θ ≡ 1 (mod 4) 且 t2 ≠ 0；分子 N_i mod 2 ≡ (1+c_i)²(c_i + c_jc_k) 在 Γ mod 2 上
        不恒为 0（只在 c_i = 1 那一片上为 0），且 G 的剩余不由 N mod 2 决定（分母 2(1+P) 含 2）。
        不中（G ≢ c mod 2 在 BK 或 Z2×Z2）⟹ 闭式或赋值算错，停下查。
    (b) 预期：mod 2 只分得开「正交」；BK 与正四面体、角点要到 mod 4（BK 的 t1 ∉ 𝔽2，参照的 t1 ∈ 𝔽2）；
        正四面体 vs 角点要到 mod 8。曲线/曲面级参照构型无数据（不在 Γ 上），只读形式闭式值并标「形式」。
    (c) 预期：族内不变的 2-进读数（若存在）与 (叶数 3, 端数 3, χ 1, 三重点 1) 之间无可推出的等式；
        只有整数层的奇偶 T ≡ χ ≡ n ≡ deg g ≡ 1 (mod 2)，那不是代数读数的 2-进约化。
        若某个数字对上（如 32 = 2^5 与 deg g = 5），按「撞脸候选、未证」报，不焊。
    (d) 预期：BK 与 Z2×Z2 在定义域级、mod 2 就不同（c̄ = (1,1,1) vs (1,0,0)，剩余域 𝔽8 vs 𝔽4）；
        曲面级整数全同；G ≡ c (mod 2) 与 G ≡ Frob(c) (mod 4) 两成员都成立。
  证伪臂（预注册哪一格会 FAIL）
    X1  随机 Γ 实点（c2, c3 ∈ ℚ 奇分母，c1 ∈ ℚ(√Δ)，Δ ≡ 1 或 5 mod 8，全部 2-整）上测
        「G ≡ c mod 2」：任一点任一槽 v(G_i − c_i) ≤ 0 ⟹ FAIL。
        「G ≡ Frob(c) mod 4」：任一点任一槽 v(G_i − Frob c_i) ≤ 1 ⟹ FAIL。
    X2  「剩余域无 𝔽4（Δ ≡ 1 mod 8 分裂，剩余 𝔽2）⟹ c̄ = (1,1,1)」：分裂点里出现某 c̄_i ≠ 1 ⟹ FAIL。
    X3  「v(det G) = 2 族内恒定」：任一点 v(det G) ≠ 2 ⟹ FAIL（预期它会 FAIL——只是两点同值，不信它）。
  第三部分
    预期 Pf(M′) = Γ/Π(1−c_i²) 可在旋量规范 s1=(1,0), s2=(1,A), s3=(1,Bω)（ω̄ = 1/ω）下作为有理函数恒等式直接验证；
    闭式 G 可用 4×4 子 Pfaffian 写出核向量后对 Γ 取伪余式验证。风险：表达式膨胀，卡住则报卡在哪一步。

辖域
    只读 W = 12π 族的两个对称成员（BK、Z2×Z2）与随机 Γ 实点；闭式 G 在 Γ 上为数值拟合（上一臂 50 位核对），
    第三部分若证出则升级。参照构型（−1/3、角点、正交）不在 Γ 上，曲线级以上只有「形式」读数。
    「2-进读数」只对 2-整元定义；坐标依赖的量（极点、留数向量）注明所用标架，另给标架无关的不变量。
"""

# ---------------------------------------------------------------------------
# §0 2-进工具（非分歧数域：赋值 · 剩余 · Teichmüller 位）
# ---------------------------------------------------------------------------
from fractions import Fraction as Fr

INF = float('inf')


def v2i(n):
    n = int(n)
    if n == 0:
        return INF
    k = 0
    while n % 2 == 0:
        n //= 2; k += 1
    return k


def v2q(q):
    q = Fr(q)
    if q == 0:
        return INF
    return v2i(q.numerator) - v2i(q.denominator)


class GF2n:
    """𝔽_{2^n} = 𝔽2[x]/(gbar)，元素为位掩码整数。"""

    def __init__(self, gbar_bits, n, name):
        self.m = gbar_bits; self.n = n; self.name = name; self.q = 1 << n

    def mul(self, a, b):
        r = 0
        while b:
            if b & 1:
                r ^= a
            b >>= 1; a <<= 1
            if a >> self.n & 1:
                a ^= self.m
        return r

    def pow(self, a, e):
        r = 1
        while e:
            if e & 1:
                r = self.mul(r, a)
            a = self.mul(a, a); e >>= 1
        return r

    def inv(self, a):
        return self.pow(a, self.q - 2)

    def order(self, a):
        if a == 0:
            return 0
        k, b = 1, a
        while b != 1:
            b = self.mul(b, a); k += 1
        return k

    def in_prime_field(self, a):
        return a in (0, 1)

    def subfield_degree(self, a):
        """最小 d | n 使 a^(2^d) = a。"""
        for d in range(1, self.n + 1):
            if self.n % d == 0 and self.pow(a, 1 << d) == a:
                return d
        return self.n

    def as_power(self, a, gen):
        """a = gen^k ⟹ k；否则 None。"""
        if a == 0:
            return None
        b = 1
        for k in range(self.q):
            if b == a:
                return k
            b = self.mul(b, gen)
            if b == 1 and k > 0:
                break
        return None

    def show(self, a, gname, gen=2):
        if a == 0:
            return '0'
        if a == 1:
            return '1'
        k = self.as_power(a, gen)
        if k is not None:
            return '%s^%d' % (gname, k) if k != 1 else gname
        terms = []
        for i in range(self.n - 1, -1, -1):
            if a >> i & 1:
                terms.append('1' if i == 0 else (gname if i == 1 else '%s^%d' % (gname, i)))
        return '(' + '+'.join(terms) + ')'


class Ring2:
    """R_K = (ℤ/2^K)[x]/(g)。"""

    def __init__(self, g, K=96, name='', gname='x'):
        # g: 首一整系数 [g0, g1, ..., g_{n-1}, 1]
        self.g = [int(t) for t in g]; self.n = len(g) - 1; self.K = K; self.mod = 1 << K
        self.name = name; self.gname = gname
        bits = 0
        for i, t in enumerate(self.g):
            if t % 2:
                bits |= 1 << i
        self.F = GF2n(bits, self.n, name)

    # ---- 向量层（模 2^K 的整数向量）----
    def vmul(self, a, b):
        n = self.n; prod = [0] * (2 * n - 1)
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    prod[i + j] += x * y
        for d in range(2 * n - 2, n - 1, -1):
            c = prod[d]
            if c:
                for i in range(n):
                    prod[d - n + i] -= c * self.g[i]
        return [t % self.mod for t in prod[:n]]

    def vadd(self, a, b):
        return [(x + y) % self.mod for x, y in zip(a, b)]

    def vscal(self, s, a):
        return [(s * x) % self.mod for x in a]

    def one(self):
        return [1] + [0] * (self.n - 1)

    def gen(self):
        return ([0, 1] + [0] * (self.n - 2)) if self.n > 1 else None

    def vres(self, a):
        bits = 0
        for i, x in enumerate(a):
            if x % 2:
                bits |= 1 << i
        return bits

    def vlift(self, bits):
        return [(bits >> i) & 1 for i in range(self.n)]

    def vpow(self, a, e):
        r = self.one()
        while e:
            if e & 1:
                r = self.vmul(r, a)
            a = self.vmul(a, a); e >>= 1
        return r

    def teich(self, bits):
        if bits == 0:
            return [0] * self.n
        x = self.vlift(bits)
        m = (self.K + self.n) // self.n + 1
        return self.vpow(x, (1 << self.n) ** m)

    def vinv_unit(self, a):
        r0 = self.F.inv(self.vres(a))
        x = self.vlift(r0)
        for _ in range(self.K.bit_length() + 2):
            ax = self.vmul(a, x)
            x = self.vmul(x, self.vadd(self.vscal(2, self.one()), self.vscal(-1, ax)))
        return x

    # ---- 带赋值的元素 ----
    def elem(self, e, vec):
        vec = [t % self.mod for t in vec]
        if all(t == 0 for t in vec):
            return (INF, [0] * self.n)
        while all(t % 2 == 0 for t in vec):
            vec = [t // 2 for t in vec]; e += 1
        return (e, vec)

    def from_rat(self, q):
        q = Fr(q)
        if q == 0:
            return (INF, [0] * self.n)
        e = v2q(q)
        num = q.numerator; den = q.denominator
        while num % 2 == 0:
            num //= 2
        while den % 2 == 0:
            den //= 2
        u = (num * pow(den, -1, self.mod)) % self.mod
        return (e, [u] + [0] * (self.n - 1))

    def from_vec(self, vec_unit):
        return self.elem(0, vec_unit)

    def add(self, a, b):
        if a[0] == INF:
            return b
        if b[0] == INF:
            return a
        e = min(a[0], b[0])
        va = self.vscal(1 << (a[0] - e), a[1]); vb = self.vscal(1 << (b[0] - e), b[1])
        return self.elem(e, self.vadd(va, vb))

    def neg(self, a):
        return a if a[0] == INF else (a[0], self.vscal(-1, a[1]))

    def sub(self, a, b):
        return self.add(a, self.neg(b))

    def mul(self, a, b):
        if a[0] == INF or b[0] == INF:
            return (INF, [0] * self.n)
        return self.elem(a[0] + b[0], self.vmul(a[1], b[1]))

    def inv(self, a):
        assert a[0] != INF
        return (-a[0], self.vinv_unit(a[1]))

    def div(self, a, b):
        return self.mul(a, self.inv(b))

    def pw(self, a, k):
        if k < 0:
            return self.pw(self.inv(a), -k)
        r = (0, self.one())
        for _ in range(k):
            r = self.mul(r, a)
        return r

    def val(self, a):
        return a[0]

    def digits(self, a, nd=3):
        """Teichmüller 位 t_0..t_{nd-1}（只对 v ≥ 0）；返回位掩码列表。"""
        e, vec = a
        if e == INF:
            return [0] * nd
        assert e >= 0
        full = self.vscal(1 << e, vec)
        out = []
        for _ in range(nd):
            t = self.vres(full); out.append(t)
            dlt = [(x - y) % self.mod for x, y in zip(full, self.teich(t))]
            assert all(x % 2 == 0 for x in dlt)
            full = [x // 2 for x in dlt]
        return out

    def mod4(self, a):
        e, vec = a
        if e == INF:
            return [0] * self.n
        return [((1 << e) * x) % 4 for x in vec] if e >= 0 else None

    def hensel_root(self, poly, approx_bits):
        """poly：整系数（低次在前），在 R_K 里求根 ≡ approx（位掩码）mod 2；要求单根。"""
        def ev(P, xv):
            r = [0] * self.n
            for cf in reversed(P):
                r = self.vadd(self.vmul(r, xv), self.vscal(cf, self.one()))
            return r
        dP = [i * P_ for i, P_ in enumerate(poly)][1:]
        x = self.vlift(approx_bits)
        for _ in range(self.K.bit_length() + 3):
            fx = ev(poly, x); dfx = ev(dP, x)
            x = self.vadd(x, self.vscal(-1, self.vmul(fx, self.vinv_unit(dfx))))
        return x

    def frob_gen(self):
        """算术 Frobenius 在生成元 x 上的像：g 的根 ≡ x² mod 2。"""
        if self.n == 1:
            return None
        return self.hensel_root(self.g, self.F.mul(2, 2))

    def apply_poly_hom(self, vec, ximg):
        """vec 为 x 的多项式系数，x ↦ ximg（环自同态）。"""
        r = [0] * self.n
        for cf in reversed(vec):
            r = self.vadd(self.vmul(r, ximg), self.vscal(cf, self.one()))
        return r

    def frob(self, a):
        if a[0] == INF or self.n == 1:
            return a
        return self.elem(a[0], self.apply_poly_hom(a[1], self.frob_gen()))

    def from_qvec(self, qv, ximg=None):
        """Σ qv[i] θ^i，θ ↦ ximg（默认 x）。qv 为 Fraction 列表。"""
        if ximg is None:
            ximg = self.gen() if self.n > 1 else None
        acc = (INF, [0] * self.n)
        pw_ = (0, self.one())
        X = (0, ximg) if ximg is not None else None
        for i, q in enumerate(qv):
            if i > 0:
                pw_ = self.mul(pw_, X)
            if Fr(q) != 0:
                acc = self.add(acc, self.mul(self.from_rat(q), pw_))
        return acc


import sys
import time
import random
import itertools
from fractions import Fraction as Fr
import sympy as sp
import mpmath as mp

sys.stdout.reconfigure(encoding='utf-8')
T0 = time.time()
LOG = []
TABLE = []
VERDICT = {}


def say(s=""):
    print(s)
    LOG.append(str(s))


def hdr(s):
    say("")
    say("=" * 78)
    say(s)
    say("=" * 78)


def verdict(key, ok, note=""):
    VERDICT[key] = (bool(ok), note)
    say("    [%s] %s %s" % (key, 'PASS' if ok else 'FAIL', note))


# ===========================================================================
# 各环与剩余域的显示约定
# ===========================================================================
K = 96
Rw = Ring2([-1, 3, 0, 1], K=K, name='F8', gname='w')            # ℚ(w)：w³+3w−1，2 惰性，𝔽8
Rp = Ring2([-1, -1, 1], K=K, name='F4', gname='φ')               # ℚ(√5)=ℚ(φ)：φ²−φ−1，2 惰性，𝔽4
R6 = Ring2([1, 0, 0, -3, 0, 0, 1], K=K, name='F64', gname='r')  # ℚ(r0)：x⁶−3x³+1，2 惰性，𝔽64
F8, F4, F64 = Rw.F, Rp.F, R6.F
RB = '̄'  # 上横线


def sh8(t):
    return F8.show(t, 'w' + RB)


def sh4(t):
    return F4.show(t, 'φ' + RB)


# 𝔽64 = 𝔽2(r̄)，r̄ 本原 9 次单位根；子域 𝔽4 = 𝔽2(φ̄)（φ̄ = r̄³），𝔽8 = 𝔽2(w̄)（w̄ = r̄⁴ + r̄⁵）
PHIBAR_64 = F64.pow(2, 3)
WBAR_64 = F64.pow(2, 4) ^ F64.pow(2, 5)


def sh64(t):
    if t in (0, 1):
        return str(t)
    dg = F64.subfield_degree(t)
    if dg == 2:
        k = F64.as_power(t, PHIBAR_64)
        return 'φ%s^%d' % (RB, k) if k != 1 else 'φ' + RB
    if dg == 3:
        k = F64.as_power(t, WBAR_64)
        return 'w%s^%d' % (RB, k) if k != 1 else 'w' + RB
    k = F64.as_power(t, 2)
    if k is not None:
        return 'r%s^%d' % (RB, k) if k != 1 else 'r' + RB
    return F64.show(t, 'r' + RB) + '（∉𝔽4∪𝔽8）'


SHOW = {id(Rw): sh8, id(Rp): sh4, id(R6): sh64}


def vstr(v):
    return '∞(=0)' if v == INF else str(v)


def read(R, a, nd=4):
    """返回 (v, mod2 串, mod4 位串, 全部位) —— 对 v<0 给单位部分。"""
    sh = SHOW.get(id(R), lambda t: str(t))
    v = R.val(a)
    if v == INF:
        return v, '0', '0', []
    if v < 0:
        u = R.mul(a, R.from_rat(Fr(2) ** (-v)))
        dg = R.digits(u, nd)
        return v, '—（v<0；2^%d·α 的剩余 %s）' % (-v, sh(dg[0])), '—', dg
    dg = R.digits(a, max(nd, v + 2))
    m2 = sh(dg[0])
    m4 = sh(dg[1])
    if v >= 2:
        m4 += '（首个非零位 t%d = %s）' % (v, sh(dg[v]))
    return v, m2, m4, dg


def row(level, name, field, R=None, a=None, v=None, m2=None, m4=None):
    if R is not None:
        v_, m2_, m4_, _ = read(R, a)
        v = vstr(v_) if v is None else v
        m2 = m2_ if m2 is None else m2
        m4 = m4_ if m4 is None else m4
    TABLE.append((level, name, field, str(v), m2, m4))


def rat(R, q):
    return R.from_rat(Fr(q))


# ===========================================================================
hdr("§1 第一部分 · 主线程手推五条")
# ===========================================================================
x = sp.symbols('x')
GF2 = sp.GF(2)
fw = sp.Poly(x**3 + 3*x - 1, x)
disc_w = sp.discriminant(fw.as_expr(), x)
fw2 = sp.Poly(x**3 + 3*x - 1, x, modulus=2)
roots_f2 = [r_ for r_ in (0, 1) if (r_**3 + 3*r_ - 1) % 2 == 0]
recip = sp.Poly(sp.expand(x**3 * (fw2.as_expr().subs(x, 1/x))), x, modulus=2)
prod_ = sp.Poly(fw2.as_expr() * recip.as_expr(), x, modulus=2)
phi7 = sp.Poly(sum(x**k for k in range(7)), x, modulus=2)
say("① disc(w³+3w−1) = %s ；mod 2 = %s ；𝔽2 上根 = %s（三次无根 ⟹ 不可约）；disc 奇 ⟹ 2 ∤ [O:ℤ[w]] ⟹ 2 惰性，剩余域 𝔽8" % (
    disc_w, fw2.as_expr(), roots_f2))
say("   倒数多项式 x³·f(1/x) mod 2 = %s ；f·f* mod 2 = %s ；Φ7 mod 2 = %s" % (recip.as_expr(), prod_.as_expr(), phi7.as_expr()))
ok1 = disc_w == -135 and not roots_f2 and recip == sp.Poly(x**3 + x**2 + 1, x, modulus=2) and prod_ == phi7
verdict('①', ok1, "（附：惰性还需 2∤指数，由 disc 奇给出——主线程手推里这一步是隐含的）")

w = (0, Rw.gen())
c_bk = Rw.sub(Rw.mul(rat(Rw, 2), w), rat(Rw, 1))
d_bk = Rw.from_qvec([Fr(19, 49), Fr(-60, 49), Fr(-6, 49)])
v_c13 = Rw.val(Rw.add(c_bk, rat(Rw, Fr(1, 3))))
_, c_m2, _, c_dg = read(Rw, c_bk)
_, d_m2, _, d_dg = read(Rw, d_bk)
say("② c = 2w−1：剩余 %s ；d = (19−60w−6w²)/49：剩余 %s ；v(c + 1/3) = %s（≥1 ⟹ c ≡ −1/3 mod 2；=1 ⟹ ≢ mod 4）" % (c_m2, d_m2, v_c13))
verdict('②', c_dg[0] == 1 and d_dg[0] == 1 and v_c13 == 1)

c1s, c2s, c3s = sp.symbols('c1 c2 c3')
Gam_s = (c1s**2 + 3)*(c2s**2 + 3)*(c3s**2 + 3) - 32*(c1s*c2s*c3s + 1)
Gam2 = sp.Poly(Gam_s, c1s, c2s, c3s, modulus=2)
tgt2 = sp.Poly(((c1s + 1)*(c2s + 1)*(c3s + 1))**2, c1s, c2s, c3s, modulus=2)
say("③ Γ mod 2 = %s ；Π(c_i+1)² mod 2 相等: %s ；Γ(0,0,0) = %s ≡ %s mod 2" % (
    Gam2.as_expr(), Gam2 == tgt2, Gam_s.subs({c1s: 0, c2s: 0, c3s: 0}), Gam_s.subs({c1s: 0, c2s: 0, c3s: 0}) % 2))
verdict('③', Gam2 == tgt2 and Gam_s.subs({c1s: 0, c2s: 0, c3s: 0}) % 2 == 1)


def G_closed_sym(c1, c2, c3):
    dd = 2*(1 + c1*c2*c3)
    return [(c1*(1 + c1**2) + c2*c3*(3 - c1**2))/dd, (c2*(1 + c2**2) + c3*c1*(3 - c2**2))/dd,
            (c3*(1 + c3**2) + c1*c2*(3 - c3**2))/dd]


s5 = sp.sqrt(5)
Gz = [sp.nsimplify(sp.radsimp(g)) for g in G_closed_sym(s5/3, 0, 0)]
Gz_alt = [sp.nsimplify(sp.radsimp(g)) for g in G_closed_sym(0, s5/3, 0)]
sqrt5 = Rp.from_qvec([-1, 2])                    # √5 = 2φ − 1
cz1 = Rp.mul(sqrt5, rat(Rp, Fr(1, 3)))
Gz1 = Rp.mul(sqrt5, rat(Rp, Fr(7, 27)))
_, cz_m2, cz_m4, _ = read(Rp, cz1)
_, gz_m2, gz_m4, _ = read(Rp, Gz1)
say("④ c = (√5/3, 0, 0)：剩余 (%s, 0, 0) ∈ 𝔽2³ ⊂ 𝔽4³；mod 4 位 t1(√5/3) = %s" % (cz_m2, cz_m4))
say("   闭式：c = (√5/3,0,0) ⟹ G = %s ；c = (0,√5/3,0) ⟹ G = %s" % (Gz, Gz_alt))
say("   G 读作 (%s, 0, 0)（t1(7√5/27) = %s）。背景写的「c = (√5/3,0,0)，G = (0, 7√5/27, 0)」是槽位错配：G_i 与 c_i 同槽" % (gz_m2, gz_m4))
say("   （家族脚本 §9 用的是 c = (e2·e3, e3·e1, e1·e2) = (0, √5/3, 0)，故 G = (0, 7√5/27, 0)；两种写法各自自洽，混写一句则错。）")
verdict('④', cz_m2 == '1' and Gz[0] == 7*s5/27 and Gz[1] == 0 and Gz[2] == 0,
        "（坐标读数 PASS；背景中 c 与 G 的槽位搭配不准，见上）")
y_, t_ = sp.symbols('y t')
P_cos = 49*y_**3 - 111*y_**2 + 171*y_ - 45
P_d = 49*t_**3 - 93*t_**2 + 255*t_ + 5
fc2 = sp.factor_list(sp.Poly(P_cos, y_, modulus=2).as_expr(), modulus=2)
fd2 = sp.factor_list(sp.Poly(P_d, t_, modulus=2).as_expr(), modulus=2)
dc = sp.factorint(sp.discriminant(P_cos, y_)); ddd = sp.factorint(sp.discriminant(P_d, t_))
cos2_bk = Rw.div(Rw.add(rat(Rw, 1), Rw.mul(rat(Rw, 2), d_bk)), rat(Rw, 3))


def k_rational_depth(R, a):
    """最大 k 使 a ≡ 有理整数 (mod 2^k)：逐位看 Teichmüller 位是否落在 𝔽2。"""
    dg = R.digits(a, 12)
    k = 0
    for t in dg:
        if t in (0, 1):
            k += 1
        else:
            break
    return k, dg


kc, dgc = k_rational_depth(Rw, cos2_bk)
kd, dgd = k_rational_depth(Rw, d_bk)
kw, _ = k_rational_depth(Rw, w)
say("⑤ cos²θ 多项式 mod 2 = %s ；d 多项式 mod 2 = %s" % (fc2, fd2))
say("   判别式 2-部分：cos²θ 的 2^%d，d 的 2^%d ；同一域里 w 的极小多项式 mod 2 = x³+x+1（不可约，k = %d）" % (dc.get(2, 0), ddd.get(2, 0), kw))
say("   元素读数：Teichmüller 位 cos²θ = %s（k = %d：≡ 有理整数 mod 2^%d，第 %d 位离开 𝔽2）；d = %s（k = %d）" % (
    [sh8(t) for t in dgc[:4]], kc, kc, kc, [sh8(t) for t in dgd[:4]], kd))
say("   [O_2 : ℤ_2[y]] = 2^{3k}（y = a + 2^k u，ū 生成 𝔽8）⟹ disc 的 2-部分 = 2^{6k}：cos²θ 6k = %d，d 6k = %d" % (6*kc, 6*kd))
ok5 = (fc2[1] == [(y_ + 1, 3)] and fd2[1] == [(t_ + 1, 3)] and dc.get(2, 0) == 6*kc and ddd.get(2, 0) == 6*kd)
verdict('⑤', ok5, "（同余 PASS；归因：都不是——是元素的剩余落在素域 𝔽2 ⊂ 𝔽8；2^12 是同一事实的更细读数 k=2，不是原因）")

# ===========================================================================
hdr("§2 BK · 定义域一级")
# ===========================================================================
r = (0, R6.gen())
phi6 = R6.sub(rat(R6, 2), R6.pw(r, 3))                 # φ = 2 − r0³（由 r0³ = φ^{−2} = 2 − φ）
phir = R6.mul(phi6, r)                                  # φ^{1/3} = φ·r0
w6 = R6.sub(phir, R6.inv(phir))                         # w = φ^{1/3} − φ^{−1/3}
c6 = R6.sub(R6.mul(rat(R6, 2), w6), rat(R6, 1))
chk_w = R6.val(R6.add(R6.add(R6.pw(w6, 3), R6.mul(rat(R6, 3), w6)), rat(R6, -1)))
chk_phi = R6.val(R6.sub(R6.sub(R6.mul(phi6, phi6), phi6), rat(R6, 1)))
say("自检：在 ℤ_2[r0] 中 φ = 2 − r0³ 满足 φ²−φ−1（v = %s）；w = φr0 − (φr0)^{−1} 满足 w³+3w−1（v = %s）；w̄ = %s ∈ 𝔽64" % (
    vstr(chk_phi), vstr(chk_w), sh64(R6.vres(w6[1]))))
say("r̄0 的乘法阶 = %d，生成的子域次数 = %d ⟹ r̄0 = 𝔽64 中本原 9 次单位根（Φ9 = x⁶+x³+1 = x⁶−3x³+1 mod 2）" % (F64.order(2), F64.subfield_degree(2)))
_, r_m2, r_m4, r_dg = read(R6, r)
say("r0 的 Teichmüller 位 = %s ⟹ r0 ≡ ζ9（2-进 9 次单位根）mod 4，v(r0 − ζ9) = 2" % [sh64(t) for t in r_dg[:4]])
row('定义域', 'r0 = φ^{−2/3}（内极点模长）', 'ℚ(r0)，x⁶−3x³+1，deg 6；2 惰性 𝔽64', R6, r, m4='0（r0 ≡ ζ9 mod 4；t2 = r̄）')
_, ph_m2, ph_m4, ph_dg = read(Rp, (0, Rp.gen()))
row('定义域', 'φ（√5 = 2φ−1 的来源）', 'ℚ(√5)，2 惰性 𝔽4', Rp, (0, Rp.gen()))
row('定义域', '√5（D 的系数）', 'ℚ(√5)，𝔽4', Rp, sqrt5)
# ζ3 at 𝔓：Teichmüller(r̄³)
zeta = (0, R6.teich(F64.pow(2, 3)))
say("素理想选取：L = ℚ(r0, ζ3)（deg 12）中 2 = 𝔓𝔓′（f = 6），L_𝔓 ≅ ℚ_2(r0)；𝔓 := {ζ̄3 = r̄³ = φ̄}，𝔓′ := {ζ̄3 = r̄⁶}")
say("   ζ3 ↦ Teichmüller(r̄³)：ζ²+ζ+1 的 v = %s" % vstr(R6.val(R6.add(R6.add(R6.mul(zeta, zeta), zeta), rat(R6, 1)))))
row('定义域', 'ζ3（三极点的辐角）', 'ℚ(ζ3)，2 惰性 𝔽4；在 L_𝔓 里 = Teichmüller(r̄³)', R6, zeta, m2='ζ̄3 = φ̄（本原 3 次单位根）', m4='0（ζ3 本身是 Teichmüller 代表元）')
poles = [R6.mul(r, R6.pw(zeta, k)) for k in range(3)] + [R6.neg(R6.div(R6.pw(zeta, k), r)) for k in range(3)]
pres = [R6.vres(p_[1]) for p_ in poles]
pdig = [R6.digits(p_, 3) for p_ in poles]
say("六极点（Kusner 坐标；内 r0ζ^k，外 I(r0ζ^k) = −ζ^k/r0），在 𝔓 处：")
for k in range(6):
    say("   p%d：剩余 %s（阶 %d）；Teichmüller 位 %s" % (k, sh64(pres[k]), F64.order(pres[k]), [sh64(t) for t in pdig[k]]))
mu9 = sorted(F64.pow(2, e) for e in (1, 2, 4, 5, 7, 8))
say("   六个剩余 = 全部本原 9 次单位根：%s" % (sorted(pres) == mu9))
minv = min(R6.val(R6.sub(poles[i], poles[j])) for i in range(6) for j in range(i + 1, 6))
say("   15 对极点差的最小 v = %s（mod 2 六点两两不撞）" % vstr(minv))
row('定义域', '六极点 {r0ζ^k, −ζ^k/r0}（Kusner 坐标）', 'L = ℚ(r0,ζ3) deg 12；2 = 𝔓𝔓′，f = 6', v='0（各点；15 对差 min v = %s）' % vstr(minv),
    m2='{r̄,r̄⁴,r̄⁷ | r̄⁸,r̄²,r̄⁵} = 全部本原 9 次单位根', m4='内三点 t1 = 0；外三点 t1 = t0（来自 I 的 −1）')
row('定义域', 'D(w) = w⁶ + √5 w³ − 1（极点多项式）', 'ℤ[φ][w]', v='系数皆 2-单位',
    m2='w⁶ + w³ + 1 = Φ9（𝔽2 上不可约；𝔽4 上 = (w³−φ̄)(w³−φ̄²)）', m4='√5 ≡ 3+2φ，−1 ≡ 3：mod 4 = w⁶ + (3+2φ)w³ + 3')
# 对径映射 I
conj_zeta_res = F64.pow(2, 6)
say("对径映射 I(z) = −1/z̄：系数 −1 与 +1 差 2，v = 1 ⟹ mod 2 时 I ≡ J：z ↦ 1/z̄（J 有不动圆，I 无），mod 4 才分开")
say("   复共轭：r0 ↦ r0、ζ3 ↦ ζ3²；若共轭保 𝔓，它在 𝔽64 上诱导的自同构固定 r̄ ⟹ 恒等 ⟹ 需 ζ̄3² = ζ̄3；实际 ζ̄3 = %s、ζ̄3² = %s ⟹ 共轭交换 𝔓 ↔ 𝔓′" % (
    sh64(F64.pow(2, 3)), sh64(conj_zeta_res)))
say("   ⟹ I 不是单个剩余域上的映射：它把 𝔓 处读数送到 𝔓′ 处（读数以 Frobenius 共轭出现）")
row('定义域', '对径映射 I(z) = −1/z̄', '系数 ∈ ℤ；复共轭 ∈ Gal(L/ℚ)', v='v(−1−1) = 1',
    m2='I ≡ J: z ↦ 1/z̄（有不动圆）；共轭交换 𝔓↔𝔓′', m4='t1(−1) = 1：I 与 J 在 mod 4 分开')
_, c_m2, c_m4, c_dg = read(Rw, c_bk)
say("端轴余弦 c = 2w − 1：Teichmüller 位 %s ；mod 4 系数（基 1,w,w²）= %s" % ([sh8(t) for t in c_dg], Rw.mod4(c_bk)))
row('定义域', '端轴余弦 c = 2w−1（三轴两两）', 'ℚ(w)，w³+3w−1，deg 3；2 惰性 𝔽8', Rw, c_bk)
for nm, q in [('1 − c = 2(1−w)', Rw.sub(rat(Rw, 1), c_bk)), ('1 + c = 2w', Rw.add(rat(Rw, 1), c_bk))]:
    row('定义域', nm + '（= |e_i ∓ e_j|²/2）', 'ℚ(w)，𝔽8', Rw, q)
csq3 = Rw.add(Rw.mul(c_bk, c_bk), rat(Rw, 3))
onepP = Rw.add(rat(Rw, 1), Rw.pw(c_bk, 3))
say("Γ 的 2-进重量：v(c²+3) = %s（×3），v(1+P) = v(1+c³) = %s ⟹ Σv(c_i²+3) = %d = 5 + v(1+P) = %d" % (
    vstr(Rw.val(csq3)), vstr(Rw.val(onepP)), 3*Rw.val(csq3), 5 + Rw.val(onepP)))
row('定义域', 'c_i² + 3（Γ 左因子，各）', 'ℚ(w)，𝔽8', Rw, csq3)
row('定义域', '1 + c1c2c3 = 1 + c³（Γ 右因子）', 'ℚ(w)，𝔽8', Rw, onepP)
detC = Rw.mul(Rw.mul(Rw.sub(rat(Rw, 1), c_bk), Rw.sub(rat(Rw, 1), c_bk)), Rw.add(rat(Rw, 1), Rw.mul(rat(Rw, 2), c_bk)))
row('定义域', 'det C = (1−c)²(1+2c)（端轴 Gram 行列式）', 'ℚ(w)，𝔽8', Rw, detC)
omc2 = Rw.sub(rat(Rw, 1), Rw.mul(c_bk, c_bk))
row('定义域', 'Π(1−c_i²) = (1−c²)³（Pf 的分母）', 'ℚ(w)，𝔽8', Rw, Rw.pw(omc2, 3))
# K–S σ
s1_6 = R6.div(R6.mul(R6.sub(rat(R6, 1), R6.mul(rat(R6, 2), w6)), R6.sub(rat(R6, 1), R6.mul(r, r))), R6.mul(w6, r))
s2_6 = R6.neg(R6.div(R6.mul(c6, R6.sub(R6.mul(rat(R6, 3), w6), rat(R6, 2))), R6.mul(w6, R6.sub(rat(R6, 1), w6))))
s3_6 = R6.neg(s1_6)
tau_6 = R6.add(R6.mul(s1_6, s1_6), R6.mul(rat(R6, 3), s2_6))
Om_6 = R6.sub(R6.add(R6.mul(tau_6, tau_6), R6.mul(s1_6, s3_6)), rat(R6, 20))
# 数值核对（K–S 规范：一端在 0，另两端 a1 = ρe^{iα}, a2 = ρe^{−iα}，四点积 = 1）
mp.mp.dps = 50
wv = mp.findroot(lambda z: z**3 + 3*z - 1, 0.3)
cv = 2*wv - 1
rv = ((1 + mp.sqrt(5))/2) ** (-mp.mpf(2)/3)
rho = mp.sqrt((1 - cv)/(1 + cv)); al = mp.acos(cv/(1 + cv))/2
a1n = rho*mp.expj(al); a2n = rho*mp.expj(-al)
ends4 = [a1n, -1/mp.conj(a1n), a2n, -1/mp.conj(a2n)]
esym = lambda vv, k: sum(mp.fprod(cb) for cb in itertools.combinations(vv, k))
S1n, S2n, S3n = esym(ends4, 1), -esym(ends4, 2), esym(ends4, 3)
s1_closed = (1 - 2*wv)*(1 - rv**2)/(wv*rv)
s2_closed = -(2*wv - 1)*(3*wv - 2)/(wv*(1 - wv))
say("K–S 规范（端 {0,∞,a1,I(a1),a2,I(a2)}，a1a2·I(a1)I(a2) = 1，c 取 BK）数值：σ1 = %s，σ2 = %s，σ3 = %s，e4 = %s" % (
    mp.nstr(S1n, 20), mp.nstr(S2n, 20), mp.nstr(S3n, 20), mp.nstr(esym(ends4, 4), 5)))
say("   闭式：σ1 = (1−2w)(1−r0²)/(w r0) ∈ ℚ(r0)（= −(c/w)·√((4w−1)/(1−w))，√ 内 = 1/r0 − r0，由 X³+3X = √5 的 Cardano 根）偏差 %s ；"
    "σ2 = −(2w−1)(3w−2)/(w(1−w)) ∈ ℚ(w) 偏差 %s ；σ3 = −σ1 ；τ1 = τ3 = σ1² + 3σ2" % (
        mp.nstr(abs(S1n - s1_closed), 3), mp.nstr(abs(S2n - s2_closed), 3)))
say("   Ω = τ1τ3 + σ1σ3 − 20 在 ℤ_2[r0] 中的 v = %s（精确 0 的 2-进像）" % vstr(R6.val(Om_6)))
row('定义域', 'K–S σ1（BK，K–S 规范）', 'ℚ(r0)，𝔽64', R6, s1_6)
row('定义域', 'K–S σ2 = −e2(四端)', 'ℚ(w)，𝔽8', R6, s2_6)
row('定义域', 'K–S σ3 = −σ̄1 = −σ1', 'ℚ(r0)，𝔽64', R6, s3_6)
row('定义域', 'K–S τ1 = τ3 = σ1² + 3σ2', 'ℚ(w)，𝔽8', R6, tau_6)
tm = R6.sub(tau_6, s1_6); tp = R6.add(tau_6, s1_6)
row('定义域', 'τ1 − σ1 ，τ1 + σ1（Ω = (τ1−σ1)(τ1+σ1) − 20）', 'ℚ(r0)', v='%s，%s' % (vstr(R6.val(tm)), vstr(R6.val(tp))),
    m2='0，0', m4='%s，%s' % (read(R6, tm)[2], read(R6, tp)[2]))
s1r = R6.vres(s1_6[1]); s2r = R6.vres(s2_6[1])
say("   Ω mod 2（多项式）= (σ1²+σ2)(σ3²+σ2) + σ1σ3 ；在 σ3 = −σ1 上 = (σ1² + σ1 + σ2)² ⟹ 剩余关系 σ̄2 = σ̄1 + σ̄1²：%s + %s = %s，σ̄2 = %s" % (
    sh64(s1r), sh64(F64.mul(s1r, s1r)), sh64(s1r ^ F64.mul(s1r, s1r)), sh64(s2r)))
VERDICT['KS_mod2'] = ((s1r ^ F64.mul(s1r, s1r)) == s2r, '')
row('定义域', 'K–S 条件 Ω = τ1τ3 + σ1σ3 − 20 = 0', 'ℤ[σ1,σ2,σ3]', v='v(20) = 2；v(τ1∓σ1) = 1 各',
    m2='(σ1²+σ2)(σ3²+σ2)+σ1σ3；σ3=σ1 时 = (σ1²+σ1+σ2)²', m4='20 ≡ 0：Ω ≡ (σ1²−σ2)(σ3²−σ2)+σ1σ3')
row('定义域', 'Pf(M′) = Γ/Π(1−c_i²)', '有理函数（§9 符号证）', v='Γ(BK) = 0；Π(1−c²) 的 v = %s' % vstr(Rw.val(Rw.pw(omc2, 3))),
    m2='Γ ≡ Π(c_i+1)²；BK 处 0', m4='Γ ≡ Π(c_i²−1) (mod 4)；Γ ≡ Π(c_i²+3) (mod 32)')

# ===========================================================================
hdr("§3 BK · 曲线一级（零曲线 Φ = (−ih1, h2, −ih3)，Kusner 坐标；X = Re Φ）")
# ===========================================================================
sq5_6 = R6.sub(R6.mul(rat(R6, 2), phi6), rat(R6, 1))


def Nvals(z):
    z4 = R6.pw(z, 4)
    N1 = R6.mul(rat(R6, Fr(-3, 2)), R6.mul(z, R6.sub(rat(R6, 1), z4)))
    N2 = R6.mul(rat(R6, Fr(-3, 2)), R6.mul(z, R6.add(rat(R6, 1), z4)))
    N3 = R6.add(rat(R6, 1), R6.pw(z, 6))
    Dp = R6.add(R6.mul(rat(R6, 6), R6.pw(z, 5)), R6.mul(R6.mul(rat(R6, 3), sq5_6), R6.pw(z, 2)))
    return [R6.div(N1, Dp), R6.div(N2, Dp), R6.div(N3, Dp)], Dp


RES = []
for k in range(6):
    a_, Dp = Nvals(poles[k])
    RES.append(a_)
# 实内极点处的闭式核对
a_exact = [R6.div(R6.sub(R6.pw(r, 4), rat(R6, 1)), R6.mul(rat(R6, 6), r)),
           R6.neg(R6.div(R6.add(R6.pw(r, 4), rat(R6, 1)), R6.mul(rat(R6, 6), r))),
           R6.div(r, rat(R6, 3))]
say("实内极点 r0 处 (Res h1, Res h2, Res h3) = ((r0⁴−1)/(6r0), −(r0⁴+1)/(6r0), r0/3)：与 N_i/D′ 之差的 v = %s" % [
    vstr(R6.val(R6.sub(RES[0][i], a_exact[i]))) for i in range(3)])
say("   即 Pythagoras 三元组 (m²−1, −(m²+1), 2m)/(6r0)，m = r0²；D′(r0ζ^k) = ±9(r0ζ^k)²（2-单位）")
dot = lambda a, b: R6.sub(R6.mul(a[1], b[1]), R6.add(R6.mul(a[0], b[0]), R6.mul(a[2], b[2])))   # A·A′ = −a1a1′ + a2a2′ − a3a3′
for k in range(6):
    vs = [R6.val(t) for t in RES[k]]
    sc = [R6.mul(t, rat(R6, 2)) for t in RES[k]]
    rs = [R6.vres(t[1]) if R6.val(t) == 0 else 0 for t in sc]
    say("   p%d：v(Res h_i) = %s ；×2 后剩余 (%s) ；ā1+ā2+ā3 = %s ；A·A 的 v = %s" % (
        k, [vstr(t) for t in vs], ', '.join(sh64(t) for t in rs), sh64(rs[0] ^ rs[1] ^ rs[2]), vstr(R6.val(dot(RES[k], RES[k])))))
row('曲线', '留数 (Res h1,Res h2,Res h3) @ r0', 'ℚ(r0)，𝔽64（A = (−ia1, a2, −ia3) 另含 i：ℚ(i) 分歧）', v='(−1, −1, 0)',
    m2='×2 后 ((r̄⁴+1)/r̄, (r̄⁴+1)/r̄, 0) = (%s, %s, 0)' % tuple(sh64(R6.vres(R6.mul(RES[0][i], rat(R6, 2))[1])) for i in range(2)),
    m4='×2 后 a2−a1 = −2r0³/3，a2+a1 = −2/(3r0)：v 各 1')
row('曲线', '零性 A_k·A_k = 0（a2² = a1² + a3²）', '各 p_k ∈ L', v='精确 0',
    m2='特征 2 中 −a1²+a2²−a3² = (a1+a2+a3)² ⟹ 线性关系 ā1+ā2+ā3 = 0（×2 后；六极点全验）', m4='(a2−a1)(a2+a1) = a3²，v(a3²) = 2 ⟹ v(a2∓a1) = 1 各（Lorentz 型，ℚ 上各向同性，不需 𝔽4）')
SUM = [rat(R6, 0)] * 3
for k in range(6):
    SUM = [R6.add(SUM[i], RES[k][i]) for i in range(3)]
say("Σ_{6 个有限极点} (Res h_i) = %s（v）；= (3/2, −3/2, 0)？差的 v = %s" % (
    [vstr(R6.val(t)) for t in SUM], [vstr(R6.val(R6.sub(SUM[i], rat(R6, q)))) for i, q in enumerate([Fr(3, 2), Fr(-3, 2), 0])]))
say("   ⟹ 「Σ 留数 = 0」对六个有限极点不成立：Σ = −Res_∞(Φ dw) = Φ 在 w=∞ 处对 u = 1/w 的导数，曲面在该点浸入 ⟹ 必 ≠ 0；它自身是零向量 (−3i/2)² + (−3/2)² + 0 = 0")
VERDICT['sum_res_nonzero'] = (all(R6.val(R6.sub(SUM[i], rat(R6, q))) >= K - 8 for i, q in enumerate([Fr(3, 2), Fr(-3, 2), 0])), '')
row('曲线', 'Σ_k 留数（6 个有限极点）', 'ℚ', v='(−1, −1, ∞)', m2='×2 后 (1, 1, 0)：零向量，非 0', m4='×2 后 mod 4 = (3, 1, 0)')
# 主部恒等式
say("Φ′·Φ′ ≡ 0 的主部恒等式（每个 j）：S2_j = Σ_{k≠j} A_j·A_k/(p_j−p_k)² = 0，S3_j = Σ_{k≠j} A_j·A_k/(p_j−p_k)³ = 0")
live = []
for j in range(6):
    t2 = [R6.div(dot(RES[j], RES[k]), R6.pw(R6.sub(poles[j], poles[k]), 2)) for k in range(6) if k != j]
    t3 = [R6.div(dot(RES[j], RES[k]), R6.pw(R6.sub(poles[j], poles[k]), 3)) for k in range(6) if k != j]
    s2 = t2[0]; s3 = t3[0]
    for q in t2[1:]:
        s2 = R6.add(s2, q)
    for q in t3[1:]:
        s3 = R6.add(s3, q)
    v2s = [R6.val(q) for q in t2]; v3s = [R6.val(q) for q in t3]
    m2_ = min(v2s); n2 = sum(1 for q in v2s if q == m2_)
    m3_ = min(v3s); n3 = sum(1 for q in v3s if q == m3_)
    live.append((n2, n3))
    say("   j=%d：S2 项的 v = %s（min %d 处 %d 项）；S3 项 v = %s（min %d 处 %d 项）；和的 v = %s, %s" % (
        j, v2s, m2_, n2, v3s, m3_, n3, vstr(R6.val(s2)), vstr(R6.val(s3))))
row('曲线', '主部恒等式 S2_j = S3_j = 0（自检）', 'L', v='各 j 的 5 项 v 全 = %s；和 = 0' % sorted(set(min(R6.val(R6.div(dot(RES[j], RES[k]), R6.pw(R6.sub(poles[j], poles[k]), e))) for k in range(6) if k != j) for j in range(6) for e in (2, 3))),
    m2='×2 后：每个 j 是 𝔽64 中 5 个非零项之和 = 0 的非平凡线性关系（S2、S3 各一条）', m4='—')
# M 的 mod 2 秩与初等因子
Mloc = [[None if j == k else R6.inv(R6.sub(poles[j], poles[k])) for k in range(6)] for j in range(6)]


def pf_ring(Mm, idx):
    if not idx:
        return (0, R6.one())
    i = idx[0]; tot = (INF, [0] * R6.n)
    for pos, j in enumerate(idx[1:]):
        rest = [k for k in idx[1:] if k != j]
        term = R6.mul(Mm[i][j], pf_ring(Mm, rest))
        tot = R6.add(tot, term if pos % 2 == 0 else R6.neg(term))
    return tot


pfM = pf_ring(Mloc, list(range(6)))
say("M_jk = 1/(p_j − p_k)（家族脚本的 6×6 反对称阵，Kusner 坐标）：全部 30 个非对角元 v = %s；Pf(M) 的 v = %s（精确 0 的像）" % (
    sorted(set(R6.val(Mloc[j][k]) for j in range(6) for k in range(6) if j != k)), vstr(R6.val(pfM))))


def elem_divisors(Mm):
    A_ = [[(INF, [0]*R6.n) if Mm[j][k] is None else Mm[j][k] for k in range(6)] for j in range(6)]
    n = 6; out = []
    rows_, cols_ = list(range(n)), list(range(n))
    for step in range(n):
        best = None
        for i in rows_:
            for j in cols_:
                v_ = R6.val(A_[i][j])
                if v_ != INF and (best is None or v_ < best[0]):
                    best = (v_, i, j)
        if best is None or best[0] > K - 16:
            break
        v_, pi, pj = best
        out.append(v_)
        piv = A_[pi][pj]
        for i in rows_:
            if i == pi:
                continue
            f_ = R6.div(A_[i][pj], piv)
            for j in cols_:
                A_[i][j] = R6.sub(A_[i][j], R6.mul(f_, A_[pi][j]))
        rows_.remove(pi); cols_.remove(pj)
    return out


ed = elem_divisors(Mloc)
say("   M 在 ℤ_2[r0] 上的初等因子赋值 = %s（其余为 0）⟹ rank_𝔽64(M̄) = %d，rank_L(M) = %d" % (ed, sum(1 for e in ed if e == 0), len(ed)))
row('曲线', 'M = (1/(p_j−p_k))（平坦端条件阵）', 'L；Kusner 坐标', v='元素皆 0；初等因子 %s' % ed,
    m2='rank_𝔽64 M̄ = %d = rank_L M ⟹ 核 mod 2 仍 2 维' % sum(1 for e in ed if e == 0), m4='—')

# ===========================================================================
hdr("§4 BK · 曲面一级（整数）")
# ===========================================================================
Rz = Ring2([0, 1], K=K, name='F2', gname='1')
SHOW[id(Rz)] = lambda t: str(t)
for nm, val, note in [('Gauss 映射次数（二重覆盖 S²）', 5, 'Jorge–Meeks：∫K = 2π(χ − Σ(I_j+1))，二重覆盖 χ=2、6 端 ⟹ −20π = −4π·5'),
                      ('全曲率 ∫K dA / π（ℝP²）', -10, '= 2π(1 − 3·2)；单位写明：以 π 计 −10，以 2π 计 −5，以 4π 计 −5/2（v = −1）'),
                      ('端数 n', 3, 'W = 4πn'), ('χ(ℝP²)', 1, '非定向闭曲面')]:
    a_ = Rz.from_rat(val)
    say("   %s = %d（%s）" % (nm, val, note))
    row('曲面', nm, 'ℤ', Rz, a_)

# ===========================================================================
hdr("§5 BK · 空间一级（三重点）")
# ===========================================================================
_, d_m2, d_m4, d_dg = read(Rw, d_bk)
Fc = Rw.frob(c_bk)
say("d = G_ij：Teichmüller 位 %s；mod 4 系数 %s；t1(d) = t1(c)² ：%s" % ([sh8(t) for t in d_dg], Rw.mod4(d_bk), F8.mul(c_dg[1], c_dg[1]) == d_dg[1]))
say("   Frob（ℚ_2(w)/ℚ_2 的算术 Frobenius，Frob(w) ≡ w² mod 2）：v(d − Frob c) = %s ；v(d − c) = %s" % (
    vstr(Rw.val(Rw.sub(d_bk, Fc))), vstr(Rw.val(Rw.sub(d_bk, c_bk)))))
row('空间', 'd = G_ij = n_i·n_j（三对相同）', 'ℚ(w)，𝔽8', Rw, d_bk)
row('空间', 'd − Frob(c)', 'ℚ_2(w)（Frob 只在 2-进上存在）', Rw, Rw.sub(d_bk, Fc))
omd = Rw.sub(rat(Rw, 1), d_bk)
row('空间', 'G = (1−d)I + dJ（矩阵）', 'ℚ(w)', v='1−d 的 v = %s' % vstr(Rw.val(omd)),
    m2='J（全 1，rank_𝔽2 = 1）= C mod 2', m4='G ≡ J + 2·[%s]·(I − J)' % read(Rw, omd)[2])
detG = Rw.mul(Rw.mul(omd, omd), Rw.add(rat(Rw, 1), Rw.mul(rat(Rw, 2), d_bk)))
row('空间', 'det G = (1−d)²(1+2d)', 'ℚ(w)，𝔽8', Rw, detG)
row('空间', 'cos²θ = (1+2d)/3（法向对 C3 轴）', 'ℚ(w)，𝔽8', Rw, cos2_bk, m4='0（t2 = %s ≠ 0：≡ 有理整数 mod 4 不 mod 8）' % sh8(read(Rw, cos2_bk)[3][2]))
t2c = d_dg  # placeholder
_, _, _, cdg = read(Rw, cos2_bk)
u_bar = cdg[2]
tr = u_bar ^ F8.mul(u_bar, u_bar) ^ F8.pow(u_bar, 4)
say("cos θ = √(cos²θ)：cos²θ = 1 + 4u，ū = t2 = %s；√ = 1 + 2x 要 x² + x = ū，Tr_{𝔽8/𝔽2}(ū) = %d ⟹ %s" % (
    sh8(u_bar), tr, '𝔽8 内无解 ⟹ cos θ 生成非分歧二次扩张，剩余域 𝔽64' if tr == 1 else '𝔽8 内有解'))
row('空间', 'cos θ = √(cos²θ)', 'ℚ(w, cos θ) deg 6，2 不分歧，𝔽64', v='0', m2='1', m4='x̄，x̄² + x̄ = %s（𝔽64∖𝔽8）' % sh8(u_bar))
for nm, val in [('W/4π', 3), ('三重点个数 T', 1), ('三重点处叶数', 3)]:
    row('空间', nm, 'ℤ', Rz, Rz.from_rat(val))
row('空间', 'Banchoff：T ≡ χ (mod 2)', 'ℤ', v='—', m2='1 ≡ 1', m4='T = 1，χ = 1：mod 4 也相等（非定理内容）')

# ===========================================================================
hdr("§6 Z2×Z2 成员 c = (√5/3, 0, 0)（同表）")
# ===========================================================================
TABLE_Z = []


def rowz(level, name, field, R=None, a=None, v=None, m2=None, m4=None):
    if R is not None:
        v_, m2_, m4_, _ = read(R, a)
        v = vstr(v_) if v is None else v
        m2 = m2_ if m2 is None else m2
        m4 = m4_ if m4 is None else m4
    TABLE_Z.append((level, name, field, str(v), m2, m4))


phi = (0, Rp.gen())
rowz('定义域', '端轴余弦 c1 = √5/3（c2 = c3 = 0 精确）', 'ℚ(√5)，𝔽4', Rp, cz1)
say("c1 = √5/3：Teichmüller 位 %s" % [sh4(t) for t in read(Rp, cz1)[3]])
for nm, q in [('1 − c1', Rp.sub(rat(Rp, 1), cz1)), ('1 + c1', Rp.add(rat(Rp, 1), cz1))]:
    rowz('定义域', nm, 'ℚ(√5)，𝔽4', Rp, q)
rowz('定义域', '1 ∓ c2，1 ∓ c3（正交对）', 'ℚ', v='0', m2='1', m4='0（1∓0 = 1）')
cz_sq3 = Rp.add(Rp.mul(cz1, cz1), rat(Rp, 3))
say("Γ 重量：v(c1²+3) = v(32/9) = %s，v(c2²+3) = v(c3²+3) = v(3) = 0，v(1+P) = v(1) = 0 ⟹ Σ = %s = 5 + 0" % (vstr(Rp.val(cz_sq3)), vstr(Rp.val(cz_sq3))))
rowz('定义域', 'c1² + 3 = 32/9（c2²+3 = c3²+3 = 3）', 'ℚ', Rp, cz_sq3)
rowz('定义域', '1 + c1c2c3 = 1', 'ℚ', v='0', m2='1', m4='0')
rowz('定义域', 'det C = 1 − c1² = 4/9', 'ℚ', Rp, Rp.sub(rat(Rp, 1), Rp.mul(cz1, cz1)))
rowz('定义域', 'Π(1−c_i²) = 4/9', 'ℚ', Rp, Rp.from_rat(Fr(4, 9)))
rowz('定义域', 'K–S σ1 = σ3 = 0（e2 置于 0）', 'ℚ', v='∞', m2='0', m4='0')
sz2 = Rp.mul(sqrt5, rat(Rp, Fr(2, 3)))
rowz('定义域', 'K–S σ2 = 2√5/3', 'ℚ(√5)，𝔽4', Rp, sz2)
tz = Rp.mul(sqrt5, rat(Rp, 2))
rowz('定义域', 'K–S τ1 = τ3 = 2√5（τ1² = 20）', 'ℚ(√5)，𝔽4', Rp, tz)
rowz('定义域', 'τ1 ∓ σ1', 'ℚ(√5)', v='1，1', m2='0，0', m4='%s，%s' % (read(Rp, tz)[2], read(Rp, tz)[2]))
rowz('定义域', '六极点（K–S 对称标架）{0,∞,±a,±ā}，a = (φ+i/φ)/√3', 'ℚ(√5,√3,i) deg 8；2 分歧（i）', v='a 单位；±a,±ā 四点两两差 v = 1',
     m2='六点 mod 𝔓 只剩三点 {0, ∞, 1}（a² = (√5+2i)/3 ≡ 1）', m4='四点在 mod 4 分开')
say("Z2×Z2 极点（K–S 规范 = 其对称标架）：a² = (√5+2i)/3 数值核 %s；a − (−a) = 2a，a − ā = 2i·sinβ，a + ā = 2cosβ，cosβ = φ/√3、sinβ = 1/(φ√3) 皆 2-单位 ⟹ 四点两两差 v = 1" % (
    mp.nstr(abs(((1 + mp.sqrt(5))/2 + 1j*2/(1 + mp.sqrt(5)))**2/3 - (mp.sqrt(5) + 2j)/3), 3)))
rowz('曲线', '留数向量 / 主部恒等式 / M mod 2', '—', v='未取到精确形式', m2='K–S 标架下 M 的元有 v = −1（四点相撞）⟹ M 不 2-整，不约化', m4='—')
for nm, val in [('Gauss 映射次数（二重覆盖）', 5), ('全曲率 /π（ℝP²）', -10), ('端数 n', 3), ('χ', 1)]:
    rowz('曲面', nm, 'ℤ', Rz, Rz.from_rat(val))
rowz('空间', 'G1 = n2·n3 = 7√5/27（G2 = G3 = 0 精确）', 'ℚ(√5)，𝔽4', Rp, Gz1)
say("G1 = 7√5/27：Teichmüller 位 %s ；t1(G1) = t1(c1)² ? %s" % ([sh4(t) for t in read(Rp, Gz1)[3]],
                                                       F4.mul(read(Rp, cz1)[3][1], read(Rp, cz1)[3][1]) == read(Rp, Gz1)[3][1]))
Fcz = Rp.frob(cz1)
say("   Frob(√5) = −√5（ℚ_2(√5)/ℚ_2 的 Frobenius = 共轭）：v(G1 − c1) = %s ；v(G1 − Frob c1) = v(16√5/27) = %s" % (
    vstr(Rp.val(Rp.sub(Gz1, cz1))), vstr(Rp.val(Rp.sub(Gz1, Fcz)))))
rowz('空间', 'G1 − Frob(c1) = 16√5/27', 'ℚ(√5)', Rp, Rp.sub(Gz1, Fcz))
rowz('空间', 'G 矩阵', 'ℚ(√5)', v='—', m2='[[1,0,0],[0,1,1],[0,1,1]]（rank_𝔽2 = 2）= C mod 2', m4='G − C 只在 (2,3)(3,2) 位 = G1 − c1，v = 1')
detGz = Rp.sub(rat(Rp, 1), Rp.mul(Gz1, Gz1))
rowz('空间', 'det G = 1 − G1² = (22/27)²', 'ℚ', Rp, detGz)
for nm, val in [('W/4π', 3), ('三重点个数 T', 1), ('三重点处叶数', 3)]:
    rowz('空间', nm, 'ℤ', Rz, Rz.from_rat(val))

# ===========================================================================
hdr("§7 参照构型（不在 Γ 上的只有形式读数）")
# ===========================================================================
TABLE_R = []
Rq = Rz


def qread(q):
    q = Fr(q)
    if q == 0:
        return '∞', '0', '0'
    v_, m2_, m4_, _ = read(Rq, Rq.from_rat(q))
    return vstr(v_), m2_, m4_


refs = [('正四面体 c = (−1/3)³', [Fr(-1, 3)]*3), ('角点 M0 c = (1,1,1)', [Fr(1)]*3), ('正交 c = (0,0,0)', [Fr(0)]*3)]
for nm, cc in refs:
    P_ = cc[0]*cc[1]*cc[2]
    Gm = (cc[0]**2 + 3)*(cc[1]**2 + 3)*(cc[2]**2 + 3) - 32*(P_ + 1)
    dd = 2*(1 + P_)
    G1 = (cc[0]*(1 + cc[0]**2) + cc[1]*cc[2]*(3 - cc[0]**2))/dd
    pi_ = (1 - cc[0]**2)*(1 - cc[1]**2)*(1 - cc[2]**2)
    say("%s：Γ = %s（v = %s）；P = %s；形式闭式 G_i = %s；Π(1−c²) = %s" % (nm, Gm, vstr(v2q(Gm)), P_, G1, pi_))
    for qn, q in [('c_i', cc[0]), ('P = c1c2c3', P_), ('Γ(c)', Gm), ('形式 G_i（闭式代入）', G1)]:
        v_, m2_, m4_ = qread(q)
        TABLE_R.append((nm, qn, 'ℚ', v_, m2_, m4_))
v_tp, _, _ = qread(Fr(-1, 27) - 1)
say("正四面体 vs 角点：c 差 −4/3（v = 2，mod 8 才分开）；P 差 −1/27 − 1 = −28/27（v = %s）；带号 S4 像 (−1/3,1/3,1/3) vs (1,−1,−1) 亦同" % v_tp)
say("BK 的 S4 不变量：P = c³ ≡ %s mod 4（t1 = %s ∉ 𝔽2）；四面体 P ≡ 1，角点 P = 1（t1 ∈ 𝔽2）" % (Rw.mod4(Rw.pw(c_bk, 3)), sh8(read(Rw, Rw.pw(c_bk, 3))[3][1])))

# ===========================================================================
hdr("§8 证伪臂 X1–X3 · 随机 Γ 实点（c2, c3 ∈ ℚ 奇分母，c1 ∈ ℚ(√Δ)）")
# ===========================================================================


class QF:
    """ℚ(√D) 的元 a + b√D（D 无平方因子；D = 1 时为 ℚ）。"""

    def __init__(self, D, a, b=0):
        self.D = D; self.a = Fr(a); self.b = Fr(b) if D != 1 else Fr(0)
        if D == 1:
            self.a += Fr(b)

    def __add__(s, o):
        o = o if isinstance(o, QF) else QF(s.D, o)
        return QF(s.D, s.a + o.a, s.b + o.b)
    __radd__ = __add__

    def __neg__(s):
        return QF(s.D, -s.a, -s.b)

    def __sub__(s, o):
        return s + (-(o if isinstance(o, QF) else QF(s.D, o)))

    def __rsub__(s, o):
        return QF(s.D, o) - s

    def __mul__(s, o):
        o = o if isinstance(o, QF) else QF(s.D, o)
        return QF(s.D, s.a*o.a + s.D*s.b*o.b, s.a*o.b + s.b*o.a)
    __rmul__ = __mul__

    def conj(s):
        return QF(s.D, s.a, -s.b)

    def inv(s):
        n = s.a*s.a - s.D*s.b*s.b
        return QF(s.D, s.a/n, -s.b/n)

    def __truediv__(s, o):
        o = o if isinstance(o, QF) else QF(s.D, o)
        return s*o.inv()

    def is_zero(s):
        return s.a == 0 and s.b == 0


def sqfree(n):
    sgn = -1 if n < 0 else 1
    n = abs(n)
    f = sp.factorint(n)
    core = 1; sq = 1
    for p_, e in f.items():
        core *= p_ ** (e % 2); sq *= p_ ** (e // 2)
    return sgn*core, sq


def places(D):
    """返回 [(环, θ 像, Frob 是否非平凡)]；θ = (1+√D)/2（D≠1）。分歧返回 None。"""
    if D == 1:
        return [(Ring2([0, 1], K=K, name='F2'), None, False, 'ℚ')]
    m = D % 8
    if m == 5:
        R = Ring2([(1 - D)//4, -1, 1], K=K, name='F4'); SHOW[id(R)] = sh4
        return [(R, None, True, '惰性 𝔽4')]
    if m == 1:
        out = []
        for b0 in (0, 1):
            R = Ring2([0, 1], K=K, name='F2')
            th = R.hensel_root([(1 - D)//4, -1, 1], b0)
            out.append((R, th, False, '分裂 𝔽2（θ≡%d）' % b0))
        return out
    return None


def to_ring(R, th, q):
    """q = a + b√D = (a − b) + 2bθ。"""
    if q.D == 1:
        return R.from_rat(q.a)
    vec = [q.a - q.b, 2*q.b]
    if th is None:
        return R.from_qvec(vec)
    return R.from_qvec(vec, ximg=th)


stats = dict(pairs=0, real=0, ramified=0, nonint=0, used=0)
X1a_fail = []; X1b_fail = []; X2_fail = []; X3_vals = {}
vGF = {}; pat_count = {}; R3_bad = []; v1P_dist = {}
CAT = {}          # (素位类型, 排序 c̄, v(1+P)) -> [槽数, v(G−c)≥1 槽数, v(G−Frob c)≥2 槽数, v(G)<0 槽数]
split_v1P = {}
dens = [1, 3, 5, 7, 9, 11, 13, 15]
vals_q = sorted(set(Fr(n, q) for q in dens for n in range(-q + 1, q)))
for c2q in vals_q:
    for c3q in vals_q:
        stats['pairs'] += 1
        Kq = (c2q**2 + 3)*(c3q**2 + 3)
        Dq = (32*c2q*c3q)**2 - 4*Kq*(3*Kq - 32)
        if Dq <= 0:
            continue
        core, sqp = sqfree(Dq.numerator*Dq.denominator)
        root = Fr(sqp, Dq.denominator)            # √Δ = root·√core
        for sgn in (1, -1):
            c1 = QF(core, 32*c2q*c3q/(2*Kq), sgn*root/(2*Kq))
            c1f = float(c1.a) + float(c1.b)*abs(core)**0.5
            if abs(c1f) >= 1:
                continue
            stats['real'] += 1
            pl = places(core)
            if pl is None:
                stats['ramified'] += 1
                continue
            cs = [c1, QF(core, c2q), QF(core, c3q)]
            P_ = cs[0]*cs[1]*cs[2]
            gam = (cs[0]*cs[0] + 3)*(cs[1]*cs[1] + 3)*(cs[2]*cs[2] + 3) - 32*(P_ + 1)
            assert gam.is_zero(), 'not on Gamma'
            Gs = [(cs[i]*(1 + cs[i]*cs[i]) + cs[(i+1) % 3]*cs[(i+2) % 3]*(3 - cs[i]*cs[i]))/(2*(1 + P_)) for i in range(3)]
            detG_ = 1 - (Gs[0]*Gs[0] + Gs[1]*Gs[1] + Gs[2]*Gs[2]) + 2*Gs[0]*Gs[1]*Gs[2]
            for (R, th, frob_nt, kind) in pl:
                rc = [to_ring(R, th, ci) for ci in cs]
                if min(R.val(t) for t in rc) < 0:
                    stats['nonint'] += 1
                    continue
                stats['used'] += 1
                pat = tuple(R.vres(t[1]) if R.val(t) == 0 else 0 for t in rc)
                kind0 = kind.split('（')[0]
                key = (kind0, tuple(sorted(pat)))
                pat_count[key] = pat_count.get(key, 0) + 1
                sv = sum(R.val(to_ring(R, th, ci*ci + 3)) for ci in cs)
                v1P = R.val(to_ring(R, th, P_ + 1))
                if sv != 5 + v1P:
                    R3_bad.append((kind, c2q, c3q, sgn))
                v1P_dist[v1P] = v1P_dist.get(v1P, 0) + 1
                ck = (kind0, tuple(sorted(pat)), v1P)
                cat = CAT.setdefault(ck, [0, 0, 0, 0])
                for i in range(3):
                    dGc = Gs[i] - cs[i]
                    dGF = Gs[i] - (cs[i].conj() if frob_nt else cs[i])
                    vG = R.val(to_ring(R, th, Gs[i]))
                    v1 = INF if dGc.is_zero() else R.val(to_ring(R, th, dGc))
                    v2_ = INF if dGF.is_zero() else R.val(to_ring(R, th, dGF))
                    vGF[v2_] = vGF.get(v2_, 0) + 1
                    cat[0] += 1; cat[1] += v1 >= 1; cat[2] += v2_ >= 2; cat[3] += vG < 0
                    if v1 < 1:
                        X1a_fail.append((kind, str(c2q), str(c3q), sgn, i, v1, vG))
                    if v2_ < 2:
                        X1b_fail.append((kind, str(c2q), str(c3q), sgn, i, v2_, vG))
                if '分裂' in kind or kind == 'ℚ':
                    split_v1P[v1P] = split_v1P.get(v1P, 0) + 1
                    if any(t != 1 for t in pat):
                        X2_fail.append((kind, str(c2q), str(c3q), sgn, pat))
                vd = INF if detG_.is_zero() else R.val(to_ring(R, th, detG_))
                X3_vals[vd] = X3_vals.get(vd, 0) + 1
say("(c2,c3) 对（分母 ∈ {1,…,15} 奇，全枚举）%(pairs)d；实且 |c1|<1 的点 %(real)d；ℚ(√Δ) 在 2 处分歧（跳过）%(ramified)d；c 非 2-整（跳过）%(nonint)d；入测（点×素位）%(used)d" % stats)
say("剩余模式（素位类型, 排序后的 c̄）计数：")
for k_, n_ in sorted(pat_count.items(), key=lambda t: -t[1]):
    say("   %s %s : %d" % (k_[0], k_[1], n_))
say("v(G_i − Frob c_i) 分布（槽计）：%s" % dict(sorted(vGF.items(), key=lambda t: (t[0] == INF, t[0]))))
say("按 (素位类型, c̄ 模式, v(1+P)) 分类：[槽数, G≡c mod 2 的槽, G≡Frob c mod 4 的槽, G 非 2-整的槽]")
for k_, cnt in sorted(CAT.items(), key=lambda t: (t[0][0], t[0][1], t[0][2])):
    say("   %s c̄=%s v(1+P)=%s : %s" % (k_[0], k_[1], vstr(k_[2]), cnt))
verdict('X1a', not X1a_fail, "G ≡ c (mod 2)：反例 %d 槽，首例 %s" % (len(X1a_fail), X1a_fail[:2]))
verdict('X1b', not X1b_fail, "G ≡ Frob(c) (mod 4)：反例 %d 槽，首例 %s" % (len(X1b_fail), X1b_fail[:2]))
sub_ok = all(cnt[1] == cnt[0] and cnt[2] == cnt[0] for k_, cnt in CAT.items() if k_[1] == (1, 1, 1) and k_[2] == 1)
sub_n = sum(cnt[0] for k_, cnt in CAT.items() if k_[1] == (1, 1, 1) and k_[2] == 1)
verdict('X1c(事后)', sub_ok and sub_n > 0, "子轨迹 c̄=(1,1,1) 且 v(1+P)=1 上 G≡c (mod 2) 与 G≡Frob(c) (mod 4) 全成立（%d 槽；手推见报告；非预注册）" % sub_n)
verdict('X2', not X2_fail and set(split_v1P) <= {1}, "剩余 𝔽2 ⟹ c̄ = (1,1,1) 且 v(1+P)=1：分裂点 %d 个，反例 %d %s；v(1+P) 分布 %s" % (
    sum(split_v1P.values()), len(X2_fail), X2_fail[:2], split_v1P))
verdict('R3', not R3_bad, "Σv(c_i²+3) = 5 + v(1+P)（Γ 的直接推论，自检）：反例 %d；v(1+P) 分布 %s" % (len(R3_bad), dict(sorted(v1P_dist.items()))))
verdict('X3', set(X3_vals) == {2}, "v(det G) 分布 %s（预注册预期此格 FAIL）" % dict(sorted(X3_vals.items(), key=lambda t: (t[0] == INF, t[0]))))

# ===========================================================================
hdr("§9 第三部分 · 符号证明（旋量规范 s1=(1,0)→p1=0, s2 ↔ p2=A, s3 ↔ p3=Bω，ω̄ = 1/ω）")
# ===========================================================================
A_, B_, om = sp.symbols('A B omega')
pp = [sp.Integer(0), A_, B_*om]
ppc = [sp.Integer(0), A_, B_/om]
SP = [(pp[k], sp.Integer(1)) for k in range(3)] + [(sp.Integer(-1), ppc[k]) for k in range(3)]
brk = lambda a, b: a[0]*b[1] - b[0]*a[1]
MS = [[(0 if j == k else 1/brk(SP[j], SP[k])) for k in range(6)] for j in range(6)]


def pf_sym(idx):
    if not idx:
        return sp.Integer(1)
    i = idx[0]; tot = 0
    for pos, j in enumerate(idx[1:]):
        rest = [k for k in idx[1:] if k != j]
        tot += (-1)**pos*MS[i][j]*pf_sym(rest)
    return tot


C3 = (1 - A_**2)/(1 + A_**2); C2 = (1 - B_**2)/(1 + B_**2)
C1 = (2*A_*B_*(om + 1/om) + (A_**2 - 1)*(B_**2 - 1))/((1 + A_**2)*(1 + B_**2))
GamS = (C1**2 + 3)*(C2**2 + 3)*(C3**2 + 3) - 32*(C1*C2*C3 + 1)
PFn = pf_sym(list(range(6)))*(1 + A_**2)*(1 + B_**2)        # 归一化旋量：Pf 乘 Π|s_j|²
resid = sp.cancel(sp.together(PFn*(1 - C1**2)*(1 - C2**2)*(1 - C3**2) - GamS))
say("Pf(M′)·Π(1−c_i²) − Γ(c) 化简为：%s ⟹ 恒等式 Pf(M′) = Γ/Π(1−c_i²) 对一切构型成立（有理函数恒等）" % resid)
verdict('Pf_symbolic', resid == 0)
Fnum = sp.Poly(sp.expand(sp.fraction(sp.cancel(sp.together(GamS)))[0]), om)
fl = sp.factor_list(Fnum.as_expr())
say("Γ 分子 F(A,B,ω)：ω 次数 %d；ℚ 上不可约因子 %d 个（%s）" % (Fnum.degree(), len(fl[1]), [(sp.degree(f_, om), sp.degree(f_, A_), sp.degree(f_, B_), e) for f_, e in fl[1]]))


def pf4(rws):
    a, b, c, d = rws
    return MS[a][b]*MS[c][d] - MS[a][c]*MS[b][d] + MS[a][d]*MS[b][c]


uK = []
for k in range(6):
    if k == 0:
        uK.append(sp.Integer(0)); continue
    rest = [m for m in range(6) if m not in (0, k)]
    uK.append(sp.cancel(sp.together((-1)**(k + 1)*pf4(rest))))
uKc = [sp.cancel(t.subs(om, 1/om)) for t in uK]
# 核向量性质：M′u = Pf·e_0（离 Γ 时）——检查 M′u 的分量 1..5 恒 0、分量 0 = ±Pf
Mu = [sp.cancel(sp.together(sum(MS[i][k]*uK[k] for k in range(6)))) for i in range(6)]
PFraw = sp.cancel(pf_sym(list(range(6))))
say("子 Pfaffian 向量 u（j = 0）：M′u 的分量 1..5 = %s；分量 0 / Pf = %s" % ([t for t in Mu[1:]], sp.cancel(Mu[0]/PFraw)))
P3 = C1*C2*C3
proof_ok = True
for i, (jj, kk) in enumerate([(1, 2), (2, 0), (0, 1)]):
    num = (uK[kk]*uKc[jj + 3] - uK[jj]*uKc[kk + 3])*(uKc[kk]*uK[jj + 3] - uKc[jj]*uK[kk + 3])
    den = (uK[jj]*uKc[jj] + uK[jj + 3]*uKc[jj + 3])*(uK[kk]*uKc[kk] + uK[kk + 3]*uKc[kk + 3])
    ci, cj, ck = [C1, C2, C3][i], [C1, C2, C3][(i + 1) % 3], [C1, C2, C3][(i + 2) % 3]
    Ni = ci*(1 + ci**2) + cj*ck*(3 - ci**2)
    En = sp.Poly(sp.expand(sp.fraction(sp.cancel(sp.together((den - 2*num)*2*(1 + P3) - Ni*den)))[0]), om)
    Dn = sp.Poly(sp.expand(sp.fraction(sp.cancel(sp.together(den)))[0]), om)
    rE = sp.prem(En, Fnum); rD = sp.prem(Dn, Fnum)
    ok_i = rE.is_zero and not rD.is_zero
    proof_ok = proof_ok and ok_i
    say("G_%d：[G_i^旋量·2(1+P) − N_i] 的分子对 F 伪余式 = 0：%s；分母 (|u_j|²+|u_j+3|²)(…) 对 F 伪余式 ≠ 0：%s" % (i + 1, rE.is_zero, not rD.is_zero))
say("⟹ 在 Γ 上 G_i^旋量 = N_i/(2(1+P))（F 不可约且不整除首项系数 ⟹ F | 分子）")
say("   G_i^旋量 := 1 − 2|u_k ū_{j+3} − u_j ū_{k+3}|² / ((|u_j|²+|u_{j+3}|²)(|u_k|²+|u_{k+3}|²))，u ∈ ker M′；"
    "由 v′_k = i·ū′_{k+3}（家族脚本 τ 在旋量规范下的形式）与零向量 A ∝ (1−g², i(1+g²), 2g) 的 Gauss 像 g_k = v′_k/u′_k 得到")
verdict('G_symbolic', proof_ok, "（前提：旋量表示 + Weierstrass–Gauss 对应；与家族脚本 Re A×Im A 法向在 3 个随机 Γ 点 40 位数值一致，见 scratch explore_p3b）")
# 数值复核：本 §9 的旋量公式与闭式在一个 Γ 点上
mp.mp.dps = 40
Av, Bv = mp.mpf('0.7'), mp.mpf('1.3')
c3v, c2v = (1 - Av**2)/(1 + Av**2), (1 - Bv**2)/(1 + Bv**2)
Kv = (c2v**2 + 3)*(c3v**2 + 3)
c1v = (32*c2v*c3v + mp.sqrt((32*c2v*c3v)**2 - 4*Kv*(3*Kv - 32)))/(2*Kv)
cosphi = (c1v*(1 + Av**2)*(1 + Bv**2) - (Av**2 - 1)*(Bv**2 - 1))/(4*Av*Bv)
omv = mp.expj(mp.acos(cosphi))
subs_ = {A_: sp.Float(str(Av), 40), B_: sp.Float(str(Bv), 40), om: sp.Float(str(mp.re(omv)), 40) + sp.I*sp.Float(str(mp.im(omv)), 40)}
uu = [complex(sp.N(t.subs(subs_), 30)) for t in uK]
uuc = [complex(sp.N(t.subs(subs_), 30)) for t in uKc]
say("数值复核点 (A,B) = (0.7,1.3)：ū 的符号表达 = conj(u) 偏差 %.1e" % max(abs(a.conjugate() - b) for a, b in zip(uu, uuc)))

# ===========================================================================
hdr("§10 (a)–(d) 自动判读")
# ===========================================================================
say("(a) BK 链上的 mod 2 读数：c̄ = d̄ = 1，σ̄2 = %s，σ̄1 = %s，r̄0 = 本原 9 次单位根，六极点 = μ9 本原，cos²θ ≡ 1" % (sh64(s2r), sh64(s1r)))
say("    关系（两成员）：G ≡ C (mod 2)；G ≡ Frob(c) (mod 4)，实测 v(G−Frob c) = %s（BK）、%s（Z2×Z2）；"
    "Ω mod 2 = (σ1²+σ1+σ2)² ⟹ σ̄2 = σ̄1 + σ̄1²（%s）；零性 ⟹ ā1+ā2+ā3 = 0" % (
        vstr(Rw.val(Rw.sub(d_bk, Fc))), vstr(Rp.val(Rp.sub(Gz1, Fcz))), 'PASS' if VERDICT['KS_mod2'][0] else 'FAIL'))
say("    族内：G ≡ C (mod 2) 不是 Γ 上的同余（X1a %s）；只在子轨迹 c̄=(1,1,1) 且 v(1+P)=1 上成立并升为 G ≡ Frob(c) (mod 4)（X1c %s）；"
    "剩余域次数为奇（无 𝔽4）的 2-整点必落在该子轨迹（X2 %s，手推）——BK 是其例" % (
        'PASS' if VERDICT['X1a'][0] else 'FAIL', 'PASS' if VERDICT['X1c(事后)'][0] else 'FAIL', 'PASS' if VERDICT['X2'][0] else 'FAIL'))
Nn = [c1s*(1 + c1s**2) + c2s*c3s*(3 - c1s**2)]
N1_2 = sp.Poly(Nn[0], c1s, c2s, c3s, modulus=2)
tgtN = sp.Poly((1 + c1s)**2*(c1s + c2s*c3s), c1s, c2s, c3s, modulus=2)
onc1 = [sp.Poly(sp.expand(t.subs(c1s, 1)), c2s, c3s, modulus=2).as_expr() for t in
        [Nn[0], c2s*(1 + c2s**2) + c3s*c1s*(3 - c2s**2), c3s*(1 + c3s**2) + c1s*c2s*(3 - c3s**2)]]
say("    N_1 mod 2 = (1+c1)²(c1 + c2c3)：%s；Γ mod 2 = ∪_i {c_i = 1}（二重）；在分支 c1 = 1 上 (N1, N2, N3) mod 2 = %s ⟹ 不恒为 0" % (
    N1_2 == tgtN, onc1))
say("    且 G 的剩余不由 N mod 2 决定：G = N/(2(1+P))，BK 处 v(2(1+P)) = 2，故要 N mod 8")
VERDICT['N_mod2_identity'] = (N1_2 == tgtN, '')
say("(b) 分离级（BK vs 参照）：定义域级 c 与 S4 不变量 P：mod 2 只分开正交；mod 4 分开四面体、角点（BK 的 t1 ∉ 𝔽2）；四面体 vs 角点 mod 8")
say("    空间级形式 G：四面体 −1/39 ≡ 1 (mod 4)，角点 1，正交 0；BK d ≡ 3+2w² ⟹ 同样 mod 4 才分开")
say("(c) 整数层（全族同）：deg g = 2n−1 = 5，∫K/π = 2(χ−2n) = −10，W/4π = n = 3，T = 1 ≡ χ (mod 2)（Banchoff）。")
say("    2-进读数里族内恒定的只有 Γ 的推论 Σv(c_i²+3) = 5 + v(1+P)（R3 %s）；其中 5 = v(32) 与 deg g = 5 数值相同、无推导连接（撞脸候选，不焊）；"
    "v(1+P) 在 BK 为 1、在 Z2×Z2 为 0 ⟹ 与 T = 1 不对应；v(det G) 族内不恒定（X3）。⟹ 未找到与 (3,3,1,1) 的等式或同余" % (
        'PASS' if VERDICT['R3'][0] else 'FAIL'))
say("(d) BK vs Z2×Z2：定义域级 mod 2 已不同（c̄ = (1,1,1) vs (1,0,0)；剩余域 𝔽8 vs 𝔽4；v(1+P) 1 vs 0）；曲面级整数全同；空间级 mod 2 不同（G̅ = J rank 1 vs rank 2）；"
    "共有：G ≡ C (mod 2)、G ≡ Frob(c) (mod 16，两者 v = 4 实测)、v(τ1∓σ1) = 1、v(det G) = 2")

hdr("§11 预注册判读（自动）")
for k_, (ok, note) in VERDICT.items():
    say("    %-16s %s %s" % (k_, 'PASS' if ok else 'FAIL', note[:120]))
say("")
say("用时 %.1f s" % (time.time() - T0))


def fmt_table(rows_, title):
    out = [title, '| 级 | 量 | 数域 | 2 处赋值 | mod 2 剩余类 | mod 4 多出的一位 |', '|---|---|---|---|---|---|']
    for rw in rows_:
        out.append('| ' + ' | '.join(str(t) for t in rw) + ' |')
    return out


TXT = []
TXT += fmt_table(TABLE, '§T1 BK（D3 成员）· 2-进读数表（v 归一 v(2)=1；mod 4 位 = Teichmüller 第二位 t1；w̄³ = w̄+1，r̄⁶ = r̄³+1，φ̄² = φ̄+1）')
TXT.append('')
TXT += fmt_table(TABLE_Z, '§T2 Z2×Z2 成员 c = (√5/3, 0, 0) · 同表')
TXT.append('')
TXT += ['§T3 参照构型（ℚ；不在 Γ 上者只有形式读数）', '| 构型 | 量 | 数域 | 2 处赋值 | mod 2 剩余类 | mod 4 多出的一位 |', '|---|---|---|---|---|---|']
for rw in TABLE_R:
    TXT.append('| ' + ' | '.join(str(t) for t in rw) + ' |')
TXT.append('')
for line in TXT:
    print(line)
with open(__file__.replace('.py', '_results.txt'), 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(TXT + LOG) + '\n')
