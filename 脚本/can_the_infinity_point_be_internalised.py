"""P^1(F_q) 的 q+1 个点（= A^1 的 q 点 + 无穷远点）能否在该线自身的对称群 PGL(2,q) 内承载 F_{q+1} 的算术。

对象：`互洽（全） ⟦锚:域塔在F6断⟧` 的「线上 q+1 点 ↔ 下一级域 F_{q+1}」。计数层（F_{q+1} 存在 <=> q+1 为素数幂）
      已由 does_the_field_tower_survive_past_f5.py 判过。本脚本问结构层，分两级：
  加法级：PGL(2,q) 里有没有一个 **初等交换、在 q+1 点上正则** 的子群 E（= (F_{q+1},+) 以平移作用）
  域级  ：再要求 E 的正规化子 N(E) 在 q+1 点上 **2-传递**（= 含 AGL(1,q+1) = F_{q+1} ⋊ F_{q+1}^*，乘法也吸收）
两臂：
  A 暴力：galois 造 F_q，列 PGL(2,q) 全部元素为 q+1 点置换，逐一搜 E 与 N(E)。
  B 闭式预测（Dickson 1901 的 PSL/PGL(2,q) 子群分类，**引用非推导**）：
    非分裂环面 C_{q+1} 恒在且恒正则 ⟹ 加法级成立 <=> q+1 为素数（C_{q+1} 即初等交换），或 q+1 = 4（Klein 四元群）；
    C_{q+1} 的正规化子是二面体 D_{2(q+1)}，容不下 F_{q+1}^*（阶 q）除非 q <= 2；另 q=3 时 V4 ⊂ S4 的正规化子为 S4 ⊃ A4 = AGL(1,4)
    ⟹ 域级成立 <=> q ∈ {2,3}。
辖域：q ∈ Q（下）。q+1 非素数幂的 q 也跑（阴性对照：加法级必失败）。
读数写入同名 _results.txt。
"""
import itertools
import galois

Q = [2, 3, 4, 5, 7, 8, 9, 11, 13, 16]


def prime_power(n):
    for p in range(2, n + 1):
        if n % p == 0:
            m = n
            while m % p == 0:
                m //= p
            return (p, n) if m == 1 else None
    return None


def pgl2_perms(q):
    F = galois.GF(q)
    elems = [F(i) for i in range(q)]
    # 点：0..q-1 表示 (x:1)，q 表示 ∞ = (1:0)
    def act(a, b, c, d, pt):
        if pt == q:
            x, y = F(1), F(0)
        else:
            x, y = elems[pt], F(1)
        nx, ny = a * x + b * y, c * x + d * y
        if ny == 0:
            return q
        return int(nx / ny)
    perms = set()
    for a, b, c, d in itertools.product(elems, repeat=4):
        if a * d - b * c == 0:
            continue
        perms.add(tuple(act(a, b, c, d, pt) for pt in range(q + 1)))
    return perms


def compose(g, h):  # 先 h 后 g
    return tuple(g[h[i]] for i in range(len(h)))


def order(g):
    idt = tuple(range(len(g)))
    k, x = 1, g
    while x != idt:
        x, k = compose(g, x), k + 1
    return k


def gen_group(gens, n):
    idt = tuple(range(n))
    grp, frontier = {idt}, [idt]
    while frontier:
        new = []
        for x in frontier:
            for g in gens:
                y = compose(g, x)
                if y not in grp:
                    grp.add(y)
                    new.append(y)
        frontier = new
    return grp


def regular_elem_abelian(perms, q):
    """返回全部在 q+1 点上正则的初等交换子群（按集合去重）。"""
    n = q + 1
    pp = prime_power(n)
    if pp is None:
        return []
    r = pp[0]
    fpf = [g for g in perms if all(g[i] != i for i in range(n)) and order(g) == r]
    found = set()

    def grow(gens, grp):
        if len(grp) == n:
            if all(all(g[i] != i for i in range(n)) for g in grp if g != tuple(range(n))):
                found.add(frozenset(grp))
            return
        for h in fpf:
            if h in grp:
                continue
            if all(compose(h, g) == compose(g, h) for g in gens):
                g2 = gen_group(gens + [h], n)
                if len(g2) <= n and n % len(g2) == 0:
                    grow(gens + [h], g2)
                    if found:
                        return
    for g in fpf:
        grow([g], gen_group([g], n))
        if found:
            break
    return list(found)


def two_transitive(grp, n):
    stab = [g for g in grp if g[0] == 0]
    orbit = {g[1] for g in stab}
    return len(orbit) == n - 1 and len({g[0] for g in grp}) == n


def normaliser(perms, E):
    inv = {}
    return [g for g in perms
            if {compose(compose(g, e), tuple(sorted(range(len(g)), key=lambda i: g[i]))) for e in E} == set(E)]


def predict(q):
    n = q + 1
    add = (prime_power(n) is not None and prime_power(n)[1] == n and all(n % k for k in range(2, n))) or n == 4
    field = q in (2, 3)
    return add, field


lines = [f"{'q':>3} {'|PGL|':>6} {'q+1 素数幂':>8} | A 加法级 A 域级 | B 加法级 B 域级 | 一致"]
all_ok = True
for q in Q:
    perms = pgl2_perms(q)
    assert len(perms) == q * (q - 1) * (q + 1), (q, len(perms))
    Es = regular_elem_abelian(perms, q)
    a_add = bool(Es)
    a_field = any(two_transitive(normaliser(perms, E), q + 1) for E in Es)
    b_add, b_field = predict(q)
    ok = (a_add, a_field) == (b_add, b_field)
    all_ok &= ok
    lines.append(f"{q:>3} {len(perms):>6} {str(prime_power(q + 1) is not None):>8} | {str(a_add):>8} {str(a_field):>6} | {str(b_add):>8} {str(b_field):>6} | {ok}")
lines.append(f"两臂全一致：{all_ok}")
out = "\n".join(lines)
print(out)
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write(out + "\n")
