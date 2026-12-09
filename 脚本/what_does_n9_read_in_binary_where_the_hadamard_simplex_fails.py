"""n＝9 的二进制读数：{±1}ⁿ 里两两内积 −1 的点最多几个？正 9-单形入 ℚ⁹ 的见证长什么样？

背景（树内）：正 n-单纯形入 ℚⁿ 只 n ∈ {1,3,7,8,9,11}（n ≤ 12，边界层析 `铸币箍两层`）；
{±1}ⁿ 中 n＋1 点两两 −1 只 n ∈ {1,3,7,11}（`is_the_receipt_the_shadow_…` R4）。n＝9 可入 ℚ⁹ 却不在 ±1 上。

手推（运行前）：坐标逐位变号保内积 ⟹ 设 v₁ ＝ 𝟙。⟨v,𝟙⟩ ＝ −1 ⟺ v 恰有 k ＝ (n＋1)/2 个 −1。
两个这样的 v、w，负号集交 t 个：⟨v,w⟩ ＝ n − 2|AΔB| ＝ n − 2(n＋1−2t) ＝ 4t − n − 2；要 −1 ⟺ t ＝ (n＋1)/4。
⟹ n ≡ 1 (mod 4) 时 t 非整数 ⟹ 除 𝟙 外至多 1 个 ⟹ 至多 2 点。n ≡ 3 (mod 4) 时奇偶放行，存在与否看 n＋1 阶 Hadamard。
二进制：n 的末两位 01 ⟹ 封顶 2 点；末两位 11 ⟹ 奇偶放行。9 ＝ 1001₂，10 ＝ 1010₂（v₂(n＋1) ＝ 1，Hadamard 要 4 | n＋1）。

预注册：
  P1  n ∈ {5, 9, 13}：v₁ ＝ 𝟙 之后的候选两两之间 −1 边数 ＝ 0，最大点数 ＝ 2（会 FAIL 的格：任一 n 出现一条边）
  P2  n ∈ {3, 7, 11}：最大点数 ＝ n＋1；n ＝ 1：2 ＝ n＋1
  P3  n ＝ 9 有理见证：由 10 ＝ 1² ＋ 3²（Gauss 整数 1＋3i，块 [[1,3],[3,−1]]）做 M ＝ I₅ ⊗ 块（MMᵀ ＝ 10I），
      Householder 反射把 e₁₀ 送到 q ＝ Mᵀ𝟙/10（有理、单位长）⟹ W ＝ MH 有 WWᵀ ＝ 10I 且末列全 1；
      去末列得 10 个 ℚ⁹ 向量，Gram ＝ 10I − J（模 9、两两 −1，cos −1/9），精确有理
  P4  对照：把块换成 [[1,1],[1,−1]]（2 ＝ 1²＋1²，MMᵀ ＝ 2I）同法造不出末列全 1 的 10I——乘子不对，Gram 读数 ≠ 10I − J
"""
from fractions import Fraction as Fr
from itertools import combinations
import networkx as nx

lines = []
def out(s=""):
    print(s); lines.append(s)

# P1 P2
out("== P1 P2：{±1}ⁿ 中两两内积 −1 的最大点数（v₁ ＝ 𝟙 约化）==")
res = {}
for n in [1, 3, 5, 7, 9, 11, 13]:
    k = (n + 1) // 2
    cands = [frozenset(c) for c in combinations(range(n), k)]
    def ip(a, b):
        return n - 2 * len(a ^ b)
    G = nx.Graph()
    G.add_nodes_from(range(len(cands)))
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            if ip(cands[i], cands[j]) == -1:
                G.add_edge(i, j)
    e = G.number_of_edges()
    if len(cands) == 0:
        m = 1
    else:
        m = 1 + max(len(c) for c in nx.find_cliques(G)) if e else 1 + 1
    res[n] = (len(cands), e, m)
    out(f"n={n:2d} (二进制 {n:b}, n+1={n+1:b})  候选 {len(cands):5d}  −1 边 {e:6d}  最大点数 {m}  n+1={n+1}")
p1 = all(res[n][1] == 0 and res[n][2] == 2 for n in (5, 9, 13))
p2 = all(res[n][2] == n + 1 for n in (1, 3, 7, 11))
out(f"P1 {'PASS' if p1 else 'FAIL'} · P2 {'PASS' if p2 else 'FAIL'}")

# P3 P4
def build(block, mult):
    N = 10
    M = [[Fr(0)] * N for _ in range(N)]
    for b in range(5):
        for i in range(2):
            for j in range(2):
                M[2 * b + i][2 * b + j] = Fr(block[i][j])
    one = [Fr(1)] * N
    q = [sum(M[r][c] * one[r] for r in range(N)) / mult for c in range(N)]  # Mᵀ𝟙 / mult
    nq = sum(x * x for x in q)
    e = [Fr(0)] * N; e[N - 1] = Fr(1)
    u = [q[i] - e[i] for i in range(N)]
    uu = sum(x * x for x in u)
    H = [[(Fr(1) if i == j else Fr(0)) - 2 * u[i] * u[j] / uu for j in range(N)] for i in range(N)]
    W = [[sum(M[i][k] * H[k][j] for k in range(N)) for j in range(N)] for i in range(N)]
    return W, nq

out()
out("== P3：n ＝ 9 的有理见证（Gauss 1＋3i）==")
W, nq = build([[1, 3], [3, -1]], 10)
lastcol = [W[i][9] for i in range(10)]
V = [row[:9] for row in W]
gram = [[sum(V[i][k] * V[j][k] for k in range(9)) for j in range(10)] for i in range(10)]
ok_diag = all(gram[i][i] == 9 for i in range(10))
ok_off = all(gram[i][j] == -1 for i in range(10) for j in range(10) if i != j)
out(f"|q|² ＝ {nq} · 末列 ＝ {set(lastcol)} · Gram 对角全 9：{ok_diag} · 非对角全 −1：{ok_off}")
from math import lcm
den = 1
for row in V:
    for x in row:
        den = lcm(den, x.denominator)
out(f"坐标公分母 {den}；乘 {den} 后的整点见证（10 个 ℤ⁹ 向量，模² {9*den*den}，两两内积 {-den*den}）：")
for row in V:
    out("  " + " ".join(f"{int(x*den):4d}" for x in row))
p3 = ok_diag and ok_off and set(lastcol) == {Fr(1)}
out(f"P3 {'PASS' if p3 else 'FAIL'}")

out()
out("== P4 对照：块 [[1,1],[1,−1]]（乘子 2）==")
W2, nq2 = build([[1, 1], [1, -1]], 10)
V2 = [row[:9] for row in W2]
g2 = [[sum(V2[i][k] * V2[j][k] for k in range(9)) for j in range(10)] for i in range(10)]
bad = not all(g2[i][j] == (9 if i == j else -1) for i in range(10) for j in range(10))
out(f"|q|² ＝ {nq2}（≠ 1 ⟹ q 不是单位向量，Householder 送不到）· Gram ≠ 10I − J：{bad}")
out(f"P4 {'PASS' if bad else 'FAIL'}")

# P5（v680 追加，运行前写）：两个读者各读 n 的多少位
#   ±1 读者：判据 ＝ n ≡ 3 (mod 4) 或 n ＝ 1（奇偶闸为证明；充分性靠 n＋1 阶 Hadamard 存在，4m ≤ 664 皆已知存在，文献值）
#            ⟹ 只读末两位（外加 n ＝ 1 一个边界）
#   ℚ 读者（Schoenberg／Hasse–Minkowski，边界层析 `铸币箍两层` 判据行）：n 偶 ⟹ n＋1 为平方数；n ≡ 3 (4) 恒可；n ≡ 1 (4) ⟹ n＋1 为两平方和
#   预期：对 k ＝ 2..7，n ≤ 400 内都能找到 n ≡ n′ (mod 2ᵏ) 而 ℚ 读者判决不同的一对 ⟹ 没有有限个低位够用
#   会 FAIL 的格：某个 k 找不到这样的一对
out()
out("== P5：两个读者各读几位（n ≤ 400）==")
def two_sq(m):
    a = 0
    while a * a <= m:
        b2 = m - a * a
        b = int(round(b2 ** 0.5))
        if b * b == b2:
            return True
        a += 1
    return False
def q_reader(n):
    if n % 2 == 0:
        r = int(round((n + 1) ** 0.5)); return r * r == n + 1
    if n % 4 == 3:
        return True
    return two_sq(n + 1)
def pm_reader(n):
    return n % 4 == 3 or n == 1
pm_ok = all(pm_reader(n) == pm_reader(n % 4 if n % 4 != 1 else (1 if n == 1 else 5)) for n in range(1, 401))
out(f"±1 读者由 (n mod 4, 是否 n＝1) 决定：{pm_ok}")
p5 = True
for k in range(2, 8):
    m = 2 ** k
    pair = None
    for n in range(1, 401):
        for n2 in range(n + m, 401, m):
            if q_reader(n) != q_reader(n2):
                pair = (n, n2); break
        if pair: break
    if pair is None:
        p5 = False
    a, b = pair if pair else (None, None)
    out(f"k={k}：末 {k} 位相同而 ℚ 判决不同 {('的一对 ' + str(a) + '（' + format(a,'b') + '，' + str(q_reader(a)) + '）· ' + str(b) + '（' + format(b,'b') + '，' + str(q_reader(b)) + '）') if pair else '找不到'}")
out("n ≡ 1 (mod 4) 一族逐个（n ≤ 61）：" + " ".join(f"{n}:{'入' if q_reader(n) else '不入'}" for n in range(1, 62, 4)))
out(f"P5 {'PASS' if p5 else 'FAIL'}")

# P6（v680 追加，核验臂指出 P5 的对全从 n＝1 起、偶数族无读数、「对一切 k」只测到 7；运行前写）：
#   偶数族：n ≤ 400 内 j ＝ 2..7 各有末 j 位相同而 ℚ 判决相反的一对偶数（预期如 8 与 136）
#   奇数族构造（证明，Dirichlet）：取互异素数 p ≠ q, 皆 ≡ 3 (mod 4)、pq ≡ 1 (mod 2^{j−1}) ⟹ n ＝ 2pq − 1 ≡ 1 (mod 2^j) 且 n＋1 ＝ 2pq 非两平方和 ⟹ 不入；
#   而 n ＝ 1 入 ⟹ 末 j 位不定判决。逐 j ＝ 2..10 取 p ＝ 3 找最小的 q，核三条：q 素 · q ≡ 3 (4) · n ≡ 1 (mod 2^j) 且 q_reader(n) 为假
#   会 FAIL 的格：某 j 偶数族找不到对，或构造的 n 判为可入
out()
out("== P6：偶数族的对 · 奇数族对一切 j 的构造 ==")
p6 = True
for j in range(2, 8):
    m = 2 ** j
    pair = None
    for n in range(2, 401, 2):
        for n2 in range(n + m, 401, m):
            if q_reader(n) != q_reader(n2):
                pair = (n, n2); break
        if pair: break
    p6 &= pair is not None
    out(f"偶 j={j}：{pair}（{[format(x,'b') for x in pair] if pair else ''}，{[q_reader(x) for x in pair] if pair else ''}）")
from sympy import isprime
for j in range(2, 11):
    mod = 2 ** (j - 1)
    q = next(q for q in range(5, 10 ** 6) if q != 3 and isprime(q) and q % 4 == 3 and (3 * q) % mod == 1 % mod)
    n = 2 * 3 * q - 1
    ok = n % (2 ** j) == 1 and not q_reader(n)
    p6 &= ok
    out(f"奇 j={j}：p＝3 · q＝{q} · n＝2pq−1＝{n}（{n:b}）· n ≡ 1 (mod 2^{j})：{n % (2**j) == 1} · 入 ℚⁿ：{q_reader(n)}")
out(f"P6 {'PASS' if p6 else 'FAIL'}")

out()
out(f"总计：P1 {p1} · P2 {p2} · P3 {p3} · P4 {bad} · P5 {p5} · P6 {p6}")
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
