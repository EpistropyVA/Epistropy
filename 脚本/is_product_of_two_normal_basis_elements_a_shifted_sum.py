"""
is_product_of_two_normal_basis_elements_a_shifted_sum.py

算什么：主张「正规基 {beta, beta^2, beta^4}（GF(8) 情形）满足 (beta_i * beta_j)^2 = beta_i + beta_j
        （i != j）」。
        (a) 符号路径：从 beta 的极小多项式（GF(8)，两种模各一次）推出 beta^3 = c0 + c1*beta + c2*beta^2，
            平方后逐步算出 beta^6，核对是否等于 beta + beta^2，逐步打印。
        (b) 穷举路径：n = 2..8，枚举 GF(2^n) 的全部正规元 beta（{beta^(2^k): k=0..n-1} GF(2)-线性无关），
            对每个正规基数 (i<j) 对里 "(beta_i*beta_j)^2 恰等于某两个基之和" 与 "beta_i*beta_j 本身在正规基
            坐标下汉明重恰为 2" 各有几对；报每个 n 下"全部 i<j 都成立"的正规基个数。
            n 的不可约模取一个为主，n=3,4 另取第二个模复核。
辖域：GF(2^n)，n=2..8，模列表见 MODS（均先用 is_field() 验证是不可约多项式对应的域）。
      精确 GF(2) 算术（位运算 XOR/移位 + 模约化），无浮点。
预注册（运行前写）：
  Q1 n=3：两种模下，正规元集合里的每一个 beta 生成的正规基，(beta_i*beta_j)^2 = beta_i+beta_j 对全部
     3 对 (i<j) 都成立（3/3）。FAIL 格：若某个正规基有任意一对不成立。
  Q2 n>=4（4..8，每个 n 至少一个模，n=3/4 另加第二模）：不存在任何一个正规基使全部 i<j 都成立
     （即 "全部对成立的正规基个数" == 0）。FAIL 格：若某 n>=4 存在至少一个这样的正规基。
  n=2 只有一对 (i=0,j=1)，单独报（不并入 Q1/Q2 的判据，因为 n=2 时 "全部 i<j" 恒等于"这一对"，
     退化情形，只作为参考读数）。
证伪臂：换成多项式基 {1, x, x^2}（非正规基，用 x, x^2, x^4 中若 x 本身不正规则跳过并另选一个非正规的
        三元组）在 n=3 上重跑同一判据，预期不再是 3/3（整齐对应应消失）。
"""
import io
import itertools

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/is_product_of_two_normal_basis_elements_a_shifted_sum_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


def mul(a, b, mod, n):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & (1 << n):
            a ^= mod
    return r


def sq(a, mod, n):
    return mul(a, a, mod, n)


def is_field(mod, n):
    """穷举核验 mod 定义不可约多项式（每个非零元都有乘法逆）。"""
    N = 1 << n
    for a in range(1, N):
        if not any(mul(a, b, mod, n) == 1 for b in range(1, N)):
            return False
    return True


def is_normal(beta, mod, n):
    conj = [beta]
    x = beta
    for _ in range(n - 1):
        x = sq(x, mod, n)
        conj.append(x)
    span = {0}
    for c in conj:
        span |= {s ^ c for s in span}
    return len(span) == (1 << n)


def normal_basis(beta, mod, n):
    N = [beta]
    x = beta
    for _ in range(n - 1):
        x = sq(x, mod, n)
        N.append(x)
    return N


def coords(v, N, n):
    for m in range(1 << n):
        s = 0
        for k in range(n):
            if (m >> k) & 1:
                s ^= N[k]
        if s == v:
            return tuple((m >> k) & 1 for k in range(n))
    raise ValueError("v not in span(N) -- should not happen for a basis")


MODS = {
    2: [0b111],
    3: [0b1011, 0b1101],
    4: [0b10011, 0b11001],
    5: [0b100101],
    6: [0b1000011],
    7: [0b10000011],
    8: [0b100011011],
}

log("=" * 78)
log("is_product_of_two_normal_basis_elements_a_shifted_sum")
log("=" * 78)

# ---- 空闸自检：每个候选模都必须先验证是域 ----
all_fields_ok = True
for n, mlist in MODS.items():
    for mod in mlist:
        ok = is_field(mod, n)
        all_fields_ok &= ok
        log(f"is_field(n={n}, mod={bin(mod)}) = {ok}")
if not all_fields_ok:
    log("⚠ 有模不是不可约多项式，后续读数不可信 -- 停止")
    io.open(OUT_PATH, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
    raise SystemExit(1)

# ---- (a) 符号路径：GF(8) 两种模，从极小多项式推 beta^6 = beta + beta^2 ----
log("\n[(a) 符号路径 · GF(8)]")
for mod, name in ((0b1011, "x^3+x+1"), (0b1101, "x^3+x^2+1")):
    normals = [b for b in range(1, 8) if is_normal(b, mod, 3)]
    beta = normals[0]
    b2 = sq(beta, mod, 3)
    b4 = sq(b2, mod, 3)
    log(f"  模 {name}：正规元 {normals}，取 beta = {beta}，beta^2 = {b2}，beta^4 = {b4}")
    b3 = mul(beta, b2, mod, 3)
    coeffs = None
    for c0, c1, c2 in itertools.product((0, 1), repeat=3):
        val = (c0 * 1) ^ (c1 * beta if c1 else 0) ^ (c2 * b2 if c2 else 0)
        if val == b3:
            coeffs = (c0, c1, c2)
            break
    c0, c1, c2 = coeffs
    log(f"  step1: beta*beta^2 = beta^3 = {b3}；由 GF(2) 组合搜出 beta^3 = {c0} ^ {c1}*beta ^ {c2}*beta^2")
    b6 = sq(b3, mod, 3)
    target = beta ^ b2
    log(f"  step2: beta^6 = (beta^3)^2 = {b6}   (freshman's dream: 逐项平方，c_i in GF(2) 故 c_i^2=c_i)")
    log(f"  step3: beta + beta^2 = {target}")
    log(f"  beta^6 == beta+beta^2 : {b6 == target}  {'PASS' if b6 == target else 'FAIL'}")

# ---- (b) 穷举路径：n = 2..8 ----
log("\n[(b) 穷举路径 · n = 2..8]")
summary = {}
for n in range(2, 9):
    for mod in MODS[n]:
        normals = [b for b in range(1, 1 << n) if is_normal(b, mod, n)]
        n_all_sq = 0     # 正规基个数：全部 i<j 都满足 (beta_i beta_j)^2 == beta_i+beta_j
        n_all_ham2 = 0   # 正规基个数：全部 i<j 的 raw product 汉明重都恰为 2
        pair_sq_hits_total = 0
        pair_ham2_hits_total = 0
        pair_total = 0
        for beta in normals:
            N = normal_basis(beta, mod, n)
            all_sq_ok = True
            all_ham2_ok = True
            for i in range(n):
                for j in range(i + 1, n):
                    p = mul(N[i], N[j], mod, n)
                    p2 = sq(p, mod, n)
                    pair_total += 1
                    if p2 == (N[i] ^ N[j]):
                        pair_sq_hits_total += 1
                    else:
                        all_sq_ok = False
                    c = coords(p, N, n)
                    if sum(c) == 2:
                        pair_ham2_hits_total += 1
                    else:
                        all_ham2_ok = False
            if all_sq_ok:
                n_all_sq += 1
            if all_ham2_ok:
                n_all_ham2 += 1
        pairs_per_basis = n * (n - 1) // 2
        summary[(n, mod)] = (len(normals), pairs_per_basis, n_all_sq, n_all_ham2,
                             pair_sq_hits_total, pair_ham2_hits_total, pair_total)
        log(f"  n={n} mod={bin(mod):>12}  |normals|={len(normals):3d}  pairs/basis={pairs_per_basis:2d}  "
            f"全对成立(平方=移位和)的正规基数={n_all_sq}  全对汉明重恰2的正规基数={n_all_ham2}  "
            f"(单对命中 平方 {pair_sq_hits_total}/{pair_total} · 汉明2 {pair_ham2_hits_total}/{pair_total})")

# ---- predictions ----
log("\n[预注册核验]")
q1_ok = True
for mod in MODS[3]:
    cnt = summary[(3, mod)][2]
    total_normals = summary[(3, mod)][0]
    ok = (cnt == total_normals)
    q1_ok &= ok
    log(f"  Q1 n=3 mod={bin(mod)}: 全部 i<j 成立的正规基数 {cnt} / 正规元总数 {total_normals}  {'PASS' if ok else 'FAIL'}")

q2_ok = True
for n in range(4, 9):
    for mod in MODS[n]:
        cnt = summary[(n, mod)][2]
        ok = (cnt == 0)
        q2_ok &= ok
        log(f"  Q2 n={n} mod={bin(mod)}: 全部 i<j 成立的正规基数 {cnt}  {'PASS' if ok else 'FAIL'}")

n2 = summary[(2, MODS[2][0])]
log(f"  n=2（退化，唯一一对）参考读数：全部正规元 {n2[0]} 个中全部满足的 {n2[2]} 个（{'恒真' if n2[2]==n2[0] else '异常'}，不作为 Q1/Q2 判据）")

log(f"\n汇总：Q1 {'PASS' if q1_ok else 'FAIL'} · Q2 {'PASS' if q2_ok else 'FAIL'}")

# ---- falsification arm: polynomial basis {1, x, x^2} at n=3 ----
log("\n[证伪臂] n=3，换成多项式基 {1, x, x^2}（非正规基）")
for mod, name in ((0b1011, "x^3+x+1"), (0b1101, "x^3+x^2+1")):
    P = [1, 2, 4]
    if is_normal(2, mod, 3):
        log(f"  模 {name}：x=2 恰好是正规元，换用 {{1,3,x^2待定}} 之外的非正规三元组代替")
        # x 本身正规则改用一个已知非基组合：{1, x, x+1} 之类，仍非正规基（不满足 beta,beta^2,beta^4 结构）
        P = [1, 2, 3]
    hits_sq = 0
    total = 0
    for i in range(3):
        for j in range(i + 1, 3):
            total += 1
            p = mul(P[i], P[j], mod, 3)
            p2 = sq(p, mod, 3)
            if p2 == (P[i] ^ P[j]):
                hits_sq += 1
    log(f"  模 {name}：证伪臂对子 {P}，(P_i P_j)^2 == P_i+P_j 命中 {hits_sq}/{total}  "
        f"{'PASS(证伪臂应反应=不再3/3)' if hits_sq != total else 'FAIL(证伪臂未反应)'}")

with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
