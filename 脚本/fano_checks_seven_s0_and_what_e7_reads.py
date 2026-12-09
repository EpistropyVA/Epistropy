"""Fano 核验 0D 发出的 7 个 S⁰，e₇ 读到什么（v615，V 11-08 图景）

7 个 Fano 点都实在（元素存在才能运算）；实在／可能性住在关系里，不在点上。
   Fano 对历史读数（0D 发射的 7 个 S⁰）核验；内部是对历史的运算结果，经 e₇ 输出。
载体：Hamming[7,4,3]（列 ＝ 𝔽₂³ 的 7 个非零向量）。历史 x ∈ 𝔽₂⁷（每点一个 S⁰），
   校验子 s(x) = Σ x_v·v ∈ 𝔽₂³（校验 ＝ 线的补，7 个、秩 3；初稿写「7 条线 ＝ 7 个校验关系」，被 [F3] 证伪）。
   e₇ 的核验后状态 ＝ 译码位 x_{e₇} ⊕ [s = e₇]。
证伪臂：
  [F1] 若把 e₇ 的状态取成它自己的位 x_{e₇}（只看点，不看关系），「依赖其余 6 点」那格 FAIL（影响 = 0）。
  [F3] 把线当校验（初稿）：4 票与译码出现相反 ⟹ 校验关系是线的补，不是线。
  [F2] 「多数票 = 译码位」：若只用 star(e₇) 的 2 条线（3 票），在某些历史上不等 ⟹ FAIL 应出现。
标号：e_i ↔ i 的二进制 (b0,b1,b2)；L∞ = {e₂,e₄,e₆}；e₇ = 111。
"""
from itertools import product, combinations

FAILS = []
def check(n, c):
    print(("PASS " if c else "FAIL ") + n)
    if not c: FAILS.append(n)

P = list(range(1, 8))                      # 点 e_i 以整数 i 记，⊕ 即 XOR
LINES = [frozenset(l) for l in combinations(P, 3) if l[0] ^ l[1] == l[2]]
check("7 条线", len(LINES) == 7)
E7, LINF = 7, frozenset({2, 4, 6})
check("L∞ 是线、e₇ 不在其上", LINF in LINES and E7 not in LINF)

def syn(x):  # x: dict 点→位
    s = 0
    for p in P:
        if x[p]: s ^= p
    return s
H = [dict(zip(P, bits)) for bits in product((0, 1), repeat=7)]
dec = lambda x, p: x[p] ^ (syn(x) == p)

# 1 校验子分布
from collections import Counter
cnt = Counter(syn(x) for x in H)
print("校验子分布（地址 → 历史数）", dict(sorted(cnt.items())))
check("8 个地址各 16（完备码：无错 000 ＋ 7 个单错位）", set(cnt.values()) == {16} and len(cnt) == 8)

# 2 e₇ 的核验后状态依赖谁
def influence(f):
    out = {}
    for q in P:
        out[q] = sum(f(x) != f({**x, q: 1 - x[q]}) for x in H) / len(H)
    return out
inf_dec = influence(lambda x: dec(x, E7))
inf_raw = influence(lambda x: x[E7])
print("e₇ 译码位对各点的影响", inf_dec)
check("译码后 e₇ 依赖全部 7 点（影响皆 > 0）", all(v > 0 for v in inf_dec.values()))
check("[F1] 只看点：e₇ 原位对其余 6 点影响 = 0（证伪臂，应与上格分开）", all(inf_raw[q] == 0 for q in P if q != E7))

# 3 多数票（v615 当场更正：初稿把「线」当校验关系 ⟹ 16 例相反，FAIL 抓出。线是码字（最小的过检历史），
#   校验关系是线的补（4 点，对偶码 [7,3,4] 的码字）。保留初稿那臂作证伪臂 [F3]。）
star = [l for l in LINES if E7 in l]
def line_votes(x):   # 初稿（错）：自身 ＋ star(e₇) 三条线的奇偶
    return [x[E7]] + [x[a] ^ x[b] for l in star for a, b in [tuple(sorted(l - {E7}))]]
checks = [frozenset(P) - L for L in LINES if E7 not in L]   # 含 e₇ 的 4 个校验关系
def check_votes(x):  # 每个含 e₇ 的校验给 e₇ 一票：其余 3 点之和
    return [sum(x[q] for q in c - {E7}) % 2 for c in checks]
def tally(vf):
    a = t = d = 0
    for x in H:
        v = vf(x); k = sum(v); n = len(v)
        if 2 * k == n: t += 1
        elif (2 * k > n) == bool(dec(x, E7)): a += 1
        else: d += 1
    return a, t, d
print("含 e₇ 的校验关系", [sorted(c) for c in checks])
check("含 e₇ 的校验恰 4 个", len(checks) == 4)
a, t, d = tally(check_votes)
print(f"4 个校验票 vs 译码：一致 {a} · 平票 {t} · 相反 {d}")
from collections import Counter
print("相反／平票历史的校验子", dict(sorted(Counter(syn(x) for x in H if sum(check_votes(x)) * 2 == 4 or (sum(check_votes(x)) > 2) != bool(dec(x, E7))).items())))
a5, t5, d5 = tally(lambda x: [x[E7]] + check_votes(x))
print(f"自身 ＋ 4 校验 = 5 票 vs 译码：一致 {a5} · 相反 {d5}")
check("自身＋4 校验 5 票多数 ＝ 译码位（128/128）", a5 == 128)
la, lt, ld = tally(line_votes)
check("[F3] 初稿「线当校验」的 4 票与译码有相反（证伪臂：应 >0）", ld > 0)

# 4 信息集 ↔ 反旗
def is_info(S):
    C = [x for x in H if syn(x) == 0]
    return len({tuple(x[p] for p in sorted(S)) for x in C}) == 16
info = [frozenset(S) for S in combinations(P, 4) if is_info(S)]
af = {frozenset({p}) | L for L in LINES for p in P if p not in L}
print("信息集数", len(info), "· 反旗数", len(af))
check("Hamming[7,4] 的信息集 ＝ {点}∪{不过它的线}（反旗）一一对应", set(info) == af and len(af) == 28)
check("(e₇, L∞) 是信息集：{e₇}∪L∞ 上 4 位定整段自洽历史，triplet {e₁,e₃,e₅} 是校验位",
      frozenset({E7}) | LINF in info)

print("\n" + ("0 FAIL" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}"))
