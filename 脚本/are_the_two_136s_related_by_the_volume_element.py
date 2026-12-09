"""两个 136（反读号分级 vs 转置号分级）是不是由体积元 ω（𝔽₂ⁿ 上平移全 1 向量）互换？（v632）

对象：Cl(0,n) 的 2ⁿ 个基词 γ_S（S ⊆ {1..n}）。
  反读号 q_R(S) ＝ C(|S|,2) mod 2（`拓扑与几何对QFT自由参数的锁定 ⟦锚:136两路同源主张⟧` §4b.2 表：120 在 k ∈ {2,3,6,7}）。
  转置号 q_T(S) ＝ C(|S|+1,2) mod 2（γᵀ ＝ −γ 表示，`边界层析 §3.1` 块普查：120 在 k ∈ {1,2,5,6}）。
  二者差线性项 |S| mod 2。
手推（运行前）：q_R 的极化 B(x,y) ＝ x·(J＋I)y；n 偶 ⟹ (J＋I)² ＝ nJ＋I ＝ I，满秩；解 (J＋I)c ＝ 𝟙 得 c ＝ 𝟙（因 J𝟙 ＝ n𝟙 ＝ 0）
  ⟹ q_T(S) ＝ q_R(S ⊕ 𝟙) ＋ q_R(𝟙)，q_R(𝟙) ＝ C(n,2) mod 2。

预注册（每条带 FAIL 格）：
  V1 n ＝ 8：q_T(S) ＝ q_R(S ⊕ 𝟙) 对全部 256 个 S 成立（q_R(𝟙) ＝ 28 ≡ 0）⟹ 两个 136 由 ω 互换且态／力指派保持。FAIL：任一 S 不等。
  V2 两个 136 不是同一子集：交集 ＝ 72（私有 128 上重合部分，judge_C 臂读数），对称差 128。FAIL：交集 ≠ 72。
  V3 n 偶时 q_T(S) ＝ q_R(S⊕𝟙) ＋ C(n,2) mod 2：n ≡ 0, 2 (mod 8) 中 C(n,2) 偶者（n ≡ 0, 1 mod 4）指派保持，n ≡ 2, 3 (mod 4) 指派翻转
     （n ＝ 2,4,6,8,10 预言：翻 · 保 · 翻 · 保 · 翻）。FAIL：任一 n 不符。
  V4 n 奇：J＋I 奇异（(J＋I)𝟙 ＝ (n＋1)𝟙 ＝ 0），不存在使 q_T ＝ q_R(·⊕c)＋常数 的平移 c（全 2ⁿ 个 c 穷举）。FAIL：存在。
辖域：基词层的号分级（每个基词非对称即反对称）；不涉及算子层的符号与 ω 乘法的号；物理指派（态／力）只作标签。
"""
from math import comb


def q_R(S):
    return comb(bin(S).count("1"), 2) % 2


def q_T(S):
    return comb(bin(S).count("1") + 1, 2) % 2


rows = []
n = 8
full = (1 << n) - 1
v1 = all(q_T(S) == q_R(S ^ full) for S in range(1 << n))
symR = {S for S in range(1 << n) if q_R(S) == 0}
symT = {S for S in range(1 << n) if q_T(S) == 0}
rows.append(("V1 n＝8：q_T(S) ＝ q_R(S⊕𝟙) 全 256", v1, True))
rows.append(("V2 两个 136 的交集 · 对称差", (len(symR), len(symT), len(symR & symT), len(symR ^ symT)), (136, 136, 72, 128)))
v3 = {}
for n in (2, 4, 6, 8, 10):
    full = (1 << n) - 1
    keep = all(q_T(S) == q_R(S ^ full) for S in range(1 << n))
    flip = all(q_T(S) == 1 - q_R(S ^ full) for S in range(1 << n))
    v3[n] = "保" if keep else ("翻" if flip else "都不是")
rows.append(("V3 n 偶：ω 平移下指派保／翻", v3, {2: "翻", 4: "保", 6: "翻", 8: "保", 10: "翻"}))
v4 = {}
for n in (3, 5, 7, 9):
    N = 1 << n
    found = [c for c in range(N) for k in (0, 1) if all(q_T(S) == (q_R(S ^ c) + k) % 2 for S in range(N))]
    v4[n] = len(found)
rows.append(("V4 n 奇：使 q_T ＝ q_R(·⊕c)＋常数 的 c 个数", v4, {3: 0, 5: 0, 7: 0, 9: 0}))

ok = True
for name, got, want in rows:
    f = "PASS" if got == want else "FAIL"
    ok &= got == want
    print(f"{f}  {name}: {got}  (预注册 {want})")
print("全部 PASS" if ok else "有 FAIL")
