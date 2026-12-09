"""频率的 ½ 与中点的 ½：同一枚币吗？施工的中线何时与设计的中线一致？

对象：`边界层析` 税=铸币对偶「二值系统取中间值(频率要p,0.1₂要进位)是否即借此币」。
  中点 ½：从 {0,1} 反复取中点，只用 2⁻¹，值域应停在 ℤ[½]
  频率 ½：k/n，0≤k≤n，需全体 n⁻¹，值域在 ℚ
  施工保 σ（k↦n−k 下权重不变）时频率均值是否恰 ½；破 σ 时偏离；单样本何时能落在 ½
预注册：
  F1 中点闭包 6 层全为二进分数                       —— 否则 FAIL
  F2 n≤64 的频率值中存在非二进者（1/3 在内）           —— 全二进 ⟹ 两币不可分，FAIL
  F3 σ 不变权重（n=1..20 各 50 例，随机整数权）均值恰 ½ —— 否则 FAIL
  F4 证伪臂：随机权（破 σ）均值 ≠ ½ 的比例 > 90%        —— 否则 F3 无鉴别力
  F5 单样本 k/n = ½ ⟺ n 偶（n=1..12）                —— 否则 FAIL
"""
import random
from fractions import Fraction as F

random.seed(0)
res = []


def check(name, ok, detail=''):
    res.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


dyad = lambda q: (q.denominator & (q.denominator - 1)) == 0

pts = {F(0), F(1)}
for _ in range(6):
    s = sorted(pts)
    pts |= {(a + b) / 2 for a, b in zip(s, s[1:])}
check('F1 中点闭包 6 层全二进', all(dyad(q) for q in pts), f"{len(pts)} 点")

fr = {F(k, n) for n in range(1, 65) for k in range(n + 1)}
nd = sum(dyad(q) for q in fr)
check('F2 频率 n≤64 含非二进值', len(fr) - nd > 0 and F(1, 3) in fr, f"不同值 {len(fr)} · 二进 {nd}")
x = F(1, 3)
bits = []
for _ in range(12):
    x *= 2
    b = int(x)
    bits.append(b)
    x -= b
print(f"  1/3 二进 12 位 0.{''.join(map(str, bits))} · 余数非零 {x != 0}")


def mean_freq(w, n):
    return sum(F(k, n) * w[k] for k in range(n + 1)) / sum(w)


ok_sym = True
dev = []
for n in range(1, 21):
    for _ in range(50):
        half = [F(random.randint(0, 9)) for _ in range(n // 2 + 1)]
        w = [half[min(k, n - k)] for k in range(n + 1)]
        if sum(w) == 0:
            continue
        ok_sym &= mean_freq(w, n) == F(1, 2)
        v = [F(random.randint(0, 9)) for _ in range(n + 1)]
        if sum(v):
            dev.append(mean_freq(v, n) != F(1, 2))
check('F3 保 σ ⟹ 均值恰 ½', ok_sym)
check('F4 证伪臂 破 σ 偏离 > 90%', sum(dev) / len(dev) > 0.9, f"{sum(dev)}/{len(dev)}")
hit = [n for n in range(1, 13) if any(F(k, n) == F(1, 2) for k in range(n + 1))]
check('F5 单样本落 ½ ⟺ n 偶', hit == list(range(2, 13, 2)), f"{hit}")
print(f"\n{sum(res)}/{len(res)} PASS")
