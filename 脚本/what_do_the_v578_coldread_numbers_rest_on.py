"""what_do_the_v578_coldread_numbers_rest_on.py

v578 冷读报告（product delta）里几条「读不通／越界」的数，逐条现算它们站在什么上。

算什么：
  C1  反解损失「𝔽₂ 10 ＝ 35 − 25」：35 / 25 各数的是什么，ℤ 分不开的是哪一对
  C2  ℤ/4 比 𝔽₂ 多分开的对，每对至少一侧非自由 —— 读数；以及 UCT 推出的定理形式：
      两侧 ℤ/4 读数皆自由 ⟹ 𝔽₂ 读数相同 ⟺ ℤ/4 读数相同（9 对象全部对上逐对核）
  C3  Heawood 图（Fano 点–线关联图）完美匹配数（穷举 7! 个双射）
  C4  n ＝ 2^k − 1：|QR(n)| ＝ φ(n)/2^r 与 k；界 |QR(n)| ≥ (2/√15)·√n，k ≥ 8 时 > k
  C5  η ＝ 2 − γ/ν 的算术（γ 闭式已撤，只核小数位）
辖域：C1/C2 为 `f2_versus_z4_what_the_four_segments_carry.OBJECTS` 的 9 对象、H_0..H_2；
      C4 为 k ＝ 2..60（k ≤ 7 是界不覆盖的那几格，由穷举兜）。
证伪臂：C2 把「皆自由」条件删掉 ⟹ 定理格必出现反例（预期 FAIL 格 ＝ 一侧非自由的对）；
        C3 把一条线换成非线三点 ⟹ 计数必变；C4 把常数换成 1（即 |QR| ≥ √n）⟹ 必有 k 违界。
"""
import sys, os, itertools, math
from sympy import factorint, totient

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from f2_versus_z4_what_the_four_segments_carry import OBJECTS, homology_Z, homology_mod_m, group_str  # noqa: E402

out = []
def say(s=''):
    out.append(s); print(s)
verdicts = []
def gate(name, ok, note=''):
    verdicts.append((name, ok)); say('[%s] %s  %s' % ('PASS' if ok else '**FAIL**', name, note))

names = [n for n, _ in OBJECTS]; objd = dict(OBJECTS)
pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
rz = lambda n: tuple(group_str(*homology_Z(objd[n], d)) for d in (0, 1, 2))
rm = lambda n, m: tuple(group_str(*homology_mod_m(objd[n], d, m)) for d in (0, 1, 2))

say('C1  反解损失的两个数')
sepZ = {p for p in pairs if rz(p[0]) != rz(p[1])}
sep2 = {p for p in pairs if rm(p[0], 2) != rm(p[1], 2)}
blind = [p for p in pairs if p not in sepZ]
say('  对象 %d · 对 %d · ℤ 分开 %d · 𝔽₂ 分开 %d · 𝔽₂ 分开 ⊂ ℤ 分开: %s' % (len(names), len(pairs), len(sepZ), len(sep2), sep2 <= sepZ))
say('  ℤ 分不开: %s' % [(p, rz(p[0])) for p in blind])
gate('C1', len(sepZ) == 35 and len(sep2) == 25 and len(sepZ - sep2) == 10 and sep2 <= sepZ,
     '10 ＝ |sep ℤ| − |sep 𝔽₂| ＝ 35 − 25')

say(); say('C2  ℤ/4 多分开的对 · 自由性')
def free4(n):
    return all(g in ('Z/4', '0') or set(g.replace(' ', '').replace('+', '⊕').split('⊕')) == {'Z/4'} for g in rm(n, 4))
sep4 = {p for p in pairs if rm(p[0], 4) != rm(p[1], 4)}
extra = sorted(sep4 - sep2)
for a, b in extra:
    say('  %-22s %-22s 自由? %s / %s' % (a, b, free4(a), free4(b)))
gate('C2-读数', len(extra) == 6 and all(not (free4(a) and free4(b)) for a, b in extra), '6 对，每对至少一侧非自由')
both_free = [(a, b) for a, b in pairs if free4(a) and free4(b)]
thm = all((rm(a, 2) == rm(b, 2)) == (rm(a, 4) == rm(b, 4)) for a, b in both_free)
gate('C2-定理格', thm, '皆自由的 %d 对：𝔽₂ 同 ⟺ ℤ/4 同（UCT：无 ℤ/2 直和项 ⟹ dim_𝔽₂ ＝ rank_ℤ/4）' % len(both_free))
arm = [(a, b) for a, b in pairs if (rm(a, 2) == rm(b, 2)) != (rm(a, 4) == rm(b, 4))]
gate('C2-证伪臂', len(arm) > 0 and all(not (free4(a) and free4(b)) for a, b in arm),
     '删「皆自由」⟹ 反例 %d 对，全为一侧非自由（预期 FAIL 格）' % len(arm))

say(); say('C3  Heawood 图完美匹配')
LINES = [(0, 1, 3), (1, 2, 4), (2, 3, 5), (3, 4, 6), (4, 5, 0), (5, 6, 1), (6, 0, 2)]
pm = lambda L: sum(1 for p in itertools.permutations(range(7)) if all(p[i] in L[i] for i in range(7)))
c = pm(LINES)
gate('C3', c == 24, '完美匹配 %d（7-旗横截集按定义即完美匹配：每旗 ＝ 关联图一条边，点线各现一次）' % c)
bad = LINES[:6] + [(6, 0, 1)]
gate('C3-证伪臂', pm(bad) != 24, '换一条线为非线三点 ⟹ %d ≠ 24' % pm(bad))

say(); say('C4  |QR(2^k−1)| 与 k')
def qr(n):
    return int(totient(n)) // 2 ** len(factorint(n))
eq, viol, viol1 = [], [], []
for k in range(2, 61):
    n = 2 ** k - 1; q = qr(n)
    if q == k: eq.append(k)
    if q < 2 / math.sqrt(15) * math.sqrt(n) - 1e-9: viol.append(k)
    if q < math.sqrt(n) - 1e-9: viol1.append(k)
small = [(k, qr(2 ** k - 1)) for k in range(2, 8)]
say('  k ≤ 7: %s' % small)
gate('C4', eq == [3] and not viol and all(2 / math.sqrt(15) * math.sqrt(2 ** k - 1) > k for k in range(8, 61)),
     '|QR|＝k 只 k＝3；界 (2/√15)√n 无违例；k≥8 时界 > k')
gate('C4-证伪臂', len(viol1) > 0, '常数换 1 ⟹ 违界 k ＝ %s' % viol1[:6])

say(); say('C5  η 算术')
eta = 2 - 1.156960 / 0.587592
gate('C5', round(eta, 4) == 0.0310, 'η ＝ 2 − 1.156960/0.587592 ＝ %.6f（四位 0.0310）' % eta)

say(); say('闸门汇总：%d/%d PASS（证伪臂 PASS ＝ 预期 FAIL 格确实出现）' % (sum(ok for _, ok in verdicts), len(verdicts)))

if __name__ == '__main__':
    with open(os.path.join(HERE, 'what_do_the_v578_coldread_numbers_rest_on_results.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')
