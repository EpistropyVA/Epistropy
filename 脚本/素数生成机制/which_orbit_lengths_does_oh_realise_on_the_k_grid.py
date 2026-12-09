"""Which orbit lengths does O_h realise on the k-point grid (Z/L)^3?

算什么：O_h（48 个带符号置换矩阵）作用于 (Z/L)^3（`互洽（全）§45/§47` 的 k 点格，坐标按立方轴），
        逐 L 列出出现的轨道长度集合，与 48 的除数 {1,2,3,4,6,8,12,16,24,48} 对账。
辖域：L = 2..24 全量枚举（每个 L 的 L³ 个点逐一归轨道）。只回答「哪些指数实现为 k 点轨道长」，
      不涉及 Galois 范数与素数出现。
预注册：d = 2, 4, 16 在任何 L 都不出现；d = 3 只在偶 L 出现（(L/2,0,0) 与其负元重合）。
对照：轨道长之和 ＝ L³（每个 L），否则枚举漏点。
"""
import itertools

OUT = []


def say(s=""):
    OUT.append(s)
    print(s)


G = []
for perm in itertools.permutations(range(3)):
    for sg in itertools.product((1, -1), repeat=3):
        G.append((perm, sg))
assert len(G) == 48

union, even_has3, odd_has3 = set(), True, False
for L in range(2, 25):
    seen, lens = set(), set()
    total = 0
    for p in itertools.product(range(L), repeat=3):
        if p in seen:
            continue
        orb = {tuple((sg[i] * p[perm[i]]) % L for i in range(3)) for perm, sg in G}
        seen |= orb
        lens.add(len(orb))
        total += len(orb)
    assert total == L**3, (L, total)
    union |= lens
    if L % 2 == 0:
        even_has3 &= 3 in lens
    else:
        odd_has3 |= 3 in lens
    say(f"L={L:2d}  轨道长 {sorted(lens)}")

divisors = {1, 2, 3, 4, 6, 8, 12, 16, 24, 48}
say()
say(f"L=2..24 出现的轨道长并集：{sorted(union)}；从不出现的 48 的除数：{sorted(divisors - union)}")
checks = [("d=2,4,16 从不出现", {2, 4, 16} == divisors - union),
          ("d=3 在每个偶 L 出现", even_has3), ("d=3 不在任何奇 L 出现", not odd_has3)]
for n, ok in checks:
    say(f"[{'PASS' if ok else 'FAIL'}] {n}")
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
