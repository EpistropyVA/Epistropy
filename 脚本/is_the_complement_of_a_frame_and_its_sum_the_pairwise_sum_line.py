# -*- coding: utf-8 -*-
"""D4（对抗读 维 · 界外条 / B-12）：F ∪ {a+b+c} 的补集 ＝ 两两和线，对一切标架 F 成立（恒等式）。

对象：𝔽₂³ 非零 7 点（位掩码 1..7，加法 ＝ XOR）；标架 F ＝ 无序基 {a,b,c}（不共线三点，28 个）；
      「SC 标架」{e₁,e₂,e₄} ＝ {1,2,4} 是其中一个。线 ＝ {x, y, x⊕y}。
预期（先写后跑）：
  P1 28/28 标架：7 点 ∖ (F ∪ {a⊕b⊕c}) ＝ {a⊕b, b⊕c, a⊕c}，且该三点成线。
  P2 28/28：a⊕b ＝ c ⊕ (a⊕b⊕c)（逐元恒等）。
  P3 28/28：F 的补集（4 点）内恰含 1 条线，就是两两和线（对抗读附注「定理，不是实测」）。
FAIL 格（预注册）：任一标架 P1 不成立。
证伪臂：把 F 换成 7 条线（共线三点，a⊕b⊕c ＝ 0 不是点）——P1 的判据应对 7/7 报不成立。
"""
import itertools, os
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "is_the_complement_of_a_frame_and_its_sum_the_pairwise_sum_line_results.txt")
LOG = []
def say(s=""):
    print(s); LOG.append(s)

PTS = list(range(1, 8))
LINES = {frozenset((x, y, x ^ y)) for x, y in itertools.combinations(PTS, 2)}
assert len(LINES) == 7
def is_line(S): return frozenset(S) in LINES

frames = [F for F in itertools.combinations(PTS, 3) if (F[0] ^ F[1] ^ F[2]) != 0]
assert len(frames) == 28

def p1(F):
    a, b, c = F
    s = a ^ b ^ c
    if s == 0:
        return False
    comp = set(PTS) - set(F) - {s}
    pw = {a ^ b, b ^ c, a ^ c}
    return comp == pw and is_line(pw)

n1 = sum(p1(F) for F in frames)
n2 = sum((a ^ b) == (c ^ (a ^ b ^ c)) for a, b, c in frames)
n3 = 0
for a, b, c in frames:
    comp = set(PTS) - {a, b, c}
    inside = [L for L in LINES if L <= comp]
    n3 += (len(inside) == 1 and inside[0] == frozenset({a ^ b, b ^ c, a ^ c}))
sc = (1, 2, 4)
say("D4 · F ∪ {a+b+c} 的补集 ＝ 两两和线")
say(f"P1 补集 ＝ 两两和线且成线 : {n1}/28 · SC 标架 {{1,2,4}} : {p1(sc)}")
say(f"P2 a+b ＝ c+(a+b+c) : {n2}/28")
say(f"P3 F 的补集恰含 1 条线且即两两和线 : {n3}/28")
arm = sum(p1(tuple(L)) for L in LINES)
say(f"证伪臂 F 换成 7 条线 : P1 成立 {arm}/7（应 0）→ {'臂 FAIL（预期）' if arm == 0 else '臂 PASS（判据无判别力）'}")
ok = n1 == 28 and n2 == 28 and n3 == 28 and arm == 0
head = f"VERDICT D4: {'命题成立' if ok else '命中 FAIL 格'} · P1 {n1}/28 · P2 {n2}/28 · P3 {n3}/28 · 臂 {arm}/7"
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join([head] + LOG) + "\n")
print(head)
