"""what_stabilizes_the_nu1_unions_in_oh — W³ §1.8.4 号 3:1 并中 ν＝1 者在 O_h 与 T_h 内的稳定子阶。

算什么：拷贝位置取 8 个 ±tᵢ（t₁＝(1,1,1)、t₂＝(1,−1,−1)、t₃＝(−1,1,−1)、t₄＝(−1,−1,1)），
号类 ＝ {tᵢ}／{−tᵢ}。号 3:1 的 4-份并 U ＝ 落单那份 T ∪ 另一号类的三份；ν＝1 ⟺ 那三份含 T 的对径份。
对 O_h（48 个带号置换）与 T_h（其中置换为偶的 24 个）逐元判是否把 U 映到自身，报稳定子阶分布。
辖域：只看拷贝位置集合（位置集读法）；不看面集。正典「O_h 内稳定子均平凡」按 U 的面集读，不由本脚本判（面集读法下平凡 24/24，为另一独立实现的读数）。精确，全量（24 个 ν＝1 并）。
预注册（位置集读法）：若 O_h 也平凡，O_h 列应全为 1。
"""
import itertools
from collections import Counter

T = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]


def neg(v):
    return tuple(-a for a in v)


def act(g, v):
    p, s = g
    return tuple(s[i] * v[p[i]] for i in range(3))


def even(p):
    return p in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]


Oh = [(p, s) for p in itertools.permutations(range(3)) for s in itertools.product([1, -1], repeat=3)]
Th = [g for g in Oh if even(g[0])]


def stab(G, U):
    return sum(1 for g in G if frozenset(act(g, v) for v in U) == U)


def main():
    c = Counter()
    n = 0
    for sign in (1, -1):
        cls = [tuple(sign * a for a in t) for t in T]      # 三份所在号类
        for t in cls:                                        # T 为对面号类中 t 的对径份
            lone = neg(t)
            for pair in itertools.combinations([x for x in cls if x != t], 2):
                U = frozenset([lone, t, *pair])
                c[(stab(Oh, U), stab(Th, U))] += 1
                n += 1
    print(f"ν＝1 并数：{n}")
    print("(|Stab_Oh|, |Stab_Th|) 分布：", dict(c))
    ok = all(k[0] == 1 for k in c)
    print("位置集读法下 O_h 亦平凡：", "PASS" if ok else "FAIL（σ_d 稳定位置集；面集读法不受此判）")


if __name__ == "__main__":
    main()
