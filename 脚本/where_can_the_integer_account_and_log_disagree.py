"""
where_can_the_integer_account_and_log_disagree.py

算什么：`互洽（全） ⟦锚:税设下一张网⟧` 的整数账 k(n) ＝ ⌈log₂ n⌉ 与 log₂ 在因子分解上的分歧位置。
        板上开口：「维度局部」（1D 只受整数账、3D 的 log 不下探）与「同时满足」（3D 在场即筛掉 k 不可加的分解）
        两制度的分辨读数。两制度只在 k 不可加的分解上给出不同答案 ⟹ 先定位这些分解住在哪里。
辖域：整数精确；n ≤ 4096；群阶 24（G）· 48（O_h）· 168（GL(3,2)）· 1344（AGL(3,2)）· 5040（S₇）；S₇ 作用于 𝔽₂³∖{0} 的 7 个标号。
预注册（运行前写）：
  P1 n ≤ 4096 的全部因子对 a·b ＝ n：k(a)＋k(b) ＝ k(n) ⟺ k(u)＋k(v) ＝ k(uv)（u, v 为 a, b 的奇部）。FAIL 格：任一例外。
  P2 24 · 48 · 168 · 1344 的全部因子对皆 k-可加。FAIL 格：任一不可加。
  P3 5040 的 k-不可加因子对，其奇部无序对全为 {9, 35}。FAIL 格：出现别的奇部对。
  P4 S₇ 中「{111} ＋ 重量 1 三点 ＋ 重量 2 三点」分划的稳定子：两层无序时阶 72、轨道 70；有序时阶 36、轨道 140；二者皆 k-不可加。
     FAIL 格：阶不符或可加。
  对照 Fano 结构：8!/|AGL(3,2)| ＝ 30，30 × 168 ＝ 5040 可加（5 ＋ 8 ＝ 13）。FAIL ⟹ 读数器错。
"""
import itertools

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
OUT = BASE + "where_can_the_integer_account_and_log_disagree_results.txt"


def k(n):
    return (n - 1).bit_length()


def odd(n):
    while n % 2 == 0:
        n //= 2
    return n


def add(a, b):
    return k(a) + k(b) == k(a * b)


def main():
    log = []
    ex = 0
    for n in range(1, 4097):
        for a in range(1, n + 1):
            if n % a == 0:
                b = n // a
                if add(a, b) != add(odd(a), odd(b)):
                    ex += 1
    log.append(f"P1 奇部引理 n ≤ 4096 例外 {ex} —— {'PASS' if ex == 0 else 'FAIL'}")
    p2 = True
    for N in (24, 48, 168, 1344):
        bad = [(a, N // a) for a in range(1, N + 1) if N % a == 0 and not add(a, N // a)]
        p2 &= not bad
        log.append(f"  |群| ＝ {N}（奇部 {odd(N)}）不可加因子对 {bad}")
    log.append(f"P2 3D 原生群阶全可加 —— {'PASS' if p2 else 'FAIL'}")
    bad = [(a, 5040 // a) for a in range(1, 5041) if 5040 % a == 0 and not add(a, 5040 // a)]
    oddpairs = {frozenset((odd(a), odd(b))) for a, b in bad}
    p3 = oddpairs == {frozenset((9, 35))}
    log.append(f"P3 5040 不可加因子对 {len(bad)} 个，奇部对 {[sorted(p) for p in oddpairs]}；含 (70, 72) {(70, 72) in bad} —— {'PASS' if p3 else 'FAIL'}")
    pts = [v for v in itertools.product((0, 1), repeat=3) if any(v)]
    top = (1, 1, 1)
    L1 = frozenset(v for v in pts if sum(v) == 1)
    L2 = frozenset(v for v in pts if sum(v) == 2)
    idx = {v: i for i, v in enumerate(pts)}
    st_un = st_or = 0
    for p in itertools.permutations(range(7)):
        img = lambda S: frozenset(pts[p[idx[v]]] for v in S)
        if pts[p[idx[top]]] != top:
            continue
        a, b = img(L1), img(L2)
        if a == L1 and b == L2:
            st_or += 1
            st_un += 1
        elif a == L2 and b == L1:
            st_un += 1
    p4 = st_un == 72 and st_or == 36 and not add(5040 // 72, 72) and not add(5040 // 36, 36)
    log.append(f"P4 两层无序稳定子 {st_un}（轨道 {5040 // st_un}，k {k(5040 // st_un)}＋{k(st_un)} vs {k(5040)}）· 有序 {st_or}（轨道 {5040 // st_or}，k {k(5040 // st_or)}＋{k(st_or)}）—— {'PASS' if p4 else 'FAIL'}")
    ctrl = add(30, 168)
    log.append(f"对照 Fano 30 × 168：k {k(30)}＋{k(168)} ＝ {k(30) + k(168)} vs {k(5040)} —— {'PASS' if ctrl else 'FAIL（读数器错）'}")
    log.append(f"总判 : {'PASS' if ex == 0 and p2 and p3 and p4 and ctrl else 'FAIL'}")
    print("\n".join(log))
    open(OUT, "w", encoding="utf-8").write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
