"""
does_the_quotient_record_one_digit_of_the_group.py

算什么：`what_does_the_sign_blind_quotient_record.py` 读数——K/ε 的记录恰一位 ℤ/2。「恰存一位」以 log_n 定，
        奇偶为 log₂。Cartan–Leray（文献值）：X 连通、H₁(X) ＝ 0、有限群 G 自由作用 ⟹ H₁(X/G) ≅ G^ab。
        K（W³ 8 份之并）满足前二者 ⟹ 对 G ＝ T_h 中每个在 K 上自由作用的循环子群 ⟨g⟩，商记录 H₁ ＝ ℤ/ord(g)，
        即恰一位 ord(g) 进制数。本脚本把 T_h 全部循环子群扫一遍：判自由（无非单位元整体保持任何单形）；
        读 H₁(K/⟨g⟩) 的 ℚ 秩与 p-挠（p ＝ 2, 3）。

辖域：K 面集同 `does_the_handshake_live_in_no_single_copy.py`；G ＝ 保 K 面集的带号坐标置换（24 元）；
      商链复形 ＝ 单形的 ⟨g⟩ 轨道，定向号由顶点置换给出（自由作用时合法）。

预注册（运行前写）：
  F  自由的循环子群：⟨−I⟩（阶 2，已知）· ⟨−C₃⟩（阶 6，含 −I 与 C₃²……）——⚠ ⟨−C₃⟩ ⊇ ⟨C₃⟩，C₃ 绕体对角，
     固定该对角上的两个角位 ⟹ ⟨−C₃⟩ **不自由**。故预言：自由的循环子群只有 ⟨−I⟩。FAIL 格：另有自由者。
  D  对每个自由的 ⟨g⟩：H₁(K/⟨g⟩) 的 ℚ 秩 0，且 p-挠位数与 ord(g) 的 p-部分一致（ℤ/ord(g)）。FAIL 格：不一致
     （⟹ 定理的前提或商复形实现有误）。
  探索：非自由的 ⟨g⟩（有不动单形）照算商链复形的 H₁ 并报，但不入判（商链复形此时不计商空间同调）。
"""
import io
import itertools
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
SRC = BASE + "why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT = BASE + "does_the_quotient_record_one_digit_of_the_group_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def rank_mod(rows, p):
    piv = {}
    rank = 0
    for r in rows:
        r = {c: v % p for c, v in r.items() if v % p}
        while r:
            c = max(r)
            if c in piv:
                pr = piv[c]
                f = r[c] * pow(pr[c], p - 2, p) % p
                for cc, vv in pr.items():
                    r[cc] = (r.get(cc, 0) - f * vv) % p
                    if r[cc] == 0:
                        del r[cc]
            else:
                piv[c] = r
                rank += 1
                break
    return rank


def act(g, v):
    perm, s = g
    return tuple(s[i] * v[perm[i]] for i in range(3))


def compose(g, h):
    basis = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    img = [act(g, act(h, e)) for e in basis]
    perm, sg = [None] * 3, [None] * 3
    for j, e in enumerate(img):
        for i in range(3):
            if e[i]:
                perm[i], sg[i] = j, e[i]
    return tuple(perm), tuple(sg)


E = ((0, 1, 2), (1, 1, 1))


def powers(g):
    out, x = [E], g
    while x != E:
        out.append(x)
        x = compose(g, x)
    return out


def oriented(s, f):
    im = [f(v) for v in s]
    srt = sorted(im)
    perm = [srt.index(x) for x in im]
    inv = sum(1 for i in range(len(perm)) for j in range(i + 1, len(perm)) if perm[i] > perm[j])
    return tuple(srt), (-1) ** inv


def quotient_h1(S, grp):
    rep_of = {}
    reps = {}
    for s in sorted(S):
        if s in rep_of:
            continue
        for g in grp:
            t, sg = oriented(s, lambda v: act(g, v))
            if t not in rep_of:
                rep_of[t] = (s, sg)
        reps.setdefault(len(s) - 1, []).append(s)
    idx = {n: {s: i for i, s in enumerate(reps.get(n, []))} for n in range(4)}

    def mat(n):
        rows = []
        for s in reps.get(n, []):
            row = Counter()
            for i in range(len(s)):
                r, sg = rep_of[s[:i] + s[i + 1:]]
                row[idx[n - 1][r]] += (-1) ** i * sg
            rows.append(dict(row))
        return rows
    M1, M2 = mat(1), mat(2)
    out = {}
    for name, p in (("Q", 1000003), ("F2", 2), ("F3", 3)):
        r1, r2 = rank_mod(M1, p), rank_mod(M2, p)
        b0 = len(idx[0]) - r1
        b1 = len(idx[1]) - r1 - r2
        out[name] = (b0, b1)
    return out


def main():
    src = io.open(SRC, encoding="utf-8").read()
    MARK = "print(" + chr(34) + chr(92) + "n[G1]"
    ns = {"itertools": itertools, "Counter": Counter}
    exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
    loc_B, f8inv, FANO = ns["loc_B"], ns["f8inv"], ns["FANO"]
    TWIN = {frozenset(f8inv(x) for x in L) for L in FANO}
    faces = set()
    for b in range(8):
        for L in FANO | TWIN:
            f = frozenset(loc_B(b, x)[1:] for x in L)
            if len(f) == 3:
                faces.add(f)
    S = set()
    for f in faces:
        f = tuple(sorted(f))
        for k in (1, 2, 3):
            S |= set(itertools.combinations(f, k))
    FT = {tuple(sorted(f)) for f in faces}
    G = [(p, s) for p in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)
         if {tuple(sorted(act((p, s), v) for v in f)) for f in FT} == FT]
    assert len(G) == 24
    subs = {}
    for g in G:
        H = frozenset(powers(g))
        subs.setdefault(H, g)
    log(f"T_h 的循环子群：{len(subs)} 个（含平凡）")
    free_list = []
    F_ok, D_ok = True, True
    rows = Counter()
    for H, g in sorted(subs.items(), key=lambda kv: len(kv[0])):
        n = len(H)
        if n == 1:
            continue
        fixed = sum(1 for s in S for h in H if h != E and oriented(s, lambda v: act(h, v))[0] == s)
        q = quotient_h1(S, list(H))
        t2 = q["F2"][1] - q["Q"][1]
        t3 = q["F3"][1] - q["Q"][1]
        is_neg = g == ((0, 1, 2), (-1, -1, -1))
        free = fixed == 0
        if free:
            free_list.append(n)
            exp2 = 1 if n % 2 == 0 else 0
            exp3 = 1 if n % 3 == 0 else 0
            D_ok &= q["Q"][1] == 0 and t2 == exp2 and t3 == exp3
        rows[(n, "自由" if free else f"不动单形 {fixed}", f"H₁ ℚ秩 {q['Q'][1]}", f"2-挠 {t2}", f"3-挠 {t3}",
              "−I" if is_neg else "")] += 1
    for k, c in sorted(rows.items(), key=str):
        log(f"  ×{c} 阶 {k[0]} · " + " · ".join(x for x in k[1:] if x))
    F_ok = free_list == [2]
    log(f"F 自由的循环子群只有 ⟨−I⟩（实得阶 {free_list}）—— {'PASS' if F_ok else 'FAIL'}")
    log(f"D 自由者 H₁(K/⟨g⟩) ≅ ℤ/ord(g) —— {'PASS' if D_ok else 'FAIL'}")
    log(f"总判 : {'PASS' if (F_ok and D_ok) else 'FAIL'}")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
