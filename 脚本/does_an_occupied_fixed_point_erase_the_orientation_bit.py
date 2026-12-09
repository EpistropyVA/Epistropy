"""
does_an_occupied_fixed_point_erase_the_orientation_bit.py

算什么：W³ 上「符号盲记录恰一位」（`what_does_the_sign_blind_quotient_record.py`，四对象皆含 K，来源数 1）的
        修正版定律——定向那一位被记下 ⟺ 符号对合的不动集不碰复形（原点空）——在不含 K 的载体上测。
        T ＝ W² 单份 K₇ 环面（面 {i,i+1,i+3}、{i,i+2,i+3}，i ∈ ℤ/7），对合 s : x ↦ −x（固定顶点 0，
        并整体翻转 {1,6}、{2,5}、{3,4} 三棱）⟹ 不动集碰复形，原点（0）被占。对照 O ＝ 正八面体边界（缺陷八面体），
        −I 自由。对合有整体保持的单形 ⟹ 先做重心细分 Sd，再取商链复形（细分后不动单形逐点不动）。

辖域：两个对象；𝔽₂、ℚ（模大素数）秩；2-挠 ＝ 𝔽₂ 与 ℚ Betti 之差逐度剥离。

预注册（运行前写）：
  G  闸：Sd(T) Betti (1,2,1)、Sd(O) (1,0,1)；细分后对合整体保持的单形皆逐点不动。
  P1 T/s：H ＝ (ℤ, 0, ℤ)（枕套 S²，椭圆对合商，文献值）⟹ 2-挠 0 位。FAIL 格：任何 2-挠。
  P2 O/−I：H₁ ＝ ℤ/2（ℝP²）⟹ 一位（Cartan–Leray，定理；本格只是读数器对照）。
  ⟹ 若 P1、P2 皆 PASS：「原点被占 ⟹ 零位、原点空且自由 ⟹ 一位」在一个不含 K 的载体上成立。
"""
import itertools
from collections import Counter

OUT = ("D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
       "does_an_occupied_fixed_point_erase_the_orientation_bit_results.txt")
_LOG = []
P = 1000003


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def rank_mod(rows, p):
    piv, rank = {}, 0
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


def sd(faces):
    """重心细分：新顶点 ＝ 原单形（frozenset），新单形 ＝ 旗。返回极大单形列表（frozenset 的元组）。"""
    tops = []
    for f in faces:
        f = tuple(sorted(f))
        for perm in itertools.permutations(f):
            chain = tuple(frozenset(perm[:k]) for k in range(1, len(f) + 1))
            tops.append(chain)
    return tops


def closure(tops):
    S = set()
    for t in tops:
        for k in range(1, len(t) + 1):
            for c in itertools.combinations(t, k):
                S.add(tuple(sorted(c, key=lambda s: (len(s), sorted(map(repr, s))))))
    return S


def vkey(s):
    return (len(s), sorted(map(repr, s)))


def oriented(simplex, f):
    im = [f(v) for v in simplex]
    srt = sorted(im, key=vkey)
    perm = [srt.index(x) for x in im]
    inv = sum(1 for i in range(len(perm)) for j in range(i + 1, len(perm)) if perm[i] > perm[j])
    return tuple(srt), (-1) ** inv


def homology(S, f=None, top=2):
    """f 为 None：S 本身；否则 S/⟨f⟩ 的商链复形。返回 {'Q':[...], 'F2':[...]}。"""
    rep_of, reps = {}, {}
    for s in sorted(S, key=lambda t: [vkey(v) for v in t]):
        if s in rep_of:
            continue
        rep_of[s] = (s, 1)
        if f is not None:
            t, sg = oriented(s, f)
            if t != s:
                rep_of[t] = (s, sg)
            elif sg == -1:
                raise ValueError("翻转保持的单形——须细分")
        reps.setdefault(len(s) - 1, []).append(s)
    idx = {n: {s: i for i, s in enumerate(reps.get(n, []))} for n in range(top + 2)}
    mats = {}
    for n in range(1, top + 2):
        rows = []
        for s in reps.get(n, []):
            row = Counter()
            for i in range(len(s)):
                r, sg = rep_of[s[:i] + s[i + 1:]]
                row[idx[n - 1][r]] += (-1) ** i * sg
            rows.append(dict(row))
        mats[n] = rows
    out = {}
    for name, p in (("Q", P), ("F2", 2)):
        rk = {n: rank_mod(mats[n], p) for n in mats}
        out[name] = [len(idx[n]) - rk.get(n, 0) - rk.get(n + 1, 0) for n in range(top + 1)]
    t = []
    for n in range(top + 1):
        t.append(out["F2"][n] - out["Q"][n] - (t[n - 1] if n else 0))
    out["t2"] = t
    return out


def main():
    T = [frozenset(((i) % 7, (i + 1) % 7, (i + 3) % 7)) for i in range(7)] + \
        [frozenset(((i) % 7, (i + 2) % 7, (i + 3) % 7)) for i in range(7)]
    s_T = lambda x: (-x) % 7
    ax = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    O = [frozenset((a, b, c)) for a in ax[0:2] for b in ax[2:4] for c in ax[4:6]]
    s_O = lambda v: tuple(-c for c in v)

    rows = {}
    G = True
    for name, F, s in (("T", T, s_T), ("O", O, s_O)):
        S = closure(sd(F))
        lift = lambda simp, s=s: frozenset(s(x) for x in simp)
        # 细分后整体保持的单形须逐点不动
        bad = 0
        for t in S:
            im, _ = oriented(t, lift)
            if im == t and any(lift(v) != v for v in t):
                bad += 1
        h = homology(S)
        hq = homology(S, lift)
        rows[name] = (h, hq, bad)
        log(f"[{name}] Sd Betti ℚ {h['Q']} · 逐点不动闸违例 {bad} · 商 ℚ {hq['Q']} · 𝔽₂ {hq['F2']} · 2-挠各度 {hq['t2']}")
        G &= bad == 0
    G &= rows["T"][0]["Q"] == [1, 2, 1] and rows["O"][0]["Q"] == [1, 0, 1]
    P1 = rows["T"][1]["Q"] == [1, 0, 1] and sum(rows["T"][1]["t2"]) == 0
    P2 = rows["O"][1]["Q"][1] == 0 and rows["O"][1]["t2"][1] == 1
    log(f"G 闸 —— {'PASS' if G else 'FAIL'}")
    log(f"P1 T/(x↦−x)：(ℤ,0,ℤ)，零位 —— {'PASS' if P1 else 'FAIL'}")
    log(f"P2 O/−I：H₁ ＝ ℤ/2，一位 —— {'PASS' if P2 else 'FAIL'}")
    log(f"总判 : {'PASS' if (G and P1 and P2) else 'FAIL'}")
    open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
