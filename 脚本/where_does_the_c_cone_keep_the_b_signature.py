"""
where_does_the_c_cone_keep_the_b_signature.py

算什么：`W³` 新点锥表 ② 的 B 档（锥过 K[P]，P ＝ 8 个体对角位，K[P] ＝ ∂T₊ ⊔ ∂T₋）给签名 proj₂ ＝ 2、new₁ ＝ 1；
        C 档（单个新点锥过整个 K，即「以本周期全部为 link 的单个新点」）约化同调全 0。问 C 档上 B 档的 2＋1 如何读出。
        推导（运行前）：new₁ ＝ b₀(link) − 1，C 档 link ＝ K 连通 ⟹ 绝对同调读不到「1」；
        (L_C, L_B) 长正合列 ＋ H_*(L_C) ＝ 0 ⟹ H_{n+1}(L_C, L_B) ≅ H_n(L_B)；切除 ⟹ H_{n+1}(L_C, L_B) ≅ H_n(K, K[P])；
        K[P] → K 的长正合列 ⟹ H₁(K, K[P]) ≅ H̃₀(K[P]) ＝ 𝔽₂（两分支），H₂(K, K[P]) ＝ 29 − 2 ＝ 27。
        本脚本把这几步逐个实算。

辖域：K ＝ W³ 8 份之并（面集同 `does_the_handshake_live_in_no_single_copy.py`，组合边界）；O 为新顶点；𝔽₂；
      L_B ＝ K ∪ O∗K[P]，L_C ＝ K ∪ O∗K。全量（单个对象）。

预注册（运行前写）：
  G  复现闸：H_*(K) ＝ (1, 0, 29)；K[P] 恰 8 面、两分支、各为球面（H ＝ (1,0,1)）；H_*(L_B) 的 b₁ ＝ 1、b₂ ＝ 27；
     H̃_*(L_C) ＝ 0。
  C1 H_*(K, K[P]) ＝ (0, 1, 27)（n ＝ 0, 1, 2）。FAIL 格：任一不同。
  C2 H_*(L_C, L_B) ＝ (0, 0, 1, 27)（n ＝ 0..3），且与 C1 逐度错一位相等；L_B 的新圈在 L_C 中为边界。FAIL 格：任一不同。
  C3 K 中无一棱连 T₊ 的顶点与 T₋ 的顶点 ⟹ 相对 1-类的任一代表（T₊ → T₋ 的路径）必经 P 外的顶点（轴位，r² ＝ 1）；
     最短代表长度 ＝ 2。FAIL 格：存在 T₊–T₋ 直连棱。
"""
import io
import itertools
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
SRC = BASE + "why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT = BASE + "where_does_the_c_cone_keep_the_b_signature_results.txt"
_LOG = []
O = ("O",)


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def rank2(vs):
    piv = {}
    for v in vs:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    return len(piv)


def closure(tops):
    S = set()
    for s in tops:
        s = tuple(sorted(s, key=repr))
        for k in range(1, len(s) + 1):
            for f in itertools.combinations(s, k):
                S.add(frozenset(f))
    return S


def rel_homology(X, A, top=4):
    """𝔽₂ 上 H_n(X, A)，X ⊇ A 为单形集合（frozenset）。返回 [b_0..b_top]。"""
    rel = [s for s in X if s not in A]
    by = {}
    for s in rel:
        by.setdefault(len(s) - 1, []).append(s)
    idx = {n: {s: i for i, s in enumerate(sorted(by.get(n, []), key=lambda s: sorted(map(repr, s))))}
           for n in range(top + 2)}
    ranks = {}
    for n in range(1, top + 2):
        cols = []
        for s in idx[n]:
            v = 0
            for f in itertools.combinations(s, n):
                f = frozenset(f)
                if f in idx[n - 1]:
                    v |= 1 << idx[n - 1][f]
            cols.append(v)
        ranks[n] = rank2(cols)
    return [len(idx[n]) - ranks.get(n, 0) - ranks.get(n + 1, 0) for n in range(top + 1)]


def main():
    src = io.open(SRC, encoding="utf-8").read()
    MARK = "print(" + chr(34) + chr(92) + "n[G1]"
    ns = {"itertools": itertools, "Counter": Counter}
    exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
    loc_B, f8inv = ns["loc_B"], ns["f8inv"]
    FANO = ns["FANO"]
    TWIN = {frozenset(f8inv(x) for x in L) for L in FANO}
    faces = set()
    for b in range(8):
        for L in FANO | TWIN:
            faces.add(frozenset(loc_B(b, x)[1:] for x in L))
    faces = {f for f in faces if len(f) == 3}
    K = closure(faces)
    V = {next(iter(s)) for s in K if len(s) == 1}
    P = {v for v in V if sum(c * c for c in v) == 3}
    KP = {s for s in K if s <= P}
    empty = frozenset()

    def absolute(X):
        return rel_homology(X, set(), 3)

    hK = absolute(K)
    hKP = absolute(KP)
    KP_faces = [s for s in KP if len(s) == 3]
    LB = K | {s | {O} for s in KP} | {frozenset({O})}
    LC = K | {s | {O} for s in K} | {frozenset({O})}
    hLB = absolute(LB)
    hLC = absolute(LC)
    G = (hK[:3] == [1, 0, 29] and len(KP_faces) == 8 and hKP[:3] == [2, 0, 2] and hLB[1] == 1
         and hLB[2] == 27 and hLC[:4] == [1, 0, 0, 0])
    log(f"G 复现闸：H(K) {hK[:3]} · K[P] 面 {len(KP_faces)} H {hKP[:3]} · H(L_B) {hLB[:4]} · H(L_C) {hLC[:4]}"
        f" —— {'PASS' if G else 'FAIL'}")

    hKrel = rel_homology(K, KP, 3)
    C1 = hKrel[:3] == [0, 1, 27]
    log(f"C1 H(K, K[P]) ＝ {hKrel[:3]} —— {'PASS' if C1 else 'FAIL'}")

    hCB = rel_homology(LC, LB, 4)
    C2 = hCB[:4] == [0, 0, 1, 27] and hCB[1:4] == [0] + hKrel[1:3]
    log(f"C2 H(L_C, L_B) ＝ {hCB[:4]}（与 C1 错一位）—— {'PASS' if C2 else 'FAIL'}")

    # 两分支
    comps = []
    for v in P:
        for c in comps:
            if any(frozenset({v, w}) in KP for w in c):
                c.add(v)
                break
        else:
            comps.append({v})
    merged = True
    while merged:
        merged = False
        for a, b in itertools.combinations(range(len(comps)), 2):
            if any(frozenset({x, y}) in KP for x in comps[a] for y in comps[b]):
                comps[a] |= comps.pop(b)
                merged = True
                break
    cross = [s for s in K if len(s) == 2 and len(comps) == 2
             and len(s & comps[0]) == 1 and len(s & comps[1]) == 1]
    mids = [v for v in V - P
            if any(frozenset({v, x}) in K for x in comps[0]) and any(frozenset({v, y}) in K for y in comps[1])]
    C3 = len(comps) == 2 and not cross and len(mids) > 0
    log(f"C3 K[P] 分支 {len(comps)}（{[len(c) for c in comps]} 点）· T₊–T₋ 直连棱 {len(cross)} · "
        f"可作中转的轴位 {len(mids)}/6（最短代表长 2）—— {'PASS' if C3 else 'FAIL'}")
    log(f"总判 : {'PASS' if (G and C1 and C2 and C3) else 'FAIL'}")
    io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


if __name__ == "__main__":
    main()
