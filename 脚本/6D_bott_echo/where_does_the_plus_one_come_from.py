# -*- coding: utf-8 -*-
"""period 2 的 β₂(C⁺)−β₂(C⁻)=+1 从哪来？排 v₈ 的 3/2 从哪来？（#10 · #14 · #16 同批）

对象：§30 对称化 25V（do_volume_defects_cross_periods.py 的 model_sym 同构造：锥集照抄 ·
Step 4 末加 12 张 cube 面 · Step 8 v₁₆/v₂₆ 两锥顶）。σ ＝ 反足 a→a⊕7 ＋ v↔v±10，v₈ 不动。
C^± 的基：轨道基 s ± sgn·σs（σ 定集的单形按其符号落一侧）；β_d^± ＝ dim − rank∂_d − rank∂_{d+1}。

写脚本前从 LES 推出的预言（H_n(X,A) ≅ H̃_{n−1}(L)⊕H̃_{n−1}(σL)，L＝v₁₃ 在 A 里的 link，
σ 交换两项 ⟹ 相对同调是正则表示）：
  P10a  β₂(L)＝1，生成元是 12 张 cube 面的定向和 α（S²）。
  P10b  σ#α ＝ −α：反足在 S² 上度 (−1)³＝−1 ⟹ α 纯 C⁻，[α]≠0 于 H₂(A)。
        ⟹ δ 的像落 C⁻ 一维 ⟹ β₂ 差 ＝ a⁻−a⁺ ＝ 1 且 β₃ 差 ＝ 1。+1 来源 ＝ cube 面球面的反足度。
  P10c  消融：删 cube 面（其余照抄）⟹ Step 5–7 β₂ 差 ＝ 0。
        FAIL ⟺ 无 cube 面时 +1 仍在 ⟹ P10b 不是来源。
  P10d  对照：删 v₈（triage 指定的消融臂），只读数，不预言。
  P16   12 个轨道逐个排：只有 v₈ 保 +1。依据：排 v₈ 时 H₂(闭合) ≅ H̃₁(lk v₈)；
        lk v₈ ＝ Q₃（立方体 1-骨架）⟹ β＝5 ；σ 自由作用 Q₃ ⟹ 迹 ＝ 1 ⟹ 3/2。
        FAIL ⟺ 别的轨道也 ±差 1，或 lk v₈ ≠ Q₃。
  P14   4D 开放下排 v₈：β₂ 仍 5（3/2，H₂ 只依赖 ∂₂ ∂₃）；读 β₃ 与 β₃^±。
        triage 预言：β₃ ≠ 77/76；β₃＝0 ⟹ 排 v₈ 路线不走悬挂抬升。
校准：Step 4 6/6 · Step 5–7 14/13 20/19 25/24 · β₃ 1/0 1/0 2/1 · K-close 3D 79/79 · 4D 24/25 · 排 v₈ 3/2。
臂：𝔽₃ · 𝔽₅ 同跑（奇特征都有 C^±）；轨道基与 do_volume_defects 的投影算子是两种写法，后者是归档读数。
"""
import os
import time
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
out = []


def say(s=""):
    print(s, flush=True)
    out.append(s)


CUBE_E = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
CUBE_FACES = [(0, 1, 3), (0, 2, 3), (4, 5, 7), (4, 6, 7), (0, 2, 6), (0, 4, 6),
              (1, 3, 7), (1, 5, 7), (2, 3, 7), (2, 6, 7), (0, 1, 5), (0, 4, 5)]
SYM = [(1, [(9, {3, 5, 6}), (19, {4, 2, 1})]),
       (2, [(10, {1, 2, 4, 9}), (20, {6, 5, 3, 19})]),
       (3, [(11, {0, 3, 5, 6}), (21, {7, 4, 2, 1})]),
       (4, [(12, {0, 1, 2, 3, 4, 5, 6, 9, 10, 11}), (22, {7, 6, 5, 4, 3, 2, 1, 19, 20, 21})]),
       (5, [(13, {0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11}), (23, {0, 1, 2, 3, 4, 5, 6, 7, 19, 20, 21})]),
       (6, [(14, {0, 1, 2, 4, 5, 6, 9, 10, 11}), (24, {1, 2, 3, 5, 6, 7, 19, 20, 21})]),
       (7, [(15, {0, 1, 2, 3, 4, 5, 6, 7, 9, 11}), (25, {0, 1, 2, 3, 4, 5, 6, 7, 19, 21})])]


def sigma(v):
    return v ^ 7 if v < 8 else (8 if v == 8 else (v + 10 if v <= 16 else v - 10))


class K:
    def __init__(self, pent, faces=True, drop=()):
        self.pent, self.faces, self.drop = pent, faces, set(drop)
        self.s = set()

    def add(self, *vs):
        if self.drop & set(vs):
            return
        self.s.add(tuple(sorted(vs)))

    def has(self, *vs):
        return tuple(sorted(vs)) in self.s

    def verts(self):
        return sorted(s[0] for s in self.s if len(s) == 1)

    def cone(self, v, S):
        if v in self.drop:
            return
        S = sorted(x for x in S if x not in self.drop)
        self.add(v)
        for x in S:
            self.add(v, x)
        for r in (2, 3) + ((4,) if self.pent else ()):
            for q in combinations(S, r):
                if self.has(*q):
                    self.add(v, *q)

    def face(self, *vs):
        for k in range(1, len(vs) + 1):
            for c in combinations(vs, k):
                self.add(*c)


def build(step, pent=False, faces=True, drop=()):
    c = K(pent, faces, drop)
    for i in range(9):
        c.add(i)
    for a, b in CUBE_E:
        c.add(a, b)
    for i in range(8):
        c.add(8, i)
    for a, b in CUBE_E:
        c.add(a, b, 8)
    for st, cones in SYM:
        if st > step:
            break
        for v, S in cones:
            c.cone(v, S)
        if st == 4 and faces:
            for f in CUBE_FACES:
                c.face(*f)
    return c


def rank_mod(cols, p):
    piv = {}
    rank = 0
    for col in cols:
        c = {k: v % p for k, v in col.items() if v % p}
        while c:
            l = max(c)
            if l not in piv:
                inv = pow(c[l], p - 2, p)
                piv[l] = {k: v * inv % p for k, v in c.items()}
                rank += 1
                break
            q = piv[l]
            f = c[l]
            for k, v in q.items():
                nv = (c.get(k, 0) - f * v) % p
                if nv:
                    c[k] = nv
                else:
                    c.pop(k, None)
    return rank


def perm_sign(seq):
    s = 1
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                s = -s
    return s


def act(s):
    img = tuple(sigma(v) for v in s)
    return tuple(sorted(img)), perm_sign(img)


def bd_chain(chain, p):
    res = {}
    for s, c in chain.items():
        for j in range(len(s)):
            f = s[:j] + s[j + 1:]
            res[f] = (res.get(f, 0) + c * (-1) ** j) % p
    return {k: v for k, v in res.items() if v}


def to_idx(chains):
    idx = {}
    res = []
    for ch in chains:
        col = {}
        for k, v in ch.items():
            col[idx.setdefault(k, len(idx))] = v
        res.append(col)
    return res


def eigenbasis(simps, eps, p):
    res = []
    seen = set()
    for s in simps:
        if s in seen:
            continue
        t, sg = act(s)
        seen.add(s)
        seen.add(t)
        if t == s:
            if sg == eps:
                res.append({s: 1})
        else:
            res.append({s: 1, t: (eps * sg) % p})
    return res


def betti_total(c, p, top=4):
    by = {d: sorted(s for s in c.s if len(s) == d + 1) for d in range(0, top + 2)}
    rk = {0: 0}
    for d in range(1, top + 2):
        rk[d] = rank_mod(to_idx([bd_chain({s: 1}, p) for s in by[d]]), p) if by[d] else 0
    return tuple(len(by[d]) - rk[d] - rk[d + 1] for d in range(0, top + 1))


def betti_split(c, p, top=4):
    """返回 ((β₀⁺..),(β₀⁻..))。c 须 σ 不变。"""
    by = {d: sorted(s for s in c.s if len(s) == d + 1) for d in range(0, top + 2)}
    res = []
    for eps in (1, -1):
        dim = {}
        rk = {0: 0}
        for d in range(0, top + 2):
            B = eigenbasis(by[d], eps, p) if by[d] else []
            dim[d] = len(B)
            if d >= 1:
                rk[d] = rank_mod(to_idx([bd_chain(b, p) for b in B]), p) if B else 0
        res.append(tuple(dim[d] - rk[d] - rk[d + 1] for d in range(0, top + 1)))
    return tuple(res)


def is_sigma_inv(c):
    return all(act(s)[0] in c.s for s in c.s)


def fmt(sp):
    return " ".join(f"β{d} {a}/{b}" for d, (a, b) in enumerate(zip(*sp)))


def kernel(hi, p):
    """∂ 在 hi（d-单形列表）上的核的一组基，chain 用 dict。"""
    piv = {}
    ker = []
    lo_idx = {}
    for s in hi:
        col = {}
        for f, v in bd_chain({s: 1}, p).items():
            col[lo_idx.setdefault(f, len(lo_idx))] = v
        rec = {s: 1}
        while col:
            l = max(col)
            if l not in piv:
                inv = pow(col[l], p - 2, p)
                piv[l] = ({k: v * inv % p for k, v in col.items()}, {k: v * inv % p for k, v in rec.items()})
                break
            q, qr = piv[l]
            f = col[l]
            for k, v in q.items():
                nv = (col.get(k, 0) - f * v) % p
                if nv:
                    col[k] = nv
                else:
                    col.pop(k, None)
            for k, v in qr.items():
                nv = (rec.get(k, 0) - f * v) % p
                if nv:
                    rec[k] = nv
                else:
                    rec.pop(k, None)
        if not col:
            ker.append(rec)
    return ker


def sigma_chain(ch, p):
    res = {}
    for s, c in ch.items():
        t, sg = act(s)
        res[t] = (res.get(t, 0) + c * sg) % p
    return {k: v for k, v in res.items() if v}


def add_chain(a, b, x, y, p):
    res = {}
    for k, v in a.items():
        res[k] = v * x % p
    for k, v in b.items():
        res[k] = (res.get(k, 0) + v * y) % p
    return {k: v for k, v in res.items() if v}


def rank_mod_chains(chains, p):
    return rank_mod(to_idx(chains), p)


def link(c, v):
    lk = set()
    for s in c.s:
        if v in s and len(s) > 1:
            lk.add(tuple(x for x in s if x != v))
    return lk


def is_Q3(lk):
    ve = sorted(s for s in lk if len(s) == 2)
    vv = sorted(s[0] for s in lk if len(s) == 1)
    hi = [s for s in lk if len(s) >= 3]
    return vv == list(range(8)) and ve == sorted(CUBE_E) and not hi


def main():
    t0 = time.time()
    for p in (3, 5):
        say(f"\n======== 𝔽{p} ========")
        say("校准：每步 C⁺/C⁻（3D 封顶）")
        expect = {4: ((6, 6), (0, 0)), 5: ((14, 13), (1, 0)), 6: ((20, 19), (1, 0)), 7: ((25, 24), (2, 1))}
        for st in (4, 5, 6, 7):
            c = build(st)
            assert is_sigma_inv(c)
            sp = betti_split(c, p)
            say(f"  Step {st}: {fmt(sp)}")
            got = ((sp[0][2], sp[1][2]), (sp[0][3], sp[1][3]))
            assert got == expect[st], (st, got)

        # #10
        A = build(4)
        S13 = sorted(SYM[4][1][0][1])
        L = {s for s in A.s if set(s) <= set(S13)}
        tri = sorted(s for s in L if len(s) == 3)
        Z = kernel(tri, p)
        B2L = [bd_chain({s: 1}, p) for s in sorted(x for x in L if len(x) == 4)]
        # H₂(L)：Z 模 B₂(L)
        r0 = rank_mod_chains(B2L, p) if B2L else 0
        H2L = []
        cur = list(B2L)
        for z in Z:
            if rank_mod_chains(cur + [z], p) > rank_mod_chains(cur, p) if cur else True:
                H2L.append(z)
                cur.append(z)
        say(f"\n#10 L＝lk(v₁₃,A)：顶点 {len([s for s in L if len(s) == 1])} · 边 {len([s for s in L if len(s) == 2])} · 面 {len(tri)} · 四面体 {len([s for s in L if len(s) == 4])}")
        say(f"  dim Z₂(L) {len(Z)} · rank B₂(L) {r0} · β₂(L) {len(H2L)}（P10a 预言 1）")
        BA = [bd_chain({s: 1}, p) for s in sorted(x for x in A.s if len(x) == 4)]
        rBA = rank_mod_chains(BA, p) if BA else 0

        def in_BA(z):
            return (rank_mod_chains(BA + [z], p) if BA else (1 if z else 0)) == rBA

        faces = {tuple(sorted(f)) for f in CUBE_FACES}
        for z in H2L:
            sz = sigma_chain(z, p)
            plus = add_chain(z, sz, pow(2, p - 2, p), pow(2, p - 2, p), p)
            minus = add_chain(z, sz, pow(2, p - 2, p), (-pow(2, p - 2, p)) % p, p)
            supp = set(z)
            say(f"  生成元支撑 {len(supp)} 面 · 全是 cube 面 {supp <= faces} · σ#z＝−z {sz == {k: (-v) % p for k, v in z.items()}} · σ#z＝z {sz == z}")
            say(f"  [z]≠0 于 H₂(A)：{not in_BA(z)} · [π⁺z]≠0：{not in_BA(plus) if plus else False} · [π⁻z]≠0：{not in_BA(minus) if minus else False}")

        # 消融
        say("\nP10c 消融 · 无 cube 面：")
        for st in (4, 5, 6, 7):
            c = build(st, faces=False)
            assert is_sigma_inv(c)
            say(f"  Step {st}: {fmt(betti_split(c, p))}")
        say("P10d 对照 · 删 v₈：")
        for st in (4, 5, 6, 7):
            c = build(st, drop={8})
            assert is_sigma_inv(c)
            say(f"  Step {st}: {fmt(betti_split(c, p))}")
        say("交叉 · 无 cube 面 且 删 v₈：")
        for st in (5, 7):
            c = build(st, faces=False, drop={8})
            say(f"  Step {st}: {fmt(betti_split(c, p))}")

        # #16 · #14
        K7 = build(7)
        lk8 = link(K7, 8)
        say(f"\nP16 lk(v₈, Step 7) ＝ Q₃：{is_Q3(lk8)}")
        Q = K(False)
        Q.s = set(lk8)
        assert is_sigma_inv(Q)
        spQ = betti_split(Q, p)
        say(f"  Q₃ 直读 C^±：{fmt(spQ)}（预言 β₁ 3/2：χ(Q₃)＝−4，σ 自由 ⟹ 商 χ＝−2 ⟹ H₁⁺＝3，H₁⁻＝5−3＝2）")
        assert (spQ[0][1], spQ[1][1]) == (3, 2)
        L8 = K(False)
        L8.s = {s for s in K7.s if 8 not in s}
        say(f"  K−v₈ 的 β {betti_total(L8, p)}（H₁＝0 ⟹ H₂(闭合) ≅ H̃₁(lk v₈)）")
        verts = K7.verts()
        orbits = sorted({tuple(sorted({v, sigma(v)})) for v in verts}, key=lambda o: (len(o), o))
        say(f"  轨道数 {len(orbits)}（预期 12）")
        assert len(orbits) == 12
        rows = []
        for O in orbits:
            for pent in (False, True):
                c = build(7, pent=pent)
                ex = [v for v in c.verts() if v not in O]
                c.cone(16, ex)
                c.cone(26, ex)
                assert is_sigma_inv(c)
                sp = betti_split(c, p)
                b2p, b2m = sp[0][2], sp[1][2]
                if not pent:
                    rows.append((O, b2p + b2m, b2p - b2m))
                say(f"  排 {O} {'4D 开放' if pent else '3D 封顶'}: {fmt(sp)} · β₂ 差 {b2p - b2m}")
        keep = [r for r in rows if r[2] != 0]
        say(f"  β₂ 差≠0 的轨道 {[r[0] for r in keep]}（P16 预言只有 (8,)）· 最小 β₂ 在 {min(rows, key=lambda r: r[1])}")

        # K-close 4D 对照
        c = build(7, pent=True)
        ex = c.verts()
        c.cone(16, ex)
        c.cone(26, ex)
        say(f"\n对照 K-close 4D 开放：{fmt(betti_split(c, p))}（校准 β₃ 24/25）")
        c3 = build(7)
        ex = c3.verts()
        c3.cone(16, ex)
        c3.cone(26, ex)
        say(f"对照 K-close 3D 封顶：{fmt(betti_split(c3, p))}（校准 β₃ 79/79）")
        say(f"  {time.time() - t0:.1f}s")
    with open(os.path.join(HERE, "where_does_the_plus_one_come_from_results.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
