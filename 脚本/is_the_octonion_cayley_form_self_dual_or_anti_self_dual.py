"""
Cayley 4-形式在 14-flat 链上是自对偶还是反自对偶（整数精确，自包含）。

对象：F2^3 的 8 点 0..7（加法 = 异或）；14 个 flat（XOR 和为零的 4 点集，7 个含 0、7 个不含）；
7 条 Fano 线（非零点三元组）；线定向 lambda（每线一个循环序，共 128 种）；
由 lambda 定的 8 维代数（e0=1, e_x^2=-1, 沿循环序 e_x e_y=+e_z，反序取负）。
「交错的 lambda」= 结合子在基向量上对前两位、后两位皆反对称者。
链：14 个 flat 升序 4 元组上的整数系数。
  W_lambda：含 0 的 flat {0,x,y,z} 取 0*(x->y->z) 的号（线 {x,y,z} 的 lambda 循环序里 x,y,z 循环 => +1）；
            不含 0 的 flat U+t 取 U 的号经 x->x^t 推前并升序重排乘置换号（对所有 t 检验结果一致）。
  R_lambda：含 0 的 flat 同 W，不含 0 的取 -W。
  对偶 *e_F = sgn(F,Fc) e_Fc。
  Phi_lambda：升序 (p,q,r,s)：p=0 取 phi=<e_q,e_r e_s>；p!=0 取 psi=1/2<e_p,(e_q e_r)e_s - e_q(e_r e_s)>。
  「对 4 变元全反对称」的检验定义：psi 在全部 7^4 个虚单位有序 4 元组上全反对称（含重复为 0），
  phi 在全部 7^3 个有序 3 元组上全反对称；含 0 的 flat 由 phi 承担（0 放第一位是该公式的定义）。

预注册（先于计算）：
 P1 全部 128 lambda：*W=W，*R=-R。
 P2 16 个交错 lambda：Phi 支撑恰 14 flat、系数 +-1、全反对称。
 P3 16 个交错 lambda：Phi 属 {W,R}。 （号约定备案：若不成立，报 psi 取负的变体）
 P4 恰 8 个 Phi=W、8 个 Phi=R；lambda -> 反向 lambda 把两类对换。
 P5 标准表（先核交错）属 R 类。
 D1（证伪格，预期不成立）：16 个交错 lambda 全有 Phi=W。
 Q1 两类各 8 与「无公共块 STS 伙伴 B」（A=Fano 线集；B 为 {1..7} 上与 A 无公共块的 STS(7)，
    B 的各块按「每条边与 A 的走向相反」定向，须逐块一致 => lambda 能延拓为 ℤ-闭）的关系。
 Q2 非交错 112 lambda 上 Phi 是否仍全反对称（报反例数）。

读数写入同目录 *_results.txt（每项一行：预期 · 读数 · PASS/FAIL）。
辖域：仅此 F2^3 / 128 个 lambda / 上列各格；不涉其他文档。
"""
import itertools, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "is_the_octonion_cayley_form_self_dual_or_anti_self_dual_results.txt")

LINES = sorted(tuple(sorted(t)) for t in itertools.combinations(range(1, 8), 3) if t[0] ^ t[1] ^ t[2] == 0)
assert len(LINES) == 7
LINE_OF = {frozenset(l): i for i, l in enumerate(LINES)}
FLATS = [t for t in itertools.combinations(range(8), 4) if t[0] ^ t[1] ^ t[2] ^ t[3] == 0]
assert len(FLATS) == 14


def perm_sign(seq):
    s = 1
    n = len(seq)
    for i in range(n):
        for j in range(i + 1, n):
            if seq[i] > seq[j]:
                s = -s
    return s


def cyc_order(lam, i):
    a, b, c = LINES[i]
    return (a, b, c) if not (lam >> i) & 1 else (a, c, b)


def is_cyclic(order, t):
    return any(tuple(order[(k + j) % 3] for j in range(3)) == tuple(t) for k in range(3))


class Alg:
    def __init__(self, lam):
        self.lam = lam
        T = [[None] * 8 for _ in range(8)]
        for x in range(8):
            for y in range(8):
                if x == 0:
                    T[x][y] = (1, y)
                elif y == 0:
                    T[x][y] = (1, x)
                elif x == y:
                    T[x][y] = (-1, 0)
                else:
                    z = x ^ y
                    o = cyc_order(lam, LINE_OF[frozenset((x, y, z))])
                    T[x][y] = (1 if is_cyclic(o, (x, y, z)) else -1, z)
        self.T = T

    def mulv(self, u, v):
        r = [0] * 8
        for x in range(8):
            if u[x]:
                for y in range(8):
                    if v[y]:
                        s, z = self.T[x][y]
                        r[z] += s * u[x] * v[y]
        return r

    def assoc(self, x, y, z):
        e = lambda k: [1 if i == k else 0 for i in range(8)]
        a = self.mulv(self.mulv(e(x), e(y)), e(z))
        b = self.mulv(e(x), self.mulv(e(y), e(z)))
        return [p - q for p, q in zip(a, b)]

    def alternating(self):
        for x in range(8):
            for y in range(8):
                for z in range(8):
                    A = self.assoc(x, y, z)
                    if any(p + q for p, q in zip(A, self.assoc(y, x, z))): return False
                    if any(p + q for p, q in zip(A, self.assoc(x, z, y))): return False
        return True

    def phi(self, q, r, s):
        sg, z = self.T[r][s]
        return sg if z == q else 0

    def psi2(self, p, q, r, s):  # 2*psi，整数
        A = self.assoc_basis(q, r, s)
        return A[p]

    def assoc_basis(self, q, r, s):
        # (e_q e_r) e_s - e_q (e_r e_s)
        return self.assoc(q, r, s)

    def Phi(self, sign_psi=1):
        ch = {}
        for f in FLATS:
            p, q, r, s = f
            if p == 0:
                v = self.phi(q, r, s)
            else:
                v2 = self.psi2(p, q, r, s)
                assert v2 % 2 == 0
                v = sign_psi * v2 // 2
            if v: ch[f] = v
        return ch

    def antisym_ok(self):
        bad = 0
        for t in itertools.product(range(1, 8), repeat=3):
            v = self.phi(*t)
            if len(set(t)) < 3:
                if v: bad += 1
            else:
                if v != perm_sign(t) * self.phi(*sorted(t)): bad += 1
        for t in itertools.product(range(1, 8), repeat=4):
            v = self.psi2(*t)
            if len(set(t)) < 4:
                if v: bad += 1
            else:
                if v != perm_sign(t) * self.psi2(*sorted(t)): bad += 1
        return bad == 0


def sline(lam, line):  # +1 若 line=(x,y,z) 在 lam 循环序下循环
    return 1 if is_cyclic(cyc_order(lam, LINE_OF[frozenset(line)]), line) else -1


def sort_sign(t):
    return perm_sign(t), tuple(sorted(t))


def W_chain(lam):
    ch = {}
    for F in FLATS:
        if 0 in F:
            ch[F] = sline(lam, F[1:])
        else:
            vals = set()
            for t in F:
                U = sorted(f ^ t for f in F)
                line = tuple(U[1:])
                s = sline(lam, line)
                tup = (t,) + tuple(x ^ t for x in line)
                ps, key = sort_sign(tup)
                assert key == F
                vals.add(ps * s)
            assert len(vals) == 1, "平移不一致"
            ch[F] = vals.pop()
    return ch


def R_chain(lam):
    W = W_chain(lam)
    return {F: (v if 0 in F else -v) for F, v in W.items()}


def dual(ch):
    out = {}
    for F, v in ch.items():
        Fc = tuple(x for x in range(8) if x not in F)
        out[Fc] = out.get(Fc, 0) + perm_sign(F + Fc) * v
    return out


def neg(ch): return {F: -v for F, v in ch.items()}


def full(ch): return {F: ch.get(F, 0) for F in FLATS}


def all_sts7():
    pts = range(1, 8)
    triples = list(itertools.combinations(pts, 3))
    res = []

    def rec(used, chosen, start):
        if len(chosen) == 7:
            res.append(list(chosen)); return
        # 最小未覆盖对
        for pr in itertools.combinations(pts, 2):
            if pr not in used: break
        else:
            return
        for t in triples:
            if pr[0] in t and pr[1] in t:
                ps = set(itertools.combinations(t, 2))
                if ps & used: continue
                rec(used | ps, chosen + [t], 0)
    rec(set(), [], 0)
    return res


def edge_dir_A(lam, u, v):  # A 在边 u,v 上的走向：+1 表 u->v
    o = cyc_order(lam, LINE_OF[frozenset((u, v, u ^ v))])
    i = o.index(u)
    return 1 if o[(i + 1) % 3] == v else -1


def extends(lam, B):
    for blk in B:
        u, v, w = blk
        req = [-edge_dir_A(lam, a, b) for a, b in ((u, v), (v, w), (w, u))]
        if len(set(req)) != 1: return False
    return True


def main():
    lines = []
    npass = 0

    def rec(name, exp, read, ok):
        nonlocal npass
        lines.append(f"{name} · 预期 {exp} · 读数 {read} · {'PASS' if ok else 'FAIL'}")

    # P1
    okW = okR = 0
    for lam in range(128):
        W, R = W_chain(lam), R_chain(lam)
        if full(dual(W)) == full(W): okW += 1
        if full(dual(R)) == full(neg(R)): okR += 1
    p1 = okW == 128 and okR == 128
    rec("P1", "128/128 自对偶 W、128/128 反自对偶 R", f"*W=W {okW}/128，*R=-R {okR}/128", p1)

    algs = {lam: Alg(lam) for lam in range(128)}
    alt = [lam for lam in range(128) if algs[lam].alternating()]
    rev = lambda l: l ^ 127
    altinfo = f"交错 {len(alt)} 个（预期 16），对反向封闭 {all(rev(l) in alt for l in alt)}"

    # P2
    p2cnt = 0
    for lam in alt:
        Phi = algs[lam].Phi()
        if set(Phi) == set(FLATS) and all(abs(v) == 1 for v in Phi.values()) and algs[lam].antisym_ok(): p2cnt += 1
    p2 = len(alt) == 16 and p2cnt == 16
    rec("P2", "16/16 支撑=14 flat、系数±1、全反对称", f"{p2cnt}/{len(alt)}；{altinfo}", p2)

    # P3 / P4
    cls = {}
    for lam in alt:
        Phi = full(algs[lam].Phi()); W = full(W_chain(lam)); R = full(R_chain(lam))
        cls[lam] = 'W' if Phi == W else ('R' if Phi == R else '?')
    p3 = all(c in 'WR' for c in cls.values())
    nW = sum(c == 'W' for c in cls.values()); nR = sum(c == 'R' for c in cls.values())
    rec("P3", "16/16 属 {W,R}", f"W {nW}，R {nR}，其他 {16 - nW - nR}", p3)
    swap = all(rev(l) in cls and cls[rev(l)] != cls[l] and cls[l] in 'WR' and cls[rev(l)] in 'WR' for l in alt)
    p4 = nW == 8 and nR == 8 and swap
    rec("P4", "8 W + 8 R；反向对换两类", f"W {nW}，R {nR}，反向对换 {swap}", p4)
    # 号约定变体
    var = {}
    for sp in (1, -1):
        c = {'W': 0, 'R': 0, '?': 0}
        for lam in alt:
            Phi = full(algs[lam].Phi(sp)); W = full(W_chain(lam)); R = full(R_chain(lam))
            c['W' if Phi == W else ('R' if Phi == R else '?')] += 1
        var[sp] = c
    rec("号约定备案", "仅当 P3 落空才需", f"psi 取+：{var[1]}；psi 取-：{var[-1]}", True)

    # P5
    tab = [(1, 2, 1, 3), (1, 4, 1, 5), (1, 6, 1, 7), (2, 4, 1, 6), (2, 5, -1, 7), (3, 4, -1, 7), (3, 5, -1, 6)]
    lam5 = 0
    for x, y, s, z in tab:
        o = (x, y, z) if s == 1 else (y, x, z)
        a, b, c = LINES[LINE_OF[frozenset((x, y, z))]]
        bit = 0 if is_cyclic(o, (a, b, c)) else 1
        lam5 |= bit << LINE_OF[frozenset((x, y, z))]
    A5 = algs[lam5]
    ok_tab = all(A5.T[x][y] == (s, z) for x, y, s, z in tab)
    isalt = lam5 in alt
    c5 = cls.get(lam5, 'n/a')
    rec("P5", "标准表交错且 Phi=R", f"表复现 {ok_tab}，交错 {isalt}，类 {c5}", ok_tab and isalt and c5 == 'R')

    # D1
    d1 = all(c == 'W' for c in cls.values())
    rec("D1", "不成立（16 个全 W 为假）", f"全 W = {d1}（W {nW}/16）", not d1)

    # Q1
    A = [tuple(l) for l in LINES]
    Aset = {frozenset(l) for l in A}
    stsB = [B for B in all_sts7() if not ({frozenset(b) for b in B} & Aset)]
    nsts = len(all_sts7())
    per_lam = {lam: [bi for bi, B in enumerate(stsB) if extends(lam, B)] for lam in range(128)}
    ext_all = sum(len(v) for v in per_lam.values())
    cnt_alt = {len(per_lam[l]) for l in alt}
    per_B = []
    for bi, B in enumerate(stsB):
        ls = [l for l in alt if bi in per_lam[l]]
        cW = sum(cls[l] == 'W' for l in ls); cR = sum(cls[l] == 'R' for l in ls)
        pm = all((rev(l) in ls) for l in ls)
        per_B.append((len(ls), cW, cR, pm))
    n_ext_any = sum(1 for l in range(128) if per_lam[l])
    rec("Q1", "（不预设）", f"STS(7) 共 {nsts}，与 A 无公共块 {len(stsB)}；能延拓的 lambda {n_ext_any}/128，(lambda,B) 对 {ext_all}；"
        f"交错 lambda 各有 B 数集合 {sorted(cnt_alt)}；每个 B 上交错 lambda (数,W,R,±同在) = {per_B}", True)

    # Q2
    na = [l for l in range(128) if l not in alt]
    bad = sum(1 for l in na if not algs[l].antisym_ok())
    rec("Q2", "（不预设）", f"非交错 {len(na)} 个中 Phi 不全反对称 {bad} 个", True)

    npass = sum(1 for l in lines if l.split(' · ')[0] in ('P1', 'P2', 'P3', 'P4', 'P5') and l.endswith('PASS'))
    head = f"Cayley 形式：P1–P5 PASS {npass}/5 · D1 {'不成立' if not d1 else '成立'} · 两类 {nW}/{nR}"
    txt = head + "\n" + "\n".join(lines) + "\n"
    with open(OUT, "w", encoding="utf-8") as f: f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
