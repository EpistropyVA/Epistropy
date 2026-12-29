"""W² · Part A。给定主代表坐标和两侧核线，逐类比较不交族及其核。

重算每族七个四面体的相对内部相交数和在模二同调上消掉的线。
见证和链环给出的两份侧核都从同一张输入表读取，逐行查它们相合。
本程序不重建嵌入分类和侧核表，也不计算原程序中另一个问题 Part B。

族、φ 与逐类读数取自同名程序的 Part A。消元及输入格式取自
do_the_heegaard_kernels_decide_which_W2_pairs_fit.py，有理相交测试取自
which_W2_new_wholes_fit_in_realization_B.py。直接给出 K1 的十四面，
与 which_two_sets_does_the_new_point_cone.py 中的 W² 单份标号相同。
"""
import itertools
from pathlib import Path
import re
from collections import Counter

from gmpy2 import mpq

BASE = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name(Path(__file__).stem + "_results.txt")
SWEEP_RES = BASE / "does_W2_168_stay_out_under_every_torus_embedding_results.txt"
HK_RES = BASE / "do_the_heegaard_kernels_decide_which_W2_pairs_fit_results.txt"
LINES = ("a", "b", "a+b")
LN = dict(enumerate(LINES, 1))

V = list(range(1, 8))
EIDX = {edge: i for i, edge in enumerate(itertools.combinations(V, 2))}
F = sorted([t for t in itertools.combinations(V, 3) if t[0] ^ t[1] ^ t[2] == 0]
           + [(1, 2, 4), (1, 3, 6), (1, 5, 7), (2, 3, 7), (2, 5, 6), (3, 4, 5), (4, 6, 7)])


def emask(es):
    m = 0
    for (x, y) in es:
        m ^= 1 << EIDX[tuple(sorted((x, y)))]
    return m


def cyc_mask(vs):
    return emask([(vs[i], vs[(i + 1) % len(vs)]) for i in range(len(vs))])


def echelon(vecs):
    basis = {}
    for v in vecs:
        for h in sorted(basis, reverse=True):
            if (v >> h) & 1:
                v ^= basis[h]
        if v:
            h = v.bit_length() - 1
            # 回代保持完全约化
            for k in list(basis):
                if (basis[k] >> h) & 1:
                    basis[k] ^= v
            basis[h] = v
    return basis


def reduce_(v, basis):
    for h in sorted(basis, reverse=True):
        if (v >> h) & 1:
            v ^= basis[h]
    return v


B1 = [emask([(f[0], f[1]), (f[0], f[2]), (f[1], f[2])]) for f in F]
B1E = echelon(B1)
FSET = set(F)
nonface = [t for t in itertools.combinations(V, 3) if t not in FSET]
_nz = [(t, reduce_(cyc_mask(list(t)), B1E)) for t in nonface]
_nz = [x for x in _nz if x[1]]
BA = _nz[0]
BB = next(x for x in _nz if x[1] != BA[1])
REP = {1: cyc_mask(list(BA[0])), 2: cyc_mask(list(BB[0]))}
REP[3] = REP[1] ^ REP[2]
assert (BA[0], BB[0]) == ((1, 2, 5), (1, 2, 6)) and len(B1E) == 13


def solve_square(A, b):
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = None
        for r in range(c, n):
            if M[r][c] != 0:
                piv = r
                break
        if piv is None:
            return None
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c] / pv
                M[r] = [M[r][j] - f * M[c][j] for j in range(n + 1)]
    return [M[i][n] / M[i][i] for i in range(n)]


def relint_intersect(P, Q):
    """P,Q: 单形顶点坐标列表。relint(P)∩relint(Q)≠∅ ?"""
    for ax in range(3):
        if max(p[ax] for p in P) < min(q[ax] for q in Q):
            return False
        if max(q[ax] for q in Q) < min(p[ax] for p in P):
            return False
    k1, k2 = len(P), len(Q)
    n = k1 + k2
    Z0 = P[0][0] - P[0][0]   # 与输入同域的 0、1
    O1 = Z0 + 1
    rows = []
    for ax in range(3):
        rows.append([p[ax] for p in P] + [-q[ax] for q in Q] + [Z0])
    rows.append([O1] * k1 + [Z0] * k2 + [O1])
    rows.append([Z0] * k1 + [O1] * k2 + [O1])
    M = rows
    rk = 0
    for c in range(n):
        piv = None
        for r in range(rk, 5):
            if M[r][c] != 0:
                piv = r
                break
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        pv = M[rk][c]
        M[rk] = [x / pv for x in M[rk]]
        for r in range(5):
            if r != rk and M[r][c] != 0:
                f = M[r][c]
                M[r] = [M[r][j] - f * M[rk][j] for j in range(n + 1)]
        rk += 1
    for r in range(rk, 5):
        if M[r][n] != 0:
            return False
    A = [M[r][:n] for r in range(rk)]
    b = [M[r][n] for r in range(rk)]
    covered = [False] * n
    for basis in itertools.combinations(range(n), rk):
        sol = solve_square([[A[r][j] for j in basis] for r in range(rk)], b)
        if sol is None:
            continue
        if any(s < 0 for s in sol):
            continue
        for j, s in zip(basis, sol):
            if s > 0:
                covered[j] = True
        if all(covered):
            return True
    return all(covered)


def dc(u, v, n=7):
    d = (u - v) % n
    return min(d, n - d)


def families_z7():
    n = 7
    A0 = [tuple(sorted((i % n, (i + 1) % n, (i + 3) % n))) for i in range(n)]
    B0 = [tuple(sorted((i % n, (i + 2) % n, (i + 3) % n))) for i in range(n)]
    fams = {}
    for d in (1, 2, 3):
        fam = []
        for i in range(n):
            hj = [j for j in range(n) if len(set(A0[i]) & set(B0[j])) == 2
                  and dc(*sorted(set(A0[i]) & set(B0[j]))) == d]
            assert len(hj) == 1
            fam.append(tuple(sorted(set(A0[i]) | set(B0[hj[0]]))))
        assert len(set(fam)) == 7
        fams[d] = fam
    return set(A0) | set(B0), fams


def isos(T0):
    out = []
    for p in itertools.permutations(range(7)):
        phi = dict(zip(V, p))
        if {tuple(sorted(phi[x] for x in f)) for f in F} == T0:
            out.append(phi)
    return out


def fam_kernel(tets):
    tri2 = set(F)
    for t in tets:
        tri2 |= set(itertools.combinations(t, 3))
    Bs = echelon([emask([(f[0], f[1]), (f[0], f[2]), (f[1], f[2])]) for f in tri2])
    return [LN[k] for k in (1, 2, 3) if reduce_(REP[k], Bs) == 0]


def setup_families():
    T0, fz = families_z7()
    ISO = isos(T0)
    phi = ISO[0]
    inv = {z: v for v, z in phi.items()}
    fam = {d: [tuple(sorted(inv[z] for z in t)) for t in fz[d]] for d in (1, 2, 3)}
    cyc = {d: [tuple(sorted((inv[(k * d) % 7], inv[((k + 1) * d) % 7]))) for k in range(7)] for d in (1, 2, 3)}
    ker = {d: fam_kernel(fam[d]) for d in (1, 2, 3)}
    # 换 φ：族集合是否不变（只换名）
    base = {frozenset(fam[d]) for d in (1, 2, 3)}
    same = 0
    for ph in ISO:
        iv = {z: v for v, z in ph.items()}
        s = {frozenset(tuple(sorted(iv[z] for z in t)) for t in fz[d]) for d in (1, 2, 3)}
        same += s == base
    return dict(phi=phi, n_iso=len(ISO), iso_same=same, fam=fam, cyc=cyc, ker=ker)


def load_coords():
    txt = SWEEP_RES.read_text(encoding="utf-8")
    coords = []
    for line in txt.splitlines():
        m = re.match(r"\s*类(\d+)：(.*?)\s*(?:‖|$)", line)   # 类 24 无第二代表，行内无 ‖
        if m:
            pts = dict((int(v), (int(x), int(y), int(z)))
                       for v, x, y, z in re.findall(r"(\d):\((-?\d+),(-?\d+),(-?\d+)\)", m.group(2)))
            coords.append((int(m.group(1)), pts))
    return coords


def load_ell():
    """HK 结果第 1 节：类 → (ℓ_in, ℓ_out, {线: (n, fit)}, {线: (内, 外)})。只收见证 = 链环的行。"""
    out = {}
    pat = re.compile(r"^\| (\d+) \| (\d+)/(\d+) \| (\d+)/(\d+) \| (\d+)/(\d+) \| \w+ \| "
                     r"(\d+)/(\d+)/(\d+)/(\d+) \| (\d+)/(\d+)/(\d+)/(\d+) \| (\d+)/(\d+)/(\d+)/(\d+) \| "
                     r"\['([ab+]+)'\]·\['([ab+]+)'\] \| \['([ab+]+)'\]·\['([ab+]+)'\] \|")
    for line in HK_RES.read_text(encoding="utf-8").splitlines():
        m = pat.match(line)
        if not m:
            continue
        g = m.groups()
        k = int(g[0])
        assert g[19] == g[20] and g[21] == g[22], line
        fit = {LINES[t]: (int(g[1 + 2 * t]), int(g[2 + 2 * t])) for t in range(3)}
        io_ = {LINES[t]: (int(g[7 + 4 * t]), int(g[8 + 4 * t])) for t in range(3)}
        assert k not in out and g[19] != g[21] and g[19] in LINES and g[21] in LINES
        out[k] = (g[19], g[21], fit, io_)
    return out


def partA(FS, coords, ELL):
    rows = []
    for clsno, P in coords:
        cq = {v: tuple(mpq(x) for x in P[v]) for v in P}
        ov = {}
        for d in (1, 2, 3):
            ov[d] = sum(1 for t1, t2 in itertools.combinations(FS["fam"][d], 2)
                        if relint_intersect([cq[v] for v in t1], [cq[v] for v in t2]))
        win = [d for d in (1, 2, 3) if ov[d] == 0]
        lin, lout, _, _ = ELL[clsno]
        third = [x for x in LINES if x not in (lin, lout)][0]
        fam_of = {FS["ker"][d][0]: d for d in (1, 2, 3)}
        rows.append(dict(cls=clsno, ov=ov, win=win, lin=lin, lout=lout, third=third,
                         win_ker=[FS["ker"][d][0] for d in win],
                         dout=fam_of[lout], d3=fam_of[third]))
    return rows


def partA_lines(FS, rowsA):
    L = []
    log = L.append
    a1 = [r["cls"] for r in rowsA if len(r["win"]) != 1]
    a2 = [r["cls"] for r in rowsA if len(r["win"]) == 1 and r["win_ker"][0] != r["lin"]]
    kers_bij = sorted(FS["ker"][d][0] for d in (1, 2, 3)) == sorted(LINES) and all(len(FS["ker"][d]) == 1 for d in (1, 2, 3))
    a3 = [r["cls"] for r in rowsA if len(r["win"]) == 1 and not (r["dout"] != r["win"][0] and r["d3"] not in (r["win"][0], r["dout"]))]
    # ℓ_out 所属族在两个输家里的相交对数名次
    rank = Counter()
    for r in rowsA:
        if len(r["win"]) != 1:
            continue
        losers = [d for d in (1, 2, 3) if d != r["win"][0]]
        o_out, o_3 = r["ov"][r["dout"]], r["ov"][r["d3"]]
        rank["ℓ_out 族相交更少" if o_out < o_3 else ("相等" if o_out == o_3 else "ℓ_out 族相交更多")] += 1
    J = lambda b: "PASS" if b else "FAIL"
    log("=" * 78)
    log("Part A 结论表 · 族与侧（72 主代表）")
    log("=" * 78)
    log("| 检查 | FAIL 格 | 读数 | 判 |")
    log("|---|---|---|---|")
    log(f"| A1 一族独赢 | 任一坐标两两不交族数 ≠ 1 | 违例 {len(a1)}/72 {a1[:10]} · 独赢族数分布 {dict(Counter(len(r['win']) for r in rowsA))} | {J(not a1)} |")
    log(f"| A2 独赢族即内核 | 任一坐标独赢族核 ≠ ℓ_in | 违例 {len(a2)}/{sum(1 for r in rowsA if len(r['win']) == 1)} {a2[:10]} | {J(not a2)} |")
    log(f"| A3 第三线即剩族 | 第三线 ≠ 非独赢·非 ℓ_out 族的核 | 违例 {len(a3)}/72 {a3[:10]} · 族核是 族→线 双射：{kers_bij}（⟹ A2 成立时 A3 与「ℓ_out 属某输家族」按构造成立，已由前述条件推出） | {J(not a3)}（按构造） |")
    log(f"| 回归 Császár（类 1） | 相交对数 ≠ 18/0/8 · 核 ≠ a+b/b/a | {[rowsA[0]['ov'][d] for d in (1, 2, 3)]} · {[FS['ker'][d] for d in (1, 2, 3)]} | "
        f"{J([rowsA[0]['ov'][d] for d in (1, 2, 3)] == [18, 0, 8] and [FS['ker'][d] for d in (1, 2, 3)] == [['a+b'], ['b'], ['a']])} |")
    log(f"| 换 φ 族集合不变 | 42 个 φ 中任一给出不同族集合 | 相同 {FS['iso_same']}/{FS['n_iso']} | {J(FS['iso_same'] == FS['n_iso'])} |")
    log("")
    log(f"两个输家族里 ℓ_out 所属族的相交对数名次：{dict(rank)}")
    log(f"独赢族 d 分布：{dict(Counter(r['win'][0] for r in rowsA if len(r['win']) == 1))} · "
        f"(ℓ_in, ℓ_out) 族对分布：{dict(Counter((r['win'][0] if r['win'] else None, r['dout']) for r in rowsA))}")
    log(f"φ（K1 → Z/7，42 取第一个）：{FS['phi']}")
    for d in (1, 2, 3):
        log(f"  F_{d}：{FS['fam'][d]} · 核 {FS['ker'][d]} · C_{d} 棱 {FS['cyc'][d]}")
    log("辖域：72 类主代表坐标；族与核是 K1 组合量（与坐标无关），只有相交对数随坐标变；ℓ_in/ℓ_out 读自 HK 结果第 1 节。")
    log("")
    log("A · 逐类")
    log("| 类 | F1 相交对 | F2 | F3 | 独赢族 | 其核 | ℓ_in | ℓ_out（族） | 第三线（族） | A1 | A2 | A3 |")
    log("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rowsA:
        w = r["win"]
        log(f"| {r['cls']} | {r['ov'][1]} | {r['ov'][2]} | {r['ov'][3]} | {w} | {r['win_ker']} | {r['lin']} | "
            f"{r['lout']}（F{r['dout']}） | {r['third']}（F{r['d3']}） | {J(len(w) == 1)} | "
            f"{J(len(w) == 1 and r['win_ker'][0] == r['lin'])} | {J(r['cls'] not in a3)} |")
    return L, dict(a1=a1, a2=a2, a3=a3)


def main():
    if not __debug__:
        raise RuntimeError("需要启用断言")
    fs = setup_families()
    coords = load_coords()
    ell = load_ell()
    assert [c for c, _ in coords] == sorted(ell) == list(range(1, 73))
    assert all(sorted(pts) == V for _, pts in coords)
    assert fs["n_iso"] == fs["iso_same"] == 42
    assert sorted(fs["ker"].values()) == sorted([[v] for v in LINES])
    rows = partA(fs, coords, ell)
    lines, errors = partA_lines(fs, rows)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:15]))
    assert not any(errors.values()) and not any("| FAIL |" in line for line in lines)
    assert {(row["lin"], row["lout"]) for row in rows} == set(itertools.permutations(LINES, 2))


if __name__ == "__main__":
    main()
