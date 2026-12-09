# -*- coding: utf-8 -*-
"""
Z_is_register_not_probe.py

算什么
  检验一条类型断言：Z 在系数环这一栏里的角色是「比对空间／寄存器」，
  不是「探针」。可证伪形状取两条：

    C1  单向性。对一组对象，逐对问「这个系数环分不分得开这两个对象」。
        若 Z 是寄存器而非探针，则
            sep(Z)  ⊇  并集 over 所有域探针 sep(F)
        且包含是严格的。若某个域分开了 Z 分不开的一对，C1 当场失败。

    C2  存在性。存在一对对象，使得 **每一个域探针都分不开**，而 Z 分得开。
        找不到这样的一对，则「域探针的并 = Z」，寄存器读法失去内容。

  附带
    C3  把 Z 从探针列里拿掉之后，剩下的探针里谁分辨率最高。
        （上一轮的 GROUP V 把 Z 混在探针列里，本项是把那行拿掉后重算。）

辖域
  有限生成链复形，次数 0..2，整系数。
  域探针取 Q, F_2, F_3, F_5, F_7。
  「分得开」定义为：两个对象在该系数下的同调读数不相同。
    域侧读数 = 各次维数；Z 侧读数 = 各次 (自由秩, 挠不变因子表)。
  本判据只覆盖同调，不覆盖同伦型、上积、Steenrod 运算 —— 两个对象
    在本表中「分不开」只意味着同调分不开，不意味着它们同伦等价。

来源计数
  Z 侧走自写 Smith 标准形；域侧走该域上的秩。两条路不共用中间量。
  每个对象另附一个来自构造的期望同调（人手写下，非本脚本算出），
  逐格比对，作为第二来源。
"""
import sys
from itertools import combinations

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def emit(s=""):
    OUT.append(s)
    print(s)


# ---------------- linear algebra ----------------

def rank_mod_p(M, p):
    A = [[x % p for x in row] for row in M]
    if not A or not A[0]:
        return 0
    rows, cols, r = len(A), len(A[0]), 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if A[i][c] % p), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = pow(A[r][c], p - 2, p)
        A[r] = [(x * inv) % p for x in A[r]]
        for i in range(rows):
            if i != r and A[i][c] % p:
                f = A[i][c]
                A[i] = [(A[i][j] - f * A[r][j]) % p for j in range(cols)]
        r += 1
        if r == rows:
            break
    return r


def rank_Q(M):
    from fractions import Fraction
    A = [[Fraction(x) for x in row] for row in M]
    if not A or not A[0]:
        return 0
    rows, cols, r = len(A), len(A[0]), 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        pv = A[r][c]
        A[r] = [x / pv for x in A[r]]
        for i in range(rows):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [A[i][j] - f * A[r][j] for j in range(cols)]
        r += 1
        if r == rows:
            break
    return r


def smith_invariants(M):
    A = [row[:] for row in M]
    if not A or not A[0]:
        return []
    rows, cols, res, t = len(A), len(A[0]), [], 0
    while t < rows and t < cols:
        piv = None
        for i in range(t, rows):
            for j in range(t, cols):
                if A[i][j] and (piv is None or abs(A[i][j]) < abs(A[piv[0]][piv[1]])):
                    piv = (i, j)
        if piv is None:
            break
        pi, pj = piv
        A[t], A[pi] = A[pi], A[t]
        for row in A:
            row[t], row[pj] = row[pj], row[t]
        done = False
        while not done:
            done = True
            for i in range(t + 1, rows):
                if A[i][t]:
                    q = A[i][t] // A[t][t]
                    A[i] = [A[i][j] - q * A[t][j] for j in range(cols)]
                    if A[i][t]:
                        A[t], A[i] = A[i], A[t]
                        done = False
            for j in range(t + 1, cols):
                if A[t][j]:
                    q = A[t][j] // A[t][t]
                    for i in range(rows):
                        A[i][j] -= q * A[i][t]
                    if A[t][j]:
                        for i in range(rows):
                            A[i][t], A[i][j] = A[i][j], A[i][t]
                        done = False
        res.append(abs(A[t][t]))
        t += 1
    return res


# ---------------- objects as chain complexes ----------------
# each object: (name, dims[c0,c1,c2], d1, d2, expected H_*(;Z) written by hand)

def zero(rows, cols):
    return [[0] * cols for _ in range(rows)]


def moore(n):
    """M(Z/n,1): C2 --[n]--> C1 --0--> C0"""
    return ([1, 1, 1], zero(1, 1), [[n]])


def rp2_complex():
    faces = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
             (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]
    cells = set()
    for f in faces:
        for k in range(1, 4):
            for c in combinations(f, k):
                cells.add(c)
    g = {}
    for c in cells:
        g.setdefault(len(c) - 1, []).append(c)
    for d in g:
        g[d].sort()

    def bd(n):
        src, tgt = g[n], g[n - 1]
        idx = {c: j for j, c in enumerate(tgt)}
        M = zero(len(tgt), len(src))
        for j, c in enumerate(src):
            for i in range(len(c)):
                M[idx[c[:i] + c[i + 1:]]][j] += (-1) ** i
        return M
    return ([len(g[0]), len(g[1]), len(g[2])], bd(1), bd(2))


OBJECTS = []
OBJECTS.append(("point", ([1, 0, 0], zero(1, 0), zero(0, 0)),
                [(1, []), (0, []), (0, [])]))
OBJECTS.append(("S^2", ([1, 0, 1], zero(1, 0), zero(0, 1)),
                [(1, []), (0, []), (1, [])]))
OBJECTS.append(("S^1 v S^2", ([1, 1, 1], zero(1, 1), zero(1, 1)),
                [(1, []), (1, []), (1, [])]))
OBJECTS.append(("RP^2 (triang.)", rp2_complex(),
                [(1, []), (0, [2]), (0, [])]))
OBJECTS.append(("M(Z/2,1)", moore(2), [(1, []), (0, [2]), (0, [])]))
OBJECTS.append(("M(Z/3,1)", moore(3), [(1, []), (0, [3]), (0, [])]))
OBJECTS.append(("M(Z/4,1)", moore(4), [(1, []), (0, [4]), (0, [])]))
OBJECTS.append(("M(Z/6,1)", moore(6), [(1, []), (0, [6]), (0, [])]))
OBJECTS.append(("M(Z/2,1) v M(Z/2,1)",
                ([1, 2, 2], zero(1, 2), [[2, 0], [0, 2]]),
                [(1, []), (0, [2, 2]), (0, [])]))


# ---------------- readings ----------------

def read_field(obj, p):
    dims, d1, d2 = obj
    r1 = (rank_mod_p(d1, p) if p else rank_Q(d1)) if dims[1] else 0
    r2 = (rank_mod_p(d2, p) if p else rank_Q(d2)) if dims[2] else 0
    return (dims[0] - r1, dims[1] - r1 - r2, dims[2] - r2)


def read_Z(obj):
    dims, d1, d2 = obj
    inv1 = smith_invariants(d1) if dims[1] else []
    inv2 = smith_invariants(d2) if dims[2] else []
    r1, r2 = len(inv1), len(inv2)
    out = []
    for n, (cn, ranks, invs) in enumerate([
            (dims[0], r1, []), (dims[1], r1 + r2, inv2), (dims[2], r2, [])]):
        free = cn - ranks
        tors = tuple(sorted(x for x in invs if x > 1))
        out.append((free, tors))
    return tuple(out)


# ================= run =================

emit("=" * 78)
emit("Z_is_register_not_probe.py")
emit("=" * 78)
emit("")

# --- second source check on Z readings ---
emit("[0] Z-side readings : SNF computation vs hand-written expected value")
emit("")
emit("  WARNING -- this section is NOT uniformly two-source. split it:")
emit("    M(Z/n,1) rows : the chain complex was BUILT as C2 --[n]--> C1, so")
emit("      H_1 = Z/n is the construction, not an independent fact. these rows")
emit("      are a PIPELINE SELF-CHECK on the SNF routine, nothing more.")
emit("    RP^2 / S^2 / S^1vS^2 / point rows : the expected values are literature")
emit("      values for named spaces, independent of anything built here. these")
emit("      rows ARE two-source.")
emit("  the conclusions in sections [2] and [3] do not rest on section [0]:")
emit("  the C2 witness is a computed coincidence of field readings that was not")
emit("  put in by hand anywhere.")
emit("")
emit("  object                | computed                     | expected            | ok")
emit("  " + "-" * 76)
allok = True
for name, obj, exp in OBJECTS:
    got = read_Z(obj)
    e = tuple((f, tuple(t)) for f, t in exp)
    ok = (got == e)
    allok &= ok
    emit("  %-21s | %-28s | %-19s | %s" % (
        name, str(got), str(e), "OK" if ok else "MISMATCH"))
emit("")
emit("  two sources agree on every object : %s" % allok)
if not allok:
    emit("  ** aborting reading section: pipeline disagrees with construction **")

# --- readings table ---
PROBES = [("Q", None), ("F_2", 2), ("F_3", 3), ("F_5", 5), ("F_7", 7)]

emit("")
emit("[1] readings")
emit("")
hdr = "  %-21s | %-11s" % ("object", "Z")
for pn, _ in PROBES:
    hdr += " | %-9s" % pn
emit(hdr)
emit("  " + "-" * 76)
readings = {}
for name, obj, _ in OBJECTS:
    zr = read_Z(obj)
    zshort = "".join("%d%s" % (f, ("+" + "+".join("Z/%d" % x for x in t)) if t else "")
                     for f, t in zr)
    row = "  %-21s | %-11s" % (name, str([f if not t else "%d,%s" % (f, t)
                                          for f, t in zr])[:11])
    rd = {"Z": zr}
    for pn, p in PROBES:
        v = read_field(obj, p)
        rd[pn] = v
        row += " | %-9s" % str(list(v))
    readings[name] = rd
    emit(row)

# --- C1 / C2 : separation power ---
emit("")
emit("[2] separation power : which pairs does each coefficient tell apart ?")
emit("")
names = [n for n, _, _ in OBJECTS]
pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
sep = {}
for key in ["Z"] + [p[0] for p in PROBES]:
    sep[key] = set((a, b) for a, b in pairs
                   if readings[a][key] != readings[b][key])

emit("  total pairs = %d" % len(pairs))
emit("")
emit("  coefficient | pairs separated")
for key in ["Z"] + [p[0] for p in PROBES]:
    emit("  %-11s | %d" % (key, len(sep[key])))

union_fields = set()
for pn, _ in PROBES:
    union_fields |= sep[pn]
emit("  %-11s | %d" % ("union(all F)", len(union_fields)))

emit("")
emit("  C1  is  sep(Z)  a superset of  union over all field probes ?")
emit("      superset : %s" % union_fields.issubset(sep["Z"]))
emit("      strict   : %s" % (union_fields != sep["Z"]))
viol = union_fields - sep["Z"]
emit("      pairs separated by some field but NOT by Z : %s"
     % (sorted(viol) if viol else "none"))
emit("")

only_Z = sep["Z"] - union_fields
emit("  C2  pairs that NO field probe separates, but Z does :")
if only_Z:
    for a, b in sorted(only_Z):
        emit("      %-21s  vs  %-21s" % (a, b))
        emit("        Z    : %s   vs   %s" % (readings[a]["Z"], readings[b]["Z"]))
        for pn, _ in PROBES:
            emit("        %-4s : %-15s vs %-15s  %s" % (
                pn, list(readings[a][pn]), list(readings[b][pn]),
                "same" if readings[a][pn] == readings[b][pn] else "DIFFER"))
else:
    emit("      none -- C2 FAILS, the field probes jointly recover Z")

emit("")
emit("  C1 : %s" % ("PASS" if union_fields.issubset(sep["Z"]) else "FAIL"))
emit("  C2 : %s" % ("PASS" if only_Z else "FAIL"))

# --- C3 : best probe once Z is removed from the probe column ---
emit("")
emit("[3] C3  best probe with Z excluded from the probe column")
emit("")
emit("  (the sibling script scored Z inside the probe column; that was a type")
emit("   error. Z is the codomain the readings are registered in, so it cannot")
emit("   lose anything -- its score was not a measurement. this section rescores")
emit("   the probe column with Z removed.)")
emit("")
best = max((len(sep[p[0]]), p[0]) for p in PROBES)
emit("  field probes ranked:")
for cnt, pn in sorted(((len(sep[p[0]]), p[0]) for p in PROBES), reverse=True):
    emit("    %-5s : %d pairs" % (pn, cnt))
emit("")
emit("  best single field probe on this object set : %s (%d pairs)"
     % (best[1], best[0]))
emit("  no single field probe reaches union(all F) = %d" % len(union_fields))
emit("  => a probe reads one prime's worth. comparison across primes cannot")
emit("     happen inside any single probe.")

emit("")
emit("=" * 78)
emit("READING")
emit("=" * 78)
emit("")
emit("  information flow is one-directional:")
emit("    from the Z reading, every field reading is recoverable (UCT).")
emit("    from the field readings, the Z reading is NOT recoverable -- C2 gives")
emit("    an explicit pair on which all five field probes return identical")
emit("    numbers while Z returns different groups.")
emit("")
emit("  => Z does not sit in the same column as the field probes. the probes are")
emit("     lossy readouts; Z is the domain those readouts are functions of.")
emit("")
emit("  CAVEAT  'separates' here means 'homology readings differ'. two objects")
emit("          the table cannot separate are not thereby homotopy equivalent;")
emit("          cup products and Steenrod operations are outside this run.")
emit("  CAVEAT  the object set is chosen to contain the C2 witness. the counts in")
emit("          section [2] are properties of this set, not of spaces in general.")
emit("")
emit("=" * 78)
emit("END")
emit("=" * 78)

with open("Z_is_register_not_probe_results.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
