# -*- coding: utf-8 -*-
"""
the_register_is_the_target_of_partial.py

算什么
  把系数短正合列 0 -> Z --x2--> Z -> F_2 -> 0 的连接同态 delta 在**链层**造出来，
  看它把 F_2 侧的读数送进 Z 侧的什么位置。

  链层配方（标准）：
    z 是 mod 2 的 n-闭链  ->  取整系数提升 z~（系数全取 0/1）
    -> d(z~) 逐项为偶（因为 z 是 mod 2 闭链）
    -> w := d(z~) / 2  是整系数 (n-1)-闭链
    -> delta[z] := [w]  属于 H_{n-1}(X;Z)

  两臂：
    阳性臂  RP^2（六点极小三角剖分）。H_1(;Z) = Z/2。
    阴性对照 八面体（S^2，可定向，无挠）。H_1(;Z) = 0 => delta 必须为零。
  报零之前先跑阳性对照，两臂同一段代码。

预注册（写在运行之前）
  P1  RP^2：dim ker(d_2 mod 2) = 1，生成元 = 全部十个面之和
  P2  RP^2：d(z~) 每一项属于 {0, +-2}   （非零项存在）
  P3  RP^2：w = d(z~)/2 满足 d_1 w = 0
  P4  RP^2：[w] != 0 in H_1(;Z)  —— 即 delta 非零，读数落进了挠
  P5  八面体：同一段代码走完，[w] = 0  —— 阴性对照必须给零
  P6  提升的选取无关性：换若干组面定向重跑，P4 的判定不变
  FALSIFICATION ARM: P4 与 P5 中任一给出与上表相反的值，本读法作废，照报。

辖域
  有限单纯复形；系数列固定为 0 -> Z --x2--> Z -> F_2 -> 0。
  同调侧（非上同调侧）；本脚本不构造 c_1，也不碰层系数——
  指数序列与本序列只是**同一类**算子（系数短正合列的连接同态）的两条不同实例，
  本脚本不主张两者之间有映射。
  [w] != 0 的判定经万有系数把「Z 侧非零」换成「mod 2 侧不在像里」，
    该换算是定理步，**不是独立臂**，已在读数中标注。

来源计数
  臂 A  阳性对象 RP^2 上的链层计算
  臂 B  阴性对象 S^2 上的同一段计算
  两臂共用代码，不共用对象；判定的分辨力来自两臂读数相反，
  而不是来自任一臂单独通过。
"""
import sys
from itertools import combinations

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def emit(s=""):
    OUT.append(s)
    print(s)


RP2_FACES = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
             (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]

# octahedron: vertices 1..6, 1/6 and 2/4 and 3/5 antipodal
OCTA_FACES = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 2),
              (6, 2, 3), (6, 3, 4), (6, 4, 5), (6, 5, 2)]


def closure(faces):
    cells = set()
    for f in faces:
        f = tuple(sorted(f))
        for k in range(1, len(f) + 1):
            for c in combinations(f, k):
                cells.add(c)
    return cells


def graded(cells):
    g = {}
    for c in cells:
        g.setdefault(len(c) - 1, []).append(c)
    for d in g:
        g[d].sort()
    return g


def boundary_matrix(g, n, face_signs=None):
    """d_n over Z. face_signs optionally flips the orientation of each n-cell."""
    if n < 1 or n not in g or (n - 1) not in g:
        return []
    src, tgt = g[n], g[n - 1]
    idx = {c: j for j, c in enumerate(tgt)}
    M = [[0] * len(src) for _ in range(len(tgt))]
    for j, c in enumerate(src):
        s = 1 if face_signs is None else face_signs[j]
        for i in range(len(c)):
            M[idx[c[:i] + c[i + 1:]]][j] += s * ((-1) ** i)
    return M


def rank_mod_p(M, p=2):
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


def nullspace_mod2(M, ncols):
    """Basis of ker(M) over F_2, M given as rows."""
    A = [[x % 2 for x in row] for row in M] if M else [[0] * ncols]
    rows = len(A)
    piv_of = {}
    r = 0
    for c in range(ncols):
        piv = next((i for i in range(r, rows) if A[i][c]), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        for i in range(rows):
            if i != r and A[i][c]:
                A[i] = [(A[i][j] + A[r][j]) % 2 for j in range(ncols)]
        piv_of[c] = r
        r += 1
    free = [c for c in range(ncols) if c not in piv_of]
    basis = []
    for fc in free:
        v = [0] * ncols
        v[fc] = 1
        for c, rr in piv_of.items():
            v[c] = A[rr][fc] % 2
        basis.append(v)
    return basis


def matvec(M, v):
    if not M:
        return []
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]


def in_image_mod2(M, w):
    """is w in the F_2-column-space of M ?"""
    if not M:
        return all(x % 2 == 0 for x in w)
    base = rank_mod_p(M, 2)
    aug = [M[i] + [w[i]] for i in range(len(M))]
    return rank_mod_p(aug, 2) == base


def run(label, faces, expect_nonzero, face_signs=None, quiet=False):
    g = graded(closure(faces))
    d1 = boundary_matrix(g, 1)
    d2 = boundary_matrix(g, 2, face_signs)
    nf = len(g[2])

    ker = nullspace_mod2(d2, nf)
    if not quiet:
        emit("  dim ker(d_2 mod 2)        : %d   (top-class present iff >= 1)" % len(ker))
    if not ker:
        return None
    z = ker[0]
    if not quiet:
        emit("  mod-2 cycle z             : %s" % ("all faces" if all(z) else str(z)))

    dz = matvec(d2, z)                       # integral lift has coeffs = z in {0,1}
    vals = sorted(set(dz))
    if not quiet:
        emit("  entries of d(z~)          : %s   (must all be even)" % vals)
    all_even = all(x % 2 == 0 for x in dz)
    nonzero_present = any(x for x in dz)

    w = [x // 2 for x in dz]
    d1w = matvec(d1, w)
    is_cycle = all(x == 0 for x in d1w)
    if not quiet:
        emit("  w = d(z~)/2               : entries %s" % sorted(set(w)))
        emit("  d_1 w = 0                 : %s" % is_cycle)

    # [w] != 0 in H_1(;Z)  <=>  w mod 2 not in image of d_2 mod 2   (UCT step)
    nonzero_class = (not in_image_mod2(d2, w)) if nonzero_present else False
    if not quiet:
        emit("  [w] != 0 in H_1(;Z)       : %s   (expected %s)"
             % (nonzero_class, expect_nonzero))
    return {"all_even": all_even, "nonzero_present": nonzero_present,
            "is_cycle": is_cycle, "nonzero_class": nonzero_class}


# ================= run =================

emit("=" * 78)
emit("the_register_is_the_target_of_partial.py")
emit("=" * 78)
emit("")
emit("PRE-REGISTERED")
emit("  P1 RP^2 : dim ker(d_2 mod 2) = 1")
emit("  P2 RP^2 : every entry of d(z~) in {0,+-2}, at least one nonzero")
emit("  P3 RP^2 : d_1 (d(z~)/2) = 0")
emit("  P4 RP^2 : [w] != 0 in H_1(;Z)      -- delta lands in the torsion")
emit("  P5 S^2  : [w] == 0                 -- negative control must read zero")
emit("  P6      : verdict independent of the chosen lift orientations")
emit("  FALSIFICATION ARM: P4 or P5 reading the other way voids the reading.")
emit("")

emit("-" * 78)
emit("[ARM A] positive : RP^2, six-vertex minimal triangulation")
A = run("RP2", RP2_FACES, True)

emit("")
emit("-" * 78)
emit("[ARM B] negative control : octahedron = S^2, orientable, torsion-free")
B = run("S2", OCTA_FACES, False)

emit("")
emit("-" * 78)
emit("[P6] lift-independence : re-run ARM A with flipped face orientations")
import random
random.seed(20260826)
nf = len(graded(closure(RP2_FACES))[2])
agree = 0
trials = 12
for t in range(trials):
    signs = [random.choice([1, -1]) for _ in range(nf)]
    r = run("RP2/flip", RP2_FACES, True, face_signs=signs, quiet=True)
    if r and r["nonzero_class"] and r["all_even"] and r["is_cycle"]:
        agree += 1
emit("  %d random face-orientation choices, verdict [w] != 0 held : %d/%d"
     % (trials, agree, trials))

emit("")
emit("=" * 78)
emit("VERDICTS")
emit("=" * 78)
verd = [
    ("P1", A is not None),
    ("P2", A["all_even"] and A["nonzero_present"]),
    ("P3", A["is_cycle"]),
    ("P4", A["nonzero_class"] is True),
    ("P5", B["nonzero_class"] is False),
    ("P6", agree == trials),
]
for n, ok in verd:
    emit("  %s : %s" % (n, "PASS" if ok else "FAIL"))
emit("  total : %d/%d" % (sum(1 for _, o in verd if o), len(verd)))

emit("")
emit("=" * 78)
emit("READING")
emit("=" * 78)
emit("")
emit("  delta takes a reading that lives on the F_2 side and deposits it in the")
emit("  Z side. on RP^2 the top mod-2 class is carried to the generator of the")
emit("  Z/2 torsion; on the orientable control it is carried to zero, because")
emit("  there is nothing in the register to carry it to.")
emit("")
emit("  the map runs INTO Z. the sequence provides no map out of the Z column")
emit("  that raises degree -- the register receives and terminates. that is the")
emit("  content of 'the register is the target of d, not its source'.")
emit("")
emit("  note the failure mode the negative control rules out: a positive-only")
emit("  run would be consistent with delta being nonzero for a reason having")
emit("  nothing to do with torsion (e.g. an artefact of the lift). the control")
emit("  runs the identical code on an object whose register is empty.")
emit("")
emit("  CAVEAT  '[w] != 0 over Z' is decided by reducing mod 2 and testing")
emit("          membership in the image. that substitution is a universal-")
emit("          coefficient step -- a theorem, not a second measurement. the")
emit("          independent content of this run is ARM A vs ARM B, not either")
emit("          arm alone.")
emit("  CAVEAT  this is the coefficient sequence 0->Z->Z->F_2->0. the exponential")
emit("          sequence 0->Z->C->C^x->1 is a DIFFERENT sequence with the same")
emit("          shape. no map between the two is constructed here and none")
emit("          should be cited from this file.")
emit("")
emit("=" * 78)
emit("END")
emit("=" * 78)

with open("the_register_is_the_target_of_partial_results.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
