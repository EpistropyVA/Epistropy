"""
does_crossing_read_the_incidence_angle.py

算什么：压扁 join S ＝ A∗B∗{c₁,c₂}（共面的 S⁰∗S⁰∗S⁰，见 `which_spheres_are_round_stretched_or_flattened.py`）
        把 c₂ 换成平面外的原点 o 得 S' ＝ A∗B∗{c₁,o}；o ＝ 质心 ＋ 3u ＋ h·n（u 为平面内方向，n 为法向），
        h 扫过 −3 … 3，入射角 ＝ atan(h|n| ／ 3|u|) 随 h 单调。读 S' 在采样点上的映射度取值。
辖域：8 个压扁 join 中的第 1 个、四种 c₂ 取法（6 顶点中按配对取 3 对 × 2）；采样为 [−4,4]³ 内 1/4 步网格加扰动，区域为下界。
预注册（运行前写）：
  I1 h ≠ 0：映射度取值 ⊂ {−1, 0, 1} 且非零点存在（有厚度），与 |h| 无关。
  I2 h 变号：非零值的符号翻转。
  I3 h ＝ 0（入射角 0，o 落入平面）：映射度处处为 0。
  FAIL 格：照报取值集合。
"""
import io
import builtins
import runpy
import contextlib
from fractions import Fraction as Fr

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/does_crossing_read_the_incidence_angle_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


_real_open, _real_bopen = io.open, builtins.open


def _guard_open(path, mode="r", *a, **k):
    if "w" in mode and str(path).startswith(BASE):
        return io.StringIO()
    return _real_open(path, mode, *a, **k)


io.open = builtins.open = _guard_open
try:
    with contextlib.redirect_stdout(io.StringIO()):
        R = runpy.run_path(BASE + "/which_spheres_are_round_stretched_or_flattened.py")
finally:
    io.open, builtins.open = _real_open, _real_bopen

G = R["G"]
FACES, cross, sub, dot, hit, DIRS = G["FACES"], G["cross"], G["sub"], G["dot"], G["hit"], G["DIRS"]
v = R["ker"][0]
fs = [FACES[i] for i in range(len(FACES)) if v[i]]
verts = sorted({p for f in fs for p in f})
# 配对：两个顶点从不同在一张面 ⟺ 同一对 S⁰
pairs = []
for a in verts:
    for b in verts:
        if a < b and not any(a in f and b in f for f in fs):
            pairs.append((a, b))
assert len(pairs) == 3, pairs
n = cross(sub(verts[1], verts[0]), sub(verts[2], verts[0]))
if n == (0, 0, 0):
    n = cross(sub(verts[1], verts[0]), sub(verts[3], verts[0]))
cen = tuple(Fr(sum(p[i] for p in verts), 6) for i in range(3))
log(f"压扁 join：顶点 {verts}")
log(f"   三对 S⁰ {pairs} · 平面法向 {n} · 质心 {tuple(str(x) for x in cen)}")
eps = (Fr(1, 97), Fr(1, 89), Fr(1, 83))
PTS = [(Fr(2 * i + 1, 8) + eps[0], Fr(2 * j + 1, 8) + eps[1], Fr(2 * k + 1, 8) + eps[2])
       for i in range(-16, 16, 2) for j in range(-16, 16, 2) for k in range(-16, 16, 2)]
PTS += [(Fr(2 * i + 1, 8) + eps[0], Fr(2 * j + 1, 8) + eps[1], Fr(2 * k + 1, 8) + eps[2])
        for i in range(-8, 8) for j in range(-8, 8) for k in range(-8, 8)]


def sprime(o, keep, drop, other):
    """A∗B∗{keep, o}：A, B 为另两对。面按排序定向，系数取使其为闭链的 ±1（由 ∂ 消元得）。"""
    A, B = other
    tris = [(a, b, keep) for a in A for b in B] + [(a, b, o) for a in A for b in B]
    # 定向：join 的标准定向 sgn ＝ (−1)^{[a 取第二个] + [b 取第二个] + [第三个取 o]}，再乘排序置换的符号
    out = []
    for a in A:
        for b in B:
            for t, w in ((0, keep), (1, o)):
                s = (-1) ** (A.index(a) + B.index(b) + t)
                tri = [a, b, w]
                st = sorted(tri)
                inv = sum(1 for x in range(3) for y in range(x + 1, 3) if tri[x] > tri[y])
                out.append((tuple(st), s * (-1) ** inv))
    # 校验闭链
    bd = {}
    for (p, q, r), c in out:
        for e, sg in (((q, r), 1), ((p, r), -1), ((p, q), 1)):
            bd[e] = bd.get(e, 0) + sg * c
    assert all(x == 0 for x in bd.values()), "S' 不是闭链"
    return out


def degs(chain):
    vals = []
    for q in PTS:
        for d in DIRS:
            hs = [hit(f, q, d) for f, _ in chain]
            if all(x is not None for x in hs):
                vals.append(sum(c * x for (_, c), x in zip(chain, hs)))
                break
    return vals


ok = True
for pi_ in range(3):
    drop_pair = pairs[pi_]
    other = [list(p) for k, p in enumerate(pairs) if k != pi_]
    for keep, drop in (drop_pair, drop_pair[::-1]):
        u = sub(drop, cen)
        row = []
        for h in (-3, -1, Fr(-1, 3), 0, Fr(1, 3), 1, 3):
            o = tuple(cen[i] + 3 * u[i] + h * n[i] for i in range(3))
            vals = degs(sprime(o, keep, drop, other))
            nz = sorted({x for x in vals if x})
            row.append((h, nz, sum(1 for x in vals if x)))
        # 判
        i1 = all(set(nz) <= {-1, 1} and len(nz) == 1 and cnt > 0 for h, nz, cnt in row if h != 0)
        i3 = all(cnt == 0 for h, nz, cnt in row if h == 0)
        neg = {tuple(nz) for h, nz, cnt in row if h < 0}
        pos = {tuple(nz) for h, nz, cnt in row if h > 0}
        i2 = len(neg) == 1 and len(pos) == 1 and neg != pos
        ok &= i1 and i2 and i3
        log(f"\n换掉 {drop}（留 {keep}）：")
        for h, nz, cnt in row:
            log(f"   h＝{str(h):>5}：非零值 {nz} · 非零采样点 {cnt}")
        log(f"   I1 {'PASS' if i1 else 'FAIL'} · I2 {'PASS' if i2 else 'FAIL'} · I3 {'PASS' if i3 else 'FAIL'}")
log(f"\n预注册总判 : {'PASS' if ok else 'FAIL（见上）'}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
