# 边界层析 §3.2: 壳影 = 菱形十二面体 (14 = 8 stations + 6 double-steps, 12 rhombic seams = 12 k=1 station pairs,
# shell = 8 three-petal territories). Claim under test: each of the 8 W³ copies (stations) owns exactly pi/2 of the 4pi.
# FAIL cells: territory curvature != pi/2, or station combinatorial kappa != 1/4.
import itertools, math
from fractions import Fraction as Fr

st = [v for v in itertools.product((1, -1), repeat=3)]                       # 8 stations (±1,±1,±1)
ax = [tuple(2 * s if i == k else 0 for i in range(3)) for k in range(3) for s in (1, -1)]  # 6 double-steps
# rhombi: for each pair of non-opposite axis points (+-x,+-y) etc. -> the two stations adjacent to both
faces = []
for a, b in itertools.combinations(ax, 2):
    ia = next(i for i in range(3) if a[i]); ib = next(i for i in range(3) if b[i])
    if ia == ib: continue
    ss = [s for s in st if s[ia] * a[ia] > 0 and s[ib] * b[ib] > 0]
    faces.append((a, ss[0], b, ss[1]))
V = len(st) + len(ax); F = len(faces); E = 2 * F
print(f"V={V} E={E} F={F} chi={V - E + F}")

def ang(p, q, r):  # angle at q
    u = [p[i] - q[i] for i in range(3)]; w = [r[i] - q[i] for i in range(3)]
    return math.acos(sum(x * y for x, y in zip(u, w)) / math.dist(p, q) / math.dist(r, q))
defect = {}
kappa = {}
for v in st + ax:
    tot = 0.0; deg = 0
    for f in faces:
        if v in f:
            i = f.index(v); tot += ang(f[i - 1], v, f[(i + 1) % 4]); deg += 1
    defect[v] = 2 * math.pi - tot
    kappa[v] = 1 - Fr(deg, 2) + Fr(deg, 4)   # all faces are quadrilaterals
print("station: kappa =", set(kappa[s] for s in st), " 2*pi*kappa =", round(2 * math.pi * float(kappa[st[0]]), 6),
      " geometric defect =", round(defect[st[0]], 6))
print("double-step: kappa =", set(kappa[a] for a in ax), " geometric defect =", round(defect[ax[0]], 6))
print("sum defects =", round(sum(defect.values()), 9), " 4pi =", round(4 * math.pi, 9))
# territory of a station = its 3 half-rhombi; it owns its own vertex fully and 1/4 of each of its 3 axis neighbours
nb = lambda s: [a for a in ax if any(s[i] * a[i] > 0 for i in range(3))]
terr = [defect[s] + sum(defect[a] / 4 for a in nb(s)) for s in st]
print("territory curvature per copy:", sorted(set(round(t, 9) for t in terr)), " pi/2 =", round(math.pi / 2, 9))
print("share of each copy's pi/2 sitting on its own station:", round(defect[st[0]] / (math.pi / 2), 4))

# seams: each rhombus joins two stations; their sign vectors differ in exactly one coordinate (k=1 pair)
seam_w = [sum(1 for i in range(3) if f[1][i] != f[3][i]) for f in faces]
print("rhombic seams join station pairs of Hamming weight:", sorted(set(seam_w)), "count", len(seam_w))
# all 28 copy pairs by weight of b ⊕ b'
w = [sum(1 for i in range(3) if p[i] != q[i]) for p, q in itertools.combinations(st, 2)]
print("28 copy pairs by weight 1/2/3:", [w.count(k) for k in (1, 2, 3)])
