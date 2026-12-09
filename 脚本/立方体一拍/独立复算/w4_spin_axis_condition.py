# verify2 / S3(c) on doc §5 "首阶各向同性靠 Σ d_i d_i^T = I；自旋轴换成不满足此式的四个方向，首阶即各向异性"
# first-order n = M k, M := 1/2 Σ â_i d_i^T  (W_â(θ) ≈ I - iθ â·σ, θ_i = k·d_i/2) ; omega^2 ≈ k^T M^T M k
import itertools
import sympy as sp
OUT = __file__.replace('.py', '_results.txt'); LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.append(s)
h = sp.Rational(1, 2)
d = [sp.Matrix(v) * h for v in ((1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1))]
dh = [v / v.norm() for v in d]
def MtM(ahat): M = sum((ahat[i] * d[i].T for i in range(4)), sp.zeros(3)) / 2; return sp.simplify(M.T * M)
log('sum d d^T =', sum((v*v.T for v in d), sp.zeros(3)).tolist(), '; sum dhat dhat^T =', sum((v*v.T for v in dh), sp.zeros(3)).tolist())
log('spin axes = dhat           : M^T M =', MtM(dh).tolist())
flip = [-dh[0], dh[1], dh[2], dh[3]]
log('spin axes = (-d1,d2,d3,d4) : sum a a^T =', sum((v*v.T for v in flip), sp.zeros(3)).tolist(), ' M^T M eigen =', MtM(flip).eigenvals())
ax = [sp.Matrix([1,0,0]), sp.Matrix([0,1,0]), sp.Matrix([0,0,1]), dh[0]]
log('spin axes = (x,y,z,d1)     : M^T M eigen =', {sp.nsimplify(k): v for k, v in MtM(ax).eigenvals().items()})
same = [dh[0]] * 4
log('spin axes all = d1         : M =', (sum((same[i] * d[i].T for i in range(4)), sp.zeros(3)) / 2).tolist())
with open(OUT, 'w', encoding='utf-8') as f: f.write('\n'.join(LOG) + '\n')
