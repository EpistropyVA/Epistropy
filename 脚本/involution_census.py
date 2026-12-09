import sys; sys.stdout.reconfigure(encoding='utf-8')
import itertools, numpy as np
from fractions import Fraction

# ---- GL(3,F2) 全部 168 元，挑对合，数 dim Fix 与 (s-I) 的幂零性 ----
vecs=[np.array(v,dtype=int) for v in itertools.product([0,1],repeat=3)]
mats=[np.array(m,dtype=int).reshape(3,3) for m in itertools.product([0,1],repeat=9)]
def det2(M):
    M=M.copy()%2; d=1
    for c in range(3):
        p=[r for r in range(c,3) if M[r,c]%2]
        if not p: return 0
        if p[0]!=c: M[[c,p[0]]]=M[[p[0],c]]
        for r in range(3):
            if r!=c and M[r,c]%2: M[r]=(M[r]+M[c])%2
    return 1
def rank2(M):
    M=M.copy()%2; r=0
    for c in range(3):
        p=[i for i in range(r,3) if M[i,c]%2]
        if not p: continue
        if p[0]!=r: M[[r,p[0]]]=M[[p[0],r]]
        for i in range(3):
            if i!=r and M[i,c]%2: M[i]=(M[i]+M[r])%2
        r+=1
    return r
G=[M for M in mats if det2(M)]
assert len(G)==168, len(G)
I=np.eye(3,dtype=int)
invol=[M for M in G if ((M@M)%2==I).all() and not (M==I).all()]
print("GL(3,F2) 阶 =",len(G),"| 非平凡对合个数 =",len(invol))
from collections import Counter
c=Counter()
nilp_ok=True
for M in invol:
    N=(M-I)%2
    dimFix=3-rank2(N)                 # Fix = ker(M-I)
    dimIm =rank2(N)
    if not ((N@N)%2==0).all(): nilp_ok=False
    # 直和项检验: V = ker ⊕ im ?
    direct = (dimFix+dimIm==3) and rank2(np.vstack([N.T, (I-N).T]).T)>=0
    # 显式: im ⊂ ker ?
    im_in_ker = all(((N@(N@v))%2==0).all() for v in vecs)
    c[(dimFix,dimIm,im_in_ker)]+=1
print("F2 侧: (dimFix, dim im(s-I), im⊆ker?) ->", dict(c))
print("F2 侧 (s-I)^2 = 0 对全部对合成立 ?", nilp_ok)

# ---- 同一批矩阵放到 R 上（0/1 视作实数），看是否可对角化 / 直和 ----
bad=0; ok=0
for M in invol:
    Mr=M.astype(float)
    if not np.allclose(Mr@Mr, np.eye(3)):   # 在 R 上未必仍是对合
        bad+=1; continue
    ok+=1
print("这批 F2-对合中，把 0/1 直读为实数后仍是 R-对合的个数 =",ok,"/",len(invol))

# ---- R 上一个真对合：坐标置换 (12) ----
P=np.array([[0,1,0],[1,0,0],[0,0,1]],dtype=float)
print("\nR 上 (12):  P^2=I ?",np.allclose(P@P,np.eye(3)))
ev=np.linalg.eigvals(P); print("  特征值 =",np.round(ev,6))
Pp=(np.eye(3)+P)/2; Pm=(np.eye(3)-P)/2
print("  投影 P+=(I+P)/2 秩 =",np.linalg.matrix_rank(Pp)," P-=(I-P)/2 秩 =",np.linalg.matrix_rank(Pm),
      " 和 =",np.linalg.matrix_rank(Pp)+np.linalg.matrix_rank(Pm))
print("  (P-I) 幂零 ?",np.allclose((P-np.eye(3))@(P-np.eye(3)),0),
      "  (P-I)^2 =\n",(P-np.eye(3))@(P-np.eye(3)))

# 同一个置换矩阵在 F2 上
P2=np.array([[0,1,0],[1,0,0],[0,0,1]],dtype=int)
N2=(P2-I)%2
print("\nF2 上同一个 (12):  dimFix =",3-rank2(N2)," (s-I)^2=0 ?",((N2@N2)%2==0).all())
print("  1/2 在 F2 存在 ? ->  2 = 0 (mod 2), 不可逆 ⟹ 投影 (I±s)/2 写不出")
