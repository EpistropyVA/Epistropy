# one-off: are the m=4 residual sets (k=8, sigma=0, non-affine) pullbacks, i.e. S+u=S for some u!=0?
# and m=5 sample of residual (k%4==0, sigma=0): fraction invariant under some translation (pullback from m=4)
import random
def aff(S):
    Ss=set(S); return len(S)&(len(S)-1)==0 and all(x^y^z in Ss for x in S for y in S for z in S)
def period(S,N):
    Ss=set(S); return [u for u in range(1,N) if all(x^u in Ss for x in S)]
res=0; lifted=0
for mask in range(1,1<<16):
    S=[p for p in range(16) if mask>>p&1]
    if len(S)!=8: continue
    s=0
    for v in S: s^=v
    if s or aff(S): continue
    res+=1; lifted+= bool(period(S,16))
print(f"m=4 residual k=8: {res}, invariant under a translation (pullback from m=3): {lifted}")
random.seed(1); tot=0; lift=0; ks={}
while tot<2000:
    k=random.choice([8,12,16,20,24]); S=random.sample(range(32),k)
    s=0
    for v in S: s^=v
    if s or aff(S): continue
    tot+=1; p=bool(period(S,32)); lift+=p; ks.setdefault(k,[0,0]); ks[k][0]+=1; ks[k][1]+=p
print(f"m=5 residual sample: {tot}, pullbacks {lift}; by k (n, pullbacks): {ks}")
