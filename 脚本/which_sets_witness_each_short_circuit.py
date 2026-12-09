# one-off: for each minimal exposer mask (3-/4-circuit), sizes of non-affine S with E(S) == mask, m=2,3,4
from fractions import Fraction as Fr
from itertools import product
from collections import defaultdict, Counter
def vecs(m): return list(product([0,1],repeat=m))
def dot(a,v): return sum(x*y for x,y in zip(a,v))%2
def add(u,v): return tuple((x+y)%2 for x,y in zip(u,v))
def is_affine(S):
    Ss=set(S); return len(S)&(len(S)-1)==0 and all(add(add(x,y),z) in Ss for x in S for y in S for z in S)
for m in (2,3,4):
    pts=vecs(m); n=len(pts); nz=[a for a in pts if any(a)]
    wit=defaultdict(list)
    for mask in range(1,1<<n):
        S=[pts[i] for i in range(n) if mask>>i&1]
        if is_affine(S): continue
        k=len(S); E=frozenset(a for a in nz if Fr(sum(dot(a,v) for v in S),k).denominator>2)
        if len(E) in (3,4): wit[E].append(S)
    bysize=defaultdict(Counter)
    for E,Ss in wit.items():
        if len(E)==3 and len(set(map(len,[E])))and True: pass
        bysize[len(E)][tuple(sorted(Counter(len(S) for S in Ss).items()))]+=1
    for L in sorted(bysize):
        print(f"m={m} mask size {L}: witness |S| profile -> #masks: {dict(bysize[L])}")
    # example minimal witness for a 4-mask with its pair structure
    for E,Ss in wit.items():
        if len(E)==4:
            S=min(Ss,key=len); print("   e.g. 4-mask",sorted(E),"min witness",S); break
