"""已知短证预测，非盲。固定十个标签，检查 2^14×2^14 全有序对。
直接构造最小下闭包，四顶面和五顶胞分别取包含位图。
预期骨架包含 ⇔ 只改终字的三邻全异面，任一严格终字仅容自身。
四胞包含恒迫字同。全零起，逐个前缀写回不许删时，一条非空指令即 FAIL。
只写批末与逐前缀写回分开。预期整批仅 z=0 时能达严格终态且保零骨架。
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from experiment import Experiment

F=[frozenset((i,(i+x)%7,(i+3)%7)) for x in (1,2) for i in range(7)]
E=list(combinations(range(7),2))
P,Q,R=7,8,9
SIZE=1<<14
ALL=(1<<SIZE)-1
def cells(z):
    t={tuple(sorted((*f,Q,R))) for f in F}
    for i,f in enumerate(F):
        t.add(tuple(sorted((*f,P,Q if (z>>i)&1 else R))))
    for a,b in E:
        faces=[i for i,f in enumerate(F) if a in f and b in f]
        if sum(z>>i&1 for i in faces)==1:
            t.add((a,b,P,Q,R))
    return t
def bitmap():
    masks={}
    for z in range(SIZE):
        for t in cells(z):
            for key in (t,*combinations(t,4)):
                if key not in masks:masks[key]=bytearray(SIZE//8)
                masks[key][z//8]|=1<<(z%8)
    return {t:int.from_bytes(b,'little') for t,b in masks.items()}
def included(masks,test):
    # 第 z 位表示 X_z 中有这个单形。任一 X_w 缺失的项都不能入 X_z。
    forbidden=0
    for col in masks:
        if not col&test:forbidden|=col
    return ALL^forbidden
def main():
    with Experiment(__file__,goal='核最小接合的检查与写回区别，非盲',
              scope='固定七旧三新顶，十四面字的全部有序对，21条单棱变动',
              method='从四单形独立取全体四顶子面，用布尔列位图逐对核包含，再与面邻接条件比较') as e:
        e.register('criterion','骨架包含与终字孤立面恰等价')
        e.register('wide','严格终字仅容本字')
        e.register('full','五顶胞包含恒迫字同')
        e.register('single','单棱加入后 epr 从骨架消失，且没有别的四顶面消失',keys=E)
        e.register('any','已有全零骨架可无删写入某一单棱变动',expect=False)
        masks=bitmap()
        sk=[m for t,m in masks.items() if len(t)==4]
        top=[m for t,m in masks.items() if len(t)==5]
        bits=[sum(1<<z for z in range(SIZE) if z>>i&1) for i in range(14)]
        links=[[j for j,g in enumerate(F) if len(f&g)==2] for f in F]
        hist=Counter()
        bad=[[],[],[]]
        sub=eq4=strict=okcount=zero_into=0
        for w in range(SIZE):
            bit=1<<w
            actual=included(sk,bit)
            cell=included(top,bit)
            expect=ALL
            for i,neighbors in enumerate(links):
                x=w>>i&1
                if any((w>>j&1)==x for j in neighbors):expect&=bits[i] if x else ALL^bits[i]
            if actual!=expect:bad[0].append(w)
            # 直接查没有额外边界齐全的四单形
            gate=all((m&bit) or any(not masks[s]&bit for s in combinations(t,4))
                     for t,m in masks.items() if len(t)==5)
            if gate:
                strict+=1
                okcount+=actual.bit_count()
                zero_into+=actual&1
                if actual!=bit:bad[1].append(w)
            if cell!=bit:bad[2].append(w)
            sub+=actual.bit_count()
            eq4+=cell.bit_count()
            hist[actual.bit_count()]+=1
        e.observe('criterion',not bad[0],evidence={'tested':SIZE**2,'inclusions':sub,
                  'histogram':sorted(hist.items()),'fail':bad[0][:3]})
        e.observe('wide',not bad[1] and strict==3796 and zero_into==1,
                  evidence={'strict':strict,'inclusions':okcount,'from_zero':zero_into,'fail':bad[1][:3]})
        e.observe('full',not bad[2],evidence={'tested':SIZE**2,'inclusions':eq4,'fail':bad[2][:3]})
        good=[]
        for a,b in E:
            z=sum(1<<i for i,t in enumerate(F) if a in t and b in t)
            dropped=[t for t,m in masks.items() if len(t)==4 and m&1 and not (m>>z&1)]
            e.observe('single',dropped==[(a,b,P,R)],key=(a,b),evidence={'z':z,'lost':dropped})
            if not dropped:good.append([a,b])
        e.observe('any',bool(good),evidence={'n':len(good)})
    return e.exit_code
if __name__=='__main__':raise SystemExit(main())
