"""Read path, I and extendible only, without regenerating any paths."""
from pathlib import Path
import json
from collections import defaultdict
from itertools import combinations

_here = Path(__file__).resolve().parent
_inputs = (Path() if Path.cwd() == _here else _here) / "inputs"
source = _inputs / "prefix_axes.json"
rows = json.loads(source.read_text(encoding="utf-8"))
E = {r['path']: r['extendible'] for r in rows}
P = {r['path']: (''.join(sorted(r['path'])), ''.join(sorted(set(r['I'])))) for r in rows}
Y = {h: ''.join(sorted(g[-1] for g in E if g[:-1]==h)) for h in E}
C = {h: ''.join(y for y in Y[h] if E[h+y]) for h in E}
R = {h: h[-2] if len(h)>1 else '-' for h in E}
def group(key):
    G=defaultdict(list)
    for h in E: G[key(h)].append(h)
    return G
if __name__=='__main__':
    for p,hs in group(P.get).items():
        if len(hs)>1:
            overlap=[(h,g,set(Y[h])&set(Y[g])) for h,g in combinations(hs,2)
                     if R[h]==R[g] and h[-1]!=g[-1] and set(Y[h])&set(Y[g])]
            print(*p,len(hs),'R/E',len({h[-2:] for h in hs}),'C/R',len({(C[h],R[h]) for h in hs}), 'overlap',overlap[:1])
            print(' '.join(f'{h}={Y[h]}/{C[h]}' for h in hs))
