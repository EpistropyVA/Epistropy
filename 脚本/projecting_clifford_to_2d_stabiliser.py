"""projecting_clifford_to_2d_stabiliser.py

What it computes
    The seven quaternion subalgebras of the octonion table: each is origin + a Fano line; the
    1344 automorphism group is transitive on them with stabiliser 192; Stab(point), Stab(line) in
    GL(3,2) are both order 24 and non-conjugate; each subalgebra is Cl(0,2).

Scope
    octonion table and automorphism list from where_fano_sits_inside_cl08.py; GL(3,2) by brute force.

Basis
    Cited by product/math/F₂³射影几何与Clifford-八元数分叉的Fano机制.md §6b （锚 2D投影稳定子192）.
    Code body recovered verbatim from the original run (Bash heredoc, 2026-08-29; the
    original was run from stdin and never saved as a .py file). Only three edits to that
    body: a FALSIFY switch at one line, the output path routed through OUTFILE, and the
    reconciliation gate appended.

Rebuild note
    重建件：v543 按 `projecting_clifford_to_2d_stabiliser_results_old.txt` 复现，同方法、见过旧值
    (transcript recovery of the same code: a re-run of one reading, not an independent source).

Reconciliation gate
    Every output line and every numeric token is compared with projecting_clifford_to_2d_stabiliser_results_old.txt;
    a normal run asserts full identity and writes projecting_clifford_to_2d_stabiliser_results.txt.

Falsification arm (python projecting_clifford_to_2d_stabiliser.py --falsify ; writes no file)
    --falsify replaces the Fano line by a non-line (a frame). The |Stab(line)| line and gate F4
    must differ; F1, F2, F3, F5 lines must stay identical.
    Predicted-FAIL line prefixes: ['  |Stab(point)|', '  F4 ']
    Predicted-SAME line prefixes: ['  distinct quaternion', '  |G|=', '  F1 ', '  F2 ', '  F3 ', '  F5 ']
"""
import io, os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
NAME = "projecting_clifford_to_2d_stabiliser"
FALSIFY = "--falsify" in sys.argv
OUTFILE = os.devnull if FALSIFY else NAME + "_results.txt"
EXPECT_FAIL = ['  |Stab(point)|', '  F4 ']
EXPECT_SAME = ['  distinct quaternion', '  |G|=', '  F1 ', '  F2 ', '  F3 ', '  F5 ']
# ---- recovered body begins ----
import sys; sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, importlib.util
from itertools import product, combinations
spec=importlib.util.spec_from_file_location('m','where_fano_sits_inside_cl08.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
G=m.automorphisms(); TAB=m.TAB
out=[]; w=out.append
w("Projecting the Clifford structure down to 2D: what is the stabiliser?")
w("")
w("pre-registered: F1 seven quaternion subalgebras. F2 each = origin plus a")
w("Fano line. F3 the 1344 is transitive on them with stabiliser 192.")
w("F4 Stab(point) and Stab(line) in GL(3,2) both have order 24 and are NOT")
w("conjugate. F5 each subalgebra is Cl(0,2).")
w("")
subs=set()
for i,j in combinations(range(1,8),2):
    k,_=TAB[i][j]; subs.add(frozenset([0,i,j,k]))
lines={frozenset(x for x in s if x!=0) for s in subs}
xorlines={frozenset([a,b,a^b]) for a in range(1,8) for b in range(a+1,8) if a^b>b}
w("== F1/F2 ==")
w("  distinct quaternion index sets = %d ; distinct triples = %d"%(len(subs),len(lines)))
w("  triples coincide with the seven F_2 lines : %s"%(lines==xorlines))
F1=len(subs)==7; F2=(lines==xorlines)

w("")
w("== F3 ==")
def pidx(Mat):
    return {i:int(np.nonzero(Mat[:,i])[0][0]) for i in range(8)}
s0=sorted(next(iter(subs))); orb=set(); stab=0
for Mat in G:
    p=pidx(Mat); img=frozenset(p[i] for i in s0); orb.add(img)
    if img==frozenset(s0): stab+=1
w("  |G|=%d  orbit=%d  stabiliser=%d  product=%d"%(len(G),len(orb),stab,len(orb)*stab))
F3=(len(orb)==7 and stab==192)

w("")
w("== F4 ==")
E=[(1,0,0),(0,1,0),(0,0,1)]
def mats():
    R=[]
    for cols in product([tuple(x) for x in product((0,1),repeat=3)],repeat=3):
        M=tuple(zip(*cols))  # rows
        span=set()
        for c in product((0,1),repeat=3):
            span.add(tuple(sum(c[j]*cols[j][r] for j in range(3))%2 for r in range(3)))
        if len(span)==8: R.append(cols)
    return R
GL=mats()
def app(cols,v): return tuple(sum(v[j]*cols[j][r] for j in range(3))%2 for r in range(3))
def comp(a,b): return tuple(app(a,app(b,e)) for e in E)   # a after b, as column images
ID=tuple(E)
inv={}
for g in GL:
    for h in GL:
        if comp(g,h)==ID: inv[g]=h; break
pt=(1,1,1); Ln=frozenset([(1,0,0),(0,1,0),(1,1,0)] if not FALSIFY else [(1,0,0),(0,1,0),(0,0,1)])
Sp=frozenset(g for g in GL if app(g,pt)==pt)
Sl=frozenset(g for g in GL if frozenset(app(g,v) for v in Ln)==Ln)
w("  |Stab(point)| = %d   |Stab(line)| = %d"%(len(Sp),len(Sl)))
conj=any(frozenset(comp(comp(g,s),inv[g]) for s in Sl)==Sp for g in GL)
w("  conjugate in GL(3,2) : %s"%conj)
F4=(len(Sp)==24 and len(Sl)==24 and not conj)

w("")
w("== F5 ==")
ok=0
for s in subs:
    i,j=sorted(x for x in s if x!=0)[:2]
    ki,ci=TAB[i][i]; kj,cj=TAB[j][j]; kij,cij=TAB[i][j]; kji,cji=TAB[j][i]
    if ki==0 and ci==-1 and kj==0 and cj==-1 and kij==kji and cij==-cji: ok+=1
w("  generators square to -1 and anticommute : %d/%d"%(ok,len(subs)))
F5=(ok==len(subs))

w("")
w("== gates ==")
for n,v in (("F1 seven quaternion subalgebras",F1),("F2 each = origin + a Fano line",F2),
            ("F3 transitive, stabiliser 192 = 1344/7",F3),
            ("F4 both stabilisers order 24, non-conjugate",F4),
            ("F5 each is Cl(0,2)",F5)):
    w("  %-46s : %s"%(n,"PASS" if v else "FAIL"))
txt="\n".join(out); print(txt)
open(OUTFILE,"w",encoding="utf-8").write(txt+"\n")
# ---- recovered body ends ----

# ---------------------------------------------------------------------------
# reconciliation gate (rebuild v543): compare against the pre-rebuild reading
# ---------------------------------------------------------------------------
def _reconcile(txt):
    import re
    oldp = NAME + "_results_old.txt"
    if not os.path.exists(oldp):
        raise SystemExit("reconciliation gate: %s missing (old reading must be kept beside this script)" % oldp)
    old = io.open(oldp, encoding="utf-8").read().rstrip("\n").split("\n")
    new = txt.rstrip("\n").split("\n")
    num = lambda s: re.findall(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", s)
    on = [x for l in old for x in num(l)]; nn = [x for l in new for x in num(l)]
    N = max(len(old), len(new))
    get = lambda a, i: a[i] if i < len(a) else "<absent>"
    diff = [i for i in range(N) if get(old, i) != get(new, i)]
    nok = sum(1 for a, b in zip(on, nn) if a == b)
    print("")
    print("== reconciliation vs %s ==" % oldp)
    print("  lines identical   : %d/%d   (old %d lines, new %d lines)" % (N - len(diff), N, len(old), len(new)))
    print("  numeric tokens    : %d/%d identical   (old %d tokens, new %d tokens)" % (nok, max(len(on), len(nn)), len(on), len(nn)))
    for i in diff[:40]:
        print("  line %d  old: %s" % (i + 1, get(old, i)))
        print("  line %d  new: %s" % (i + 1, get(new, i)))
    if not FALSIFY:
        assert not diff and on == nn, "reconciliation gate FAILED"
        print("  gate: PASS (every line and every numeric token identical)")
    else:
        dl = [get(old, i) for i in diff]
        miss = [p for p in EXPECT_FAIL if not any(l.startswith(p) for l in dl)]
        leak = [p for p in EXPECT_SAME if any(l.startswith(p) for l in dl)]
        print("  falsification arm: predicted-FAIL prefixes hit %d/%d ; predicted-SAME prefixes leaked %d/%d"
              % (len(EXPECT_FAIL) - len(miss), len(EXPECT_FAIL), len(leak), len(EXPECT_SAME)))
        if miss: print("    not hit :", miss)
        if leak: print("    leaked  :", leak)
        assert diff and not miss and not leak, "falsification arm did not fire as predicted"
        print("  arm: FIRED as predicted")

_reconcile(txt)
