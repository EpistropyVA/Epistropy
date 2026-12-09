"""how_many_line_product_twists.py

What it computes
    dim Z^2, B^2, H^2 of F_2^3 with F_2 coefficients (exact F_2 rank, 64 unknowns, 512 equations);
    whether the carry parity chi(x,y)=popcount(x&y) mod 2 is a cocycle and a non-coboundary;
    whether chi and the Cl(0,3) sign function are symmetric (v578: chi is NOT the Clifford twist).

Scope
    group F_2^3, trivial F_2 coefficients; normalised/unnormalised cochains not distinguished.

Basis
    Cited by product/math/F₂³射影几何与Clifford-八元数分叉的Fano机制.md ⟦锚:线积共用扭曲分身⟧
    (moved there from S⁰串联 §1b.34 in v577).
    Code body recovered verbatim from the original run (Bash heredoc, 2026-08-29; the
    original was run from stdin and never saved as a .py file). Only three edits to that
    body: a FALSIFY switch at one line, the output path routed through OUTFILE, and the
    reconciliation gate appended. v578 relabel: the old header called chi "the Clifford twist";
    chi is symmetric => commutative algebra (five-type row C+C+C+C), while Cl(0,3) = H+H
    (`clifford_bits` in how_many_isomorphism_types_among_64_line_product_twists.py). The header
    is renamed and two symmetry lines are computed; numbers unchanged.

Rebuild note
    重建件：v543 按 `how_many_line_product_twists_results_old.txt` 复现，同方法、见过旧值
    (transcript recovery of the same code: a re-run of one reading, not an independent source).

Reconciliation gate
    Every output line and every numeric token is compared with how_many_line_product_twists_results_old.txt;
    a normal run asserts full identity and writes how_many_line_product_twists_results.txt.
    Declared differences (v578), and nothing else: RELABEL rewrites one old line before the
    comparison (the old text is asserted, so a drifted old file fails); lines starting with an
    INSERTED prefix are dropped from the new reading before the comparison.

Falsification arm (python how_many_line_product_twists.py --falsify ; writes no file)
    --falsify drops the f(x^y) term of the coboundary map. The dim B^2 and dim H^2 lines and
    gate H3 must differ; the dim Z^2 line and 'chi is a cocycle' must stay identical.
    Predicted-FAIL line prefixes: ['  dim B^2', '  dim H^2', '  H3 ']
    Predicted-SAME line prefixes: ['  dim Z^2', '  chi is a cocycle']
"""
import io, os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
NAME = "how_many_line_product_twists"
FALSIFY = "--falsify" in sys.argv
OUTFILE = os.devnull if FALSIFY else NAME + "_results.txt"
EXPECT_FAIL = ['  dim B^2', '  dim H^2', '  H3 ']
EXPECT_SAME = ['  dim Z^2', '  chi is a cocycle']
RELABEL = {13: ("== the Clifford twist chi(x,y) = popcount(x AND y) mod 2 ==",
                "== the carry-parity twist chi(x,y) = popcount(x AND y) mod 2 ==")}
INSERTED = ['  chi is symmetric', '  Cl(0,3) sign symmetric']
# ---- recovered body begins ----
import sys; sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from itertools import product
V=[x for x in range(8)]
pairs=[(x,y) for x in V for y in V]; pi={p:i for i,p in enumerate(pairs)}
out=[]; w=out.append
w("How many distinct line-product twists are there on F_2^3?")
w("")
w("pre-registered: H1 the carry parity chi is a 2-cocycle.")
w("                H2 chi is NOT a coboundary.")
w("                H3 dim H^2(F_2^3 ; F_2) = 6, so |H^2| = 64.")
w("                H4 the octonion epsilon is not a cocycle.")
w("")
# Z^2 : delta s (x,y,z) = s(y,z)+s(x^y,z)+s(x,y^z)+s(x,y) = 0
rows=[]
for x in V:
    for y in V:
        for z in V:
            r=np.zeros(64,dtype=np.int8)
            for p in ((y,z),(x^y,z),(x,y^z),(x,y)): r[pi[p]]^=1
            rows.append(r)
A=np.array(rows)%2
def rank2(M):
    M=M.copy()%2; r=0; rows_,cols=M.shape
    for c in range(cols):
        piv=None
        for i in range(r,rows_):
            if M[i,c]: piv=i; break
        if piv is None: continue
        M[[r,piv]]=M[[piv,r]]
        for i in range(rows_):
            if i!=r and M[i,c]: M[i]^=M[r]
        r+=1
        if r==rows_: break
    return r
rZ=64-rank2(A)
# B^2 : delta f (x,y) = f(x)+f(y)+f(x^y)
Brows=[]
for k in range(8):
    v=np.zeros(64,dtype=np.int8)
    for (x,y) in pairs:
        t=0
        if x==k: t^=1
        if y==k: t^=1
        if (x^y)==k and not FALSIFY: t^=1
        v[pi[(x,y)]]=t
    Brows.append(v)
rB=rank2(np.array(Brows))
w("== dimensions over F_2 ==")
w("  dim Z^2 (cocycles)      = %d"%rZ)
w("  dim B^2 (coboundaries)  = %d"%rB)
w("  dim H^2 = %d   =>  |H^2| = %d"%(rZ-rB, 2**(rZ-rB)))
H3 = (rZ-rB)==6

# chi = popcount(x & y) mod 2
chi=np.array([bin(x&y).count('1')%2 for (x,y) in pairs],dtype=np.int8)
def is_cocycle(s):
    for x in V:
        for y in V:
            for z in V:
                if (s[pi[(y,z)]]^s[pi[(x^y,z)]]^s[pi[(x,y^z)]]^s[pi[(x,y)]]): return False
    return True
H1=is_cocycle(chi)
# in B^2 ?
Bm=np.array(Brows)
aug=np.vstack([Bm,chi.reshape(1,-1)])
H2 = not (rank2(aug)==rank2(Bm))
w("")
w("== the carry-parity twist chi(x,y) = popcount(x AND y) mod 2 ==")
w("  chi is a cocycle      : %s"%H1)
w("  chi is a coboundary   : %s   (so the class is %s)"
  %(not H2,"nontrivial" if H2 else "trivial"))
diag=sorted({(x,bin(x&x).count('1')%2) for x in V})
w("  diagonal values chi(x,x) = popcount(x) mod 2 : %s"
  %[d[1] for d in diag])
w("  a coboundary has constant diagonal delta g(x,x) = g(0); this one is not.")
# v578: Cl(0,3) sign of e_x e_y = reorder inversions + popcount(x&y) (each e_i^2 = -1)
def cl03(x,y):
    inv=sum(1 for i in range(3) for j in range(3) if (x>>i)&1 and (y>>j)&1 and i>j)
    return (inv+bin(x&y).count('1'))%2
chi_sym=all(chi[pi[(x,y)]]==chi[pi[(y,x)]] for x in V for y in V)
cl_sym=all(cl03(x,y)==cl03(y,x) for x in V for y in V)
assert chi_sym and not cl_sym
w("  chi is symmetric      : %s   (commutative algebra => not Cl(0,3))"%chi_sym)
w("  Cl(0,3) sign symmetric: %s  (Cl(0,3) = H+H is not commutative)"%cl_sym)

w("")
w("== gates ==")
for n,v in (("H1 chi is a 2-cocycle",H1),("H2 chi is not a coboundary",H2),
            ("H3 dim H^2 = 6, |H^2| = 64",H3)):
    w("  %-38s : %s"%(n,"PASS" if v else "FAIL"))
w("")
if H1 and H2 and H3:
    w("  reading (hangs on H1-H3): the line product e_x e_y = s(x,y) e_{x xor y}")
    w("  is the same for every twisted group algebra on F_2^3. What separates")
    w("  them is the class of s. There are 64 classes; Clifford sits at a")
    w("  nonzero one. The octonion twist is not in this set at all, since its")
    w("  s is not a cocycle.")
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
    for k, (a, b) in RELABEL.items():
        assert old[k - 1] == a, "RELABEL: old line %d drifted" % k
        old[k - 1] = b
    new = [l for l in txt.rstrip("\n").split("\n") if not any(l.startswith(p) for p in INSERTED)]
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
