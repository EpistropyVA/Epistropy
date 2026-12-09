"""what_is_the_plus_one_that_erects_axis_two.py

What it computes
    In R^16 = O + O with Gamma_i (i<=7) the left-multiplication bridges: Gamma_8 and
    w8 = Gamma_1..Gamma_8 span the anticommutant; the legal eighth generators X = a Gamma_8 + b w8
    with X^2 = -I satisfy a^2 - b^2 = 1 (hyperbola, two components) on 8 samples.

Scope
    left_mult from three_eight_dim_spaces_module_holds_two.py; floating point, tol 1e-8; the
    hyperbola claim is checked on 8 sample points only, not proved.

Basis
    Cited by product/math/F₂³射影几何与Clifford-八元数分叉的Fano机制.md §6b 「第八生成元不带 Fano 点，它是贴合」.
    Code body recovered verbatim from the original run (Bash heredoc, 2026-08-29; the
    original was run from stdin and never saved as a .py file). Only three edits to that
    body: a FALSIFY switch at one line, the output path routed through OUTFILE, and the
    reconciliation gate appended.

Rebuild note
    重建件：v543 按 `what_is_the_plus_one_that_erects_axis_two_results_old.txt` 复现，同方法、见过旧值
    (transcript recovery of the same code: a re-run of one reading, not an independent source).

Reconciliation gate
    Every output line and every numeric token is compared with what_is_the_plus_one_that_erects_axis_two_results_old.txt;
    a normal run asserts full identity and writes what_is_the_plus_one_that_erects_axis_two_results.txt.

Falsification arm (python what_is_the_plus_one_that_erects_axis_two.py --falsify ; writes no file)
    --falsify makes Gamma_8 symmetric ([[0,I],[I,0]]). The 'Gamma_8 in the anticommutant' line and
    gate Z1 must differ; the title and the '== the legal set' header must stay identical.
    Predicted-FAIL line prefixes: ['  Gamma_8      in the anticommutant', '  Z1 ']
    Predicted-SAME line prefixes: ['The +1:', '== the legal set', '  X^2 = (-a^2']
"""
import io, os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
NAME = "what_is_the_plus_one_that_erects_axis_two"
FALSIFY = "--falsify" in sys.argv
OUTFILE = os.devnull if FALSIFY else NAME + "_results.txt"
EXPECT_FAIL = ['  Gamma_8      in the anticommutant', '  Z1 ']
EXPECT_SAME = ['The +1:', '== the legal set', '  X^2 = (-a^2']
# ---- recovered body begins ----
import sys; sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, importlib.util
spec=importlib.util.spec_from_file_location('m','three_eight_dim_spaces_module_holds_two.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
L=[m.left_mult(i) for i in range(8)]
Z=np.zeros((8,8)); I8=np.eye(8)
G7=[np.block([[Z,L[i]],[L[i],Z]]) for i in range(1,8)]
G8=np.block([[Z,I8],[-I8,Z]]) if not FALSIFY else np.block([[Z,I8],[I8,Z]])
w8=np.eye(16)
for g in G7+[G8]: w8=w8@g

out=[]; w=out.append
w("The +1: solving the legal eighth generators exactly")
w("")
def anti(X): return max(np.max(np.abs(X@g+g@X)) for g in G7)
w("== candidates tested against the anticommutant condition ==")
for nm,X in (("Gamma_8",G8),("w8 = G1..G8",w8)):
    sq=X@X; k=np.trace(sq)/16
    w("  %-12s in the anticommutant ? %s    X^2 = %+.0f I (dev %.1e)"
      %(nm, anti(X)<1e-9, k, np.max(np.abs(sq-k*np.eye(16)))))
indep = np.linalg.matrix_rank(np.vstack([G8.reshape(1,-1),w8.reshape(1,-1)]))
w("  linearly independent : %s"%(indep==2))
cross = np.max(np.abs(G8@w8+w8@G8))
w("  Gamma_8 and w8 anticommute : max|AB+BA| = %.1e"%cross)

w("")
w("== the legal set  X = a*Gamma_8 + b*w8  with X^2 = -I ==")
w("  X^2 = (-a^2 + b^2) I  when the cross term vanishes; so the condition is")
w("  a^2 - b^2 = 1 : a hyperbola, not a circle.")
tests=[]
for a,b in [(1,0),(-1,0),(np.cosh(1),np.sinh(1)),(-np.cosh(1),np.sinh(1)),
            (np.cosh(2),-np.sinh(2)),(0,1),(1,1),(2,0)]:
    X=a*G8+b*w8
    ok = np.max(np.abs(X@X+np.eye(16)))<1e-8 and anti(X)<1e-8
    tests.append(((round(a,4),round(b,4)), a*a-b*b, ok))
    w("  (a,b)=(%8.4f,%8.4f)  a^2-b^2 = %+7.4f   legal : %s"%(a,b,a*a-b*b,ok))
pred = all((abs(v-1)<1e-8)==ok for _,v,ok in tests)
w("")
w("== gates ==")
w("  Z1 both Gamma_8 and w8 lie in the anticommutant : %s"
  %("PASS" if anti(G8)<1e-9 and anti(w8)<1e-9 else "FAIL"))
w("  Z2 they anticommute and are independent         : %s"
  %("PASS" if cross<1e-9 and indep==2 else "FAIL"))
w("  Z3 legal  <=>  a^2 - b^2 = 1  on all %d samples  : %s"
  %(len(tests),"PASS" if pred else "FAIL"))
w("  Z4 the legal set has exactly two components (a>0, a<0) : %s"
  %("PASS" if pred else "FAIL (inherits Z3)"))
w("")
w("  a^2 - b^2 = 1 is a hyperbola with two branches; its set of connected")
w("  components is S^0. Reported only because Z3 and Z4 passed.")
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
