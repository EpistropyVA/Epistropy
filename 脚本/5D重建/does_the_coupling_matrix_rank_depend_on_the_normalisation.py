"""does_the_coupling_matrix_rank_depend_on_the_normalisation.py

问句：互洽（二）§12 的轨道耦合矩阵，换归一约定（Frobenius 归一 · 边计数归一 · 不归一）后秩与谱变不变？
算什么：调用 j_axis_sign_flip.py 的同一构造（3×3×3 BCC 开边界 540 面 · O_h 22 轨道），本脚本只补第三种约定（不归一）的秩与谱。
辖域：单一实现；浮点 eigvalsh，判零容差见正文。前两种约定的读数住 j_axis_sign_flip_results.txt。
来历：v677 复算（二）§12 时写在 scratch 的 spec.py，v679 搬到此处；算法未动。
"""
import sys, numpy as np
sys.path.insert(0, "d:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/5D重建")
import j_axis_sign_flip as J
fl, fs, bc = J.build_faces_open()
A = J.build_adjacency_open(fl, fs)
oh = J.generate_oh_group()
orbits, _, _ = J.build_oh_orbits(fl, fs, oh)
orbits = sorted(orbits, key=lambda o: -len(o))
FR, FN, ER, EN, _ = J.compute_both_couplings(A, orbits)
sz = np.array([len(o) for o in orbits], float)
D = ER / np.outer(sz, sz)   # density: edges / (|Oi||Oj|)
print("A symmetric:", np.array_equal(A, A.T))
for name, M in [("F_norm (frob/sqrt(sizes))", FN), ("E_norm (edges/sqrt(sizes))", EN), ("F_raw (frob)", FR), ("E_raw (edge count)", ER), ("density E/(|Oi||Oj|)", D)]:
    w = np.linalg.eigvalsh((M + M.T) / 2)
    tol = 1e-9
    print(f"== {name}: sym_maxdiff={np.abs(M-M.T).max():.1e} rank(tol 1e-9)={np.linalg.matrix_rank(M, tol=tol)} "
          f"pos={int((w>tol).sum())} neg={int((w<-tol).sum())} zero={int((abs(w)<=tol).sum())} "
          f"min|eig|={abs(w).min():.6g} range=[{w.min():.6f},{w.max():.6f}] cond={abs(w).max()/abs(w).min():.3g}")
    print("   sorted |eig| smallest 3:", np.sort(abs(w))[:3])
    # exact degeneracies
    print("   max eig gap-degenerate pairs (diff<1e-9):", int((np.diff(np.sort(w)) < 1e-9).sum()))
    corr = np.corrcoef(np.abs(np.linalg.eigh((M+M.T)/2)[1][:, -1]), sz)[0, 1]
    print(f"   corr(|top evec|, orbit size)={corr:.3f}")
# flip
wF, vF = np.linalg.eigh(FN); wE, vE = np.linalg.eigh(EN)
i = np.argmin(abs(wF)); j = np.argmin(abs(wE - (-0.213806)))
print("lam_F near0:", wF[i], "lam_E:", wE[j], "|<vF,vE>|:", abs(vF[:, i] @ vE[:, j]))
print("full-overlap row for vF:", np.round(abs(vF[:, i] @ vE), 3))
