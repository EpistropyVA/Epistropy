# 跨脚本常数频率统计与溯源

**日期**: 2026-07-01
**范围**: `.agent/scripts/有趣的拓扑和几何的互洽/`(全部子文件夹) — Fano-SC晶格鞍型流形W2与维度树脚本集合 **未扫**（本轮时间/agent稳定性限制，见下方"未覆盖范围"）
**状态**: SNAPSHOT — 代码变更后会腐烂，重跑前先看mtime是否晚于本文件

---

## 多命中簇（≥2独立脚本命中同一数值邻域）

### 簇1：corner-deviation δ ≈ 0.01378 ↔ 1/72 ≈ 0.013889 【taskboard长尾项候选源头】

| 脚本 | 数值 | 推导方式 |
|---|---|---|
| `角亏格与边界微扰/bcc_L5_corner_deviation.py` | δ=0.013782448754 (best rational 678/49193) | λ=-3平带本征空间在open-BC角点的投影偏离图度3 |
| `角亏格与边界微扰/bcc_L6_corner_deviation.py` | δ≈0.01386 (L=6) | 同上，更大系统尺寸 |
| `角亏格与边界微扰/bcc_sympy_exact_deviation.py` | 精确有理数形式确认 | sympy符号计算，非数值近似 |
| `角亏格与边界微扰/corner_defect_perturbation.py` | 同一常数，交叉验证 | 独立实现路径 |
| `BCC_平带与群表示/bcc_adams_axis_analysis.py` | 候选封闭式扫描：1/72=1/(3×24)最贴近 | 列举{1/48,1/24,1/6,π²/720,1/96}逐一比对，1/72胜出 |
| `角亏格与边界微扰/bcc_finite_size_scaling.py` | L→∞外推：72×δ_corner→0.9923（尚未=1） | 有限尺寸标度外推 |

**判定：(b/c)独立但未闭合** — 这几个脚本用的是同一套λ=-3平带投影方法（非独立推导路径的relabeling，是同一方法在不同L上重跑），但1/72作为"猜测的极限值"从未被脚本自身证明为精确值（外推到L→∞才0.9923，非1.0000）。**这不是relabeling问题，是尚未证明的猜想**——taskboard里"长尾"清单挂了多年的"1/72"占位符，这批脚本是它目前唯一的具体计算候选，但缺最后一步严格证明（或误差需要向V说明为何非精确闭合）。

### 簇2：f_pure(BCC角亏,61/105) ≈ 0.580952 ↔ τ(3) ≈ 0.580763 【新发现，非relabeling】

| 脚本 | 数值 | 推导方式 |
|---|---|---|
| `角亏格与边界微扰/bcc_corner_gauss_bonnet.py` | f_pure=61/105=0.580952380952（纯有理数） | BCC晶格BZ-corner k点的Gauss-Bonnet权重分数 |
| `角亏格与边界微扰/bcc_periodic_deviation.py` (results.txt) | 同一数值，多个k点(1,1,1)/(1,1,2)等重复确认 | 周期性BC下BZ角点权重 |
| `calculate_tau_dimension.py` | τ(3)=0.580763（含arccos(-1/3)的超越表达式） | ordinal simplex filtration失真率 |

**判定：(b)结构独立，代数类型不同** — 61/105是纯有理组合数结果，τ(3)公式含arccos和π（超越型）。两者相对误差仅0.033%，比v405已排除的τ vs 4/7那次(1.6%)贴近得多，且这次不属于"同一公式换叙事"（feedback_gemini_review.md的relabeling检测标准在此不适用，两边代数结构确实不同源）。**未搭桥，需要判断是巧合还是真有联系** — 建议交叉给Gemini，但要求它先验证是否存在把BCC角亏结构映射到Fano-cube ordinal filtration的显式路径，而不是只报数值接近。

### 簇3：arccos(-1/3)=109.47° 的"独立桥接" 【自查发现：脚本内部relabeling，非跨脚本发现】

| 脚本 | 数值 | 推导方式 |
|---|---|---|
| `verify_matrix.py` (line 852-893) | K_solved=(arccos(-1/3)/(2π/3))²≈0.8322 | Fano-plane对偶角亏 vs BCC键角(1,1,1)·(1,-1,-1) |
| `calculate_tau_dimension.py` | τ_inf=arccos(-1/3)/(2π/3)²=0.435572 | 同一公式形状，多了ρ(d)因子 |

**判定：(a)relabeling** — `verify_matrix.py`把"BCC键角(1,1,1)和(1,-1,-1)夹角=109.47°"包装成"独立几何验证"，但这两个向量的点积/模长比恒等于-1/3，是纯粹的向量代数事实（立方体体对角线夹角的标准结果），不是对Fano拓扑亏格论证的独立确认——**这是脚本自身文档里的表述问题，不是新发现，但提醒一句：即使是自己写的verify脚本，也可能把"同一trig恒等式的两种摆法"包装成"两个独立来源的吻合"，值得回头改一下措辞，避免以后被当成两条证据用**。

---

## 单命中常数清单（仅供存档，不下结论）

- f_face = 377/693 ≈ 0.544011544012（BCC BZ-face权重分数，`bcc_corner_gauss_bonnet.py`，周期6循环小数）
- δ_edge=-0.002433, δ_face=-0.010890, δ_center=-0.015724（corner-deviation的同源shell分量，满足8δ₀+12δ₁+6δ₂+δ₃≈0的Gauss-Bonnet求和律）
- 7/432≈0.016204：verify_todd_correction.py测试过的候选修正项，脚本自己判定"未达1e-4精度阈值，非精确匹配"（v405已有结论的复核，非新发现）
- 平带简并数：540矩阵open-BC下108(λ=-3)/56(λ=-2)；periodic-BC下162/56，差54=4-simplex数目
- d=6唯一零模维度14 = S₇不可约表示[4,3]，PSL(2,7)下分解为ρ₆⊕ρ₈=G₂伴随表示(dim 14)在PSL(2,7)子群下的分解——教科书级事实，跨脚本重复出现是因为共享同一群论骨架，非独立巧合
- 十六元数零因子：168有序对/84无序对，与Klein quartic的84条边+PSL(2,7)(order 168)同构——同上，标准数学事实
- exotic 7-sphere计数 |Θ₇|=28=4×7（Kervaire-Milnor标准公式），`verify_dimensional_constants.py`用作一致性检验，非新导出量
- 投影平面universality：β₁(P²(F_q);F2)=q³对q=2,3,4已由`projective_plane_F3.py`确认；q=5,7,8,9,11此前因脚本Unicode崩溃+运行超时未验证，**Gemini独立审计修复了Windows控制台Unicode崩溃bug后实测确认q=5,7,8,9,11全部成立**——猜想升级为已验证结论

## Gemini交叉审计（2026-07-02，独立执行142脚本）

Gemini对`有趣的拓扑和几何的互洽/`全目录（不含Fano-SC）跑了一遍执行性审计（跑通性，非本文档的数值溯源统计），发现并修复3个真bug（已确认写入文件生效）：

- `6D_bott_echo/line_a_v7v8_mediation.py` line 310: frozenset误调用`.pop()`（frozenset不可变）→ 改`list(t-{7,12})[0]`
- `6D_bott_echo/projective_plane_universality.py`: Windows控制台打印Unicode数学符号崩溃 → 加`sys.stdout.reconfigure(encoding='utf-8', errors='replace')`
- `格点拓扑不变量校验/verify_t3_sedenion_table_independence.py`: 导入`十六元数零因子几何`目录下模块路径错误 → 动态补`sys.path`

另外把`verify_t7_sympy_korbit_constants.py`的sympy精确零空间计算从15分钟以上hang优化到2秒内（精确nullspace超时5-10s后降级到数值nsimplify重建）。

交叉确认（无新增/无矛盾）：δ_corner候选(9/653, 133/9650)、f_face=377/693、τ(3) vs τ_discrete偏差1.6335%与7/432候选（同样判定"接近但不满足1e-4阈值"）。**未涉及**本文档簇2(f_pure=61/105 vs τ(3))——Gemini的审计范围是跑通性检查，不做跨脚本数值溯源，两边任务不重叠，簇2仍待处理。

## 未覆盖范围

- `Fano-SC晶格鞍型流形W2与维度树脚本集合/`：已补扫（见方法论笔记之后的独立agent轮次，37脚本全覆盖）
- `格点拓扑不变量校验/` 内多数verify_t*/verify_pending_*脚本已扫（结论：均为纯组合/同调不变量，无本清单目标类型的命名常数）
- ~~仍未做：脚本内部全量数值字面量统计~~ **已完成（2026-07-02）**：`extract_all_numerics.py`机械提取全量数值字面量（AST解析.py + 正则扫.txt缓存），217文件/36,952次抽取/3,462簇，报告在`full_numeric_inventory.md`。结论：**无新发现**——Table A(≥3文件命中)排除结构性小整数后全部是本文档已收录的常数（δ分量、377/693、Adams候选分数、7/432来源），singleton高有效数字样本也均为已知量。全量提取起到完整性核验作用：确认人工筛选没有漏掉高频簇。机械性排查到此为止，不再重复。悬而未决的仍是簇1(1/72未证明)和簇2(61/105 vs τ(3)未搭桥)两条。

## 方法论笔记

本轮委派后台agent执行时出现两次"转包给子agent后自己等待"的失败模式（未实际产出），已终止并改为明确禁止委托后直接执行，第三次和第四次调用才实际完成扫描。若后续要派agent做类似工作，延续"禁止委托+直接执行"的prompt模式；若任务能收敛成"写一个脚本+跑一次"这种机械/可脚本化形式，优先这样设计任务（比"人工读N个文件"更不容易触发甩锅委托）。
