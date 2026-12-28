# Cover Letter — *IEEE Transactions on Smart Grid*

> 使用说明：正式提交 ScholarOne 时，请将下方 `[Bracketed Placeholders]` 替换为真实日期、通讯作者姓名、单位与邮箱，直接复制英文正文粘贴至 Cover Letter 栏或另存为 PDF 上传。

---

**Date:** [Month Day, Year]

**To:**  
Editor-in-Chief  
*IEEE Transactions on Smart Grid*  
IEEE Power & Energy Society

**Subject:** Submission of Original Manuscript — *"Unified State Estimation for Large-Scale Multi-Energy Pipe and Power Networks"*

Dear Editor-in-Chief,

We are pleased to submit our original manuscript entitled **"Unified State Estimation for Large-Scale Multi-Energy Pipe and Power Networks"** for consideration as a regular paper in *IEEE Transactions on Smart Grid*.

### Summary of Contributions
Static state estimation (SE) across natural gas, 3G--5G district heating, hydrogen, industrial steam, municipal water, and electricity-coupled networks faces several difficulties under flat starts and sparse telemetry: square-root pipe laws diverge at zero flow, thermal reversals cause discontinuous upwind jumps, 16-decade Jacobian spreads or zero-row-sum pressure islands defeat standard observability tests, multi-decade unit spreads let residual outliers distort mass and energy balances, and large weight ratios mask faults in low-weight fluid branches.

This paper addresses these problems within one sparse estimator:
1. **Smooth mixed flow-potential modeling and observability restoration:** An inverse flow-potential pipe law with bounded $C^\infty$ derivatives and closed-form retraction, paired with $C^1$ smooth Hermite upwind mixing and $O(\mathrm{nnz})$ 16-decade column-equilibrated observability restoration for unanchored fluid and thermal islands.
2. **Subspace-reduced conservation closure:** Balance equalities are enforced after BDR via weight-decade Cauchy outlier softening, thermal-hydraulic decoupling, sparse BFS subspace reduction (freezing 28.9%--49.9% of uncoupled thermal or enthalpy states), and row-scaled SPD augmented Lagrangian (SPD-ALM) filter steps with active-set bound pinning, closing balance residuals below $5\times 10^{-6}$.
3. **Cross-carrier 2-D BDR with group-equalized GNC and rank protection:** Grouping measurements by six fluid/thermal physical classes plus electrical/coupling classes crossed with weight decades $\lfloor\log_{10} w_i\rfloor$, supported by group-equalized Cauchy pre-screening and single-pass $O(\mathrm{nnz})$ bipartite-matching rank protection.

Across **231 public non-electric and electricity-coupled networks (8 classes, 5,082 strict flat-start runs up to 28,900 nodes and 86,360 states)**, the solver reaches 100.00% convergence and full rank with 94.17% bad-data precision at 106.5~ms median runtime. On 10 representative cross-carrier systems, it cuts false deletions by 83.5%, tightens conservation by five orders of magnitude, runs $2.34\times$--$2.42\times$ faster than sequential decoupled IES estimation, and lowers primary error by $4.06\times$--$5.43\times$ relative to warm-started IRLS-Huber and scaled Schweppe-GM baselines at lower total runtime.

### Statements of Originality and Compliance
- We confirm that this manuscript is original, has not been published previously, and is not currently under consideration for publication elsewhere.
- All authors have approved the manuscript and agreed with its submission to *IEEE Transactions on Smart Grid*.
- The authors declare no conflicts of interest.
- All 231 test networks derive from open public repositories; benchmark generation protocols and evaluation scripts will be released publicly upon publication.

Thank you very much for your time and consideration.

Sincerely,

**[Corresponding Author Name]**  
[Title / Position]  
[Department, Institution]  
[City, Country]  
Email: [corresponding.author@institution.edu]
