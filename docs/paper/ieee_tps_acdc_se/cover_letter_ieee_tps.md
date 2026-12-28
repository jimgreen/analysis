# Cover Letter — *IEEE Transactions on Power Systems*

> 使用说明：正式提交 ScholarOne 时，请将下方 `[Bracketed Placeholders]` 替换为真实日期、通讯作者姓名、单位与邮箱，直接复制英文正文粘贴至 Cover Letter 栏或另存为 PDF 上传。

---

**Date:** [Month Day, Year]

**To:**  
Editor-in-Chief  
*IEEE Transactions on Power Systems*  
IEEE Power & Energy Society

**Subject:** Submission of Original Manuscript — *"High-Reliability Scalable State Estimation for Large-Scale Hybrid AC/DC Power Systems"*

Dear Editor-in-Chief,

We are pleased to submit our original manuscript entitled **"High-Reliability Scalable State Estimation for Large-Scale Hybrid AC/DC Power Systems"** for consideration as a regular paper in *IEEE Transactions on Power Systems*.

### Summary of Contributions
Static state estimation (SE) on large AC, DC, and hybrid AC/DC grids remains challenging under cold flat starts and stressed conditions. Weak AC buses can drop to the lower $P$--$V$ branch, unconverged bad data rejection (BDR) trials can delete valid meters due to removed-row objective bias, 100~MVA normalization with $10{,}000\times$ weight spreads blurs low-voltage faults with transmission noise tails, and uniform high penalties on zero injections, closed switches, and VSC loss equalities degrade conditioning and slow down sparse solves.

This paper addresses these issues in a single sparse estimator without relaxing tolerances ($\mathrm{tol}=10^{-6}$) or using case-specific rules:
1. **Flat-start convergence recovery and retained-subset BDR check:** Two-stage DC-angle warm starting, upper-branch voltage reset after feasibility checks, wide-angle no-deletion continuation, and a retained-subset objective check ($J_{\mathrm{kept}}$) that removes baseline bias during unconverged BDR trials.
2. **Cross-scale BDR with residual-gap testing and matching-based rank protection:** MVA-based flow quantiles (12/50/100~MVA), a low-residual check, an ordered-residual gap test separating clustered distribution outliers from smooth heavy tails, and a single-pass $O(\mathrm{nnz})$ bipartite-matching filter that keeps full structural rank during batch deletion.
3. **Deferred row-scaled equality closure and sparse acceleration:** Admittance-scaled zero-injection weighting during BDR, followed by terminal row-scaled SPD augmented Lagrangian (SPD-ALM) projection with a fallback Hachtel saddle-point step and free-state KKT refinement, paired with Block Woodbury updates, PARDISO/CHOLMOD symbolic reuse, and C++17 sparse kernels.

Across **210 public electric grids (4,616 strict flat-start runs up to 82,000 buses and 254,988 states)**, the estimator reaches 100.00% convergence and full rank, cuts false deletions by 79.2% (precision $53.91\% \to 82.17\%$), scales near-linearly as $O(N^{0.94})$--$O(N^{0.98})$ (8.09~s warm starts on 82,000 buses), and outperforms classical WLS+$3\sigma$, warm-started IRLS-Huber, warm-started Schweppe-Huber GM ($2.17\times$--$2.26\times$ faster), IRLS-L1 (LAV), and NDR baselines.

### Statements of Originality and Compliance
- We confirm that this manuscript is original, has not been published previously, and is not currently under consideration for publication elsewhere.
- All authors have approved the manuscript and agreed with its submission to *IEEE Transactions on Power Systems*.
- The authors declare no conflicts of interest.
- All 210 test topologies derive from open public repositories; benchmark generation protocols and evaluation scripts will be released publicly upon publication.

Thank you very much for your time and consideration.

Sincerely,

**[Corresponding Author Name]**  
[Title / Position]  
[Department, Institution]  
[City, Country]  
Email: [corresponding.author@institution.edu]
