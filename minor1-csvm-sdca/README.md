# Minor Assignment 1 – Analysis and Correction of a C-SVM Solver

**Task.** "Melbo" implemented stochastic dual coordinate maximisation (SDCM/SDCA) for the C-SVM, but the
code gives ~30–35 % test accuracy on an Arbiter-PUF problem (where a C-SVM should exceed 95 %), and the
plotted primal/dual objectives violate weak duality. All bugs are confined to cell 5 of the notebook.
Data: 100 000 CRPs of a 32-bit Arbiter PUF (`APUF_CRP.txt`); 1 000 are used for training.

## Contents

| File | Purpose |
|---|---|
| `01_melbo_original_buggy.ipynb` | Starter notebook exactly as given (buggy). |
| `02_fixed_solver_report_version.ipynb` | Notebook the report's numbers come from (test accuracy ≈ 0.956, C = 0.09). |
| `03_fixed_solver_q1_q2_25_runs.ipynb` | Annotated fixes (old lines kept as comments) and 25 repeated runs: mean test accuracy ≈ **0.952** (range 0.941–0.965). |
| `04_C_sweep_q3.ipynb` | Effect of C: C = 1e-5 → 0.936, C = 1e4 → 0.977 in the logged runs. |
| `report/Minor1_Report.pdf` | Written report: errors found, corrected results, hyper-parameter study. |
| `problem/Minor1_Problem_Statement.pdf` | Official problem statement. |

## Fixes in `doCoordOptCSVMDual` (see notebook 03)

1. **Clip at the upper bound.** `if newAlphai < C: newAlphai = C` → `if newAlphai > C: newAlphai = C`.
2. **Primal bookkeeping.** `w -= (new + old)·y·x` → `w += (new − old)·y·x`, and likewise for `b`.
3. **Unconstrained optimum.** The old value of `α_i` must be taken out of the margin before solving:
   `newAlphai = (1 - y[i]*(x.dot(w) + b - alpha[i]*y[i]*normSq[i])) / normSq[i]`.

## Running

```bash
cd minor1-csvm-sdca
jupyter notebook 03_fixed_solver_q1_q2_25_runs.ipynb
```

## Note

Results vary by about ±0.5 % between runs because the train/test split is random.
