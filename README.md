# CS771 – Introduction to Machine Learning (IIT Kanpur, 2025-26-I)

Coursework for **CS771: Introduction to Machine Learning** (Instructor: Prof. Purushottam Kar), covering
SVM optimisation, generative models, kernel methods, and machine-learning attacks on Physical
Unclonable Functions (PUFs).

| Assignment | Topic | What's in this repo |
|---|---|---|
| [Minor 1](minor1-csvm-sdca/) | Debugging a C-SVM dual solver (SDCM/SDCA) on an Arbiter-PUF dataset | Buggy starter, fixed notebooks, experiments, PDF report |
| [Minor 2](minor2-gmm-generative-classifier/) | Generative classification on MNIST with Gaussian Mixture Models | Problem statement only |
| [Major 1](major1-semiparametric-kernel-and-puf-decoding/) | (1.1) Semi-parametric regression via a custom kernel, (1.2) recovering XOR-Arbiter-PUF delays from a linear model | Final `submit.py`, hyper-parameter search, results, PDF report |

## Highlights

- **Minor 1 – fixing a broken SVM solver.** Melbo's stochastic dual coordinate maximisation code reached only
  ~35 % test accuracy on a 32-bit Arbiter PUF. After the fixes it reaches **~95–96 %** (1 000 training
  points); the primal and dual objectives then behave as weak duality requires.
- **Major 1.1 – semi-parametric regression as pure kernel ridge regression.** The model
  `y = ⟨p, φ(z)⟩ · x + b` becomes plain kernel regression with

  `K̃((x₁,z₁),(x₂,z₂)) = x₁x₂ · (z₁ᵀz₂ + c)^d + 1`

  Tuned to `degree = 3, coef0 = 0.5` → **test R² ≈ 0.970**. With `coef0 = 0` the fit collapses
  (R² ≤ 0.79); see [`results/kernel_hyperparam_results.csv`](major1-semiparametric-kernel-and-puf-decoding/results/kernel_hyperparam_results.csv).
- **Major 1.2 – inverting an XOR Arbiter PUF.** A 1089-dim model `w = u ⊗ v` is reshaped to a 33×33
  (rank-1) matrix, an SVD gives `u` and `v`, and each is inverted to non-negative delays `(p, q, r, s)`.
  On the 10 provided models the 256 decoded delays reproduce `w` to ~1e-16, all ≥ 0.

## Repository layout

```
cs771-intro-to-ml/
├── README.md
├── requirements.txt
├── minor1-csvm-sdca/
│   ├── 01_melbo_original_buggy.ipynb          # starter code from the assignment
│   ├── 02_fixed_solver_report_version.ipynb   # notebook the report is based on
│   ├── 03_fixed_solver_q1_q2_25_runs.ipynb    # annotated fixes, 25 repeated runs
│   ├── 04_C_sweep_q3.ipynb                    # C = 1e-5 and C = 1e4
│   ├── APUF_CRP.txt                           # 100 000 CRPs of a 32-bit Arbiter PUF
│   ├── report/Minor1_Report.pdf
│   └── problem/Minor1_Problem_Statement.pdf
├── minor2-gmm-generative-classifier/
│   └── problem/Minor2_Problem_Statement.pdf
└── major1-semiparametric-kernel-and-puf-decoding/
    ├── submit.py                              # final submission: my_kernel + my_decode
    ├── q1_kernel_hyperparameter_search.ipynb  # degree / coef0 sweep
    ├── results/kernel_hyperparam_results.csv
    ├── public_*.txt                           # public train/test data + the 10 models
    └── problem/Major1_Problem_Statement.pdf
```

## Getting started

```bash
git clone <this-repo-url>
cd cs771-intro-to-ml
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Notebooks load data via relative paths, so **run each notebook from inside its own project folder**
(e.g. `cd minor1-csvm-sdca`).

## Notes

- Assignment problem statements belong to the course instructors and are included only for context.
- Dataset files are those distributed with the assignments.
- If you are taking this or a similar course, follow your institute's academic-integrity policy.
