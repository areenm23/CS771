# Major Assignment 1 – Semi-parametric Kernel Regression & XOR-Arbiter-PUF Delay Recovery

Both problems are answered by [`submit.py`](submit.py), which exposes the two functions the course
autograder requires: `my_kernel` and `my_decode`.

## Problem 1.1 – "Melbo is Hiring" (`my_kernel`)

Model: `y = p(z)·x + b = ⟨p, φ(z)⟩ x + b`, with `z ∈ [0,1]²` and polynomial kernel
`K(z₁,z₂) = (z₁ᵀz₂ + c)^d`. `sklearn.kernel_ridge` has no explicit bias, so the problem is converted to
pure kernel regression through the feature map `ψ(x,z) = [x·φ(z); 1]`:

```
K̃((x₁,z₁),(x₂,z₂)) = x₁·x₂ · (z₁ᵀz₂ + c)^d + 1
```

`degree` and `coef0` were grid-searched with kernel ridge regression (α = 1e-3) on the 4 000 / 1 000
train/test split. Test R²:

| coef0 \ degree | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 0.0 | 0.790 | 0.571 | 0.440 | 0.363 | 0.307 |
| 0.5 | 0.9697 | 0.9699 | **0.9699** | 0.9698 | 0.9696 |

The full table is in [`results/kernel_hyperparam_results.csv`](results/kernel_hyperparam_results.csv).
`coef0 > 0` is essential and degrees 2–4 are practically tied; `submit.py` uses `degree = 3, coef0 = 0.5`.
`q1_kernel_hyperparameter_search.ipynb` repeats the search (α = 1e-2) over degrees 1–10 and coef0 ∈ {0, 1}.

## Problem 1.2 – Delay recovery for a 32-bit XOR Arbiter PUF (`my_decode`)

Given `w = u ⊗ v ∈ R^1089` (Kronecker product of the two arbiter-PUF models `u, v ∈ R^33`):

1. Reshape `w` to a 33×33 matrix `W = u vᵀ` (rank 1); its leading SVD component gives `u` and `v`, up to the
   unavoidable scale/sign ambiguity (sign fixed so that `u₀ ≥ 0`).
2. Invert the model recurrence `m₀ = α₀`, `mᵢ = αᵢ + βᵢ₋₁`, `m₃₂ = β₃₁` to get `α, β`, where
   `α = (p−q+r−s)/2` and `β = (p−q−r+s)/2`.
3. Choose minimal non-negative delays: `S = α+β = p−q` and `D = α−β = r−s` are each split into a positive part
   and a zero (e.g. `p = max(S,0)`, `q = max(−S,0)`).

On the 10 provided models (`public_mod.txt`) the returned 256 non-negative delays regenerate `w` with
max error ≈ 1.7e-16.

## Files

| Path | Purpose |
|---|---|
| `submit.py` | Final submission code (`my_kernel`, `my_decode`). |
| `q1_kernel_hyperparameter_search.ipynb` | Degree / coef0 sweep for the kernel. |
| `results/kernel_hyperparam_results.csv` | Grid-search results (R² on train/test). |
| `public_x_*.txt`, `public_Z_*.txt`, `public_y_*.txt` | Train (4 000) / test (1 000) data: video length x, features z = (popularity, difficulty), target y. |
| `public_mod.txt` | The 10 linear models (1 089 numbers each) for Problem 1.2. |
| `report/Major1_Report.pdf` | Written report: kernel derivation, hyper-parameter analysis, PUF inversion method. |
| `problem/Major1_Problem_Statement.pdf` | Official problem statement. |

## Quick check

```bash
cd major1-semiparametric-kernel-and-puf-decoding
python -c "import numpy as np; from submit import my_decode; o = my_decode(np.loadtxt('public_mod.txt')[0]); print(len(o), min(a.min() for a in o))"
```

This prints `8 0.0`: eight delay vectors of length 32, all non-negative.
