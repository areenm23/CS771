# Minor Assignment 2 – Generative Classification with Gaussian Mixture Models (MNIST)

**Task** (see `problem/Minor2_Problem_Statement.pdf`). Extend the lecture's single-Gaussian-per-class
generative classifier on MNIST to a mixture of K Gaussians per class:

1. Derive training (EM) for class-conditional GMMs with non-uniform mixing weights π_c ∈ Δ^{K-1}.
2. Derive inference for a new test point.
3. Implement it and plot train/test accuracy against K ∈ {1, 2, 5, 10, 15, 20, …}.
4. Handle test images with missing pixels (classification and reconstruction); plot accuracy vs. K.
5. Bonus: do some digits need fewer components than others?

> This folder contains the problem statement only; the implementation is not included in this repository.
