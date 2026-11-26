import numpy as np
from sklearn.metrics.pairwise import polynomial_kernel

# ---------- HYPERPARAMETERS (set defaults; tuned values) ----------
BEST_DEGREE = 3
BEST_COEF0 = 0.5

def my_kernel(X1, Z1, X2, Z2):
    degree = BEST_DEGREE
    coef0 = BEST_COEF0

    X1 = np.asarray(X1).reshape(-1, 1)
    X2 = np.asarray(X2).reshape(-1, 1)
    Z1 = np.asarray(Z1).reshape(-1, 2)
    Z2 = np.asarray(Z2).reshape(-1, 2)

    Kz = polynomial_kernel(Z1, Z2, degree=degree, coef0=coef0)
    Kx = X1 @ X2.T
    Ktilde = Kx * Kz + 1.0
    return Ktilde

def my_decode(w):
    k = 32
    W = np.asarray(w).reshape((k+1, k+1))

    U, S, VT = np.linalg.svd(W, full_matrices=False)
    s1 = S[0]
    u = np.sqrt(s1) * U[:, 0]
    v = np.sqrt(s1) * VT[0, :]

    if u[0] < 0:
        u = -u
        v = -v

    def recover_from_model(model_vec):
        alpha = np.zeros(k)
        beta = np.zeros(k)

        alpha[0] = model_vec[0]
        beta[k-1] = model_vec[k]

        for i in range(k-1, 0, -1):
            beta[i-1] = model_vec[i] - alpha[i]
            alpha[i] = model_vec[i] - beta[i-1]

        p = np.zeros(k); q = np.zeros(k)
        r = np.zeros(k); s = np.zeros(k)

        for i in range(k):
            Sval = alpha[i] + beta[i]
            Dval = alpha[i] - beta[i]

            if Sval >= 0:
                p[i] = Sval; q[i] = 0.0
            else:
                p[i] = 0.0; q[i] = -Sval

            if Dval >= 0:
                r[i] = Dval; s[i] = 0.0
            else:
                r[i] = 0.0; s[i] = -Dval

        return p, q, r, s

    a, b, c, d = recover_from_model(u)
    p_, q_, r_, s_ = recover_from_model(v)

    return a, b, c, d, p_, q_, r_, s_
