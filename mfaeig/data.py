import numpy as np
from sklearn.model_selection import train_test_split
from mfaeig.common import ROOT


def make_cube(n=10000, seed=0):
    """CUBE (Shim et al. 2018): D=20, 8 classes; class c is a binary-cube vertex on features c..c+2 (+N(0,0.1^2)),
    all other features U(0,1)."""
    rs = np.random.RandomState(seed)
    y = rs.randint(0, 8, n)
    X = rs.rand(n, 20)
    for i in range(n):
        c = y[i]; bits = [(c >> b) & 1 for b in range(3)]
        X[i, c:c + 3] = np.array(bits) + 0.1 * rs.randn(3)
    return X, y


def std_tr(Xtr, Xte):
    """Standardization with the mean and standard deviation of the training part only."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return ((Xtr - mu) / sd).astype(np.float32), ((Xte - mu) / sd).astype(np.float32)


def load_split(ds, seed):
    """70/30 stratified split (random_state=seed), standardized with training statistics.
    CUBE is always generated with seed 0; the run seed fixes the split and the initialization."""
    if ds == "CUBE":
        X, y = make_cube(seed=0)
    elif ds in ("Paul15", "Paul15nolib"):
        d = np.load(f"{ROOT}/data/processed/{ds}_s{seed}.npz"); X, y = d["X"], d["y"]
    else:
        d = np.load(f"{ROOT}/data/processed/{ds}.npz"); X, y = d["X"], d["y"]
    X = X.astype(np.float32)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    Xtr, Xte = std_tr(Xtr, Xte)
    return Xtr, Xte, ytr, yte, X.shape, int(y.max() + 1)


def budget(D):
    return D if D <= 20 else (int(np.ceil(0.3 * D)) if D <= 250 else int(np.ceil(0.1 * D)))


def n_factors(n_tr, K, q=5):
    """q = 5, reduced for small training sets (q = 3 on GLIOMA)."""
    return min(q, max(1, n_tr // (2 * K) - 1))
