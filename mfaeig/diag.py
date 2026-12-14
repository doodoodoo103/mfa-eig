"""Diagonal Gaussian mixture with missing features and Gauss-Hermite EIG (used for the diagonal-EIG and matched-diagonal
orders, Fig. 3), and the Laplacian score."""
import math
import numpy as np
import torch

LOG2PI = math.log(2 * math.pi)


class DiagGMM:
    def __init__(self, weights, means, variances, dev, Q=10):
        self.dev = dev
        self.logw = torch.log(torch.as_tensor(weights, dtype=torch.float32, device=dev).clamp_min(1e-12))
        self.mu = torch.as_tensor(means, dtype=torch.float32, device=dev)          # K x D
        self.var = torch.as_tensor(variances, dtype=torch.float32, device=dev)     # K x D
        self.K, self.D = self.mu.shape
        t, w = np.polynomial.hermite.hermgauss(Q)
        self.t = torch.tensor(t, dtype=torch.float32, device=dev)
        self.wq = torch.tensor(w / math.sqrt(math.pi), dtype=torch.float32, device=dev)
        self.Q = Q
        self._L = {}

    def loglik(self, X):
        """per-feature log N(x_j; mu_kj, var_kj): n x K x D."""
        return -0.5 * ((X[:, None, :] - self.mu[None]) ** 2 / self.var[None] + torch.log(self.var[None]) + LOG2PI)

    def node_table(self, j0, j1):
        key = (j0, j1)
        if key not in self._L:
            mu, var = self.mu[:, j0:j1], self.var[:, j0:j1]                                  # K x J
            xn = mu[:, None, :] + torch.sqrt(2 * var)[:, None, :] * self.t[None, :, None]   # c x Q x J
            L = -0.5 * ((xn[None] - mu[:, None, None, :]) ** 2 / var[:, None, None, :]
                        + torch.log(var)[:, None, None, :] + LOG2PI)                         # k x c x Q x J
            self._L[key] = L
        return self._L[key]

    @staticmethod
    def entropy(lp):
        return -(torch.exp(lp) * lp).sum(-1)

    def eig(self, lp, avail, chunk_pairs=20000):
        """lp: n x K normalized log posterior; avail: n x D bool (unobserved). Returns n x D EIG (-inf where not avail)."""
        n = lp.shape[0]
        H0 = self.entropy(lp)
        r = torch.exp(lp)
        out = torch.full((n, self.D), -float("inf"), device=self.dev)
        J = max(1, min(self.D, chunk_pairs // max(1, n)))
        for j0 in range(0, self.D, J):
            j1 = min(self.D, j0 + J)
            L = self.node_table(j0, j1)                                     # k c Q J
            for s0 in range(0, n, max(1, chunk_pairs // (j1 - j0))):
                s1 = min(n, s0 + max(1, chunk_pairs // (j1 - j0)))
                a = lp[s0:s1, :, None, None, None] + L[None]                   # n k c Q J
                a = a - torch.logsumexp(a, 1, keepdim=True)
                Hn = -(torch.exp(a) * a).sum(1)                                 # n c Q J
                EH = torch.einsum("ncqj,nc,q->nj", Hn, r[s0:s1], self.wq)
                out[s0:s1, j0:j1] = H0[s0:s1, None] - EH
        return out.masked_fill(~avail, -float("inf"))


def posterior_from_mask(gmm, LL, mask):
    """LL: n x K x D per-feature loglik; mask: n x D float {0,1}. Returns normalized log posterior n x K."""
    lp = gmm.logw[None] + (LL * mask[:, None, :]).sum(-1)
    return lp - torch.logsumexp(lp, 1, keepdim=True)


def run_adaptive(gmm, X, B, policy="eig", gen=None):
    """Greedy per-sample EIG acquisition under the diagonal mixture. Returns per-step decisions and the order (n x B)."""
    n, D = X.shape
    LL = gmm.loglik(X)
    mask = torch.zeros(n, D, device=X.device)
    lp = posterior_from_mask(gmm, LL, mask)
    hist, order = [], []
    for b in range(B):
        avail = mask == 0
        if policy == "eig":
            score = gmm.eig(lp, avail)
        else:
            score = torch.rand(n, D, device=X.device, generator=gen).masked_fill(~avail, -float("inf"))
        j = score.argmax(1)
        mask[torch.arange(n, device=X.device), j] = 1
        lp = lp + LL[torch.arange(n, device=X.device), :, j]
        lp = lp - torch.logsumexp(lp, 1, keepdim=True)
        hist.append(lp.argmax(1).cpu().numpy()); order.append(j.cpu().numpy())
    return hist, np.stack(order, 1)


def laplacian_score(X, k=5, nmax=2000, seed=0):
    rs = np.random.RandomState(seed)
    if len(X) > nmax:
        X = X[rs.choice(len(X), nmax, replace=False)]
    from sklearn.neighbors import NearestNeighbors
    nn_ = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dist, idx = nn_.kneighbors(X)
    t = np.mean(dist[:, 1:] ** 2)
    n = len(X)
    W = np.zeros((n, n))
    for i in range(n):
        W[i, idx[i, 1:]] = np.exp(-dist[i, 1:] ** 2 / t)
    W = np.maximum(W, W.T)
    d = W.sum(1)
    Lm = np.diag(d) - W
    f = X - (X.T @ d / d.sum())[None]
    num = np.einsum("nj,nm,mj->j", f, Lm, f); den = np.einsum("nj,n,nj->j", f, d, f) + 1e-12
    return num / den  # smaller = better
