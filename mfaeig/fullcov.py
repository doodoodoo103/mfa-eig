"""Gaussian mixture with full covariances S_c + lam*I, and an acquisition state with the interface of MFAState
(so mfa_eig applies unchanged) that conditions exactly with an incremental Cholesky factor of the observed block."""
import torch
from mfaeig.mfa import LOG2PI


class FullGMM:
    def __init__(self, K, lam, dev):
        self.K, self.lam, self.dev, self.bmask = K, lam, dev, None

    def _logpdf(self, X):
        out = []
        for c in range(self.K):
            d = X - self.mu[c]
            z = torch.linalg.solve_triangular(self.Lc[c], d.T, upper=False)
            out.append(-0.5 * ((z * z).sum(0) + 2 * torch.log(torch.diagonal(self.Lc[c])).sum() + X.shape[1] * LOG2PI))
        return torch.stack(out, 1)

    def fit(self, X, R0, iters=30):
        X = torch.as_tensor(X, dtype=torch.float64, device=self.dev)
        R = torch.as_tensor(R0, dtype=torch.float64, device=self.dev)
        n, D = X.shape
        eye = torch.eye(D, dtype=X.dtype, device=self.dev)
        self.mu = torch.zeros(self.K, D, dtype=X.dtype, device=self.dev)
        self.Lc = torch.zeros(self.K, D, D, dtype=X.dtype, device=self.dev)
        for it in range(iters):
            Nk = R.sum(0) + 1e-10
            self.logw = torch.log(Nk / n)
            for c in range(self.K):
                w = R[:, c]; mu = (w @ X) / Nk[c]; d = X - mu
                S = (d * w[:, None]).T @ d / Nk[c] + self.lam * eye
                self.mu[c] = mu; self.Lc[c] = torch.linalg.cholesky(S)
            lp = self.logw[None] + self._logpdf(X)
            R = torch.softmax(lp, 1)
        self.loglik = float(torch.logsumexp(lp, 1).mean())
        return self

    def score(self, X):
        X = torch.as_tensor(X, dtype=torch.float64, device=self.dev)
        return float(torch.logsumexp(self.logw[None] + self._logpdf(X), 1).mean())

    def predict_full(self, X):
        X = torch.as_tensor(X, dtype=torch.float64, device=self.dev)
        return (self.logw[None] + self._logpdf(X)).argmax(1).cpu().numpy()

    def finalize(self):
        """float32 covariances for acquisition."""
        self.Sig = (self.Lc @ self.Lc.transpose(1, 2)).float()
        self.mu32, self.logw32 = self.mu.float(), self.logw.float()
        del self.Lc
        torch.cuda.empty_cache()
        return self


class FullState:
    """W (n K t D) holds L_oo^{-1} Sigma_{o,:}; each step costs O(K t D) per sample and stores O(K t D) numbers."""

    def __init__(self, g, X, Bmax):
        self.m, self.X = g, X
        n, D = X.shape; K = g.K
        self.mean = g.mu32[None].expand(n, K, D).clone()
        self.var = torch.diagonal(g.Sig, dim1=1, dim2=2)[None].expand(n, K, D).clone()
        self.W = torch.zeros(n, K, Bmax, D, device=X.device)
        self.t = 0
        self.lj = g.logw32[None].repeat(n, 1)
        self.mask = torch.zeros(n, D, dtype=torch.bool, device=X.device)

    def logpost(self):
        return self.lj - torch.logsumexp(self.lj, 1, keepdim=True)

    def predictive(self, cols=None):
        if cols is None:
            return self.mean, self.var.clamp_min(1e-6)
        return self.mean[:, :, cols], self.var[:, :, cols].clamp_min(1e-6)

    def observe(self, j):
        n = self.X.shape[0]; ar = torch.arange(n, device=self.X.device)
        x = self.X[ar, j]
        mj = self.mean[ar, :, j]; vj = self.var[ar, :, j].clamp_min(1e-6)                    # n K
        self.lj = self.lj + (-0.5 * ((x[:, None] - mj) ** 2 / vj + torch.log(vj) + LOG2PI))
        s = self.m.Sig[:, j, :].permute(1, 0, 2)                                                # n K D
        if self.t:
            Wt = self.W[:, :, :self.t]                                                          # n K t D
            s = s - torch.einsum("nktd,nkt->nkd", Wt, Wt[ar, :, :, j])
        w = s / torch.sqrt(vj)[..., None]
        self.W[:, :, self.t] = w; self.t += 1
        self.mean = self.mean + w * ((x[:, None] - mj) / torch.sqrt(vj))[..., None]
        self.var = self.var - w * w
        self.mask[ar, j] = True
