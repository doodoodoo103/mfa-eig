"""Mixture of factor analyzers (MFA) with exact conditional acquisition.

Component c: x = mu_c + Lam_c u + e,  u ~ N(0, I_q), e ~ N(0, diag(psi_c)).
Given observed set o, the factor posterior is u | x_o, c ~ N(P_c^-1 b_c, P_c^-1),
  P_c = I + Lam_co^T Psi_co^-1 Lam_co,  b_c = Lam_co^T Psi_co^-1 (x_o - mu_co),
and every unobserved feature has an exact 1-D predictive  x_j | x_o, c ~ N(mu_cj + Lam_cj m_c, Lam_cj P_c^-1 Lam_cj^T + psi_cj).
Observing x_j adds log N(x_j; pred) to log p(x_o, c) (chain rule) and a rank-1 update to (P_c, b_c).
Optional binary columns (mixed MFA): Bernoulli given c, independent of the factors (Lam rows 0); exact 2-outcome EIG.
"""
import math, os
import numpy as np
import torch

LOG2PI = math.log(2 * math.pi)


class MFA:
    def __init__(self, K, q=5, dev="cuda", psi_floor=1e-3, binary=None):
        self.K, self.q, self.dev, self.floor = K, q, dev, psi_floor
        self.binary = None if binary is None or not np.any(binary) else np.asarray(binary, bool)
        self.bmask = None

    def _bits(self, X):
        return (X[..., self.bmask] > self.mid).to(X.dtype)

    # ------------------------------------------------------------------ fitting (GEM: responsibilities + FA on S_c)
    def _logpdf_full(self, X):
        """n x K log N(x; mu_c, Lam Lam^T + Psi) via Woodbury / determinant lemma."""
        out = []
        for c in range(self.K):
            d = X - self.mu[c]
            if self.bmask is not None:
                d = d * (~self.bmask).to(X.dtype)
            Pi = 1.0 / self.psi[c]
            LtPi = self.Lam[c].T * Pi                       # q x D
            M = torch.eye(self.q, device=self.dev, dtype=X.dtype) + LtPi @ self.Lam[c]
            Lm = torch.linalg.cholesky(M)
            z = torch.cholesky_solve((d @ LtPi.T).T, Lm).T  # n x q
            quad = (d * d * Pi).sum(1) - (z * (d @ LtPi.T)).sum(1)
            logdet = 2 * torch.log(torch.diagonal(Lm)).sum() + torch.log(self.psi[c]).sum()
            out.append(-0.5 * (quad + logdet + self.Dc * LOG2PI))
        out = torch.stack(out, 1)
        if self.bmask is not None:
            bt = self._bits(X)
            out = out + bt @ torch.log(self.pb[:, self.bmask]).T + (1 - bt) @ torch.log1p(-self.pb[:, self.bmask]).T
        return out

    def fit(self, X, R0, outer=30, inner=10):
        X = torch.as_tensor(X, dtype=torch.float64, device=self.dev)
        n, D = X.shape
        R = torch.as_tensor(R0, dtype=torch.float64, device=self.dev)
        self.Lam = torch.zeros(self.K, D, self.q, dtype=torch.float64, device=self.dev)
        self.psi = torch.ones(self.K, D, dtype=torch.float64, device=self.dev)
        self.mu = torch.zeros(self.K, D, dtype=torch.float64, device=self.dev)
        self.pb = torch.full((self.K, D), 0.5, dtype=torch.float64, device=self.dev)
        self.Dc = D
        if self.binary is not None:
            self.bmask = torch.as_tensor(self.binary, device=self.dev)
            xb = X[:, self.bmask]
            self.lo, self.hi = xb.min(0).values, xb.max(0).values
            self.mid = (self.lo + self.hi) / 2
            self.Dc = int((~self.bmask).sum())
            cm = (~self.bmask).to(X.dtype)
        init = True
        for it in range(outer):
            Nk = R.sum(0) + 1e-10
            self.logw = torch.log(Nk / n)
            for c in range(self.K):
                w = R[:, c]
                mu = (w @ X) / Nk[c]
                d = X - mu
                S = (d * w[:, None]).T @ d / Nk[c] + 1e-6 * torch.eye(D, dtype=X.dtype, device=self.dev)
                self.mu[c] = mu
                if self.bmask is not None:  # FA on the continuous block only; Bernoulli M-step (Beta(1,1) smoothing)
                    S = S * cm[:, None] * cm[None, :] + torch.diag(1 - cm)
                    self.pb[c, self.bmask] = (w @ self._bits(X) + 1) / (Nk[c] + 2)
                if init:  # PPCA-style start from the top-q eigenvectors of S
                    ev, V = torch.linalg.eigh(S)
                    ev, V = ev.flip(0)[:self.q], V.flip(1)[:, :self.q]
                    s2 = torch.diagonal(S).mean() * 0.5
                    self.Lam[c] = V * torch.sqrt((ev - s2).clamp_min(1e-6))
                    self.psi[c] = torch.diagonal(S).clamp_min(self.floor) * 0.5 + self.floor
                L, psi = self.Lam[c], self.psi[c]
                for _ in range(inner):  # factor-analysis EM in covariance form
                    Pi = 1.0 / psi
                    LtPi = L.T * Pi
                    G = torch.linalg.inv(torch.eye(self.q, dtype=X.dtype, device=self.dev) + LtPi @ L)
                    beta = G @ LtPi                                  # q x D
                    SbT = S @ beta.T                                 # D x q
                    Eu = torch.eye(self.q, dtype=X.dtype, device=self.dev) - beta @ L + beta @ SbT
                    L = SbT @ torch.linalg.inv(Eu)
                    psi = (torch.diagonal(S) - (L * SbT).sum(1)).clamp_min(self.floor)
                    if self.bmask is not None:
                        L = L * cm[:, None]; psi = torch.where(self.bmask, torch.ones_like(psi), psi)
                self.Lam[c], self.psi[c] = L, psi
            init = False
            lp = self.logw[None] + self._logpdf_full(X)
            R = torch.softmax(lp, 1)
        self.R_train = R
        if self.bmask is not None:  # mu on binary columns = predictive mean (used by maxvar / completions)
            self.mu[:, self.bmask] = self.lo + (self.hi - self.lo) * self.pb[:, self.bmask]
            self.lo, self.hi, self.mid = self.lo.float(), self.hi.float(), self.mid.float()
        for a in ("Lam", "psi", "mu", "logw", "pb"):
            setattr(self, a, getattr(self, a).float())
        return self

    def predict_full(self, X):
        X = torch.as_tensor(X, dtype=torch.float64, device=self.dev)
        saved = {a: getattr(self, a) for a in ("Lam", "psi", "mu", "logw", "pb")}
        for a, v in saved.items():
            setattr(self, a, v.double())
        if self.bmask is not None:
            self.mid = self.mid.double()
        p = (self.logw[None] + self._logpdf_full(X)).argmax(1).cpu().numpy()
        if self.bmask is not None:
            self.mid = self.mid.float()
        for a, v in saved.items():
            setattr(self, a, v)
        return p


class MFAState:
    """Per-sample acquisition state for all components."""

    def __init__(self, m, X):
        self.m, self.X = m, X
        n, D = X.shape
        K, q = m.K, m.q
        self.P = torch.eye(q, device=X.device).repeat(n, K, 1, 1)       # n K q q
        self.b = torch.zeros(n, K, q, device=X.device)
        self.lj = m.logw[None].repeat(n, 1)                               # log p(x_o, c)
        self.mask = torch.zeros(n, D, dtype=torch.bool, device=X.device)
        if m.bmask is not None:
            self._mid_full = torch.zeros(D, device=X.device)
            self._mid_full[m.bmask] = m.mid

    def logpost(self):
        return self.lj - torch.logsumexp(self.lj, 1, keepdim=True)

    def predictive(self, cols=None):
        """mean, var of x_j | x_o, c for columns cols: n K J."""
        m = self.m
        Lam = m.Lam if cols is None else m.Lam[:, cols]                   # K J q
        Pinv = torch.linalg.inv(self.P)                                    # n K q q
        mf = (Pinv @ self.b[..., None])[..., 0]                            # n K q
        mean = (m.mu if cols is None else m.mu[:, cols])[None] + torch.einsum("kjq,nkq->nkj", Lam, mf)
        var = torch.einsum("kjq,nkqr,kjr->nkj", Lam, Pinv, Lam) + (m.psi if cols is None else m.psi[:, cols])[None]
        if m.bmask is not None and cols is None:
            pbb = m.pb[:, m.bmask]
            var[:, :, m.bmask] = ((m.hi - m.lo) ** 2 * pbb * (1 - pbb))[None].expand(var.shape[0], -1, -1)
        return mean, var

    def observe(self, j):
        """j: n long tensor, one new feature per sample."""
        n = self.X.shape[0]
        ar = torch.arange(n, device=self.X.device)
        mean, var = self.predictive_one(j)
        x = self.X[ar, j]
        ll = -0.5 * ((x[:, None] - mean) ** 2 / var + torch.log(var) + LOG2PI)
        if self.m.bmask is not None:  # Bernoulli likelihood where the picked column is binary
            pj = self.m.pb[:, j].T                                         # n K
            llb = torch.where((x > self._mid_full[j])[:, None], torch.log(pj), torch.log1p(-pj))
            ll = torch.where(self.m.bmask[j][:, None], llb, ll)
        self.lj = self.lj + ll
        lam = self.m.Lam[:, j].permute(1, 0, 2)                            # n K q
        psi = self.m.psi[:, j].T                                           # n K
        self.P = self.P + lam[..., :, None] * lam[..., None, :] / psi[..., None, None]
        self.b = self.b + lam * ((x[:, None] - self.m.mu[:, j].T) / psi)[..., None]
        self.mask[ar, j] = True

    def predictive_one(self, j):
        lam = self.m.Lam[:, j].permute(1, 0, 2)                            # n K q
        Pinv = torch.linalg.inv(self.P)
        mf = (Pinv @ self.b[..., None])[..., 0]
        mean = self.m.mu[:, j].T + (lam * mf).sum(-1)
        var = torch.einsum("nkq,nkqr,nkr->nk", lam, Pinv, lam) + self.m.psi[:, j].T
        return mean, var


def mfa_eig(st, Q=None):
    """EIG for every unobserved feature: n x D. Gauss-Hermite order Q (default 10)."""
    Q = Q or int(os.environ.get("AFA_GHQ", "10"))
    t, w = np.polynomial.hermite.hermgauss(Q)
    t = torch.tensor(t, dtype=torch.float32, device=st.X.device)
    wq = torch.tensor(w / math.sqrt(math.pi), dtype=torch.float32, device=st.X.device)
    lp = st.logpost(); r = torch.exp(lp)
    H0 = -(r * lp).sum(1)
    n, D = st.X.shape; K = st.m.K
    out = torch.full((n, D), -float("inf"), device=st.X.device)
    J = max(1, min(D, int(1.5e8) // (n * K * K * Q)))
    for j0 in range(0, D, J):
        cols = torch.arange(j0, min(D, j0 + J), device=st.X.device)
        mean, var = st.predictive(cols)                                    # n K J
        xn = mean[:, :, None, :] + torch.sqrt(2 * var)[:, :, None, :] * t[None, None, :, None]   # n c Q J
        a = lp[:, :, None, None, None] - 0.5 * ((xn[:, None] - mean[:, :, None, None, :]) ** 2 / var[:, :, None, None, :]
                                                + torch.log(var)[:, :, None, None, :] + LOG2PI)   # n k c Q J
        a = a - torch.logsumexp(a, 1, keepdim=True)
        Hn = -(torch.exp(a) * a).sum(1)                                    # n c Q J
        out[:, j0:j0 + len(cols)] = H0[:, None] - torch.einsum("ncqj,nc,q->nj", Hn, r, wq)
    if st.m.bmask is not None:  # exact EIG over the two outcomes of each binary column
        pb = st.m.pb[:, st.m.bmask]                                        # K Db
        p1 = r @ pb                                                        # n Db

        def H(a):
            a = a - torch.logsumexp(a, 1, keepdim=True)
            return -(torch.exp(a) * a).sum(1)
        H1, H0b = H(lp[:, :, None] + torch.log(pb)[None]), H(lp[:, :, None] + torch.log1p(-pb)[None])
        out[:, st.m.bmask] = H0[:, None] - p1 * H1 - (1 - p1) * H0b
    return out.masked_fill(st.mask, -float("inf"))


def sample_completions(st, S, gen=None):
    """S joint draws of the missing features from p(x_u | x_o) under the MFA: c ~ p(c|x_o), u ~ N(P^-1 b, P^-1), x = mu + Lam u + e.
    Returns n x S x D completed vectors (observed entries kept)."""
    m, X = st.m, st.X
    n, D = X.shape
    c = torch.multinomial(torch.exp(st.logpost()), S, replacement=True, generator=gen)       # n S
    ar = torch.arange(n, device=X.device)[:, None]
    Pc, bc = st.P[ar, c], st.b[ar, c]                                                          # n S q q, n S q
    Lc = torch.linalg.cholesky(Pc)
    mean_u = torch.cholesky_solve(bc[..., None], Lc)[..., 0]
    eps = torch.randn(mean_u.shape, device=X.device, generator=gen)
    u = mean_u + torch.linalg.solve_triangular(Lc.transpose(-1, -2), eps[..., None], upper=True)[..., 0]  # cov P^-1
    xs = m.mu[c] + torch.einsum("nsdq,nsq->nsd", m.Lam[c], u) + torch.sqrt(m.psi[c]) * torch.randn(n, S, D, device=X.device, generator=gen)
    if m.bmask is not None:
        pbc = m.pb[c][..., m.bmask]
        bit = (torch.rand(pbc.shape, device=X.device, generator=gen) < pbc).float()
        xs[..., m.bmask] = m.lo + (m.hi - m.lo) * bit
    return torch.where(st.mask[:, None, :], X[:, None, :], xs)


def decision_eig(st, S=64, alpha=2.0, gen=None):
    """Decision-target information gain I(zhat_full; x_j | x_o), zhat_full = argmax_c p(c | x_full).
    Monte Carlo over S completions; p(x_j | zhat=k, x_o) moment-matched (shrunk to the pooled moments). n x D."""
    m = st.m
    n, D = st.X.shape; K = m.K
    xs = sample_completions(st, S, gen)                                                        # n S D
    T = (m.logw[None] + m._logpdf_full(xs.reshape(n * S, D))).argmax(1).reshape(n, S)
    oh = torch.nn.functional.one_hot(T, K).float()                                             # n S K
    Nk = oh.sum(1)                                                                             # n K
    pk = (Nk + 0.5 / K) / (S + 0.5)
    HT = -(pk * torch.log(pk)).sum(1)
    out = torch.full((n, D), -float("inf"), device=st.X.device)
    J = max(1, min(D, int(1.5e8) // (n * S * K)))
    for j0 in range(0, D, J):
        x = xs[:, :, j0:j0 + J]                                                                # n S J
        mall, vall = x.mean(1, keepdim=True), x.var(1, keepdim=True) + 1e-4                    # n 1 J
        mk = (torch.einsum("nsk,nsj->nkj", oh, x) + alpha * mall) / (Nk[..., None] + alpha)
        vk = (torch.einsum("nsk,nsj->nkj", oh, x * x) + alpha * (vall + mall ** 2)) / (Nk[..., None] + alpha) - mk ** 2
        vk = vk.clamp_min(1e-4)
        ll = torch.log(pk)[:, None, :, None] - 0.5 * ((x[:, :, None, :] - mk[:, None]) ** 2 / vk[:, None] + torch.log(vk[:, None]))  # n S K J
        lp = ll - torch.logsumexp(ll, 2, keepdim=True)
        out[:, j0:j0 + J] = HT[:, None] + (torch.exp(lp) * lp).sum(2).mean(1)
    return out.masked_fill(st.mask, -float("inf"))


def run_mfa(m, X, B, policy="eig", order=None, gen=None, sample_chunk=256):
    """policy: 'eig' (adaptive), 'maxvar', 'random' (per-sample random), 'fixed' (shared order), 'static_eig' (population greedy).
    Returns per-step MAP decisions (list of B arrays) and, for static_eig, the chosen order."""
    chosen = []
    n = X.shape[0]
    chunks = [slice(0, n)] if policy == "static_eig" else [slice(s, min(n, s + sample_chunk)) for s in range(0, n, sample_chunk)]
    per_chunk = []
    for sl in chunks:
        st = MFAState(m, X[sl]); hist = []
        for b in range(B):
            if policy == "eig":
                j = mfa_eig(st).argmax(1)
            elif policy == "maxvar":  # largest mixture predictive variance of x_j | x_o
                mean, var = st.predictive()
                r = torch.exp(st.logpost())[..., None]
                mv = (r * (var + mean ** 2)).sum(1) - (r * mean).sum(1) ** 2
                j = mv.masked_fill(st.mask, -float("inf")).argmax(1)
            elif policy == "random":
                j = torch.rand(st.X.shape[0], st.X.shape[1], device=X.device, generator=gen).masked_fill(st.mask, -1).argmax(1)
            elif policy == "fixed":
                j = torch.full((st.X.shape[0],), int(order[b]), device=X.device, dtype=torch.long)
            else:  # static_eig: one feature for all samples, the largest mean EIG
                jj = int(mfa_eig(st).mean(0).argmax()); chosen.append(jj)
                j = torch.full((st.X.shape[0],), jj, device=X.device, dtype=torch.long)
            st.observe(j)
            hist.append(st.logpost().argmax(1).cpu().numpy())
        per_chunk.append(hist)
    hist_all = [np.concatenate([h[b] for h in per_chunk]) for b in range(B)]
    return hist_all, chosen
