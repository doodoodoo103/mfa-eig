"""Decision-consistent fine-tuning and the order/posterior factorial comparison."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mfaeig import common
import time
import numpy as np
import torch
from sklearn.metrics import normalized_mutual_info_score as NMI
from mfaeig.mfa import MFA, MFAState, LOG2PI, mfa_eig, run_mfa
from experiments.protocol import dataset_args, start, synchronize


def main():
    args = dataset_args(__doc__)
    ds, seed = args.dataset, args.seed
    run = start("dc", ds, seed)
    if run is None:
        return
    dev, fn, Xtr, Xte, yte, n, D, K, B, qq, gm, m, full, Xe = run

    import torch.nn.functional as F
    from mfaeig.acquire import eig_orders, replay
    full_te, ztr_full = m.predict_full(Xte), m.predict_full(Xtr)          # zhat_0: reference decisions, fixed
    nval = min(1000, max(2 * K, len(Xtr) // 5))
    rs = np.random.RandomState(seed)
    perm = rs.permutation(len(Xtr)); iv, it_ = perm[:nval], perm[nval:]   # validation part, excluded from fine-tuning
    Xv, zv = torch.tensor(Xtr[iv], device=dev), ztr_full[iv]


    def fid_auc(model, Xs, ref, B_):
        h, _ = run_mfa(model, Xs, B_, "eig")
        return float(np.mean([(x == ref).mean() for x in h])), h


    class Params(torch.nn.Module):
        def __init__(self, mm):
            super().__init__()
            self.mu = torch.nn.Parameter(mm.mu.clone()); self.Lam = torch.nn.Parameter(mm.Lam.clone())
            self.rpsi = torch.nn.Parameter(torch.log(torch.expm1((mm.psi - mm.floor).clamp_min(1e-6))))
            self.logw = torch.nn.Parameter(mm.logw.clone()); self.floor = mm.floor

        def psi(self):
            return F.softplus(self.rpsi) + self.floor

        def loglik(self, x, M):
            """n x K log p(x_o, c) for masks M (n x D) — Woodbury on observed entries."""
            psi, L = self.psi(), self.Lam
            Pi = M[:, None, :] / psi[None]
            Pm = torch.eye(qq, device=dev) + torch.einsum("kjq,nkj,kjr->nkqr", L, Pi, L)
            dd = (x[:, None, :] - self.mu[None]) * M[:, None, :]
            bb = torch.einsum("nkj,kjq->nkq", dd / psi[None], L)
            Lp = torch.linalg.cholesky(Pm)
            Eu = torch.cholesky_solve(bb[..., None], Lp)[..., 0]
            quad = (dd * dd / psi[None]).sum(-1) - (bb * Eu).sum(-1)
            logdet = 2 * torch.log(torch.diagonal(Lp, dim1=-2, dim2=-1)).sum(-1) + (M[:, None, :] * torch.log(psi)[None]).sum(-1)
            return F.log_softmax(self.logw, 0)[None] - 0.5 * (quad + logdet + M.sum(1, keepdim=True) * LOG2PI)

        def to_mfa(self):
            mm = MFA(K, q=qq, dev=dev)
            with torch.no_grad():
                mm.mu, mm.Lam, mm.psi = self.mu.detach().clone(), self.Lam.detach().clone(), self.psi().detach().clone()
                mm.logw = F.log_softmax(self.logw, 0).detach().clone()
            mm.pb, mm.Dc, mm.bmask, mm.binary = torch.full((K, D), .5, device=dev), D, None, None
            return mm


    def fine_tune(lam, iters=1500, lr=1e-3):
        bs = 64 if D * K >= 20000 else 256                     # see Section 9, item 1
        nt = min(3000, len(it_))
        Xt = torch.tensor(Xtr[it_[:nt]], device=dev); zt = torch.tensor(ztr_full[it_[:nt]], device=dev)
        Htr = min(B, 100)
        seqs = []                                               # greedy EIG trajectories of the original model
        with torch.no_grad():
            for s0 in range(0, nt, 256):
                st = MFAState(m, Xt[s0:s0 + 256]); sq = []
                for b in range(Htr):
                    j = mfa_eig(st).argmax(1); st.observe(j); sq.append(j)
                seqs.append(torch.stack(sq, 1))
        seqs = torch.cat(seqs)
        pm = Params(m).to(dev)
        opt = torch.optim.Adam(pm.parameters(), lr)
        best = (fid_auc(m, Xv, zv, B)[0], 0, m)                 # iteration 0 (the original model) is a candidate
        for itn in range(1, iters + 1):
            idx = torch.randint(0, nt, (bs,), device=dev)
            x, z = Xt[idx], zt[idx]
            k = torch.randint(1, B + 1, (bs, 1), device=dev)
            half = bs // 2
            Mr = (torch.rand(bs, D, device=dev).argsort(1) < k).float()                 # random subsets, size U[1, B]
            kt = torch.randint(1, Htr + 1, (bs,), device=dev)
            Mt = torch.zeros(bs, D, device=dev)
            pos = torch.arange(Htr, device=dev)[None] < kt[:, None]
            Mt.scatter_(1, seqs[idx], pos.float())                                      # trajectory prefixes, length U[1, B']
            Mk = torch.cat([Mt[:half], Mr[half:]])
            ce = F.cross_entropy(pm.loglik(x, Mk), z)
            nll = -torch.logsumexp(pm.loglik(x, torch.ones_like(Mk)), 1).mean() / D
            loss = ce + lam * nll
            opt.zero_grad(); loss.backward(); opt.step()
            if itn % 50 == 0:
                mm = pm.to_mfa()
                v = fid_auc(mm, Xv, zv, B)[0]
                if v > best[0]:
                    best = (v, itn, mm)
        return best


    res = dict(dataset=ds, seed=seed, model=f"MFA_q{qq}", n=n, D=D, K=K, B=B, n_test=len(Xte), curves={})
    def rec(name, h, t):
        res["curves"][name] = dict(fid=[float((x == full_te).mean()) for x in h], NMI=[float(NMI(yte, x)) for x in h], sec=t)

    with torch.no_grad():
        t = time.time(); h, _ = run_mfa(m, Xe, B, "eig"); rec("eig", h, time.time() - t)            # A00
    synchronize(dev)
    t = time.time()
    LAMS = (0.1, 1.0)
    cands = [fine_tune(lam) for lam in LAMS]
    li = int(np.argmax([c[0] for c in cands]))                # eta and checkpoint chosen together by validation fidelity
    vbest, itbest, mdc = cands[li]
    synchronize(dev)
    res["ft_sec"] = time.time() - t
    res["dc_best_it"], res["dc_val"], res["dc_lam"] = itbest, vbest, LAMS[li]
    with torch.no_grad():
        t = time.time()
        h, _ = run_mfa(mdc, Xe, B, "eig"); rec("dc_eig", h, time.time() - t)                       # A11 = MFA-EIG-DC
        _, o0 = eig_orders(m, Xe, B); _, o1 = eig_orders(mdc, Xe, B)
        rec("A00_m0order_m0post", replay(m, Xe, o0), 0.0)     # must equal "eig"
        rec("A01_m0order_dcpost", replay(mdc, Xe, o0), 0.0)   # original order, fine-tuned posterior
        rec("A10_dcorder_m0post", replay(m, Xe, o1), 0.0)     # fine-tuned order, original posterior
        res["dc_full_agree"] = float((mdc.predict_full(Xte) == full_te).mean()) if itbest else 1.0
    common.save_json(res, fn)


if __name__ == "__main__":
    main()
