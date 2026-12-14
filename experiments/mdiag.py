"""Acquisition using the MFA marginal distributions with diagonal covariance."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mfaeig import common
import torch
from sklearn.metrics import normalized_mutual_info_score as NMI
from mfaeig.mfa import MFAState, mfa_eig
from experiments.protocol import dataset_args, start


def main():
    args = dataset_args(__doc__)
    ds, seed = args.dataset, args.seed
    run = start("mdiag", ds, seed)
    if run is None:
        return
    dev, fn, Xtr, Xte, yte, n, D, K, B, qq, gm, m, full, Xe = run

    from mfaeig.diag import DiagGMM, run_adaptive, posterior_from_mask
    from mfaeig.acquire import replay
    var = (m.Lam ** 2).sum(-1) + m.psi                                          # K x D marginal variances of the MFA
    G = DiagGMM(torch.exp(m.logw).cpu().numpy(), m.mu.cpu().numpy(), var.cpu().numpy(), dev)
    # checks on the first test chunk: equal initial EIG, same first feature, same posterior after it
    st = MFAState(m, Xe[:256]); e_mfa = mfa_eig(st)
    lp0 = posterior_from_mask(G, G.loglik(Xe[:256]), torch.zeros(len(st.X), D, device=dev))
    e_dg = G.eig(lp0, torch.ones(len(st.X), D, dtype=torch.bool, device=dev))
    chk = dict(max_abs_eig0=float((e_mfa - e_dg).abs().max()), first_same=float((e_mfa.argmax(1) == e_dg.argmax(1)).float().mean()))
    j = e_mfa.argmax(1); st.observe(j)
    lp1 = lp0 + G.loglik(Xe[:256])[torch.arange(len(j), device=dev), :, j]; lp1 = lp1 - torch.logsumexp(lp1, 1, keepdim=True)
    chk["max_abs_post1"] = float((torch.exp(st.logpost()) - torch.exp(lp1)).abs().max())
    _, order = run_adaptive(G, Xe, B, policy="eig")
    h = replay(m, Xe, order)
    res = dict(dataset=ds, seed=seed, B=B, checks=chk,
               curves={"mdiag_order": dict(fid=[float((x == full).mean()) for x in h], NMI=[float(NMI(yte, x)) for x in h])})

    common.save_json(res, fn)


if __name__ == "__main__":
    main()
