"""Correlated Gaussian blocks."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mfaeig import common
import argparse
import os

import numpy as np
import torch

from mfaeig.mfa import MFA, run_mfa
from sklearn.mixture import GaussianMixture


def main():
    from mfaeig.diag import DiagGMM, run_adaptive
    from mfaeig.acquire import replay
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rho", type=float)
    parser.add_argument("seed", type=int)
    parser.add_argument("block_size", type=int, choices=(5, 10, 20))
    args = parser.parse_args()
    rho, seed, m_ = args.rho, args.seed, args.block_size
    if not 0 <= rho < 1:
        parser.error("rho must be in [0, 1)")
    suffix = "" if m_ == 10 else f"_m{m_}"
    fn = f"{common.ROOT}/results/corr/r{rho:.2f}_s{seed}{suffix}.json"
    if os.path.exists(fn):
        return
    dev = common.setup()
    common.seed_all(seed)
    K, G, delta = 8, 10, 1.0
    D = G * m_
    rs = np.random.RandomState(seed)
    shift = rs.randn(K, G) * delta                             # cluster x block mean shift


    def make(n):
        z = rs.randint(K, size=n)
        f = rs.randn(n, G)                                     # shared block factor -> equicorrelation rho
        e = rs.randn(n, G, m_)
        X = shift[z][:, :, None] + np.sqrt(rho) * f[:, :, None] + np.sqrt(1 - rho) * e
        return X.reshape(n, D).astype(np.float32), z


    Xtr, ztr = make(20000); Xte, zte = make(4000)
    R0 = np.eye(K)[ztr] * 0.98 + 0.02 / K
    mf = MFA(K, q=G, dev=dev).fit(Xtr, R0, outer=10)
    gm = GaussianMixture(K, covariance_type="diag", reg_covar=1e-3, max_iter=200,
                         means_init=np.stack([Xtr[ztr == c].mean(0) for c in range(K)]), random_state=seed).fit(Xtr)
    full = mf.predict_full(Xte); Xte_t = torch.tensor(Xte, device=dev); B = 30
    h_mfa, _ = run_mfa(mf, Xte_t, B, "eig")
    h_diag_own, order = run_adaptive(DiagGMM(gm.weights_, gm.means_, gm.covariances_, dev), Xte_t, B, policy="eig")
    h_diag_order = replay(mf, Xte_t, order)
    fid = lambda H: [float((h == full).mean()) for h in H]
    res = dict(rho=rho, kappa=1 + (m_ - 1) * rho, seed=seed, K=K, G=G, m=m_, B=B,
               fid_mfa=fid(h_mfa), fid_diag_order=fid(h_diag_order), fid_diag_own=fid(h_diag_own))
    common.save_json(res, fn)


if __name__ == "__main__":
    main()
