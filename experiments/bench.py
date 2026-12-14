"""Static and adaptive MFA-EIG benchmark."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mfaeig import common
import os
import time

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI
from sklearn.mixture import GaussianMixture

from experiments.protocol import dataset_args, synchronize
from mfaeig.data import budget, load_split, n_factors
from mfaeig.mfa import MFA, run_mfa


def main():
    args = dataset_args(__doc__, mixed=True)
    ds, seed, mix = args.dataset, args.seed, args.mix == "mix"
    fn = f"{common.ROOT}/results/bench{'_mix' if mix else ''}/{ds}_q5_s{seed}.json"
    if os.path.exists(fn):
        return
    fraction = 0.12
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory
        fraction = max(fraction, min(0.75, 3.5 * 2**30 / total_memory))
    dev = common.setup(frac=fraction)
    common.seed_all(seed)
    Xtr, Xte, ytr, yte, (n, D), K = load_split(ds, seed)
    B = budget(D); qq = n_factors(len(Xtr), K)
    synchronize(dev)
    t0 = time.time()
    gm = GaussianMixture(K, covariance_type="diag", n_init=3, reg_covar=1e-3, max_iter=300, random_state=seed).fit(Xtr)
    binary = np.array([len(np.unique(Xtr[:, j])) == 2 for j in range(D)]) if mix else None   # two distinct training values
    m = MFA(K, q=qq, dev=dev, binary=binary).fit(Xtr, gm.predict_proba(Xtr))
    synchronize(dev)
    t_fit = time.time() - t0
    Xte_t = torch.tensor(Xte, device=dev)
    full = m.predict_full(Xte)
    res = dict(dataset=ds, seed=seed, model=f"MFA_q{qq}" + (f"_mix{int(binary.sum())}" if mix else ""), n=n, D=D, K=K, B=B,
               n_test=len(Xte), fit_sec=t_fit, full_NMI=float(NMI(yte, full)), full_ARI=float(ARI(yte, full)),
               diag_full_NMI=float(NMI(yte, gm.predict(Xte))), curves={}, times={})


    def record(name, hist, t):
        res["curves"][name] = dict(fid=[float((h == full).mean()) for h in hist],
                                   NMI=[float(NMI(yte, h)) for h in hist], ARI=[float(ARI(yte, h)) for h in hist])
        res["times"][name] = t


    g = torch.Generator(device=dev).manual_seed(seed)
    t = time.time(); h, _ = run_mfa(m, Xte_t, B, "eig"); record("adaptive_eig", h, time.time() - t)         # MFA-EIG
    t = time.time(); h, _ = run_mfa(m, Xte_t, B, "maxvar"); record("adaptive_maxvar", h, time.time() - t)
    t = time.time(); h, _ = run_mfa(m, Xte_t, B, "random", gen=g); record("adaptive_random", h, time.time() - t)
    # diagonal-EIG order: order chosen by greedy EIG under the separately fitted diagonal GMM, decisions by the MFA
    from mfaeig.diag import DiagGMM, run_adaptive, laplacian_score
    from mfaeig.acquire import replay
    G = DiagGMM(gm.weights_, gm.means_, gm.covariances_, dev)
    t = time.time(); _, order = run_adaptive(G, Xte_t, B, policy="eig")
    record("adaptive_eig_diag", replay(m, Xte_t, order), time.time() - t)
    # static EIG: population greedy on min(1000, n_tr) training samples
    rs = np.random.RandomState(seed)
    sub = torch.tensor(Xtr[rs.choice(len(Xtr), min(1000, len(Xtr)), replace=False)], device=dev)
    t = time.time(); _, S = run_mfa(m, sub, B, "static_eig"); record("static_eig", run_mfa(m, Xte_t, B, "fixed", order=S)[0], time.time() - t)
    ls = laplacian_score(Xtr, seed=seed)
    record("static_laplacian", run_mfa(m, Xte_t, B, "fixed", order=list(np.argsort(ls)[:B]))[0], 0.0)
    sep = (gm.weights_[:, None] * (gm.means_ - gm.means_.T @ gm.weights_) ** 2).sum(0) / (gm.weights_ @ gm.covariances_)
    record("static_gmmsep", run_mfa(m, Xte_t, B, "fixed", order=list(np.argsort(-sep)[:B]))[0], 0.0)
    hs = [run_mfa(m, Xte_t, B, "fixed", order=list(rs.permutation(D)[:B]))[0] for _ in range(3)]   # same rs, continued
    res["curves"]["static_random"] = {k: [float(v) for v in np.mean([[f(h) for h in hh] for hh in hs], 0)]
                                      for k, f in [("fid", lambda h: (h == full).mean()), ("NMI", lambda h: NMI(yte, h)), ("ARI", lambda h: ARI(yte, h))]}
    res["static_eig_set"] = [int(s) for s in S]
    common.save_json(res, fn)


if __name__ == "__main__":
    main()
