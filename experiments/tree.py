"""Tree-structured Gaussian clusters."""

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


def make(n, rs, L, delta):
    K = 2 ** L
    z = rs.randint(K, size=n)
    X = rs.randn(n, 2 * (K - 1))
    for depth in range(L):
        prefix = z >> (L - depth)
        node = (1 << depth) - 1 + prefix
        bit = (z >> (L - depth - 1)) & 1
        X[np.arange(n), node] += np.where(bit == 0, delta, -delta)
    return X.astype(np.float32), z


def main():
    from scipy.optimize import linear_sum_assignment
    from scipy.stats import norm
    from mfaeig.acquire import eig_orders, tree_orders
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("depth", type=int, choices=(3, 4, 5))
    parser.add_argument("delta", type=float, choices=(1.5, 2.5, 4.0))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    L, delta, seed = args.depth, args.delta, args.seed
    fn = f"{common.ROOT}/results/tree/L{L}_d{delta:.1f}_s{seed}.json"
    if os.path.exists(fn):
        return
    dev = common.setup()
    common.seed_all(seed)
    K = 2 ** L
    rs = np.random.RandomState(seed)
    Xtr, ztr = make(20000, rs, L, delta); Xte, zte = make(5000, rs, L, delta)
    D = Xtr.shape[1]
    R0 = np.eye(K)[ztr] * 0.98 + 0.02 / K                     # initialized at the true labels: isolates acquisition
    m = MFA(K, q=1, dev=dev).fit(Xtr, R0, outer=10)
    lab = m.predict_full(Xtr)
    C = np.zeros((K, K)); np.add.at(C, (lab, ztr), 1)
    r, c = linear_sum_assignment(-C); mp = dict(zip(r, c))    # components -> clusters
    Xte_t = torch.tensor(Xte, device=dev); B = D
    acc = lambda h: float((np.vectorize(mp.get)(h) == zte).mean())
    res = dict(L=L, K=K, D=D, delta=delta, seed=seed, full_acc=acc(m.predict_full(Xte)), curves={},
               static_bound=[max(0.0, 0.5 - b / K) for b in range(1, B + 1)],
               adaptive_bound_acc=float(1 - L * norm.cdf(-delta)))
    g = torch.Generator(device=dev).manual_seed(seed)
    _, S = run_mfa(m, torch.tensor(Xtr[:2000], device=dev), B, "static_eig")
    res["curves"]["adaptive_eig"] = [acc(x) for x in run_mfa(m, Xte_t, B, "eig")[0]]
    res["curves"]["static_eig"] = [acc(x) for x in run_mfa(m, Xte_t, B, "fixed", order=S)[0]]
    res["curves"]["adaptive_random"] = [acc(x) for x in run_mfa(m, Xte_t, B, "random", gen=g)[0]]
    _, o_g = eig_orders(m, Xte_t, B)
    h_t, _, leaf = tree_orders(m, Xte_t, L, B)
    res["curves"]["tree_search"] = [acc(x) for x in h_t]
    res["leaf_rule_acc"] = float((leaf == zte).mean())        # heap leaf index = cluster index of make()
    res["greedy_first_root"] = float((o_g[:, 0] == 0).mean())
    depth_of = np.floor(np.log2(o_g[:, 0] + 1)).astype(int)
    res["greedy_first_depth"] = {int(d): float((depth_of == d).mean()) for d in np.unique(depth_of)}
    res["static_eig_set"] = [int(s) for s in S]
    common.save_json(res, fn)


if __name__ == "__main__":
    main()
