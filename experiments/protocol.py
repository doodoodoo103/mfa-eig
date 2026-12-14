"""Training-only model initialization and metrics shared by the real-data runs."""

import argparse
from pathlib import Path
from typing import NamedTuple

from mfaeig import common
import numpy as np
import torch
from sklearn.metrics import normalized_mutual_info_score
from sklearn.mixture import GaussianMixture

from mfaeig.data import budget, load_split, n_factors
from mfaeig.mfa import MFA


class Run(NamedTuple):
    dev: torch.device
    path: str
    train: np.ndarray
    test: np.ndarray
    test_labels: np.ndarray
    n: int
    D: int
    K: int
    B: int
    factors: int
    gmm: GaussianMixture
    mfa: MFA
    full: np.ndarray
    test_tensor: torch.Tensor


def dataset_args(description, mixed=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("dataset")
    parser.add_argument("seed", type=int)
    if mixed:
        parser.add_argument("mix", nargs="?", choices=("mix",))
    return parser.parse_args()


def start(folder, dataset, seed):
    path = f"{common.ROOT}/results/{folder}/{dataset}_q5_s{seed}.json"
    if Path(path).is_file():
        return None
    dev = common.setup()
    common.seed_all(seed)
    Xtr, Xte, _, yte, (n, D), K = load_split(dataset, seed)
    B = budget(D)
    factors = n_factors(len(Xtr), K)
    gm = GaussianMixture(
        K, covariance_type="diag", n_init=3, reg_covar=1e-3, max_iter=300,
        random_state=seed,
    ).fit(Xtr)
    model = MFA(K, q=factors, dev=dev).fit(Xtr, gm.predict_proba(Xtr))
    full = model.predict_full(Xte)
    Xe = torch.tensor(Xte, device=dev)
    return Run(dev, path, Xtr, Xte, yte, n, D, K, B, factors, gm, model, full, Xe)


def result(run, dataset, seed):
    return dict(dataset=dataset, seed=seed, model=f"MFA_q{run.factors}", n=run.n,
                D=run.D, K=run.K, B=run.B, n_test=len(run.test), curves={})


def curve(hist, target, labels):
    return {
        "fid": [float((decisions == target).mean()) for decisions in hist],
        "NMI": [float(normalized_mutual_info_score(labels, decisions)) for decisions in hist],
    }


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
