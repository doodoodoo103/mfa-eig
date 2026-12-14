"""Compare full-covariance and MFA acquisition on identical batches."""

import math
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mfaeig import common
import numpy as np
import torch
from sklearn.metrics import normalized_mutual_info_score as NMI

from experiments.protocol import curve, dataset_args, result, start, synchronize
from mfaeig.acquire import eig_orders, replay
from mfaeig.fullcov import FullGMM, FullState


def select_regularization(Xtr, R0, K, seed, dev):
    perm = np.random.RandomState(seed).permutation(len(Xtr))
    nv = max(K, len(Xtr) // 5)
    iv, it = perm[:nv], perm[nv:]
    scores, errors = {}, {}
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
        try:
            score = FullGMM(K, lam, dev).fit(Xtr[it], R0[it]).score(Xtr[iv])
            if not math.isfinite(score):
                raise ValueError(f"non-finite validation log-likelihood: {score}")
            scores[lam] = score
        except (RuntimeError, ValueError) as exc:
            scores[lam] = None
            errors[lam] = str(exc)
        if torch.device(dev).type == "cuda":
            torch.cuda.empty_cache()
    valid = {lam: score for lam, score in scores.items() if score is not None}
    if not valid:
        raise RuntimeError(f"All full-covariance fits failed: {errors}")
    return max(valid, key=valid.get), scores, errors


def measure_orders(model, X, B, chunk, state=None):
    dev = X.device
    cuda = dev.type == "cuda"
    synchronize(dev)
    if cuda:
        torch.cuda.reset_peak_memory_stats(dev)
        base = torch.cuda.memory_allocated(dev)
    t = time.perf_counter()
    hist, order = eig_orders(model, X, B, chunk=chunk, state=state)
    synchronize(dev)
    step_ms = (time.perf_counter() - t) / (len(X) * B) * 1e3
    peak_mb = (torch.cuda.max_memory_allocated(dev) - base) / 2**20 if cuda else None
    return hist, order, step_ms, peak_mb


def compare_orders(full_model, mfa, X, B, chunk):
    while True:
        try:
            full = measure_orders(
                full_model, X, B, chunk, state=lambda model, batch: FullState(model, batch, B),
            )
            matched = measure_orders(mfa, X, B, chunk)
            return full, matched, chunk
        except torch.cuda.OutOfMemoryError:
            if chunk == 1 or X.device.type != "cuda":
                raise
        torch.cuda.empty_cache()
        chunk = max(1, chunk // 2)


def main():
    args = dataset_args(__doc__)
    run = start("fullcov", args.dataset, args.seed)
    if run is None:
        return
    dev, fn, Xtr, Xte, yte, _, D, K, B, qq, gm, m, full, Xe = run
    R0 = gm.predict_proba(Xtr)
    lam, scores, errors = select_regularization(Xtr, R0, K, args.seed, dev)
    synchronize(dev)
    t = time.perf_counter()
    g = FullGMM(K, lam, dev).fit(Xtr, R0)
    synchronize(dev)
    fit_sec_full = time.perf_counter() - t
    own_full = g.predict_full(Xte)
    g.finalize()
    chunk = int(max(1, min(1024, 1.5e9 // (K * B * D * 4))))
    full_orders, mfa_orders, chunk = compare_orders(g, m, Xe, B, chunk)
    h_own, order, step_ms_full, peak_mb_full = full_orders
    h_mfa, order_mfa, step_ms_mfa, peak_mb_mfa = mfa_orders
    res = result(run, args.dataset, args.seed)
    res.update(
        lam_val=scores, lam_errors=errors, lam=lam, fit_sec_full=fit_sec_full,
        own_full_NMI=float(NMI(yte, own_full)), mfa_full_NMI=float(NMI(yte, full)),
        own_full_agree_mfa=float((own_full == full).mean()), chunk_full=chunk,
        step_ms_full=step_ms_full, step_ms_mfa=step_ms_mfa,
        peak_mb_full=peak_mb_full, peak_mb_mfa=peak_mb_mfa,
        params_full=K * D * (D + 3) // 2, params_mfa=K * D * (qq + 2),
        first_feature_same=float((order[:, 0] == order_mfa[:, 0]).mean()),
    )
    res["curves"].update(
        fullcov_order_mfa=curve(replay(m, Xe, order), full, yte),
        fullcov_own=curve(h_own, own_full, yte),
        mfa_eig=curve(h_mfa, full, yte),
    )
    common.save_json(res, fn)


if __name__ == "__main__":
    main()
