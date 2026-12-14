"""GDFS with MFA pseudo-labels."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mfaeig import common
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.protocol import result, curve, synchronize
from mfaeig.mfa import MFAState
from experiments.protocol import dataset_args, start


def main():
    args = dataset_args(__doc__)
    ds, seed = args.dataset, args.seed
    run = start("gdfs_full", ds, seed)
    if run is None:
        return
    dev, fn, Xtr, Xte, yte, n, D, K, B, qq, gm, m, full, Xe = run

    import torch.nn as nn, torch.nn.functional as F
    ztr = m.predict_full(Xtr)
    def mlp(out):
        return nn.Sequential(nn.Linear(2 * D, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, out)).to(dev)
    pred, sel = mlp(K), mlp(D)
    Xt, Zt = torch.tensor(Xtr, device=dev), torch.tensor(ztr, device=dev)
    Xv_idx = torch.randperm(len(Xt), device=dev)
    nval = max(K, len(Xt) // 10)
    va, tr = Xv_idx[:nval], Xv_idx[nval:]                     # the 10% hold-out is not used for selection
    bs = min(256, len(tr))
    synchronize(dev)
    t0 = time.time()
    opt = torch.optim.Adam(pred.parameters(), 1e-3)           # 1) predictor pre-training with random masks
    for ep in range(60):
        for i in range(0, len(tr), bs):
            idx = tr[torch.randperm(len(tr), device=dev)[:bs]]
            x = Xt[idx]
            k = torch.randint(0, B + 1, (len(idx), 1), device=dev)
            mk = (torch.rand(len(idx), D, device=dev).argsort(1) < k).float()
            loss = F.cross_entropy(pred(torch.cat([x * mk, mk], 1)), Zt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    opt = torch.optim.Adam(list(pred.parameters()) + list(sel.parameters()), 1e-3)   # 2) joint greedy training
    E = 30
    for ep in range(E):
        tau = 2.0 * (0.05 ** (ep / max(1, E - 1)))            # Concrete temperature 2 -> 0.1
        for i in range(0, len(tr), bs):
            idx = tr[torch.randperm(len(tr), device=dev)[:bs]]
            x, z = Xt[idx], Zt[idx]
            mk = torch.zeros(len(idx), D, device=dev)
            loss = 0.0
            for t in range(B):                                 # horizon = full budget B
                logit = sel(torch.cat([x * mk, mk], 1)).masked_fill(mk > 0, -1e9)
                soft = F.gumbel_softmax(logit, tau=tau, hard=False)
                ms = torch.clamp(mk + soft, max=1.0)
                loss = loss + F.cross_entropy(pred(torch.cat([x * ms, ms], 1)), z)
                mk = torch.clamp(mk + F.one_hot(logit.argmax(1), D).float(), max=1.0)
            opt.zero_grad(); (loss / B).backward(); opt.step()
    synchronize(dev)
    t_train = time.time() - t0
    pred.eval(); sel.eval()
    hp, hm = [], []
    with torch.no_grad():
        mk = torch.zeros(len(Xe), D, device=dev); st = MFAState(m, Xe)
        for b in range(B):
            j = sel(torch.cat([Xe * mk, mk], 1)).masked_fill(mk > 0, -float("inf")).argmax(1)
            mk[torch.arange(len(Xe), device=dev), j] = 1.0
            st.observe(j)
            hp.append(pred(torch.cat([Xe * mk, mk], 1)).argmax(1).cpu().numpy())
            hm.append(st.logpost().argmax(1).cpu().numpy())
    # curves: gdfs_pred = hp, gdfs_order_mfa = hm; store train_sec = t_train   -> results/gdfs_full/

    res = result(run, ds, seed)
    res["train_sec"] = t_train
    res["curves"] = {
        "gdfs_pred": curve(hp, full, yte),
        "gdfs_order_mfa": curve(hm, full, yte),
    }
    common.save_json(res, fn)


if __name__ == "__main__":
    main()
