"""DIME with MFA pseudo-labels."""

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
    run = start("dime_full", ds, seed)
    if run is None:
        return
    dev, fn, Xtr, Xte, yte, n, D, K, B, qq, gm, m, full, Xe = run

    import torch.nn as nn, torch.nn.functional as F
    ztr = m.predict_full(Xtr)
    def mlp(out):
        return nn.Sequential(nn.Linear(2 * D, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, out)).to(dev)
    pred, val = mlp(K), mlp(D)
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

    inp = lambda x, mk: torch.cat([x * mk, mk], 1)
    ar = lambda k: torch.arange(k, device=dev)
    opt = torch.optim.Adam(list(pred.parameters()) + list(val.parameters()), 1e-3)
    E, H = 30, B
    for ep in range(E):
        eps = 0.5 * (0.1 ** (ep / max(1, E - 1)))
        for i in range(0, len(tr), bs):
            idx = tr[torch.randperm(len(tr), device=dev)[:bs]]
            x, z = Xt[idx], Zt[idx]; nb = len(idx)
            mk = torch.zeros(nb, D, device=dev); loss = 0.0
            for t in range(H):
                v = val(inp(x, mk)).masked_fill(mk > 0, -1e9)
                explore = torch.rand(nb, device=dev) < eps
                jr = torch.rand(nb, D, device=dev).masked_fill(mk > 0, -1.0).argmax(1)
                j = torch.where(explore, jr, v.argmax(1))
                ce0 = F.cross_entropy(pred(inp(x, mk)), z, reduction="none")
                mk2 = mk.clone(); mk2[ar(nb), j] = 1.0
                ce1 = F.cross_entropy(pred(inp(x, mk2)), z, reduction="none")
                loss = loss + F.mse_loss(v[ar(nb), j], (ce0 - ce1).detach()) + ce1.mean()   # v_j estimates the CE decrease
                mk = mk2
            opt.zero_grad(); (loss / H).backward(); opt.step()

    synchronize(dev)
    t_train = time.time() - t0
    pred.eval(); val.eval()
    hp, hm = [], []
    with torch.no_grad():
        mk = torch.zeros(len(Xe), D, device=dev); st = MFAState(m, Xe)
        for b in range(B):
            j = val(torch.cat([Xe * mk, mk], 1)).masked_fill(mk > 0, -float("inf")).argmax(1)
            mk[torch.arange(len(Xe), device=dev), j] = 1.0
            st.observe(j)
            hp.append(pred(torch.cat([Xe * mk, mk], 1)).argmax(1).cpu().numpy())
            hm.append(st.logpost().argmax(1).cpu().numpy())

    res = result(run, ds, seed)
    res["train_sec"] = t_train
    res["curves"] = {
        "dime_pred": curve(hp, full, yte),
        "dime_order_mfa": curve(hm, full, yte),
    }
    common.save_json(res, fn)


if __name__ == "__main__":
    main()
