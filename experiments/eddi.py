"""EDDI with a partial VAE and MFA pseudo-labels."""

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
    run = start("eddi", ds, seed)
    if run is None:
        return
    dev, fn, Xtr, Xte, yte, n, D, K, B, qq, gm, m, full, Xe = run

    ztr = m.predict_full(Xtr)
    synchronize(dev)
    t0 = time.time()
    Hd, Z = 256, 20
    class PVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(2 * D, Hd)
            self.enc = nn.Sequential(nn.ReLU(), nn.Linear(Hd, Hd), nn.ReLU(), nn.Linear(Hd, 2 * Z))
            self.dec = nn.Sequential(nn.Linear(Z, Hd), nn.ReLU(), nn.Linear(Hd, Hd), nn.ReLU(), nn.Linear(Hd, D))
            self.logvar = nn.Parameter(torch.zeros(D))
            self.cls = nn.Sequential(nn.Linear(Z, Hd), nn.ReLU(), nn.Linear(Hd, K))
        def encode_pre(self, pre):
            h = self.enc(pre); return h[..., :Z], h[..., Z:].clamp(-8, 8)
        def encode(self, x, mk):
            return self.encode_pre(self.l1(torch.cat([x * mk, mk], -1)))

    net = PVAE().to(dev)
    Xt, Zt = torch.tensor(Xtr, device=dev), torch.tensor(ztr, device=dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    bs = min(256, len(Xt)); steps = max(3000, 100 * (len(Xt) // bs))
    for it in range(steps):
        idx = torch.randint(0, len(Xt), (bs,), device=dev)
        x, z = Xt[idx], Zt[idx]
        k = torch.randint(0, B + 1, (bs, 1), device=dev)
        mk = (torch.rand(bs, D, device=dev).argsort(1) < k).float()
        mu_, lv = net.encode(x, mk)
        zz = mu_ + torch.exp(0.5 * lv) * torch.randn_like(mu_)
        rec = 0.5 * (((x - net.dec(zz)) ** 2) * torch.exp(-net.logvar) + net.logvar).sum(1)
        kl = 0.5 * (mu_ ** 2 + torch.exp(lv) - lv - 1).sum(1)
        loss = (rec + kl).mean() / D + F.cross_entropy(net.cls(mu_), z)
        opt.zero_grad(); loss.backward(); opt.step()
    synchronize(dev)
    t_train = time.time() - t0
    net.eval()
    M = 8 if D <= 700 else 4                                   # samples for the information reward
    hp, hm = [], []
    with torch.no_grad():
        Wx, Wm = net.l1.weight[:, :D], net.l1.weight[:, D:]
        for s0 in range(0, len(Xe), 128):
            x = Xe[s0:s0 + 128]; nb = len(x)
            mk = torch.zeros(nb, D, device=dev); st = MFAState(m, x); hpc, hmc = [], []
            for b in range(B):
                pre = net.l1(torch.cat([x * mk, mk], 1))
                mu_, lv = net.encode_pre(pre)
                lp0 = F.log_softmax(net.cls(mu_), 1)
                zs = mu_[:, None] + torch.exp(0.5 * lv)[:, None] * torch.randn(nb, M, Z, device=dev)
                xs = net.dec(zs) + torch.exp(0.5 * net.logvar) * torch.randn(nb, M, D, device=dev)
                R = torch.zeros(nb, D, device=dev)
                J = max(1, int(2e8) // (nb * M * Hd))
                for j0 in range(0, D, J):                       # first layer is linear: adding x_j is a rank-one change
                    jj = slice(j0, min(D, j0 + J))
                    pj = pre[:, None, None, :] + xs[:, :, jj, None] * Wx[:, jj].T[None, None] + Wm[:, jj].T[None, None]
                    mj, _ = net.encode_pre(pj)
                    lpj = F.log_softmax(net.cls(mj), -1)
                    R[:, jj] = (torch.exp(lpj) * (lpj - lp0[:, None, None, :])).sum(-1).mean(1)   # E KL(p(z|x_o,x_j) || p(z|x_o))
                j = R.masked_fill(mk > 0, -float("inf")).argmax(1)
                mk[torch.arange(nb, device=dev), j] = 1.0
                st.observe(j)
                mu_, _ = net.encode(x, mk)
                hpc.append(net.cls(mu_).argmax(1).cpu().numpy()); hmc.append(st.logpost().argmax(1).cpu().numpy())
            hp.append(hpc); hm.append(hmc)
    # concatenate chunks per step; curves eddi_pred, eddi_order_mfa   -> results/eddi/

    hp = [np.concatenate([chunk[b] for chunk in hp]) for b in range(B)]
    hm = [np.concatenate([chunk[b] for chunk in hm]) for b in range(B)]
    res = result(run, ds, seed)
    res["train_sec"] = t_train
    res["curves"] = {
        "eddi_pred": curve(hp, full, yte),
        "eddi_order_mfa": curve(hm, full, yte),
    }
    common.save_json(res, fn)


if __name__ == "__main__":
    main()
