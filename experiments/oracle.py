"""Full-information greedy reference."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mfaeig import common
import numpy as np
import torch
from experiments.protocol import result, curve
from mfaeig.mfa import MFAState, LOG2PI
from experiments.protocol import dataset_args, start


def main():
    args = dataset_args(__doc__)
    ds, seed = args.dataset, args.seed
    run = start("oracle", ds, seed)
    if run is None:
        return
    dev, fn, Xtr, Xte, yte, n, D, K, B, qq, gm, m, full, Xe = run

    Zf = torch.tensor(full, device=dev); hist = []
    with torch.no_grad():
        for s0 in range(0, len(Xe), 128):
            st = MFAState(m, Xe[s0:s0 + 128]); z = Zf[s0:s0 + 128]; hc = []
            ar = torch.arange(len(z), device=dev)
            for b in range(B):
                mean, var = st.predictive()                                            # n K D
                ll = -0.5 * ((st.X[:, None, :] - mean) ** 2 / var + torch.log(var) + LOG2PI)
                lpn = st.lj[:, :, None] + ll
                lpn = lpn - torch.logsumexp(lpn, 1, keepdim=True)
                j = lpn[ar, z].masked_fill(st.mask, -float("inf")).argmax(1)            # largest p(zhat_full | x_o, x_j)
                st.observe(j); hc.append(st.logpost().argmax(1).cpu().numpy())
            hist.append(hc)
    h = [np.concatenate([x[b] for x in hist]) for b in range(B)]

    res = result(run, ds, seed)
    res["curves"]["oracle_full_info"] = curve(h, full, yte)
    common.save_json(res, fn)


if __name__ == "__main__":
    main()
