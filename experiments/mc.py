"""Decision-target information gain using Monte Carlo completions."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mfaeig import common
from hashlib import sha256
import json
import os
import time
import numpy as np
import torch
from mfaeig.mfa import MFAState, mfa_eig
from experiments.protocol import dataset_args, start


SAMPLE_COUNTS = (64, 128, 256, 512)


def checkpoint_signature(dataset, seed, B, Xte, full, model):
    configuration = (dataset, seed, B, int(os.environ.get("AFA_GHQ", "10")))
    digest = sha256(repr(configuration).encode("utf-8"))
    parameters = (tensor.detach().cpu().numpy()
                  for tensor in (model.mu, model.Lam, model.psi, model.logw))
    for array in (Xte, full, *parameters):
        digest.update(repr((array.shape, array.dtype.str)).encode("ascii"))
        digest.update(np.ascontiguousarray(array))
    return digest.hexdigest()


def resume_policies(path, signature):
    try:
        with path.open(encoding="utf-8") as stream:
            checkpoint = json.load(stream)
    except FileNotFoundError:
        return {}
    except (json.JSONDecodeError, UnicodeDecodeError):
        print(f"Ignoring unreadable MC checkpoint {path}", file=sys.stderr)
        return {}
    if (not isinstance(checkpoint, dict) or checkpoint.get("signature") != signature
            or not isinstance(checkpoint.get("runs"), dict)):
        print(f"Ignoring MC checkpoint with different inputs or format: {path}", file=sys.stderr)
        return {}
    return checkpoint["runs"]


def main():
    args = dataset_args(__doc__)
    ds, seed = args.dataset, args.seed
    run = start("mc", ds, seed)
    if run is None:
        return
    dev, fn, Xtr, Xte, yte, n, D, K, B, qq, gm, m, full, Xe = run

    from mfaeig.mfa import decision_eig
    with torch.no_grad():                                      # full-feature posterior margin, float64, evaluation only
        for a in ("Lam", "psi", "mu", "logw"):
            setattr(m, a, getattr(m, a).double())
        lp = m.logw[None] + m._logpdf_full(torch.tensor(Xte, dtype=torch.float64, device=dev))
        for a in ("Lam", "psi", "mu", "logw"):
            setattr(m, a, getattr(m, a).float())
        lps = torch.log_softmax(lp, 1).sort(1, descending=True).values.cpu().numpy()
    pmargin = np.exp(lps[:, 0]) - np.exp(lps[:, 1])
    margin = lps[:, 0] - lps[:, 1]                                                   # log-odds between the two most probable clusters
    grp = np.argsort(np.argsort(margin, kind="stable"), kind="stable") * 4 // len(margin)   # rank quartiles, 0 = nearest the boundary
    res = dict(dataset=ds, seed=seed, B=B, n_test=len(Xte), margin=pmargin.tolist(), logodds_margin=margin.tolist(),
               group=grp.tolist(), runs={})


    @torch.no_grad()
    def run(policy, S=None, chunk=256):
        g = torch.Generator(device=dev).manual_seed(seed)
        hits, orders = [], []
        for s0 in range(0, len(Xe), chunk):
            st = MFAState(m, Xe[s0:s0 + chunk]); hh, oo = [], []
            for b in range(B):
                if policy == "eig":
                    j = mfa_eig(st).argmax(1)
                else:                                                                # ties broken by the EIG about z
                    j = (decision_eig(st, S=S, gen=g) + 1e-3 * mfa_eig(st)).argmax(1)
                st.observe(j); oo.append(j)
                hh.append(st.logpost().argmax(1).cpu().numpy())
            hits.append(np.stack(hh, 1)); orders.append(torch.stack(oo, 1).cpu().numpy())
        return np.concatenate(hits) == full[:, None], np.concatenate(orders)          # n x B hit matrix


    def rec(name, H, order, t):
        quartiles = [H[grp == q] for q in range(4)]
        res["runs"][name] = dict(fid=H.mean(0).tolist(), sample_auc=H.mean(1).tolist(), sec=t,
                                 fid_by_q=[hits.mean(0).tolist() if len(hits) else None for hits in quartiles],
                                 first=order[:, 0].tolist(), order10=order[:, :min(B, 10)].tolist())


    partial = Path(fn + ".partial")
    signature = checkpoint_signature(ds, seed, B, Xte, full, m)
    res["runs"].update(resume_policies(partial, signature))

    def checkpoint():
        common.save_json(dict(signature=signature, runs=res["runs"]), str(partial))

    if "eig" not in res["runs"]:
        t = time.time(); H, o = run("eig"); rec("eig", H, o, time.time() - t)
        checkpoint()
    for S in SAMPLE_COUNTS:
        if f"deig{S}" in res["runs"]:
            continue
        t = time.time(); H, o = run("deig", S, chunk=max(4, 4096 // S)); rec(f"deig{S}", H, o, time.time() - t)
        checkpoint()
    common.save_json(res, fn)

    partial.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
