"""Per-sample acquisition orders, replay of an order under another model, and the tree-search policy of Theorem 1(a)."""
import numpy as np
import torch
from mfaeig.mfa import MFAState, mfa_eig


@torch.no_grad()
def eig_orders(model, X, B, chunk=256, state=None):
    """Greedy EIG under `model`; returns per-step MAP decisions of the same model and the n x B order."""
    hist, orders = [[] for _ in range(B)], []
    for s0 in range(0, len(X), chunk):
        st = (state or MFAState)(model, X[s0:s0 + chunk]); oo = []
        for b in range(B):
            j = mfa_eig(st).argmax(1); st.observe(j); oo.append(j)
            hist[b].append(st.logpost().argmax(1).cpu().numpy())
        orders.append(torch.stack(oo, 1).cpu().numpy())
    return [np.concatenate(h) for h in hist], np.concatenate(orders)


@torch.no_grad()
def replay(model, X, order, chunk=256):
    """Decisions of the MFA `model` along a given per-sample order (n x B)."""
    B = order.shape[1]; hist = [[] for _ in range(B)]
    for s0 in range(0, len(X), chunk):
        st = MFAState(model, X[s0:s0 + chunk]); oo = torch.tensor(order[s0:s0 + chunk], device=X.device)
        for b in range(B):
            st.observe(oo[:, b]); hist[b].append(st.logpost().argmax(1).cpu().numpy())
    return [np.concatenate(h) for h in hist]


@torch.no_grad()
def tree_orders(model, X, L, B, chunk=1024):
    """Binary search of Theorem 1(a): start at the root (heap index 0), observe the node feature, go left if > 0,
    for L steps; afterwards continue with greedy EIG. Returns MAP decisions, order and the leaf reached (heap order)."""
    hist, orders, leaves = [[] for _ in range(B)], [], []
    for s0 in range(0, len(X), chunk):
        st = MFAState(model, X[s0:s0 + chunk]); n = len(st.X); ar = torch.arange(n, device=X.device)
        node = torch.zeros(n, dtype=torch.long, device=X.device); oo = []
        for b in range(B):
            if b < L:
                j = node
                node = 2 * node + 1 + (st.X[ar, j] <= 0).long()
            else:
                j = mfa_eig(st).argmax(1)
            st.observe(j); oo.append(j)
            hist[b].append(st.logpost().argmax(1).cpu().numpy())
        orders.append(torch.stack(oo, 1).cpu().numpy())
        leaves.append((node - (2 ** L - 1)).cpu().numpy())
    return [np.concatenate(h) for h in hist], np.concatenate(orders), np.concatenate(leaves)
