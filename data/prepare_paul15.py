"""Select Paul15 genes independently for each training split."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mfaeig.common import ROOT
import numpy as np
from sklearn.model_selection import train_test_split

from data.prepare_data import EXPECTED, save_npz


def training_genes(X, train, count=2000):
    return np.argsort(-X[train].var(0))[:count]


def prepare(processed, seeds):
    with np.load(processed / "Paul15_raw.npz") as source:
        C, y = source["C"], source["y"]
    lib = C.sum(1, keepdims=True)
    if (lib <= 0).any():
        raise ValueError("Paul15 contains cells with a non-positive library size")
    n, D, K = EXPECTED["Paul15"]
    Xr = np.log1p(C)
    all_cells = np.log1p(C / lib * np.median(lib))
    all_genes = np.argsort(-all_cells.var(0))[:D]
    del all_cells
    for seed in seeds:
        itr, _ = train_test_split(np.arange(len(y)), test_size=0.3, random_state=seed, stratify=y)
        Xs = np.log1p(C / lib * np.median(lib[itr]))
        g1 = training_genes(Xs, itr, D)
        g2 = training_genes(Xr, itr, D)
        for key, data, genes in (("Paul15", Xs, g1), ("Paul15nolib", Xr, g2)):
            X = data[:, genes].astype(np.float32)
            if (*X.shape, len(np.unique(y))) != (n, D, K):
                raise ValueError(f"{key}: expected {(n, D, K)}, got {(*X.shape, len(np.unique(y)))}")
            save_npz(processed / f"{key}_s{seed}.npz", X=X, y=y, genes=genes)
        print(f"Paul15 seed {seed}: {len(np.intersect1d(g1, all_genes))}/{D} genes overlap", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=range(5))
    args = parser.parse_args()
    prepare(Path(ROOT) / "data/processed", args.seeds)


if __name__ == "__main__":
    main()
