"""Compute Tables 2–4 and the numerical summaries for the reproduction."""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr, wilcoxon


T3 = ("CUBE", "IndianPines", "PaviaU", "Salinas", "Isolet", "Paul15", "lung", "ALLAML", "Prostate_GE")
CONTINUOUS = T3 + ("TOX_171", "GLIOMA")
T2 = T3[:7] + ("TOX_171", "ALLAML", "Prostate_GE", "GLIOMA", "HeartCleveland", "Thyroid")
DEPTHS, DELTAS = (3, 4, 5), (1.5, 2.5, 4.0)
CORRELATIONS = {5: (0.0, .3, .6, .9), 10: (0.0, .15, .3, .45, .6, .75, .9), 20: (0.0, .3, .6, .9)}
MC_SAMPLES = (64, 128, 256, 512)
METHODS = {
    "Static random": ("bench", "static_random"),
    "Laplacian score": ("bench", "static_laplacian"),
    "GMM separation": ("bench", "static_gmmsep"),
    "Static EIG": ("bench", "static_eig"),
    "Adaptive random": ("bench", "adaptive_random"),
    "Max variance": ("bench", "adaptive_maxvar"),
    "Diagonal-EIG order": ("bench", "adaptive_eig_diag"),
    "Matched-diagonal order": ("mdiag", "mdiag_order"),
    "Full-covariance order": ("fullcov", "fullcov_order_mfa"),
    "EDDI": ("eddi", "eddi_pred"),
    "EDDI order": ("eddi", "eddi_order_mfa"),
    "GDFS": ("gdfs_full", "gdfs_pred"),
    "GDFS order": ("gdfs_full", "gdfs_order_mfa"),
    "DIME": ("dime_full", "dime_pred"),
    "DIME order": ("dime_full", "dime_order_mfa"),
    "MFA-EIG": ("bench", "adaptive_eig"),
    "MFA-EIG-DC": ("dc", "dc_eig"),
    "Full-information greedy": ("oracle", "oracle_full_info"),
}
B90_METHODS = ("Static EIG", "Diagonal-EIG order", "Full-covariance order",
               "EDDI order", "GDFS order", "DIME order", "MFA-EIG", "MFA-EIG-DC")


def wil(a, b):
    d = np.asarray(a) - np.asarray(b)
    d = d[np.abs(d) > 1e-12]
    if len(d) == 0:
        return 1.0
    exact = len(np.unique(np.abs(d).round(12))) == len(d)
    return float(wilcoxon(d, alternative="two-sided", method="exact" if exact else "approx").pvalue)


def wtl(dif):
    return int((dif > 1e-4).sum()), int((np.abs(dif) <= 1e-4).sum()), int((dif < -1e-4).sum())


def b90(fid):
    fid = np.asarray(fid)
    return int(np.argmax(fid >= 0.9)) + 1 if (fid >= 0.9).any() else None


class Results:
    def __init__(self, root):
        self.root = Path(root)

    @lru_cache(maxsize=None)
    def read(self, subpath):
        path = self.root / subpath
        if not path.is_file():
            return {}
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)

    def experiment(self, folder, dataset, seed):
        return self.read(f"{folder}/{dataset}_q5_s{seed}.json")

    def benchmark(self, dataset, seed):
        folder = "bench_mix" if dataset in ("HeartCleveland", "Thyroid") else "bench"
        return self.experiment(folder, dataset, seed)

    def method(self, method, dataset, seed, metric="fid"):
        folder, key = METHODS[method]
        row = self.benchmark(dataset, seed) if folder == "bench" else self.experiment(folder, dataset, seed)
        return row.get("curves", {}).get(key, {}).get(metric)

    def tree(self, depth, delta, seed):
        return self.read(f"tree/L{depth}_d{delta:.1f}_s{seed}.json")

    def corr(self, m, rho, seed):
        suffix = "" if m == 10 else f"_m{m}"
        return self.read(f"corr/r{rho:.2f}_s{seed}{suffix}.json")


def mean(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def fmt(value, digits=4):
    return "NA" if value is None else f"{value:.{digits}f}"


def cell(values, sd=False, expected=None):
    present = [value for value in values if value is not None]
    if not present:
        return "NA"
    out = fmt(mean(present))
    if sd:
        out += f" ± {fmt(np.std(present))}"
    if expected is not None and len(present) != expected:
        out += f" [{len(present)}/{expected}]"
    return out


def auc(values, limit=None):
    return mean(values[:limit]) if values is not None else None


def compare(a, b, datasets, seeds):
    left, right, differences = [], [], []
    for dataset in datasets:
        pairs = [(a(dataset, seed), b(dataset, seed)) for seed in seeds]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        if pairs:
            x, y = np.asarray(pairs).T
            left.append(x.mean())
            right.append(y.mean())
            differences.extend(x - y)
    if not left:
        return "NA (no paired runs)"
    d = np.asarray(left) - np.asarray(right)
    wins, ties, losses = wtl(np.asarray(differences))
    return (f"datasets higher {sum(d > 0)}/{len(d)}, mean Δ {d.mean():+.4f}, "
            f"p={wil(left, right):.5g}, W/T/L={wins}/{ties}/{losses} ({len(differences)} pairs)")


def method_value(store, method, metric="fid", limit=None):
    return lambda dataset, seed: auc(store.method(method, dataset, seed, metric), limit)


def table2(store):
    print("\nTable 2 — fidelity AUC (five seeds)")
    names = ("MFA-EIG", "Static EIG", "Diagonal-EIG order", "Adaptive random")
    methods = [method_value(store, name) for name in names]
    print("Dataset | n | D | K | B | " + " | ".join(names) + " | W/T/L vs static")
    seeds = range(5)
    for dataset in T2:
        metadata = next((row for row in (store.benchmark(dataset, s) for s in seeds) if row), {})
        dimensions = [str(metadata.get(key, "NA")) for key in ("n", "D", "K", "B")]
        columns = [cell([method(dataset, s) for s in seeds], expected=5) for method in methods]
        pairs = [(methods[0](dataset, s), methods[1](dataset, s)) for s in seeds]
        dif = np.array([x - y for x, y in pairs if x is not None and y is not None])
        record = "/".join(map(str, wtl(dif))) if len(dif) else "NA"
        print(" | ".join((dataset, *dimensions, *columns, record)))
    for datasets in (T2, tuple(d for d in T3 if d not in ("ALLAML", "Prostate_GE"))):
        for idx in (1, 2):
            print(f"{len(datasets)} datasets, MFA-EIG vs {names[idx]} — "
                  + compare(methods[0], methods[idx], datasets, seeds))

    def gaussian(method, dataset, seed):
        _, key = METHODS[method]
        curves = store.experiment("bench", dataset, seed).get("curves", {})
        return auc(curves.get(key, {}).get("fid"))

    mfa = [gaussian("MFA-EIG", "Paul15nolib", s) for s in seeds]
    static = [gaussian("Static EIG", "Paul15nolib", s) for s in seeds]
    paired = np.array([a - b for a, b in zip(mfa, static) if a is not None and b is not None])
    record = "/".join(map(str, wtl(paired))) if len(paired) else "NA"
    print(f"Paul15nolib — MFA-EIG {cell(mfa, expected=5)}, "
          f"static EIG {cell(static, expected=5)}, W/T/L {record}")
    mixed = [methods[0]("Thyroid", s) for s in seeds]
    continuous = [gaussian("MFA-EIG", "Thyroid", s) for s in seeds]
    gaussian_static = [gaussian("Static EIG", "Thyroid", s) for s in seeds]
    paired = [a - b for a, b in zip(mixed, continuous) if a is not None and b is not None]
    print(f"Thyroid MFA-EIG — mixed {cell(mixed, expected=5)}, "
          f"all-Gaussian {cell(continuous, expected=5)}, paired difference {cell(paired, expected=5)}, "
          f"all-Gaussian static EIG {cell(gaussian_static, expected=5)}")


def table3(store):
    seeds = range(3)
    for limit, label in ((None, "full budget"), (50, "first 50 steps (c50)")):
        print(f"\nTable 3 — {label}")
        print("Method | " + " | ".join(T3) + " | Mean fidelity | Mean NMI")
        for method in METHODS:
            scores = [[method_value(store, method, limit=limit)(ds, s) for s in seeds] for ds in T3]
            nmis = [[method_value(store, method, "NMI", limit)(ds, s) for s in seeds] for ds in T3]
            columns = [cell(values, sd=True, expected=3) for values in scores]
            print(" | ".join((method, *columns, cell([mean(v) for v in scores], expected=len(T3)),
                              cell([mean(v) for v in nmis], expected=len(T3)))))
        for a in ("MFA-EIG-DC", "MFA-EIG", "Matched-diagonal order", "Full-covariance order"):
            for b in METHODS:
                if a != b:
                    print(f"{a} vs {b} — " + compare(method_value(store, a, limit=limit),
                          method_value(store, b, limit=limit), T3, seeds))
    print("\nTable 3 — NMI comparisons")
    for b in ("GDFS", "GDFS order", "DIME", "DIME order", "Full-covariance order"):
        print(f"MFA-EIG-DC vs {b} — " + compare(method_value(store, "MFA-EIG-DC", "NMI"),
              method_value(store, b, "NMI"), T3, seeds))


def table4(store):
    print("\nTable 4 — budget to reach fidelity .9 (median and per-seed values)")
    datasets = tuple(d for d in T3 if d not in ("Isolet", "Paul15"))
    print("Method | " + " | ".join(datasets))
    for method in B90_METHODS:
        columns = []
        for ds in datasets:
            values = [store.method(method, ds, s) for s in range(3)]
            reached = ["NA" if value is None else (b90(value) or "NR") for value in values]
            if "NA" in reached:
                median = "NA"
            else:
                median = sorted(reached, key=lambda x: np.inf if x == "NR" else x)[1]
            columns.append(f"{median} ({', '.join(map(str, reached))})")
        print(" | ".join((method, *columns)))


def costs(store):
    print("\nComputational cost and full-covariance comparison")
    keys = ("fit_sec_full", "own_full_NMI", "mfa_full_NMI", "own_full_agree_mfa",
            "step_ms_full", "step_ms_mfa", "peak_mb_full", "peak_mb_mfa", "first_feature_same")
    for ds in T3:
        rows = [store.experiment("fullcov", ds, s) for s in range(3)]
        if any(rows):
            print(f"{ds} full-covariance λ by seed: {[row.get('lam') for row in rows]}")
            for key in keys:
                print(f"  {key} {cell([row.get(key) for row in rows], expected=3)}")
            for key in ("params_full", "params_mfa", "chunk_full"):
                print(f"  {key} by seed: {[r.get(key) for r in rows]}")
            for num, den in (("params_full", "params_mfa"), ("step_ms_full", "step_ms_mfa"),
                             ("peak_mb_full", "peak_mb_mfa")):
                print(f"  {num}/{den} {cell([r[num] / r[den] if r.get(num) is not None and r.get(den) else None for r in rows], expected=3)}")
            for key in ("fullcov_order_mfa", "fullcov_own"):
                print(f"  {key} {cell([auc(r.get('curves', {}).get(key, {}).get('fid')) for r in rows], expected=3)}")
        benches = [store.experiment("bench", ds, s) for s in range(3)]
        timing = [row["times"]["adaptive_eig"] * 1000 / (row["n_test"] * row["B"])
                  for row in benches if row.get("times", {}).get("adaptive_eig") is not None]
        print(f"{ds} bench fit s {cell([r.get('fit_sec') for r in benches], expected=3)}, "
              f"ms per sample-step {cell(timing, expected=3)}")
        for folder in ("gdfs_full", "dime_full", "eddi"):
            values = [store.experiment(folder, ds, s).get("train_sec") for s in range(3)]
            print(f"  {folder} training s {cell(values, expected=3)}")


def dc_analysis(store):
    keys = ("eig", "A01_m0order_dcpost", "A10_dcorder_m0post", "dc_eig")
    seeds = range(3)
    print("\nDecision-consistent fine-tuning")
    selected = []
    for ds in T3:
        rows = [store.experiment("dc", ds, s) for s in seeds]
        if any(row.get("dc_best_it", 0) for row in rows):
            selected.append(ds)
        print(f"{ds} checkpoints {[r.get('dc_best_it') for r in rows]}, "
              f"η {[r.get('dc_lam') for r in rows]}, agreement {[r.get('dc_full_agree') for r in rows]}, "
              f"fine-tuning s {[r.get('ft_sec') for r in rows]}")
    for limit, label in ((None, "full budget"), (50, "c50")):
        def value(key, ds, seed):
            row = store.experiment("dc", ds, seed)
            return auc(row.get("curves", {}).get(key, {}).get("fid"), limit)

        print(f"{label} | A00 | A01 | A10 | A11 | Interaction")
        interactions, means = [], []
        for ds in T3:
            values = [mean(value(key, ds, s) for s in seeds) for key in keys]
            interaction = values[3] - values[2] - values[1] + values[0] if None not in values else None
            means.append(values)
            interactions.append(interaction)
            print(" | ".join((ds, *(fmt(x) for x in values), fmt(interaction))))
        print(" | ".join(("Mean", *(fmt(mean(x)) for x in zip(*means)), fmt(mean(interactions)))))
        for subset in (T3, selected):
            for index, name in enumerate(("A01", "A10", "A11"), start=1):
                print(f"{name} − A00 on {len(subset)} datasets — "
                      + compare(lambda d, s: value(keys[index], d, s),
                                lambda d, s: value(keys[0], d, s), subset, seeds))


def mc_analysis(store):
    print("\nDecision-target information gain")
    seeds = range(5)

    def get(ds, seed, policy):
        return store.experiment("mc", ds, seed).get("runs", {}).get(policy, {})

    def quartile(ds, seed, policy, q):
        row = store.experiment("mc", ds, seed)
        scores = get(ds, seed, policy).get("sample_auc")
        if scores is not None:
            return mean(np.asarray(scores)[np.asarray(row["group"]) == q])
        return None

    for S in MC_SAMPLES:
        key = f"deig{S}"
        ratios = []
        eig_means, decision_means = [], []
        print(f"S={S} | EIG AUC | Decision AUC | Time ratio | First feature | First 10 exact | First 10 positions")
        for ds in CONTINUOUS:
            eig = [get(ds, s, "eig") for s in seeds]
            decision = [get(ds, s, key) for s in seeds]
            pairs = [(a["sec"], b["sec"]) for a, b in zip(eig, decision) if "sec" in a and "sec" in b]
            baseline_sec = mean(a for a, _ in pairs)
            ratio = mean(b for _, b in pairs) / baseline_sec if baseline_sec else None
            if ratio is not None:
                ratios.append(ratio)
            first, exact, positions = [], [], []
            for seed, a in enumerate(decision):
                b = get(ds, seed, "deig512")
                if "first" in a and "first" in b:
                    first.append(np.mean(np.asarray(a["first"]) == b["first"]))
                    identical = np.asarray(a["order10"]) == b["order10"]
                    exact.append(identical.all(1).mean())
                    positions.append(identical.mean())
            eig_values = [auc(x.get("fid")) for x in eig]
            decision_values = [auc(x.get("fid")) for x in decision]
            eig_means.append(mean(eig_values))
            decision_means.append(mean(decision_values))
            print(" | ".join((ds, cell(eig_values, expected=5), cell(decision_values, expected=5),
                              fmt(ratio), fmt(mean(first)), fmt(mean(exact)), fmt(mean(positions)))))
        print(f"Mean AUC across datasets — EIG {cell(eig_means, expected=len(CONTINUOUS))}, "
              f"decision EIG {cell(decision_means, expected=len(CONTINUOUS))}")
        print("EIG vs decision EIG — " + compare(lambda d, s: auc(get(d, s, "eig").get("fid")),
              lambda d, s: auc(get(d, s, key).get("fid")), CONTINUOUS, seeds))
        print(f"Median time ratio {fmt(np.median(ratios) if ratios else None)}")
    for q in range(4):
        a = lambda d, s: quartile(d, s, "eig", q)
        b = lambda d, s: quartile(d, s, "deig512", q)
        m0 = mean(mean(a(d, s) for s in seeds) for d in CONTINUOUS)
        m1 = mean(mean(b(d, s) for s in seeds) for d in CONTINUOUS)
        print(f"Margin quartile {q + 1}: EIG {fmt(m0)}, decision EIG {fmt(m1)} — "
              + compare(a, b, CONTINUOUS, seeds))


def synthetic(store):
    print("\nFigure 2 numerical summaries")
    for depth in DEPTHS:
        for delta in DELTAS:
            rows = [store.tree(depth, delta, s) for s in range(3)]
            if not any(rows):
                continue
            print(f"L={depth}, Δ={delta}")
            for name in ("adaptive_eig", "static_eig", "tree_search"):
                scores = [r["curves"][name] for r in rows if name in r.get("curves", {})]
                print(f"  {name} at L / 2L: {cell([c[depth-1] for c in scores], expected=3)} / "
                      f"{cell([c[2*depth-1] for c in scores], expected=3)}")
            for key in ("leaf_rule_acc", "adaptive_bound_acc", "full_acc", "greedy_first_root"):
                print(f"  {key} {cell([r.get(key) for r in rows], expected=3)}")
            depth_values = [r["greedy_first_depth"] for r in rows if "greedy_first_depth" in r]
            distribution = {d: mean(r.get(d, 0) for r in depth_values)
                            for d in sorted(set().union(*depth_values), key=int)}
            print(f"  greedy_first_depth {distribution}")
    print("\nFigure 3 numerical summaries")
    kappas, losses = [], []
    for m, rhos in CORRELATIONS.items():
        for rho in rhos:
            rows = [store.corr(m, rho, s) for s in range(3)]
            scores = [auc(r["fid_mfa"]) - auc(r["fid_diag_order"]) for r in rows if r]
            kappa = 1 + (m - 1) * rho
            print(f"m={m}, ρ={rho:.2f}, κ={kappa:.2f}: {cell(scores, sd=True, expected=3)}")
            if scores:
                kappas.append(kappa)
                losses.append(mean(scores))
            if m == 10 and rho == .9:
                print("  Diagonal decisions: "
                      + cell([auc(r["fid_mfa"]) - auc(r["fid_diag_own"]) for r in rows if r], sd=True, expected=3))
    if len(losses) > 1 and len(set(losses)) > 1 and len(set(kappas)) > 1:
        statistic, p = spearmanr(kappas, losses)
        print(f"Spearman correlation over {len(losses)}/15 settings: {statistic:.4f} (p={p:.5g})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", default=Path(os.environ.get("MFAEIG_ROOT", ".")) / "results", type=Path)
    args = parser.parse_args()
    if sys.stdout.encoding and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    store = Results(args.results)
    print("NA denotes missing results. Brackets show available / expected values.")
    table2(store)
    table3(store)
    table4(store)
    costs(store)
    dc_analysis(store)
    mc_analysis(store)
    synthetic(store)


if __name__ == "__main__":
    main()
