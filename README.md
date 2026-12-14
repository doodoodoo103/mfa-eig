# Active Feature Acquisition for Clustering with Mixtures of Factor Analyzers

Reproduction code for Tables 2–4 and Figures 1–3. It fits a mixture of factor
analyzers (MFA), reveals one feature at a time, and measures agreement with the
MFA's full-feature clustering decision. The comparison includes static and
adaptive policies, matched diagonal and full-covariance mixtures, learned
baselines, decision-consistent fine-tuning, and decision-target information gain.

## Environment

Use Python 3.10. For the paper's CUDA 11.8 environment, create a virtual
environment and install PyTorch from its CUDA wheel index before installing the
other dependencies. NumPy is capped below 2 for compatibility with PyTorch 2.2.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu118 'torch==2.2.*'
python -m pip install -r requirements.txt
python -m unittest discover -v
```

In PowerShell use `py -3.10 -m venv .venv` and
`& .\.venv\Scripts\Activate.ps1`. Use the
`https://download.pytorch.org/whl/cpu` index for a CPU-only environment. Large
datasets and the 512-sample decision-target runs are substantially slower on
CPU. Model fitting and the reference full-feature decisions use float64.
Acquisition uses float32.

## Prepare data

```bash
python data/prepare_data.py
python data/prepare_paul15.py
```

The first script downloads missing public files into `data/raw`, reports
SHA-256 hashes, and validates the processed sample, feature, and class counts.
Pass dataset keys to prepare a subset, or pass `--offline` to use locally placed
files. The UCI files can be placed as the downloaded ZIPs or as the named data
files. CUBE is generated at run time.

The hyperspectral downloader tries the EHU URLs before the Danaroth mirror on
Hugging Face. Both Indian Pines raw files downloaded from that mirror matched
the supplied SHA-256 hashes, as did the Isolet, TOX_171, and Paul15 source
downloads. Use `--strict-checksums` to require a match for every raw file with
a supplied hash. The full runner enables this check before any experiment and
stops if preparation fails.

The Paul15 script writes separate files for the five prescribed train/test
splits. Gene selection uses training cells only. The normalized variant assumes
that total library size is already available before acquisition. The
`Paul15nolib` variant uses log counts.

## Run experiments

Run commands from the repository root. Set `MFAEIG_ROOT` to place data and
results in another directory.

```bash
python experiments/bench.py CUBE 0
python experiments/bench.py Thyroid 0 mix
python experiments/fullcov.py CUBE 0
python experiments/dc.py CUBE 0
python experiments/mc.py CUBE 0
python experiments/tree.py 3 2.5 0
python experiments/corr.py 0.9 0 10
```

Use `bash run_all.sh` for the full dataset and seed grid, including preparation,
aggregation, and plots. On Windows it can be run from Git Bash with the
environment activated. The complete grid is compute-intensive. The paper's
Paul15 fine-tuning took about 1.5 hours per seed on its GPU.

Each experiment skips an existing final JSON result. Real-data results use
`results/<experiment>/<DATASET>_q5_s<SEED>.json`, with `bench_mix`,
`gdfs_full`, and `dime_full` used for their corresponding runs. The
decision-target experiment resumes from its partial file at policy boundaries
when the fitted model, test input, and quadrature order match.
The benchmark keeps the reference GPU memory cap on the paper's hardware and
allows more of a smaller GPU's memory for the same acquisition batches. If the
full-covariance comparison runs out of GPU memory, it retries both policies
with the same smaller batch size and records the size it used.

Each dataset is split 70/30 with stratification and standardized using training
statistics. Real labels set the number of clusters, stratify the split, and
provide external metrics. Learned methods train on the full-feature MFA
pseudo-labels of the training part.

## Generate tables and figures

```bash
python analysis/aggregate.py results
python analysis/figures.py results
```

Omit the path to use the results directory under `MFAEIG_ROOT`. Aggregation
marks missing runs as `NA` and reports the seed coverage for partial results.
Table 4 uses `NR` when fidelity never reaches 0.9. Figures are saved as PNG
and PDF in `results/figures`. Full-covariance GPU memory measurements are
available on CUDA runs.

## Appendix A reference scripts

The specification lists the following paths for secondary analyses in the
original release.

| Analysis | Original script |
| --- | --- |
| Fine-tuning loss ablation | `C_dc/afa_dev2.py` with `AFA_DC_LAMS=0` or `AFA_DC_MASK=traj/random`, run by `C_dc/run_dcabl.sh` |
| CUBE acquisition orders | `F_order/afa_order.py`, `F_order/ord_an.py` |
| Redundancy on real data | `B6_theory/afa_kappa.py` |
| Incomplete training data | `MFA.fit_missing` in `B3_model_ext/afa_missing.py` |
| Unknown number of clusters | `D_dp/afa_dp.py`, `D_dp/run_dp*.sh` |
| Feature costs | `B4_cost/afa_cost.py` |
| Sensitivity to quadrature order and factor count | `B1_benchmark/afa_bench.py` with `q` in `{1, 3, 10}` and `AFA_GHQ` in `{5, 20}`, and `B7_AMS_decision/run_sens.sh` |
