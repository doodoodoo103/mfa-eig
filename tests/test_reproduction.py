"""Regression checks for data integrity, resumability, and report outputs."""

from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mfaeig import common
import numpy as np
import torch

from analysis import figures
from analysis.aggregate import Results, mc_analysis, table2, table4
from data.prepare_data import download
from experiments import mc
from mfaeig.mfa import MFA, mfa_eig


class Response(BytesIO):
    headers = {"Content-Type": "application/octet-stream"}


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)

    def test_download_verifies_checksum_before_publishing(self):
        path = self.path / "raw.mat"
        reference = b"reference"
        expected = sha256(reference).hexdigest()
        with patch("data.prepare_data.urlopen", side_effect=[Response(b"wrong"), Response(reference)]) as opener:
            download(path, ("source", "mirror"), expected=expected)
        self.assertEqual(path.read_bytes(), reference)
        self.assertEqual(opener.call_count, 2)
        self.assertEqual(list(self.path.iterdir()), [path])

    def test_mc_resume_requires_matching_data_model_and_quadrature(self):
        path = self.path / "run.json.partial"
        Xte = np.zeros((4, 2), dtype=np.float32)
        full = np.array([0, 0, 1, 1])
        model = SimpleNamespace(mu=torch.zeros(2, 2), Lam=torch.zeros(2, 2, 1),
                                psi=torch.ones(2, 2), logw=torch.zeros(2))

        def fingerprint(X, labels):
            return mc.checkpoint_signature("CUBE", 0, 2, X, labels, model)

        with patch.dict("os.environ", {"AFA_GHQ": "10"}):
            signature = fingerprint(Xte, full)
            changed_input = fingerprint(Xte + 1, full)
            changed_labels = fingerprint(Xte, full[::-1])
            model.mu[0, 0] = 1.
            changed_model = fingerprint(Xte, full)
            model.mu[0, 0] = 0.
        with patch.dict("os.environ", {"AFA_GHQ": "5"}):
            changed_q = fingerprint(Xte, full)

        saved = {"eig": {"fid": [.75, 1.]}}
        path.write_text(json.dumps({"signature": signature, "runs": saved}), encoding="utf-8")
        self.assertEqual(mc.resume_policies(path, signature), saved)
        with redirect_stderr(StringIO()):
            for other in (changed_input, changed_labels, changed_model, changed_q):
                self.assertEqual(mc.resume_policies(path, other), {})
            path.write_text("{invalid", encoding="utf-8")
            self.assertEqual(mc.resume_policies(path, signature), {})

    def test_mc_resumes_completed_policies_after_interruption(self):
        path = self.path / "result.json"
        partial = self.path / "result.json.partial"
        Xte = np.array([[-1., -.7], [.8, .9]], dtype=np.float32)
        yte = np.arange(len(Xte))
        model = MFA(K=2, q=1, dev="cpu")
        model.mu = torch.tensor([[-1., -1.], [1., 1.]])
        model.Lam = torch.full((2, 2, 1), .2)
        model.psi = torch.ones((2, 2))
        model.logw = torch.full((2,), -.693147)
        model.pb = torch.full((2, 2), .5)
        model.Dc = 2
        run = (torch.device("cpu"), str(path), Xte, Xte, yte, len(Xte), 2, 2, 2, 1,
               None, model, model.predict_full(Xte), torch.from_numpy(Xte))
        calls = []

        def score(state, S, gen):
            calls.append(S)
            if S == 128 and calls.count(S) == 1:
                raise InterruptedError("fixture interruption")
            return mfa_eig(state)

        with (
            patch.object(mc, "dataset_args", return_value=Namespace(dataset="Fixture", seed=0)),
            patch.object(mc, "start", return_value=run),
            patch.object(mc, "SAMPLE_COUNTS", (64, 128)),
            patch("mfaeig.mfa.decision_eig", side_effect=score),
        ):
            with self.assertRaises(InterruptedError):
                mc.main()
            saved = json.loads(partial.read_text(encoding="utf-8"))["runs"]
            self.assertEqual(set(saved), {"eig", "deig64"})
            self.assertFalse(path.exists())
            mc.main()
        self.assertFalse(partial.exists())
        final = json.loads(path.read_text(encoding="utf-8"))["runs"]
        self.assertEqual(calls, [64, 64, 128, 128, 128])
        self.assertEqual(final["eig"], saved["eig"])
        self.assertEqual(final["deig64"], saved["deig64"])
        self.assertEqual(final["deig128"]["fid_by_q"], [[1., 1.], None, [1., 1.], None])

    def save_curves(self, folder, dataset, seed, metadata=None, **curves):
        path = self.path / folder / f"{dataset}_q5_s{seed}.json"
        result = (metadata or {}) | {"curves": {name: {"fid": values} for name, values in curves.items()}}
        common.save_json(result, str(path))

    def test_table2_reports_mixed_and_gaussian_thyroid(self):
        for seed in range(5):
            self.save_curves("bench", "Thyroid", seed, adaptive_eig=[.81, .87])
            self.save_curves("bench_mix", "Thyroid", seed, metadata=dict(n=7200, D=21, K=3, B=7),
                             adaptive_eig=[.9, .94], static_eig=[.85])
            self.save_curves("bench", "Paul15nolib", seed, adaptive_eig=[.68], static_eig=[.58])
        report = StringIO()
        with redirect_stdout(report):
            table2(Results(self.path))
        self.assertIn("Thyroid | 7200 | 21 | 3 | 7 | 0.9200 | 0.8500 |", report.getvalue())
        self.assertIn("mixed 0.9200, all-Gaussian 0.8400, paired difference 0.0800", report.getvalue())
        self.assertIn("MFA-EIG 0.6800, static EIG 0.5800, W/T/L 5/0/0", report.getvalue())

    def test_table4_treats_unreached_as_infinity(self):
        for seed, curve in enumerate(([.95, .96], [.7, .8], [.8, .91])):
            self.save_curves("bench", "CUBE", seed, static_eig=curve)
        for seed, curve in enumerate(([.7, .8], [.7, .8], [.8, .91])):
            self.save_curves("bench", "IndianPines", seed, static_eig=curve)
        report = StringIO()
        with redirect_stdout(report):
            table4(Results(self.path))
        self.assertIn("Static EIG | 2 (1, NR, 2) | NR (NR, NR, 2) | NA (NA, NA, NA)", report.getvalue())

    def test_mc_auc_weights_datasets_equally(self):
        for dataset, seed, reference, decision in (
            ("CUBE", 0, .8, .6), ("CUBE", 1, 1., .8), ("Isolet", 0, .5, .9),
        ):
            path = self.path / "mc" / f"{dataset}_q5_s{seed}.json"
            common.save_json({"runs": {"eig": {"fid": [reference]}, "deig64": {"fid": [decision]}}}, str(path))
        report = StringIO()
        with redirect_stdout(report):
            mc_analysis(Results(self.path))
        self.assertIn("EIG 0.7000 [2/11], decision EIG 0.8000 [2/11]", report.getvalue())

    def test_figure2_plots_the_static_bound_and_three_policies(self):
        path = self.path / "tree/L3_d1.5_s0.json"
        curves = {name: [.75] * 14 for name in ("adaptive_eig", "static_eig", "tree_search")}
        common.save_json({"D": 14, "curves": curves}, str(path))

        with patch.object(figures, "save") as save:
            figures.tree(Results(self.path), self.path)
        fig = save.call_args.args[0]
        self.addCleanup(figures.plt.close, fig)
        self.assertEqual(len(fig.axes), 9)
        bound, greedy, static, tree, depth_marker = fig.axes[0].lines
        np.testing.assert_array_equal(bound.get_ydata(), .5 + np.arange(1, 15) / 8)
        self.assertEqual([line.get_linestyle() for line in (bound, greedy, static, tree)],
                         [":", "-", "--", "-."])
        np.testing.assert_array_equal(depth_marker.get_xdata(), [3, 3])


if __name__ == "__main__":
    unittest.main()
