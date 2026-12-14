"""Check that the test partition cannot affect fitted or selected models."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mfaeig import common, data
import numpy as np
from sklearn.model_selection import train_test_split
import torch

from data import prepare_paul15
from experiments import dc, dime, eddi, gdfs, protocol
from experiments.fullcov import select_regularization
from mfaeig import acquire


class NoLeakageTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.processed = self.root / "data/processed"
        self.processed.mkdir(parents=True)
        for module in (common, data):
            patcher = patch.object(module, "ROOT", str(self.root))
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(common, "setup", return_value=torch.device("cpu"))
        patcher.start()
        self.addCleanup(patcher.stop)
        torch.set_num_threads(2)
        self.rng = np.random.RandomState(43)
        self.seed = 1
        self.labels = np.repeat([0, 1], 24)
        self.features = self.rng.normal(size=(48, 6)) + self.labels[:, None] * 2
        _, self.test_indices = train_test_split(np.arange(48), test_size=.3, random_state=self.seed,
                                                stratify=self.labels)

    def save_features(self, perturb):
        X = self.features.copy()
        if perturb:
            X[self.test_indices] = self.rng.normal(10, 5, size=(len(self.test_indices), X.shape[1]))
        np.savez(self.processed / "Fixture.npz", X=X, y=self.labels)

    def test_standardization_and_initialization(self):
        def fit(perturb):
            self.save_features(perturb)
            return protocol.start("fixture", "Fixture", self.seed)

        first, altered = fit(False), fit(True)
        np.testing.assert_array_equal(first.train, altered.train)
        self.assertFalse(np.array_equal(first.test, altered.test))
        for name in ("Lam", "psi", "mu", "logw"):
            torch.testing.assert_close(getattr(first.mfa, name), getattr(altered.mfa, name), rtol=0, atol=0)
        scores = [select_regularization(run.train, run.gmm.predict_proba(run.train), run.K, self.seed, run.dev)
                  for run in (first, altered)]
        self.assertEqual(scores[0], scores[1])

    def test_paul15_genes(self):
        C = self.rng.poisson(self.rng.uniform(1, 10, size=(48, 9)))
        changed = C.copy()
        changed[self.test_indices] = self.rng.poisson(100, size=(len(self.test_indices), 9))
        gene_sets = []
        with patch.dict(prepare_paul15.EXPECTED, {"Paul15": (48, 5, 2)}):
            for counts in (C, changed):
                np.savez(self.processed / "Paul15_raw.npz", C=counts, y=self.labels)
                prepare_paul15.prepare(self.processed, [self.seed])
                current = []
                for key in ("Paul15", "Paul15nolib"):
                    with np.load(self.processed / f"{key}_s{self.seed}.npz") as file:
                        current.append(file["genes"])
                gene_sets.append(current)
        np.testing.assert_array_equal(*gene_sets)

    def test_dc_checkpoint_and_replay(self):
        selections = []
        actual_replay = acquire.replay

        def short_range(*args):
            if args == (1, 1501):
                return (1, 50)
            return range(*args)

        for perturb in (False, True):
            self.save_features(perturb)
            posteriors = []

            def capture(model, *args, **kwargs):
                posteriors.append(model)
                return actual_replay(model, *args, **kwargs)

            args = argparse.Namespace(dataset="Fixture", seed=self.seed)
            with (
                patch.object(dc, "dataset_args", return_value=args),
                patch.object(dc, "range", side_effect=short_range, create=True),
                patch.object(acquire, "replay", side_effect=capture),
            ):
                dc.main()
            path = self.root / f"results/dc/Fixture_q5_s{self.seed}.json"
            row = json.loads(path.read_text())
            path.unlink()
            self.assertEqual(row["curves"]["eig"]["fid"], row["curves"]["A00_m0order_m0post"]["fid"])
            weights = [getattr(posteriors[1], name).clone() for name in ("mu", "Lam", "psi", "logw")]
            selections.append(((row["dc_best_it"], row["dc_val"], row["dc_lam"]), weights))
        self.assertEqual(selections[0][0], selections[1][0])
        for first, altered in zip(selections[0][1], selections[1][1]):
            torch.testing.assert_close(first, altered, rtol=0, atol=0)

    def test_learned_baseline_weights(self):
        actual_step = torch.optim.Adam.step

        def short_range(*args):
            if args in ((60,), (30,), (3000,)):
                return range(2)
            return range(*args)

        for module, folder in ((gdfs, "gdfs_full"), (dime, "dime_full"), (eddi, "eddi")):
            with self.subTest(module=module.__name__):
                learned = []
                for perturb in (False, True):
                    self.save_features(perturb)
                    weights = []

                    def capture(optimizer, *args, **kwargs):
                        value = actual_step(optimizer, *args, **kwargs)
                        weights[:] = [p.detach().clone() for group in optimizer.param_groups for p in group["params"]]
                        return value

                    args = argparse.Namespace(dataset="Fixture", seed=self.seed)
                    with (
                        patch.object(module, "dataset_args", return_value=args),
                        patch.object(module, "range", side_effect=short_range, create=True),
                        patch.object(torch.optim.Adam, "step", capture),
                    ):
                        module.main()
                    path = self.root / f"results/{folder}/Fixture_q5_s{self.seed}.json"
                    self.assertTrue(path.is_file())
                    path.unlink()
                    learned.append(weights)
                self.assertTrue(learned[0])
                self.assertEqual(len(learned[0]), len(learned[1]))
                for first, altered in zip(*learned):
                    torch.testing.assert_close(first, altered, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
