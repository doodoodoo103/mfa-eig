"""Numerical checks for sequential inference, acquisition, and reporting."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

from mfaeig import common
import numpy as np
from scipy.integrate import trapezoid
from scipy.special import logsumexp
from scipy.stats import norm
import torch

from analysis.aggregate import b90, wil, wtl
from experiments.fullcov import compare_orders
from experiments.tree import make as make_tree
from mfaeig.acquire import eig_orders, replay, tree_orders
from mfaeig.diag import DiagGMM, posterior_from_mask
from mfaeig.fullcov import FullGMM, FullState
from mfaeig.mfa import MFA, MFAState, mfa_eig, run_mfa


def model(K=3, D=7, q=2, dtype=torch.float32):
    rng = torch.Generator().manual_seed(42)
    draw = lambda *shape: torch.randn(*shape, generator=rng, dtype=dtype)
    mfa = MFA(K, q, dev="cpu")
    mfa.mu = draw(K, D)
    mfa.Lam = .3 * draw(K, D, q)
    mfa.psi = .5 + draw(K, D).square()
    mfa.logw = torch.log_softmax(draw(K), 0)
    mfa.Dc = D
    mfa.pb = torch.full((K, D), .5, dtype=dtype)
    return mfa


def covariance(mfa):
    return mfa.Lam @ mfa.Lam.transpose(1, 2) + torch.diag_embed(mfa.psi)


def direct(mfa, X, sample, observed):
    cov = covariance(mfa)
    mu = mfa.mu
    if not observed:
        return mu, cov.diagonal(dim1=1, dim2=2), mfa.logw
    cross = cov[:, :, observed]
    subcov = cross[:, observed, :]
    d = X[sample, observed] - mu[:, observed]
    whitened = torch.linalg.solve(subcov, d[..., None])
    pred = mu + (cross @ whitened).squeeze(-1)
    reduction = (cross * torch.linalg.solve(subcov, cross.transpose(1, 2)).transpose(1, 2)).sum(-1)
    var = cov.diagonal(dim1=1, dim2=2) - reduction
    lj = mfa.logw - .5 * ((d[..., None] * whitened).sum((1, 2)) +
                         torch.linalg.slogdet(subcov).logabsdet + len(observed) * math.log(2 * math.pi))
    return pred, var, lj


class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_proposition_one(self):
        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        self.addCleanup(torch.set_default_dtype, old_dtype)
        mfa = model(dtype=torch.float64)
        rng = np.random.RandomState(3)
        X = torch.tensor(rng.randn(4, 7))
        order = np.stack([rng.permutation(X.shape[1]) for _ in X])
        state = MFAState(mfa, X)
        for step in range(X.shape[1]):
            state.observe(torch.from_numpy(order[:, step]))
            means, variances = state.predictive()
            for sample, seq in enumerate(order):
                expected_mean, expected_var, log_joint = direct(mfa, X, sample, seq[:step+1].tolist())
                valid = ~state.mask[sample]
                torch.testing.assert_close(state.lj[sample], log_joint, atol=1e-5, rtol=0)
                torch.testing.assert_close(means[sample, :, valid], expected_mean[:, valid], atol=1e-5, rtol=0)
                torch.testing.assert_close(variances[sample, :, valid], expected_var[:, valid], atol=1e-5, rtol=0)

    def test_quadrature(self):
        mfa = model(K=2, D=4)
        mfa.mu *= .4
        state = MFAState(mfa, torch.zeros(2, 4))
        out = mfa_eig(state, Q=10)
        self.assertTrue(torch.all(out >= 0))
        means, variances = (x.numpy() for x in state.predictive())
        lp = state.logpost().numpy()
        for n in range(len(out)):
            for j in range(out.shape[1]):
                mu, sd = means[n, :, j], np.sqrt(variances[n, :, j])
                x = np.linspace(np.min(mu - 12 * sd), np.max(mu + 12 * sd), 50001)
                density = norm.logpdf(x[None], loc=mu[:, None], scale=sd[:, None])
                mixture = logsumexp(lp[n, :, None] + density, axis=0)
                expected = trapezoid((np.exp(lp[n, :, None] + density) * (density - mixture)).sum(0), x)
                self.assertAlmostEqual(float(out[n, j]), expected, delta=1e-3)

    def test_mixed_mfa_bernoulli_gain_and_posterior(self):
        mfa = model(K=2, D=2, q=1)
        mfa.bmask = torch.tensor([False, True])
        mfa.Lam[:, 1] = 0
        mfa.psi[:, 1] = 1
        mfa.Dc = 1
        mfa.pb[:, 1] = torch.tensor([.8, .2])
        mfa.logw.fill_(-math.log(2))
        mfa.lo, mfa.mid, mfa.hi = torch.tensor([-1.]), torch.tensor([0.]), torch.tensor([1.])
        state = MFAState(mfa, torch.tensor([[0., 1.], [0., -1.]]))
        gain = math.log(2) + .8 * math.log(.8) + .2 * math.log(.2)
        torch.testing.assert_close(mfa_eig(state)[:, 1], torch.full((2,), gain), atol=1e-6, rtol=0)
        state.observe(torch.tensor([1, 1]))
        torch.testing.assert_close(state.logpost().exp(), torch.tensor([[.8, .2], [.2, .8]]),
                                   atol=1e-6, rtol=0)

    def test_full_covariance_matches_mfa(self):
        mfa = model()
        g = FullGMM(mfa.K, 0, "cpu")
        g.mu, g.logw = mfa.mu.double(), mfa.logw.double()
        g.Lc = torch.linalg.cholesky(covariance(mfa).double())
        g.finalize()
        X = torch.tensor(np.random.RandomState(12).randn(3, 7), dtype=torch.float32)
        seq = torch.tensor([[1, 3, 2], [5, 2, 1], [0, 6, 2]])
        state, full_state = MFAState(mfa, X), FullState(g, X, seq.shape[1])
        for j in seq.T:
            state.observe(j)
            full_state.observe(j)
            torch.testing.assert_close(mfa_eig(state), mfa_eig(full_state), atol=1e-6, rtol=0)
            torch.testing.assert_close(state.logpost(), full_state.logpost(), atol=1e-5, rtol=0)
        means, variances = full_state.predictive()
        for sample, obs in enumerate(seq):
            expected_mean, expected_var, lj = direct(mfa, X, sample, obs.tolist())
            valid = ~full_state.mask[sample]
            torch.testing.assert_close(means[sample, :, valid], expected_mean[:, valid], atol=1e-5, rtol=0)
            torch.testing.assert_close(variances[sample, :, valid], expected_var[:, valid], atol=1e-5, rtol=0)
            torch.testing.assert_close(full_state.lj[sample], lj, atol=1e-5, rtol=0)

    def test_full_covariance_retries_both_methods_at_the_same_batch_size(self):
        X = SimpleNamespace(device=torch.device("cuda"))
        full_model, mfa = object(), object()
        batches = []

        def measure(model, data, budget, chunk, state=None):
            batches.append((model, chunk))
            if model is mfa and chunk == 8:
                raise torch.cuda.OutOfMemoryError("fixture")
            return model, data, budget, chunk

        with (
            patch("experiments.fullcov.measure_orders", side_effect=measure),
            patch("torch.cuda.empty_cache") as empty_cache,
        ):
            full, matched, chunk = compare_orders(full_model, mfa, X, 3, 8)
        self.assertEqual(batches, [(full_model, 8), (mfa, 8), (full_model, 4), (mfa, 4)])
        self.assertEqual(empty_cache.call_args_list, [call()])
        self.assertEqual((full[-1], matched[-1], chunk), (4, 4, 4))

    def test_matched_diagonal(self):
        mfa = model()
        marginal = mfa.Lam.square().sum(-1) + mfa.psi
        gmm = DiagGMM(mfa.logw.exp().numpy(), mfa.mu.numpy(), marginal.numpy(), "cpu")
        X = torch.zeros(8, 7)
        state = MFAState(mfa, X)
        ll = gmm.loglik(X)
        lp = posterior_from_mask(gmm, ll, torch.zeros_like(X))
        a, b = mfa_eig(state), gmm.eig(lp, ~state.mask)
        torch.testing.assert_close(a, b, rtol=0, atol=2.4e-7)
        self.assertTrue(torch.equal(a.argmax(1), b.argmax(1)))
        state.observe(a.argmax(1))
        lp1 = posterior_from_mask(gmm, ll, state.mask.float())
        torch.testing.assert_close(state.logpost().exp(), lp1.exp(), rtol=0, atol=2.4e-7)

    def test_replay(self):
        mfa = model()
        X = torch.tensor(np.random.RandomState(32).randn(10, 7), dtype=torch.float32)
        reference, _ = run_mfa(mfa, X, 4, "eig")
        adaptive, order = eig_orders(mfa, X, 4)
        np.testing.assert_array_equal(adaptive, reference)
        np.testing.assert_array_equal(replay(mfa, X, order), reference)

    def test_tree_leaf_accuracy(self):
        for depth in (3, 4, 5):
            X, y = make_tree(1000, np.random.RandomState(20), depth, 50)
            mfa = model(K=2**depth, D=X.shape[1])
            _, _, leaf = tree_orders(mfa, torch.from_numpy(X), depth, depth)
            np.testing.assert_array_equal(leaf, y)

    def test_statistics(self):
        self.assertEqual(wil(np.arange(1, 10), np.zeros(9)), .00390625)
        self.assertEqual(wil([1], [1]), 1.0)
        self.assertEqual(wtl(np.array([.01, -.01, .0001, -.0001, 0])), (1, 3, 1))
        self.assertEqual(b90([.2, .9, .8, .95]), 2)
        self.assertIsNone(b90([.2, .8999, .8]))
        self.assertIsNone(b90([]))


if __name__ == "__main__":
    unittest.main()
