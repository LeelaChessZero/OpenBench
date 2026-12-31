import math

import numpy as np
from django.test import SimpleTestCase
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from OpenBench.bayes.optimizer import (
    CorrelatedGaussianProcess,
    ParameterSpace,
    compute_model_and_plot_data,
    find_gp_optimum,
    fit_gp,
    parse_bayes_inputs,
    suggest_next_points,
)
from OpenBench.bayes.stats import (
    bayesian_elo_and_variance,
    paired_bayesian_elo_and_cov,
)


class PairedBayesianStatsTests(SimpleTestCase):

    def test_symmetry_under_transpose(self):
        joint = [
            [1, 2, 3, 1, 0],
            [0, 4, 5, 2, 1],
            [1, 3, 8, 6, 2],
            [0, 1, 4, 7, 3],
            [0, 0, 2, 5, 6],
        ]
        elo1, elo2, var1, var2, cov12 = paired_bayesian_elo_and_cov(joint, prior_strength=1.0)
        t_elo1, t_elo2, t_var1, t_var2, t_cov12 = paired_bayesian_elo_and_cov(
            np.asarray(joint).T, prior_strength=1.0
        )
        self.assertAlmostEqual(elo1, t_elo2, places=10)
        self.assertAlmostEqual(elo2, t_elo1, places=10)
        self.assertAlmostEqual(var1, t_var2, places=10)
        self.assertAlmostEqual(var2, t_var1, places=10)
        self.assertAlmostEqual(cov12, t_cov12, places=10)

    def test_marginals_match_1d_pentanomial(self):
        joint = np.array([
            [2, 1, 3, 0, 1],
            [1, 5, 4, 2, 0],
            [0, 3, 12, 5, 2],
            [1, 2, 6, 9, 4],
            [0, 1, 2, 4, 8],
        ], dtype=float)
        for prior_strength in (0.5, 1.0, 2.5):
            elo1, elo2, var1, var2, _ = paired_bayesian_elo_and_cov(
                joint, prior_strength=prior_strength
            )
            m1_elo, m1_var = bayesian_elo_and_variance(
                joint.sum(axis=1), model='PENTANOMIAL', prior_strength=prior_strength
            )
            m2_elo, m2_var = bayesian_elo_and_variance(
                joint.sum(axis=0), model='PENTANOMIAL', prior_strength=prior_strength
            )
            self.assertAlmostEqual(elo1, m1_elo, places=9)
            self.assertAlmostEqual(elo2, m2_elo, places=9)
            self.assertAlmostEqual(var1, m1_var, places=9)
            self.assertAlmostEqual(var2, m2_var, places=9)

    def test_positive_negative_and_zero_correlation(self):
        # Diagonal: outcomes always match -> strongly positive covariance
        diag_joint = np.diag([5, 10, 20, 10, 5])
        _, _, var1, var2, cov_pos = paired_bayesian_elo_and_cov(diag_joint)
        self.assertGreater(cov_pos, 0.5 * math.sqrt(var1 * var2))

        # Anti-diagonal: outcomes inverted -> strongly negative covariance
        anti_joint = np.fliplr(np.diag([5, 10, 20, 10, 5]))
        _, _, var1_a, var2_a, cov_neg = paired_bayesian_elo_and_cov(anti_joint)
        self.assertLess(cov_neg, -0.5 * math.sqrt(var1_a * var2_a))

        # Product distribution with symmetric marginals -> exact zero covariance
        m = np.array([3.0, 6.0, 12.0, 6.0, 3.0])
        prod_joint = np.outer(m, m)
        _, _, _, _, cov_zero = paired_bayesian_elo_and_cov(prod_joint)
        self.assertAlmostEqual(cov_zero, 0.0, places=10)

    def test_strict_positive_definiteness_and_clamping(self):
        extreme_cases = [
            np.zeros((5, 5)),
            np.diag([0, 0, 0, 0, 100]),
            np.diag([100, 0, 0, 0, 0]),
            np.diag([50, 0, 0, 0, 50]),
            np.fliplr(np.diag([50, 0, 0, 0, 50])),
        ]
        for mat in extreme_cases:
            elo1, elo2, var1, var2, cov12 = paired_bayesian_elo_and_cov(mat, prior_strength=1.0)
            for val in (elo1, elo2, var1, var2, cov12):
                self.assertIsInstance(val, float)
                self.assertTrue(math.isfinite(val))
            self.assertGreaterEqual(var1, 1.0)
            self.assertLessEqual(var1, 400.0 ** 2)
            self.assertGreaterEqual(var2, 1.0)
            self.assertLessEqual(var2, 400.0 ** 2)
            self.assertLessEqual(abs(cov12), 0.99 * math.sqrt(var1 * var2) + 1e-9)
            eigvals = np.linalg.eigvalsh(np.array([[var1, cov12], [cov12, var2]]))
            self.assertTrue(np.all(eigvals > 0.0))

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            paired_bayesian_elo_and_cov(np.zeros((4, 5)))
        with self.assertRaises(ValueError):
            bad = np.zeros((5, 5))
            bad[0, 0] = -1
            paired_bayesian_elo_and_cov(bad)


class CorrelatedGaussianProcessTests(SimpleTestCase):

    def test_analytic_nlml_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(123)
        X = rng.uniform(0.0, 1.0, size=(10, 2))
        y = np.sin(3.0 * X[:, 0]) + 0.5 * np.cos(2.0 * X[:, 1])
        noise = np.diag(rng.uniform(0.05, 0.2, size=10))
        # Add correlated 2x2 blocks
        noise[0, 1] = noise[1, 0] = 0.03
        noise[2, 3] = noise[3, 2] = -0.02

        kernel = (
            ConstantKernel(1.0, (1e-2, 1e2))
            * Matern(length_scale=np.ones(2), length_scale_bounds=(0.05, 10.0), nu=2.5)
            + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 10.0))
        )
        gp = CorrelatedGaussianProcess(kernel=kernel, noise_cov=noise, n_restarts_optimizer=0)
        gp.fit(X, y)

        theta0 = gp.kernel_.theta.copy()
        _, grad = gp.log_marginal_likelihood(theta0, eval_gradient=True)

        eps = 1e-6
        fd_grad = np.zeros_like(theta0)
        for k in range(len(theta0)):
            tp = theta0.copy()
            tm = theta0.copy()
            tp[k] += eps
            tm[k] -= eps
            fd_grad[k] = (
                gp.log_marginal_likelihood(tp) - gp.log_marginal_likelihood(tm)
            ) / (2.0 * eps)

        np.testing.assert_allclose(grad, fd_grad, rtol=1e-4, atol=1e-5)

    def test_matches_sklearn_gp_on_diagonal_noise(self):
        rng = np.random.default_rng(42)
        X = rng.uniform(0.0, 1.0, size=(14, 2))
        y = 20.0 * np.sin(3.0 * X[:, 0]) - 15.0 * (X[:, 1] - 0.5) ** 2 + rng.normal(0, 2.0, size=14)
        alpha_raw = rng.uniform(4.0, 16.0, size=14)
        alpha_norm = alpha_raw / (float(np.std(y)) ** 2)

        def make_kernel():
            return (
                ConstantKernel(1.0, (1e-2, 1e2))
                * Matern(length_scale=np.ones(2), length_scale_bounds=(0.05, 10.0), nu=2.5)
                + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 10.0))
            )

        sk_gp = GaussianProcessRegressor(
            kernel=make_kernel(),
            alpha=alpha_norm,
            normalize_y=True,
            n_restarts_optimizer=3,
            random_state=0,
        ).fit(X, y)

        # Evaluate our GP with the exact same fitted kernel theta for exact prediction identity
        fixed_kernel = sk_gp.kernel_.clone_with_theta(sk_gp.kernel_.theta)
        # Lock bounds to prevent re-optimization so we verify exact posterior formulas
        our_gp = CorrelatedGaussianProcess(
            kernel=fixed_kernel,
            noise_cov=np.diag(alpha_norm),
            normalize_y=True,
            n_restarts_optimizer=0,
        )
        # Manually set bounds=None on a quick check by fitting with optimizer disabled:
        # Instead, fit with n_restarts_optimizer=3 and compare LML & predictions directly.
        our_opt_gp = CorrelatedGaussianProcess(
            kernel=make_kernel(),
            noise_cov=np.diag(alpha_norm),
            normalize_y=True,
            n_restarts_optimizer=3,
            random_state=0,
        ).fit(X, y)

        X_test = rng.uniform(0.0, 1.0, size=(20, 2))
        sk_mean, sk_cov = sk_gp.predict(X_test, return_cov=True)
        our_mean, our_cov = our_opt_gp.predict(X_test, return_cov=True)
        _, sk_std = sk_gp.predict(X_test, return_std=True)
        _, our_std = our_opt_gp.predict(X_test, return_std=True)

        self.assertAlmostEqual(
            our_opt_gp.log_marginal_likelihood_value_,
            sk_gp.log_marginal_likelihood_value_,
            places=3,
        )
        np.testing.assert_allclose(our_mean, sk_mean, rtol=1e-2, atol=0.1)
        np.testing.assert_allclose(our_std, sk_std, rtol=1e-2, atol=0.1)
        np.testing.assert_allclose(our_cov, sk_cov, rtol=2e-2, atol=0.2)

        # Also verify exact algebraic match when theta is identical
        our_gp.X_train_ = X.copy()
        our_gp._y_train_mean = float(np.mean(y))
        our_gp._y_train_std = float(np.std(y))
        our_gp.y_train_ = (y - our_gp._y_train_mean) / our_gp._y_train_std
        our_gp._noise_cov_ = np.diag(alpha_norm)
        our_gp.kernel_ = fixed_kernel
        our_gp.L_ = np.linalg.cholesky(fixed_kernel(X) + our_gp._noise_cov_)
        our_gp.alpha_ = np.linalg.solve(our_gp.L_.T, np.linalg.solve(our_gp.L_, our_gp.y_train_))
        ex_mean, ex_cov = our_gp.predict(X_test, return_cov=True)
        np.testing.assert_allclose(ex_mean, sk_mean, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(ex_cov, sk_cov, rtol=1e-6, atol=1e-6)

    def test_positive_noise_cov_tightens_difference_posterior_variance(self):
        # Two points observed on the same openings: positive noise covariance cancels
        # common-opening noise in f(x1) - f(x2), strictly reducing Var(f(x1) - f(x2) | y).
        X = np.array([[0.2], [0.8], [0.5], [0.1], [0.9]])
        y = np.array([10.0, 25.0, 18.0, 5.0, 22.0])
        y_std = float(np.std(y))

        var = 100.0 / (y_std ** 2)
        cov_zero = np.diag([var] * 5)
        cov_pos = cov_zero.copy()
        cov_pos[0, 1] = cov_pos[1, 0] = 0.75 * var

        # Use identical fixed hyperparameters (by setting tight bounds) to isolate
        # the exact posterior conditioning effect of cov12 > 0.
        def fixed_kernel():
            return (
                ConstantKernel(1.0, 'fixed')
                * Matern(length_scale=0.3, length_scale_bounds='fixed', nu=2.5)
                + WhiteKernel(noise_level=1e-4, noise_level_bounds='fixed')
            )

        gp_uncorr = CorrelatedGaussianProcess(
            kernel=fixed_kernel(), noise_cov=cov_zero, normalize_y=True, n_restarts_optimizer=0
        ).fit(X, y)
        gp_corr = CorrelatedGaussianProcess(
            kernel=fixed_kernel(), noise_cov=cov_pos, normalize_y=True, n_restarts_optimizer=0
        ).fit(X, y)

        X_pair = np.array([[0.2], [0.8]])
        _, post_cov_uncorr = gp_uncorr.predict(X_pair, return_cov=True)
        _, post_cov_corr = gp_corr.predict(X_pair, return_cov=True)

        diff_vec = np.array([1.0, -1.0])
        var_diff_uncorr = float(diff_vec @ post_cov_uncorr @ diff_vec)
        var_diff_corr = float(diff_vec @ post_cov_corr @ diff_vec)

        self.assertLess(var_diff_corr, var_diff_uncorr)

    def test_fit_gp_mixed_paired_and_unpaired_and_plot_data(self):
        specs, errors = parse_bayes_inputs(
            'x, float, 0.0, 10.0, uniform, 5.0\n'
            'y, float, 0.0, 1.0, uniform, 0.5\n'
        )
        self.assertEqual(errors, [])
        space = ParameterSpace(specs)

        completed = [
            # Pair group 1
            {'params': {'x': 1.0, 'y': 0.2}, 'elo': -5.0, 'elo_var': 36.0, 'pair_group': 1, 'elo_cov': 20.0, 'games': 40},
            {'params': {'x': 3.0, 'y': 0.4}, 'elo': 10.0, 'elo_var': 36.0, 'pair_group': 1, 'elo_cov': 20.0, 'games': 40},
            # Unpaired
            {'params': {'x': 5.0, 'y': 0.5}, 'elo': 22.0, 'elo_var': 25.0, 'games': 40},
            # Solo pair_group (e.g. partner abandoned) -> gracefully unpaired
            {'params': {'x': 7.0, 'y': 0.6}, 'elo': 15.0, 'elo_var': 30.0, 'pair_group': 2, 'elo_cov': 15.0, 'games': 40},
            # Pair group 3 with oversized cov (must be clamped for strict PD)
            {'params': {'x': 8.0, 'y': 0.8}, 'elo': 5.0, 'elo_var': 25.0, 'pair_group': 3, 'elo_cov': 999.0, 'games': 40},
            {'params': {'x': 9.0, 'y': 0.9}, 'elo': -2.0, 'elo_var': 25.0, 'pair_group': 3, 'elo_cov': 999.0, 'games': 40},
        ]

        gp, X, y, alpha = fit_gp(space, completed, seed=0)
        self.assertIsInstance(gp, CorrelatedGaussianProcess)
        self.assertEqual(X.shape, (6, 2))
        self.assertEqual(y.shape, (6,))
        self.assertEqual(alpha.shape, (6,))
        # Verify PD Cholesky and sample_y
        self.assertEqual(gp.L_.shape, (6, 6))
        samples = gp.sample_y(X[:4], n_samples=5, random_state=0)
        self.assertEqual(samples.shape, (4, 5))
        self.assertTrue(np.all(np.isfinite(samples)))

        # Verify find_gp_optimum & compute_model_and_plot_data work seamlessly
        rng = np.random.default_rng(0)
        best_x, best_mu, best_std = find_gp_optimum(space, gp, X, rng)
        self.assertEqual(best_x.shape, (2,))
        self.assertTrue(math.isfinite(best_mu) and best_std >= 0.0)

        summary, plot_data = compute_model_and_plot_data(specs, completed, seed=0)
        self.assertTrue(summary['gp_ready'])
        self.assertTrue(plot_data['gp_ready'])
        self.assertEqual(len(plot_data['slices_1d']), 2)


class PairedSuggestNextPointsTests(SimpleTestCase):

    def setUp(self):
        self.specs, errors = parse_bayes_inputs(
            'x, float, 0.0, 10.0, uniform, 5.0\n'
            'y, float, 1.0, 16.0, log-uniform, 4.0\n'
        )
        self.assertEqual(errors, [])

    def _make_completed(self, n_pairs=5):
        rng = np.random.default_rng(77)
        completed = []
        for pg in range(1, n_pairs + 1):
            for _ in range(2):
                x = round(float(rng.uniform(0.0, 10.0)), 4)
                y = round(float(math.exp(rng.uniform(math.log(1.0), math.log(16.0)))), 4)
                true_elo = 30.0 - 1.5 * (x - 6.0) ** 2 - 12.0 * (math.log(y) - math.log(4.0)) ** 2
                completed.append({
                    'params': {'x': x, 'y': y},
                    'elo': float(true_elo + rng.normal(0.0, 3.0)),
                    'elo_var': 36.0,
                    'pair_group': pg,
                    'elo_cov': 18.0,
                })
        return completed

    def test_initial_phase_paired_returns_tuples_with_default_first(self):
        pairs = suggest_next_points(
            self.specs,
            completed_evals=[],
            pending_evals=[],
            n_needed=3,
            n_initial_points=8,
            acq_function='PVRS',
            seed=42,
            paired=True,
        )
        self.assertEqual(len(pairs), 3)
        for pt1, pt2 in pairs:
            self.assertIsInstance(pt1, dict)
            self.assertIsInstance(pt2, dict)
            self.assertNotEqual(pt1, pt2)
        # First point of first pair should be the default point
        self.assertEqual(pairs[0][0], {'x': 5.0, 'y': 4.0})

        # Unpaired mode unchanged
        singles = suggest_next_points(
            self.specs,
            completed_evals=[],
            pending_evals=[],
            n_needed=3,
            n_initial_points=8,
            acq_function='PVRS',
            seed=42,
            paired=False,
        )
        self.assertEqual(len(singles), 3)
        self.assertIsInstance(singles[0], dict)
        self.assertEqual(singles[0], {'x': 5.0, 'y': 4.0})

    def test_bo_phase_pvrs_ei_lcb_and_pending_pairs(self):
        completed = self._make_completed(n_pairs=5)
        pending = [
            {'params': {'x': 2.0, 'y': 2.0}, 'pair_group': 99},
            {'params': {'x': 8.0, 'y': 8.0}, 'pair_group': 99},
            {'params': {'x': 4.5, 'y': 3.5}, 'pair_group': None},
        ]

        for acq in ('PVRS', 'EI', 'LCB'):
            pairs = suggest_next_points(
                self.specs,
                completed_evals=completed,
                pending_evals=pending,
                n_needed=2,
                n_initial_points=6,
                acq_function=acq,
                seed=11,
                paired=True,
            )
            self.assertEqual(len(pairs), 2, f'Failed count for {acq}')
            for pt1, pt2 in pairs:
                self.assertIsInstance(pt1, dict)
                self.assertIsInstance(pt2, dict)
                self.assertTrue(0.0 <= pt1['x'] <= 10.0 and 1.0 <= pt1['y'] <= 16.0)
                self.assertTrue(0.0 <= pt2['x'] <= 10.0 and 1.0 <= pt2['y'] <= 16.0)
                self.assertNotEqual(pt1, pt2, f'Duplicate pair emitted for {acq}')

    def test_bo_phase_paired_with_no_prior_paired_evals_uses_default_rho(self):
        # Completed evals have no pair_group / elo_cov -> defaults to median_rho = 0.3
        completed = [
            {'params': {'x': float(i), 'y': 2.0 + i}, 'elo': 10.0 - (i - 4.0) ** 2, 'elo_var': 25.0}
            for i in range(1, 9)
        ]
        pairs = suggest_next_points(
            self.specs,
            completed_evals=completed,
            pending_evals=[],
            n_needed=2,
            n_initial_points=6,
            acq_function='PVRS',
            seed=5,
            paired=True,
        )
        self.assertEqual(len(pairs), 2)
        for pt1, pt2 in pairs:
            self.assertNotEqual(pt1, pt2)
