import math
import re
import warnings

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.stats import norm, qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

MAX_BAYES_PARAMS = 20
DEFAULT_TOP_2D_PARAMS = 6


# ---------------------------------------------------------------------------
# Parameter Specification Parsing & UCI Option Merging
# ---------------------------------------------------------------------------

def parse_bayes_inputs(raw_text):
    """Parse Bayesian parameter specification lines.

    Supported formats (one parameter per non-empty line):
        name, float, min, max [, uniform|log-uniform] [, default]
        name, int, min, max [, uniform|log-uniform] [, default]
        name, categorical, val1 | val2 | val3 [, default]

    Returns (params_list, errors_list).
    """
    params = []
    errors = []
    seen = set()

    lines = [ln.strip() for ln in (raw_text or '').splitlines() if ln.strip() and not ln.strip().startswith('#')]
    if not lines:
        return [], ['No parameters provided.']

    if len(lines) > MAX_BAYES_PARAMS:
        return [], [f'At most {MAX_BAYES_PARAMS} parameters are supported for Bayesian Optimization (got {len(lines)}).']

    for idx, line in enumerate(lines):
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 3:
            errors.append(f'Line {idx + 1}: expected at least 3 comma-separated fields ("{line}").')
            continue

        name = parts[0]
        ptype = parts[1].lower()

        if not name or any(ch.isspace() for ch in name):
            errors.append(f'Line {idx + 1}: invalid parameter name "{name}" (must be non-empty without spaces).')
            continue
        if name in seen:
            errors.append(f'Line {idx + 1}: duplicate parameter "{name}".')
            continue
        seen.add(name)

        if ptype in ('float', 'int'):
            if len(parts) < 4 or len(parts) > 6:
                errors.append(
                    f'Line {idx + 1} ({name}): expected "name, {ptype}, min, max [, uniform|log-uniform] [, default]".'
                )
                continue
            try:
                lo = float(parts[2])
                hi = float(parts[3])
            except ValueError:
                errors.append(f'Line {idx + 1} ({name}): min and max must be numbers.')
                continue

            if lo >= hi:
                errors.append(f'Line {idx + 1} ({name}): max ({hi}) must be strictly greater than min ({lo}).')
                continue

            if ptype == 'int' and (int(round(lo)) != lo or int(round(hi)) != hi):
                errors.append(f'Line {idx + 1} ({name}): int parameter bounds must be integers.')
                continue

            prior = 'uniform'
            default_str = ''
            if len(parts) >= 5 and parts[4]:
                tok = parts[4].lower()
                if tok in ('uniform', 'log-uniform'):
                    prior = tok
                else:
                    # Treat 5th field as default if user omitted prior
                    default_str = parts[4]
            if len(parts) == 6 and parts[5]:
                default_str = parts[5]

            if prior == 'log-uniform' and lo <= 0.0:
                errors.append(f'Line {idx + 1} ({name}): log-uniform prior requires min > 0.')
                continue

            if default_str:
                try:
                    dval = float(default_str)
                    if not (lo <= dval <= hi):
                        errors.append(f'Line {idx + 1} ({name}): default ({dval}) must be within [{lo}, {hi}].')
                        continue
                    if ptype == 'int':
                        default_str = str(int(round(dval)))
                except ValueError:
                    errors.append(f'Line {idx + 1} ({name}): default "{default_str}" must be numeric.')
                    continue

            params.append({
                'name': name,
                'index': len(params),
                'param_type': ptype,
                'min_value': lo,
                'max_value': hi,
                'prior': prior,
                'categories': [],
                'default_value': default_str,
            })

        elif ptype == 'categorical':
            if len(parts) < 3 or len(parts) > 4:
                errors.append(
                    f'Line {idx + 1} ({name}): expected "name, categorical, val1 | val2 | ... [, default]".'
                )
                continue
            cats = [c.strip() for c in parts[2].split('|') if c.strip()]
            if len(cats) < 2:
                errors.append(f'Line {idx + 1} ({name}): categorical parameter needs at least 2 pipe-separated choices.')
                continue
            if len(set(cats)) != len(cats):
                errors.append(f'Line {idx + 1} ({name}): duplicate categorical choices.')
                continue
            default_str = parts[3] if len(parts) == 4 else ''
            if default_str and default_str not in cats:
                errors.append(f'Line {idx + 1} ({name}): default "{default_str}" is not in choices {cats}.')
                continue

            params.append({
                'name': name,
                'index': len(params),
                'param_type': 'categorical',
                'min_value': None,
                'max_value': None,
                'prior': 'uniform',
                'categories': cats,
                'default_value': default_str,
            })
        else:
            errors.append(f'Line {idx + 1} ({name}): unsupported type "{ptype}" (use float, int, or categorical).')

    return params, errors


def format_bayes_inputs(param_specs):
    """Serialize parameter specs back into the human-readable input format."""
    lines = []
    for p in param_specs:
        ptype = p['param_type']
        if ptype == 'categorical':
            row = [p['name'], 'categorical', ' | '.join(p['categories'])]
            if p.get('default_value'):
                row.append(str(p['default_value']))
        else:
            lo = int(p['min_value']) if ptype == 'int' else p['min_value']
            hi = int(p['max_value']) if ptype == 'int' else p['max_value']
            row = [p['name'], ptype, str(lo), str(hi)]
            if p.get('prior', 'uniform') != 'uniform' or p.get('default_value'):
                row.append(p.get('prior', 'uniform'))
            if p.get('default_value'):
                row.append(str(p['default_value']))
        lines.append(', '.join(row))
    return '\n'.join(lines)


def merge_uci_options(base_options, overrides):
    """Merge UCI option overrides into an OpenBench options string without duplicating keys."""
    tokens = re.findall(r'"[^"]*"|\S+', base_options or '')
    override_keys = set(overrides.keys())
    kept = []
    for tok in tokens:
        if '=' in tok:
            k = tok.split('=', 1)[0]
            if k in override_keys:
                continue
        kept.append(tok)

    for k, v in overrides.items():
        sval = str(v)
        if any(ch.isspace() for ch in sval) and not (sval.startswith('"') and sval.endswith('"')):
            sval = f'"{sval}"'
        kept.append(f'{k}={sval}')
    return ' '.join(kept)


def format_uci_value(spec, val):
    if spec['param_type'] == 'int':
        return int(round(float(val)))
    if spec['param_type'] == 'float':
        return round(float(val), 6)
    return str(val)


# ---------------------------------------------------------------------------
# Parameter Space Encoding / Decoding to [0, 1]^d
# ---------------------------------------------------------------------------

class ParameterSpace:
    """Encodes mixed float/int/categorical parameter spaces into [0, 1]^d for GP modeling."""

    def __init__(self, specs):
        self.specs = list(specs)
        self.slices = []
        offset = 0
        for s in self.specs:
            if s['param_type'] == 'categorical':
                width = len(s['categories'])
            else:
                width = 1
            self.slices.append((offset, offset + width))
            offset += width
        self.dim = offset

    def encode(self, param_dict, clamp=False):
        vec = np.zeros(self.dim, dtype=float)
        for s, (a, b) in zip(self.specs, self.slices):
            val = param_dict[s['name']]
            if s['param_type'] == 'categorical':
                cats = s['categories']
                if str(val) in cats:
                    vec[a + cats.index(str(val))] = 1.0
            else:
                lo, hi = float(s['min_value']), float(s['max_value'])
                v = float(val)
                if clamp:
                    v = min(max(v, lo), hi)
                if s.get('prior') == 'log-uniform':
                    v = max(v, 1e-12)
                    u = (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo))
                else:
                    u = (v - lo) / (hi - lo)
                vec[a] = min(max(u, 0.0), 1.0) if clamp else u
        return vec

    def decode(self, vec):
        vec = np.asarray(vec, dtype=float)
        out = {}
        for s, (a, b) in zip(self.specs, self.slices):
            if s['param_type'] == 'categorical':
                idx = int(np.argmax(vec[a:b]))
                out[s['name']] = s['categories'][idx]
            else:
                u = min(max(float(vec[a]), 0.0), 1.0)
                lo, hi = float(s['min_value']), float(s['max_value'])
                if s.get('prior') == 'log-uniform':
                    v = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
                else:
                    v = lo + u * (hi - lo)
                if s['param_type'] == 'int':
                    out[s['name']] = int(min(max(round(v), int(lo)), int(hi)))
                else:
                    out[s['name']] = round(v, 6)
        return out

    def default_point(self):
        """Return default point dict if at least one parameter specifies a default, else None."""
        if not any(s.get('default_value') for s in self.specs):
            return None
        out = {}
        for s in self.specs:
            dv = s.get('default_value')
            if dv:
                out[s['name']] = format_uci_value(s, dv)
            elif s['param_type'] == 'categorical':
                out[s['name']] = s['categories'][0]
            else:
                lo, hi = float(s['min_value']), float(s['max_value'])
                mid = math.sqrt(lo * hi) if s.get('prior') == 'log-uniform' else 0.5 * (lo + hi)
                out[s['name']] = format_uci_value(s, mid)
        return out

    def sobol_samples(self, n, seed=0, skip=0):
        """Generate n quasi-random Sobol points in parameter space."""
        if n <= 0:
            return []
        sampler = qmc.Sobol(d=self.dim, scramble=True, seed=int(seed))
        if skip > 0:
            sampler.fast_forward(skip)
        raw = sampler.random(n)
        return [self.decode(row) for row in raw]

    def random_vectors(self, n, rng):
        """Generate n random valid encoded vectors in [0, 1]^d (respecting one-hot categoricals)."""
        X = np.zeros((n, self.dim), dtype=float)
        for s, (a, b) in zip(self.specs, self.slices):
            if s['param_type'] == 'categorical':
                k = b - a
                choices = rng.integers(0, k, size=n)
                X[np.arange(n), a + choices] = 1.0
            else:
                X[:, a] = rng.uniform(0.0, 1.0, size=n)
        return X

    def snap_vector(self, vec):
        """Snap a continuous [0, 1]^d vector to the nearest valid discrete/categorical encoding."""
        return self.encode(self.decode(vec))


# ---------------------------------------------------------------------------
# Heteroscedastic Correlated-Noise GP + PVRS / EI / LCB Optimizer
# ---------------------------------------------------------------------------

class CorrelatedGaussianProcess:
    """Lightweight GP supporting a full symmetric positive-definite noise covariance matrix.

    Reuses sklearn kernel primitives (ConstantKernel, Matern, WhiteKernel) and optimizes
    hyperparameters via L-BFGS-B with exact analytic NLML gradients and random restarts.
    """

    def __init__(
        self,
        kernel,
        noise_cov=None,
        normalize_y=True,
        n_restarts_optimizer=3,
        random_state=0,
    ):
        self.kernel = kernel
        self.noise_cov = noise_cov
        self.normalize_y = bool(normalize_y)
        self.n_restarts_optimizer = int(n_restarts_optimizer)
        self.random_state = random_state

        self.kernel_ = None
        self.X_train_ = None
        self.y_train_ = None
        self.L_ = None
        self.alpha_ = None
        self._y_train_mean = 0.0
        self._y_train_std = 1.0
        self.log_marginal_likelihood_value_ = -np.inf

    @staticmethod
    def _normalize_noise_cov(noise_cov, n):
        if noise_cov is None:
            return np.full((n, n), 0.0, dtype=float) + 1e-10 * np.eye(n, dtype=float)
        arr = np.asarray(noise_cov, dtype=float)
        if arr.ndim == 0:
            return float(arr) * np.eye(n, dtype=float)
        if arr.ndim == 1:
            if arr.shape[0] != n:
                raise ValueError(f'noise_cov length {arr.shape[0]} does not match N={n}')
            return np.diag(arr)
        if arr.shape != (n, n):
            raise ValueError(f'noise_cov shape {arr.shape} does not match ({n}, {n})')
        return 0.5 * (arr + arr.T)

    @staticmethod
    def _cholesky_with_jitter(K):
        try:
            return np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            n = K.shape[0]
            eye = np.eye(n, dtype=float)
            for jitter in (1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
                try:
                    return np.linalg.cholesky(K + jitter * eye)
                except np.linalg.LinAlgError:
                    continue
            raise

    def log_marginal_likelihood(self, theta=None, eval_gradient=False):
        kernel = self.kernel_.clone_with_theta(theta) if theta is not None else self.kernel_
        if eval_gradient:
            K, K_grad = kernel(self.X_train_, eval_gradient=True)
        else:
            K = kernel(self.X_train_, eval_gradient=False)

        K_total = K + self._noise_cov_
        try:
            L = np.linalg.cholesky(K_total)
        except np.linalg.LinAlgError:
            if eval_gradient:
                return -np.inf, np.zeros_like(kernel.theta)
            return -np.inf

        y = self.y_train_
        alpha = cho_solve((L, True), y)
        lml = (
            -0.5 * float(np.dot(y, alpha))
            - float(np.sum(np.log(np.diag(L))))
            - 0.5 * len(y) * math.log(2.0 * math.pi)
        )
        if not eval_gradient:
            return lml

        # d(LML)/d(theta_k) = 0.5 * tr((alpha alpha^T - K_total^-1) dK/dtheta_k)
        K_inv = cho_solve((L, True), np.eye(len(y), dtype=float))
        W = np.outer(alpha, alpha) - K_inv
        grad = 0.5 * np.einsum('ij,ijk->k', W, K_grad)
        return lml, grad

    def fit(self, X, y, noise_cov=None):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float).ravel()
        n = X.shape[0]
        if y.shape[0] != n:
            raise ValueError(f'X has {n} samples but y has {y.shape[0]}')

        if self.normalize_y:
            self._y_train_mean = float(np.mean(y))
            y_std = float(np.std(y))
            self._y_train_std = y_std if y_std > 1e-6 else 1.0
            y_norm = (y - self._y_train_mean) / self._y_train_std
        else:
            self._y_train_mean = 0.0
            self._y_train_std = 1.0
            y_norm = y.copy()

        nc = self.noise_cov if noise_cov is None else noise_cov
        self._noise_cov_ = self._normalize_noise_cov(nc, n)
        self.X_train_ = X.copy()
        self.y_train_ = y_norm
        self.kernel_ = self.kernel.clone_with_theta(self.kernel.theta)

        bounds = self.kernel_.bounds
        if bounds is not None and len(bounds) > 0:
            def obj_func(theta):
                lml, grad = self.log_marginal_likelihood(theta, eval_gradient=True)
                if not np.isfinite(lml) or not np.all(np.isfinite(grad)):
                    return 1e25, np.zeros_like(theta)
                return -lml, -grad

            optima = []
            starts = [self.kernel_.theta.copy()]
            if self.n_restarts_optimizer > 0:
                rng = np.random.default_rng(self.random_state)
                finite_mask = np.isfinite(bounds[:, 0]) & np.isfinite(bounds[:, 1])
                for _ in range(self.n_restarts_optimizer):
                    t0 = self.kernel_.theta.copy()
                    t0[finite_mask] = rng.uniform(bounds[finite_mask, 0], bounds[finite_mask, 1])
                    starts.append(t0)

            for t0 in starts:
                try:
                    res = minimize(
                        obj_func,
                        t0,
                        method='L-BFGS-B',
                        jac=True,
                        bounds=bounds,
                    )
                    if np.isfinite(res.fun):
                        optima.append((float(res.fun), res.x.copy()))
                except Exception:
                    continue

            if optima:
                best_nlml, best_theta = min(optima, key=lambda item: item[0])
                self.kernel_.theta = best_theta
                self.log_marginal_likelihood_value_ = -best_nlml
            else:
                self.log_marginal_likelihood_value_ = self.log_marginal_likelihood()
        else:
            self.log_marginal_likelihood_value_ = self.log_marginal_likelihood()

        K_final = self.kernel_(self.X_train_) + self._noise_cov_
        self.L_ = self._cholesky_with_jitter(K_final)
        self.alpha_ = cho_solve((self.L_, True), self.y_train_)
        return self

    def predict(self, X, return_std=False, return_cov=False):
        if return_std and return_cov:
            raise RuntimeError(
                'Not returning standard deviation of predictions when returning full covariance.'
            )
        X = np.atleast_2d(np.asarray(X, dtype=float))
        K_trans = self.kernel_(X, self.X_train_)
        y_mean = (K_trans @ self.alpha_) * self._y_train_std + self._y_train_mean

        if return_cov:
            v = solve_triangular(self.L_, K_trans.T, lower=True)
            y_cov = (self.kernel_(X) - v.T @ v) * (self._y_train_std ** 2)
            return y_mean, y_cov

        if return_std:
            v = solve_triangular(self.L_, K_trans.T, lower=True)
            y_var = self.kernel_.diag(X) - np.einsum('ij,ij->j', v, v)
            y_var = np.maximum(y_var, 0.0)
            y_std = np.sqrt(y_var) * self._y_train_std
            return y_mean, y_std

        return y_mean

    def sample_y(self, X, n_samples=1, random_state=None):
        y_mean, y_cov = self.predict(X, return_cov=True)
        y_cov = 0.5 * (y_cov + y_cov.T)
        n = len(y_mean)

        if isinstance(random_state, (np.random.RandomState, np.random.Generator)):
            z = random_state.standard_normal((n, n_samples))
        else:
            rng = np.random.default_rng(random_state)
            z = rng.standard_normal((n, n_samples))

        diag_scale = max(float(np.mean(np.diag(y_cov))), 1.0)
        eye = np.eye(n, dtype=float)
        L = None
        for jitter in (1e-10, 1e-8, 1e-6, 1e-4):
            try:
                L = np.linalg.cholesky(y_cov + (jitter * diag_scale) * eye)
                break
            except np.linalg.LinAlgError:
                continue
        if L is None:
            eigvals, eigvecs = np.linalg.eigh(y_cov)
            eigvals = np.maximum(eigvals, 0.0)
            L = eigvecs * np.sqrt(eigvals)

        return y_mean[:, None] + L @ z


def _build_gp(dim, noise_cov_norm, seed=0):
    kernel = (
        ConstantKernel(1.0, (1e-2, 1e2))
        * Matern(length_scale=np.ones(dim), length_scale_bounds=(0.05, 10.0), nu=2.5)
        + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 10.0))
    )
    return CorrelatedGaussianProcess(
        kernel=kernel,
        noise_cov=noise_cov_norm,
        normalize_y=True,
        n_restarts_optimizer=3,
        random_state=int(seed),
    )


def _build_noise_cov_matrix(evals):
    """Build full N x N symmetric PD noise covariance matrix (in Elo^2 units).

    Pairs sharing a non-None 'pair_group' get a 2x2 block using 'elo_cov' clamped
    to |cov| <= 0.99 * sqrt(var_i * var_j). Unpaired rows remain 1x1 diagonal entries.
    """
    n = len(evals)
    alpha = np.array([max(float(e['elo_var']), 1.0) for e in evals], dtype=float)
    noise_cov = np.diag(alpha)

    groups = {}
    for idx, e in enumerate(evals):
        pg = e.get('pair_group')
        if pg is not None:
            groups.setdefault(pg, []).append(idx)

    for idxs in groups.values():
        if len(idxs) != 2:
            continue
        i, j = idxs
        cov_i = evals[i].get('elo_cov')
        cov_j = evals[j].get('elo_cov')
        vals = [float(v) for v in (cov_i, cov_j) if v is not None and math.isfinite(float(v))]
        if not vals:
            continue
        cov_ij = sum(vals) / len(vals)
        max_cov = 0.99 * math.sqrt(alpha[i] * alpha[j])
        cov_ij = min(max(cov_ij, -max_cov), max_cov)
        noise_cov[i, j] = cov_ij
        noise_cov[j, i] = cov_ij

    return noise_cov, alpha


def fit_gp(space, completed_evals, seed=0):
    """Fit a heteroscedastic (optionally correlated-noise) GP to completed evaluations.

    completed_evals: list of dicts with keys {'params', 'elo', 'elo_var'} and
                     optional {'pair_group', 'elo_cov'}.
    """
    X = np.vstack([space.encode(e['params']) for e in completed_evals])
    y = np.array([float(e['elo']) for e in completed_evals], dtype=float)
    noise_cov, alpha = _build_noise_cov_matrix(completed_evals)

    # normalize_y=True divides y by y_scale before adding noise_cov to the kernel,
    # so noise_cov must be scaled by 1 / y_scale^2 to stay in matching units.
    y_std = float(np.std(y))
    y_scale = y_std if y_std > 1e-6 else 1.0
    noise_cov_norm = noise_cov / (y_scale ** 2)

    gp = _build_gp(space.dim, noise_cov_norm, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        warnings.simplefilter('ignore', UserWarning)
        gp.fit(X, y)
    return gp, X, y, alpha


def find_gp_optimum(space, gp, X_obs, rng):
    """Find the point maximizing GP posterior mean within current [0, 1]^d bounds."""
    n_cand = min(4000, max(1000, 300 * space.dim))
    in_bounds_mask = np.all((X_obs >= 0.0) & (X_obs <= 1.0), axis=1)
    X_in = X_obs[in_bounds_mask]
    X_rand = space.random_vectors(n_cand, rng)
    X_cand = np.vstack([X_in, X_rand]) if len(X_in) > 0 else X_rand
    mu = gp.predict(X_cand)
    top_idx = np.argsort(mu)[-min(12, len(mu)):][::-1]

    best_x = X_cand[top_idx[0]].copy()
    best_mu = float(mu[top_idx[0]])

    # Local continuous refinement on numeric dimensions
    has_only_numeric = all(s['param_type'] != 'categorical' for s in space.specs)
    if has_only_numeric:
        bounds = [(0.0, 1.0)] * space.dim

        def neg_mu(x):
            return -float(gp.predict(np.atleast_2d(x))[0])

        for idx in top_idx[:5]:
            res = minimize(neg_mu, X_cand[idx], method='L-BFGS-B', bounds=bounds)
            snapped = space.snap_vector(res.x)
            val = float(gp.predict(np.atleast_2d(snapped))[0])
            if val > best_mu:
                best_mu = val
                best_x = snapped

    best_mu_arr, best_std_arr = gp.predict(np.atleast_2d(best_x), return_std=True)
    return best_x, float(best_mu_arr[0]), float(best_std_arr[0])


def _acquire_next_vector(space, gp, X_obs, acq_function, rng, median_var):
    """Select the next candidate vector in [0, 1]^d using PVRS, EI, or LCB."""
    n_pool = min(3000, max(800, 250 * space.dim))
    X_pool = space.random_vectors(n_pool, rng)

    # Avoid exact duplicates of already evaluated/fantasized points when possible
    mu, std = gp.predict(X_pool, return_std=True)
    std = np.maximum(std, 1e-6)

    if acq_function == 'EI':
        best_y = float(np.max(gp.predict(X_obs)))
        z = (mu - best_y) / std
        scores = (mu - best_y) * norm.cdf(z) + std * norm.pdf(z)
        return space.snap_vector(X_pool[int(np.argmax(scores))])

    if acq_function == 'LCB':
        # Maximization problem -> UCB = mu + kappa * std
        kappa = 1.96
        scores = mu + kappa * std
        return space.snap_vector(X_pool[int(np.argmax(scores))])

    # Default: PVRS (Predictive Variance Reduction Search, as in kiudee/chess-tuning-tools)
    # 1. Sample a set of plausible optima via Thompson sampling from the GP posterior
    n_thompson_pool = min(400, n_pool)
    top_k = np.argsort(mu + 2.0 * std)[-n_thompson_pool:]
    X_sub = X_pool[top_k]
    n_opt_samples = min(32, max(12, 3 * space.dim))
    try:
        samples = gp.sample_y(X_sub, n_samples=n_opt_samples, random_state=int(rng.integers(0, 2**31 - 1)))
        opt_indices = np.argmax(samples, axis=0)
        X_star = X_sub[np.unique(opt_indices)]
    except Exception:
        X_star = X_sub[np.argsort(mu[top_k])[-min(16, len(top_k)):]]

    if len(X_star) == 0:
        return space.snap_vector(X_pool[int(np.argmax(mu + 1.96 * std))])

    # 2. For each candidate x in a promising subset, compute the expected posterior variance
    #    reduction at X_star if we observe x with noise variance median_var:
    #    DeltaVar(X_star | x) = sum_{s in X_star} Cov(s, x)^2 / (Var(x) + median_var)
    #    Using the GP posterior covariance: Cov_post(A, B) = K(A, B) - K(A, X_obs) K_obs^-1 K(X_obs, B)
    n_eval_cand = min(600, n_pool)
    cand_idx = np.argsort(mu + 2.5 * std)[-n_eval_cand:]
    X_cand = X_pool[cand_idx]

    kernel = gp.kernel_
    # Posterior covariance between X_star and X_cand
    K_star_cand = kernel(X_star, X_cand)
    K_star_obs = kernel(X_star, gp.X_train_)
    K_cand_obs = kernel(X_cand, gp.X_train_)

    # gp.L_ is the lower Cholesky factor of K(X_train, X_train) + alpha * I
    v_star = np.linalg.solve(gp.L_, K_star_obs.T)  # (N_obs, N_star)
    v_cand = np.linalg.solve(gp.L_, K_cand_obs.T)  # (N_obs, N_cand)
    cov_post = K_star_cand - v_star.T @ v_cand     # (N_star, N_cand)

    # Predictive variance at X_cand (in unnormalized y scale; divide by y_std^2 if normalized)
    y_std = float(getattr(gp, '_y_train_std', 1.0)) or 1.0
    var_cand = (std[cand_idx] / y_std) ** 2
    noise_scaled = median_var / (y_std ** 2)

    # Variance reduction summed across sampled optima X_star
    var_reduction = np.sum(cov_post ** 2, axis=0) / np.maximum(var_cand + noise_scaled, 1e-9)
    best_cand = X_cand[int(np.argmax(var_reduction))]
    return space.snap_vector(best_cand)


def _estimate_median_rho(completed_evals):
    """Estimate median observation noise correlation rho from completed paired evals."""
    groups = {}
    for idx, e in enumerate(completed_evals):
        pg = e.get('pair_group')
        if pg is not None:
            groups.setdefault(pg, []).append(idx)

    rhos = []
    for idxs in groups.values():
        if len(idxs) != 2:
            continue
        i, j = idxs
        vi = max(float(completed_evals[i]['elo_var']), 1.0)
        vj = max(float(completed_evals[j]['elo_var']), 1.0)
        cov_i = completed_evals[i].get('elo_cov')
        cov_j = completed_evals[j].get('elo_cov')
        vals = [float(v) for v in (cov_i, cov_j) if v is not None and math.isfinite(float(v))]
        if not vals:
            continue
        cov_ij = sum(vals) / len(vals)
        rhos.append(cov_ij / math.sqrt(vi * vj))

    if not rhos:
        return 0.3
    return float(min(max(float(np.median(rhos)), 0.0), 0.85))


def _acquire_next_pair_pvrs(space, gp, rng, median_var, median_rho):
    """Select a pair (vec1, vec2) maximizing exact 2x2 joint PVRS variance reduction."""
    n_pool = min(3000, max(800, 250 * space.dim))
    X_pool = space.random_vectors(n_pool, rng)
    mu, std = gp.predict(X_pool, return_std=True)
    std = np.maximum(std, 1e-6)

    n_thompson_pool = min(400, n_pool)
    top_k = np.argsort(mu + 2.0 * std)[-n_thompson_pool:]
    X_sub = X_pool[top_k]
    n_opt_samples = min(32, max(12, 3 * space.dim))
    try:
        samples = gp.sample_y(X_sub, n_samples=n_opt_samples, random_state=int(rng.integers(0, 2**31 - 1)))
        opt_indices = np.argmax(samples, axis=0)
        X_star = X_sub[np.unique(opt_indices)]
    except Exception:
        X_star = X_sub[np.argsort(mu[top_k])[-min(16, len(top_k)):]]

    if len(X_star) == 0:
        order = np.argsort(mu + 1.96 * std)[::-1]
        x1 = space.snap_vector(X_pool[order[0]])
        pt1 = space.decode(x1)
        x2 = x1
        for idx in order[1:]:
            cand = space.snap_vector(X_pool[idx])
            if space.decode(cand) != pt1:
                x2 = cand
                break
        return x1, x2

    n_eval_cand = min(600, n_pool)
    cand_idx = np.argsort(mu + 2.5 * std)[-n_eval_cand:]
    X_cand = X_pool[cand_idx]

    kernel = gp.kernel_
    K_star_cand = kernel(X_star, X_cand)
    K_star_obs = kernel(X_star, gp.X_train_)
    K_cand_obs = kernel(X_cand, gp.X_train_)

    v_star = solve_triangular(gp.L_, K_star_obs.T, lower=True)  # (N_obs, N_star)
    v_cand = solve_triangular(gp.L_, K_cand_obs.T, lower=True)  # (N_obs, N_cand)
    cov_star_cand = K_star_cand - v_star.T @ v_cand             # (N_star, N_cand)

    y_std = float(getattr(gp, '_y_train_std', 1.0)) or 1.0
    var_cand = np.maximum((std[cand_idx] / y_std) ** 2, 0.0)
    noise_var = median_var / (y_std ** 2)
    noise_cov = median_rho * noise_var

    # 1. Pick x1 via 1-point PVRS
    vr_1pt = np.sum(cov_star_cand ** 2, axis=0) / np.maximum(var_cand + noise_var, 1e-9)
    x1 = space.snap_vector(X_cand[int(np.argmax(vr_1pt))])
    pt1 = space.decode(x1)

    # 2. Vectorized exact 2x2 joint posterior variance reduction over X_star for (x1, x2)
    x1_2d = np.atleast_2d(x1)
    K_1_obs = kernel(x1_2d, gp.X_train_)
    v_1 = solve_triangular(gp.L_, K_1_obs.T, lower=True)        # (N_obs, 1)
    c1 = (kernel(X_star, x1_2d) - v_star.T @ v_1).ravel()       # (N_star,)
    k11 = float(max(float(kernel.diag(x1_2d)[0]) - float(np.dot(v_1.ravel(), v_1.ravel())), 0.0))
    k12 = (kernel(x1_2d, X_cand) - v_1.T @ v_cand).ravel()      # (N_cand,)
    k22 = var_cand                                               # (N_cand,)

    a = k11 + noise_var
    b = k12 + noise_cov
    d = k22 + noise_var
    det = np.maximum(a * d - b ** 2, 1e-12)

    s11 = float(np.dot(c1, c1))
    s12 = c1 @ cov_star_cand                                     # (N_cand,)
    s22 = np.sum(cov_star_cand ** 2, axis=0)                     # (N_cand,)
    vr_2pt = (d * s11 - 2.0 * b * s12 + a * s22) / det

    # Exclude exact vector matches to x1
    same_mask = np.linalg.norm(X_cand - x1, axis=1) < 1e-9
    vr_2pt = np.where(same_mask, -np.inf, vr_2pt)

    # Pick highest-scoring candidate with decoded pt2 != pt1
    order = np.argsort(vr_2pt)[::-1]
    x2 = None
    for idx in order:
        if not np.isfinite(vr_2pt[idx]):
            break
        cand = space.snap_vector(X_cand[idx])
        if space.decode(cand) != pt1:
            x2 = cand
            break

    if x2 is None:
        # Fallback: scan full pool for any point distinct from pt1
        for row in X_pool:
            cand = space.snap_vector(row)
            if space.decode(cand) != pt1:
                x2 = cand
                break
        if x2 is None:
            x2 = x1.copy()

    return x1, x2


def suggest_next_points(
    param_specs,
    completed_evals,
    pending_evals,
    n_needed,
    n_initial_points=10,
    acq_function='PVRS',
    seed=0,
    paired=False,
):
    """Suggest up to n_needed new candidate parameter dicts (or (pt1, pt2) pairs when paired=True)."""
    if n_needed <= 0:
        return []

    space = ParameterSpace(param_specs)
    total_existing = len(completed_evals) + len(pending_evals)

    # 1. Initial exploration phase (default point first, then Sobol)
    if len(completed_evals) < max(n_initial_points, 3):
        n_pts = 2 * n_needed if paired else n_needed
        suggestions = []
        existing_keys = {
            tuple((s['name'], e['params'].get(s['name'])) for s in param_specs)
            for e in (completed_evals + pending_evals)
        }
        if total_existing == 0:
            default_pt = space.default_point()
            if default_pt is not None:
                suggestions.append(default_pt)
                existing_keys.add(tuple((s['name'], default_pt[s['name']]) for s in param_specs))

        rem = n_pts - len(suggestions)
        if rem > 0:
            sobol_pts = space.sobol_samples(rem + 4, seed=seed, skip=total_existing)
            for pt in sobol_pts:
                if len(suggestions) >= n_pts:
                    break
                key = tuple((s['name'], pt[s['name']]) for s in param_specs)
                if key not in existing_keys:
                    suggestions.append(pt)
                    existing_keys.add(key)
            # Fallback if duplicates occurred in tiny discrete spaces
            while len(suggestions) < n_pts:
                suggestions.append(sobol_pts[len(suggestions) % len(sobol_pts)])

        if not paired:
            return suggestions

        pairs = []
        for i in range(n_needed):
            pairs.append((suggestions[2 * i], suggestions[2 * i + 1]))
        return pairs

    # 2. Bayesian Optimization phase with Kriging Believer for parallel pending points
    rng = np.random.default_rng(int(seed) + len(completed_evals) * 1009 + len(pending_evals) * 17)
    gp, X_obs, y_obs, alpha_obs = fit_gp(space, completed_evals, seed=seed)
    median_var = float(np.median(alpha_obs))
    median_rho = _estimate_median_rho(completed_evals) if paired else 0.0

    # Track fresh pair_group IDs that cannot collide with completed_evals
    existing_pgs = [
        int(e['pair_group']) for e in completed_evals
        if e.get('pair_group') is not None
    ]
    next_pg = (max(existing_pgs) + 1) if existing_pgs else 1

    # Build working fantasized dataset including all ASSIGNED / already-QUEUED evaluations
    fant_evals = list(completed_evals)
    if pending_evals:
        X_pend = np.vstack([space.encode(e['params']) for e in pending_evals])
        mu_pend = gp.predict(X_pend)

        # Preserve any pending pair groups with 2x2 correlated fantasy noise blocks
        pend_pg_counts = {}
        for e in pending_evals:
            pg = e.get('pair_group')
            if pg is not None:
                pend_pg_counts[pg] = pend_pg_counts.get(pg, 0) + 1

        pend_pg_map = {}
        fant_cov = median_rho * median_var
        for e, m in zip(pending_evals, mu_pend):
            pg = e.get('pair_group')
            if pg is not None and pend_pg_counts.get(pg, 0) == 2:
                if pg not in pend_pg_map:
                    pend_pg_map[pg] = next_pg
                    next_pg += 1
                fant_evals.append({
                    'params': e['params'],
                    'elo': float(m),
                    'elo_var': median_var,
                    'pair_group': pend_pg_map[pg],
                    'elo_cov': fant_cov,
                })
            else:
                fant_evals.append({
                    'params': e['params'],
                    'elo': float(m),
                    'elo_var': median_var,
                })
        gp, X_obs, y_obs, alpha_obs = fit_gp(space, fant_evals, seed=seed)

    if not paired:
        suggestions = []
        for _ in range(n_needed):
            vec = _acquire_next_vector(space, gp, X_obs, acq_function, rng, median_var)
            pt = space.decode(vec)
            suggestions.append(pt)

            if len(suggestions) < n_needed:
                pred_mu = float(gp.predict(np.atleast_2d(vec))[0])
                fant_evals.append({'params': pt, 'elo': pred_mu, 'elo_var': median_var})
                gp, X_obs, y_obs, alpha_obs = fit_gp(space, fant_evals, seed=seed)
        return suggestions

    # Paired BO phase: return list of (pt1, pt2) tuples
    pairs = []
    fant_cov = median_rho * median_var
    for _ in range(n_needed):
        if acq_function == 'PVRS':
            vec1, vec2 = _acquire_next_pair_pvrs(space, gp, rng, median_var, median_rho)
            pt1 = space.decode(vec1)
            pt2 = space.decode(vec2)
        else:
            # EI / LCB: pick x1, fantasize x1 (Kriging Believer), pick x2
            vec1 = _acquire_next_vector(space, gp, X_obs, acq_function, rng, median_var)
            pt1 = space.decode(vec1)
            mu1_tmp = float(gp.predict(np.atleast_2d(vec1))[0])
            tmp_evals = fant_evals + [{'params': pt1, 'elo': mu1_tmp, 'elo_var': median_var}]
            gp_tmp, X_tmp, _, _ = fit_gp(space, tmp_evals, seed=seed)
            vec2 = _acquire_next_vector(space, gp_tmp, X_tmp, acq_function, rng, median_var)
            pt2 = space.decode(vec2)

        pairs.append((pt1, pt2))

        if len(pairs) < n_needed:
            mu_pair = gp.predict(np.vstack([vec1, vec2]))
            pg = next_pg
            next_pg += 1
            fant_evals.append({
                'params': pt1,
                'elo': float(mu_pair[0]),
                'elo_var': median_var,
                'pair_group': pg,
                'elo_cov': fant_cov,
            })
            fant_evals.append({
                'params': pt2,
                'elo': float(mu_pair[1]),
                'elo_var': median_var,
                'pair_group': pg,
                'elo_cov': fant_cov,
            })
            gp, X_obs, y_obs, alpha_obs = fit_gp(space, fant_evals, seed=seed)

    return pairs


# ---------------------------------------------------------------------------
# Summary & Plot Data Generation (for interactive Canvas/SVG kiudee graphs)
# ---------------------------------------------------------------------------

def compute_model_and_plot_data(param_specs, completed_evals, seed=0, selected_pair=None):
    """Fit GP and compute model_summary + plot_data JSON payloads.

    If selected_pair=(i, j) is provided, returns just that single 2D grid dict.
    """
    space = ParameterSpace(param_specs)

    # Observed best (always available if >= 1 completed eval)
    if not completed_evals:
        return {}, {}

    best_obs = max(completed_evals, key=lambda e: e['elo'])
    convergence = []
    running_best_obs = -1e9
    cum_games = 0
    for idx, e in enumerate(completed_evals, start=1):
        cum_games += int(e.get('games', 0))
        elo = float(e['elo'])
        std = math.sqrt(max(float(e['elo_var']), 0.0))
        running_best_obs = max(running_best_obs, elo)
        convergence.append({
            'iter': idx,
            'games': cum_games,
            'elo': round(elo, 2),
            'ci95': round(1.96 * std, 2),
            'best_obs_elo': round(running_best_obs, 2),
        })

    if len(completed_evals) < 3:
        summary = {
            'n_completed': len(completed_evals),
            'gp_ready': False,
            'best_observed': {
                'params': best_obs['params'],
                'elo': round(float(best_obs['elo']), 2),
                'elo_std': round(math.sqrt(max(float(best_obs['elo_var']), 0.0)), 2),
            },
        }
        plot_data = {
            'gp_ready': False,
            'params': param_specs,
            'convergence': convergence,
            'points': [
                {
                    'iter': i + 1,
                    'params': e['params'],
                    'elo': round(float(e['elo']), 2),
                    'elo_std': round(math.sqrt(max(float(e['elo_var']), 0.0)), 2),
                    'games': int(e.get('games', 0)),
                    'hexa': [
                        int(e.get('LL', 0)), int(e.get('LD', 0)), int(e.get('DD', 0)),
                        int(e.get('WL', 0)), int(e.get('DW', 0)), int(e.get('WW', 0)),
                    ],
                }
                for i, e in enumerate(completed_evals)
            ],
        }
        return summary, plot_data

    rng = np.random.default_rng(int(seed) + 42)
    gp, X_obs, y_obs, alpha_obs = fit_gp(space, completed_evals, seed=seed)
    best_x, best_mu, best_std = find_gp_optimum(space, gp, X_obs, rng)
    best_params = space.decode(best_x)

    # On-demand single 2D pair grid (for runs with > 6 params)
    if selected_pair is not None:
        i, j = selected_pair
        return _compute_2d_grid(space, gp, best_x, i, j)

    # 1D slices for every parameter
    slices_1d = []
    param_spans = {}
    for p_idx, spec in enumerate(space.specs):
        a, b = space.slices[p_idx]
        if spec['param_type'] == 'categorical':
            cats = spec['categories']
            X_grid = np.repeat(np.atleast_2d(best_x), len(cats), axis=0)
            X_grid[:, a:b] = 0.0
            for c_i in range(len(cats)):
                X_grid[c_i, a + c_i] = 1.0
            mu, std = gp.predict(X_grid, return_std=True)
            slices_1d.append({
                'param_index': p_idx,
                'name': spec['name'],
                'type': 'categorical',
                'categories': cats,
                'mean': [round(float(m), 2) for m in mu],
                'std': [round(float(s), 2) for s in std],
                'best_val': best_params[spec['name']],
            })
            param_spans[p_idx] = float(np.max(mu) - np.min(mu))
        else:
            lo, hi = float(spec['min_value']), float(spec['max_value'])
            n_grid = 50
            u_grid = np.linspace(0.0, 1.0, n_grid)
            if spec.get('prior') == 'log-uniform':
                x_vals = [math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))) for u in u_grid]
            else:
                x_vals = [lo + u * (hi - lo) for u in u_grid]
            X_grid = np.repeat(np.atleast_2d(best_x), n_grid, axis=0)
            X_grid[:, a] = u_grid
            mu, std = gp.predict(X_grid, return_std=True)
            slices_1d.append({
                'param_index': p_idx,
                'name': spec['name'],
                'type': spec['param_type'],
                'prior': spec.get('prior', 'uniform'),
                'min': lo,
                'max': hi,
                'x': [round(float(v), 6) for v in x_vals],
                'mean': [round(float(m), 2) for m in mu],
                'std': [round(float(s), 2) for s in std],
                'best_val': best_params[spec['name']],
            })
            param_spans[p_idx] = float(np.max(mu) - np.min(mu))

    # Pick top-K numeric parameters by 1D Elo span for default 2D corner matrix
    numeric_indices = [i for i, s in enumerate(space.specs) if s['param_type'] != 'categorical']
    top_numeric = sorted(numeric_indices, key=lambda i: param_spans.get(i, 0.0), reverse=True)[:DEFAULT_TOP_2D_PARAMS]
    # Keep original parameter ordering for cleaner matrix axes
    top_numeric.sort()

    grids_2d = []
    for idx_pos_y in range(1, len(top_numeric)):
        for idx_pos_x in range(idx_pos_y):
            px = top_numeric[idx_pos_x]
            py = top_numeric[idx_pos_y]
            grids_2d.append(_compute_2d_grid(space, gp, best_x, px, py))

    # Add GP posterior estimate at each evaluated point to convergence
    mu_evals, std_evals = gp.predict(X_obs, return_std=True)
    running_gp_best = -1e9
    running_gp_std = 0.0
    for idx, (m, s) in enumerate(zip(mu_evals, std_evals)):
        if float(m) > running_gp_best:
            running_gp_best = float(m)
            running_gp_std = float(s)
        convergence[idx]['gp_best_elo'] = round(running_gp_best, 2)
        convergence[idx]['gp_best_ci95'] = round(1.96 * running_gp_std, 2)

    summary = {
        'n_completed': len(completed_evals),
        'gp_ready': True,
        'best_gp': {
            'params': best_params,
            'elo': round(best_mu, 2),
            'elo_std': round(best_std, 2),
        },
        'best_observed': {
            'params': best_obs['params'],
            'elo': round(float(best_obs['elo']), 2),
            'elo_std': round(math.sqrt(max(float(best_obs['elo_var']), 0.0)), 2),
        },
        'top_2d_indices': top_numeric,
    }

    plot_data = {
        'gp_ready': True,
        'params': param_specs,
        'best_params': best_params,
        'best_elo': round(best_mu, 2),
        'best_elo_std': round(best_std, 2),
        'top_2d_indices': top_numeric,
        'convergence': convergence,
        'slices_1d': slices_1d,
        'grids_2d': grids_2d,
        'points': [
            {
                'iter': i + 1,
                'params': e['params'],
                'elo': round(float(e['elo']), 2),
                'elo_std': round(math.sqrt(max(float(e['elo_var']), 0.0)), 2),
                'games': int(e.get('games', 0)),
                'hexa': [
                    int(e.get('LL', 0)), int(e.get('LD', 0)), int(e.get('DD', 0)),
                    int(e.get('WL', 0)), int(e.get('DW', 0)), int(e.get('WW', 0)),
                ],
            }
            for i, e in enumerate(completed_evals)
        ],
    }
    return summary, plot_data


def _compute_2d_grid(space, gp, best_x, idx_x, idx_y, grid_size=25):
    spec_x = space.specs[idx_x]
    spec_y = space.specs[idx_y]
    ax, _ = space.slices[idx_x]
    ay, _ = space.slices[idx_y]

    ux = np.linspace(0.0, 1.0, grid_size)
    uy = np.linspace(0.0, 1.0, grid_size)

    def _decode_axis(spec, u_arr):
        lo, hi = float(spec['min_value']), float(spec['max_value'])
        if spec.get('prior') == 'log-uniform':
            return [round(math.exp(math.log(lo) + float(u) * (math.log(hi) - math.log(lo))), 6) for u in u_arr]
        return [round(lo + float(u) * (hi - lo), 6) for u in u_arr]

    XX, YY = np.meshgrid(ux, uy)  # shape (grid_size, grid_size), row=y, col=x
    X_grid = np.repeat(np.atleast_2d(best_x), grid_size * grid_size, axis=0)
    X_grid[:, ax] = XX.ravel()
    X_grid[:, ay] = YY.ravel()

    mu = gp.predict(X_grid).reshape(grid_size, grid_size)
    z_rows = [[round(float(v), 2) for v in row] for row in mu]

    return {
        'x_index': idx_x,
        'y_index': idx_y,
        'x_name': spec_x['name'],
        'y_name': spec_y['name'],
        'x_vals': _decode_axis(spec_x, ux),
        'y_vals': _decode_axis(spec_y, uy),
        'z': z_rows,
        'z_min': round(float(np.min(mu)), 2),
        'z_max': round(float(np.max(mu)), 2),
    }
