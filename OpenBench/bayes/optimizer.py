import math
import re
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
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
# Heteroscedastic GP + PVRS / EI / LCB Optimizer
# ---------------------------------------------------------------------------

def _build_gp(dim, alpha_norm, seed=0):
    kernel = (
        ConstantKernel(1.0, (1e-2, 1e2))
        * Matern(length_scale=np.ones(dim), length_scale_bounds=(0.05, 10.0), nu=2.5)
        + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 10.0))
    )
    return GaussianProcessRegressor(
        kernel=kernel,
        alpha=np.asarray(alpha_norm, dtype=float),
        normalize_y=True,
        n_restarts_optimizer=3,
        random_state=int(seed),
    )


def fit_gp(space, completed_evals, seed=0):
    """Fit a heteroscedastic GP to completed evaluations.

    completed_evals: list of dicts with keys {'params', 'elo', 'elo_var'}.
    """
    X = np.vstack([space.encode(e['params']) for e in completed_evals])
    y = np.array([float(e['elo']) for e in completed_evals], dtype=float)
    alpha = np.array([max(float(e['elo_var']), 1.0) for e in completed_evals], dtype=float)

    # scikit-learn's normalize_y=True divides y by np.std(y) before adding alpha to the
    # kernel diagonal, so alpha must be scaled by 1 / std(y)^2 to stay in matching units.
    y_std = float(np.std(y))
    y_scale = y_std if y_std > 1e-6 else 1.0
    alpha_norm = alpha / (y_scale ** 2)

    gp = _build_gp(space.dim, alpha_norm, seed=seed)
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


def suggest_next_points(
    param_specs,
    completed_evals,
    pending_evals,
    n_needed,
    n_initial_points=10,
    acq_function='PVRS',
    seed=0,
):
    """Suggest up to n_needed new candidate parameter dicts using Sobol + GP/Kriging Believer."""
    if n_needed <= 0:
        return []

    space = ParameterSpace(param_specs)
    total_existing = len(completed_evals) + len(pending_evals)
    suggestions = []

    # 1. Initial exploration phase (default point first, then Sobol)
    if len(completed_evals) < max(n_initial_points, 3):
        existing_keys = {
            tuple((s['name'], e['params'].get(s['name'])) for s in param_specs)
            for e in (completed_evals + pending_evals)
        }
        if total_existing == 0:
            default_pt = space.default_point()
            if default_pt is not None:
                suggestions.append(default_pt)
                existing_keys.add(tuple((s['name'], default_pt[s['name']]) for s in param_specs))

        rem = n_needed - len(suggestions)
        if rem > 0:
            sobol_pts = space.sobol_samples(rem + 4, seed=seed, skip=total_existing)
            for pt in sobol_pts:
                if len(suggestions) >= n_needed:
                    break
                key = tuple((s['name'], pt[s['name']]) for s in param_specs)
                if key not in existing_keys:
                    suggestions.append(pt)
                    existing_keys.add(key)
            # Fallback if duplicates occurred in tiny discrete spaces
            while len(suggestions) < n_needed:
                suggestions.append(sobol_pts[len(suggestions) % len(sobol_pts)])
        return suggestions

    # 2. Bayesian Optimization phase with Kriging Believer for parallel pending points
    rng = np.random.default_rng(int(seed) + len(completed_evals) * 1009 + len(pending_evals) * 17)
    gp, X_obs, y_obs, alpha_obs = fit_gp(space, completed_evals, seed=seed)
    median_var = float(np.median(alpha_obs))

    # Build working fantasized dataset including all ASSIGNED / already-QUEUED evaluations
    fant_evals = list(completed_evals)
    if pending_evals:
        X_pend = np.vstack([space.encode(e['params']) for e in pending_evals])
        mu_pend = gp.predict(X_pend)
        for e, m in zip(pending_evals, mu_pend):
            fant_evals.append({'params': e['params'], 'elo': float(m), 'elo_var': median_var})
        gp, X_obs, y_obs, alpha_obs = fit_gp(space, fant_evals, seed=seed)

    for _ in range(n_needed):
        vec = _acquire_next_vector(space, gp, X_obs, acq_function, rng, median_var)
        pt = space.decode(vec)
        suggestions.append(pt)

        if len(suggestions) < n_needed:
            pred_mu = float(gp.predict(np.atleast_2d(vec))[0])
            fant_evals.append({'params': pt, 'elo': pred_mu, 'elo_var': median_var})
            gp, X_obs, y_obs, alpha_obs = fit_gp(space, fant_evals, seed=seed)

    return suggestions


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
