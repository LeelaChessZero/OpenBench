import math
import numpy as np


def reconstruct_hexanomial(losses, draws, wins, LL, LD, DD_plus_WL, DW, WW):
    """Reconstruct exact hexanomial (LL, LD, DD, WL, DW, WW) from client trinomial + pentanomial.

    Client/worker.py updates trinomial and pentanomial atomically per completed game pair, so:
        draws  = LD + 2 * DD + DW
        wins   = WL + DW + 2 * WW
        losses = 2 * LL + LD + WL
    """
    rem_draws = draws - LD - DW
    if rem_draws >= 0 and rem_draws % 2 == 0:
        DD = rem_draws // 2
        WL = DD_plus_WL - DD
        if DD >= 0 and WL >= 0:
            # Cross-check against wins and losses
            if (WL + DW + 2 * WW == wins) and (2 * LL + LD + WL == losses):
                return (LL, LD, DD, WL, DW, WW)

    # Graceful clamped fallback if counts ever have slight inconsistency
    DD = max(0, min(DD_plus_WL, round(rem_draws / 2)))
    WL = max(0, DD_plus_WL - DD)
    return (LL, LD, DD, WL, DW, WW)


def score_to_elo(score):
    """Convert expected score in (0, 1) to logistic Elo difference."""
    s = min(max(float(score), 1e-6), 1.0 - 1e-6)
    return -400.0 * math.log10(1.0 / s - 1.0)


def bayesian_elo_and_variance(counts, model='HEXANOMIAL', prior_strength=1.0):
    """Compute Bayesian posterior mean Elo and variance using a Dirichlet prior.

    Matches the Bayesian-pentanomial / hexanomial estimator in kiudee/chess-tuning-tools:
    - HEXANOMIAL counts: (LL, LD, DD, WL, DW, WW) with pair scores [0.0, 0.25, 0.5, 0.5, 0.75, 1.0]
    - PENTANOMIAL counts: (LL, LD, M, DW, WW) with pair scores [0.0, 0.25, 0.5, 0.75, 1.0]

    Returns (elo_mean, elo_var) where elo_var > 0 is the observation variance sigma^2
    passed to the heteroscedastic Gaussian Process.
    """
    if model == 'PENTANOMIAL' and len(counts) == 6:
        LL, LD, DD, WL, DW, WW = counts
        counts = (LL, LD, DD + WL, DW, WW)

    if len(counts) == 6:
        scores = np.array([0.0, 0.25, 0.5, 0.5, 0.75, 1.0], dtype=float)
        # Symmetric prior centered at 0.5 with slightly higher draw-draw weight
        prior = np.array([0.15, 0.20, 0.20, 0.10, 0.20, 0.15], dtype=float) * (prior_strength * 5.0)
    elif len(counts) == 5:
        scores = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=float)
        prior = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=float) * (prior_strength * 5.0)
    else:
        raise ValueError(f'Expected 5 or 6 outcome buckets, got {len(counts)}')

    c = np.asarray(counts, dtype=float)
    alpha = c + prior
    alpha0 = float(np.sum(alpha))
    p = alpha / alpha0

    # Mean score under Dirichlet posterior
    mu_s = float(np.dot(p, scores))

    # Exact variance of a linear combination s^T p where p ~ Dirichlet(alpha):
    # Var(s^T p) = (sum_i p_i * s_i^2 - (sum_i p_i * s_i)^2) / (alpha0 + 1)
    # Plus sampling variance of the finite batch mean: (sum_i p_i * (s_i - mu_s)^2) / N_eff
    within_var = float(np.dot(p, (scores - mu_s) ** 2))
    n_pairs = float(np.sum(c))
    # Posterior variance of the true expected score (Dirichlet) + finite-sample noise floor
    var_s = within_var / (alpha0 + 1.0)
    if n_pairs > 0:
        # Ensure variance reflects actual pair count when prior is small
        var_s = max(var_s, within_var / max(n_pairs + prior_strength * 5.0, 1.0))
    var_s = max(var_s, 1e-7)

    # Delta-method transform from score to Elo:
    # d(Elo)/d(s) = 400 / (ln(10) * s * (1 - s))
    mu_clamped = min(max(mu_s, 1e-4), 1.0 - 1e-4)
    elo_mean = score_to_elo(mu_clamped)
    deriv = 400.0 / (math.log(10.0) * mu_clamped * (1.0 - mu_clamped))
    elo_var = float((deriv ** 2) * var_s)

    # Guard against numerical extremes
    elo_var = min(max(elo_var, 1.0), 400.0 ** 2)
    return float(elo_mean), float(elo_var)


def paired_bayesian_elo_and_cov(joint_5x5, prior_strength=1.0):
    """Compute joint Bayesian posterior mean Elos and 2x2 covariance for a 4-game pair.

    joint_5x5: 5x5 nested list or numpy array of non-negative counts for (p0, p1)
               where p0, p1 in {0, 1, 2, 3, 4} correspond to pair scores
               [0.0, 0.25, 0.5, 0.75, 1.0].

    Uses a symmetric 25-cell Dirichlet prior whose marginals match the 1D pentanomial
    prior [0.15, 0.20, 0.30, 0.20, 0.15] * (prior_strength * 5.0), then applies the
    exact Dirichlet posterior mean/covariance and 2D delta-method Jacobian to Elo space.

    Returns (elo1, elo2, var1, var2, cov12) as Python floats, with variances clamped
    to [1.0, 400.0**2] and |cov12| <= 0.99 * sqrt(var1 * var2) for strict PD.
    """
    c = np.asarray(joint_5x5, dtype=float)
    if c.shape != (5, 5):
        raise ValueError(f'Expected 5x5 joint count matrix, got shape {c.shape}')
    if np.any(c < 0):
        raise ValueError('Joint count matrix must have non-negative entries')

    scores = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=float)
    p_1d = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=float)
    prior_total = float(prior_strength) * 5.0
    prior_2d = np.outer(p_1d, p_1d) * prior_total

    alpha = c + prior_2d
    alpha0 = float(np.sum(alpha))
    if alpha0 <= 0.0:
        raise ValueError('Total Dirichlet concentration alpha0 must be positive')
    p = alpha / alpha0

    s1 = scores[:, None]
    s2 = scores[None, :]
    mu_s1 = float(np.sum(p * s1))
    mu_s2 = float(np.sum(p * s2))

    d1 = s1 - mu_s1
    d2 = s2 - mu_s2
    w11 = float(np.sum(p * d1 * d1))
    w22 = float(np.sum(p * d2 * d2))
    w12 = float(np.sum(p * d1 * d2))

    # Exact Dirichlet posterior covariance scale + matching 1D finite-sample floor
    n_pairs = float(np.sum(c))
    scale = 1.0 / (alpha0 + 1.0)
    if n_pairs > 0.0:
        scale = max(scale, 1.0 / max(n_pairs + prior_total, 1.0))

    var_s1 = max(w11 * scale, 1e-7)
    var_s2 = max(w22 * scale, 1e-7)
    cov_s12 = w12 * scale

    # 2D delta-method Jacobian J = diag(dElo/ds1, dElo/ds2)
    mu1_clamped = min(max(mu_s1, 1e-4), 1.0 - 1e-4)
    mu2_clamped = min(max(mu_s2, 1e-4), 1.0 - 1e-4)
    elo1 = score_to_elo(mu1_clamped)
    elo2 = score_to_elo(mu2_clamped)

    deriv1 = 400.0 / (math.log(10.0) * mu1_clamped * (1.0 - mu1_clamped))
    deriv2 = 400.0 / (math.log(10.0) * mu2_clamped * (1.0 - mu2_clamped))

    var1 = min(max(float((deriv1 ** 2) * var_s1), 1.0), 400.0 ** 2)
    var2 = min(max(float((deriv2 ** 2) * var_s2), 1.0), 400.0 ** 2)
    cov12 = float(deriv1 * deriv2 * cov_s12)

    max_cov = 0.99 * math.sqrt(var1 * var2)
    cov12 = min(max(cov12, -max_cov), max_cov)

    return float(elo1), float(elo2), float(var1), float(var2), float(cov12)
