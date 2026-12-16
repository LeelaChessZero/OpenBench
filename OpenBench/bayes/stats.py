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
