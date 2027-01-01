# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
#                                                                             #
#   OpenBench is a chess engine testing framework authored by Andrew Grant.   #
#   <https://github.com/AndyGrant/OpenBench>           <andrew@grantnet.us>   #
#                                                                             #
#   OpenBench is free software: you can redistribute it and/or modify         #
#   it under the terms of the GNU General Public License as published by      #
#   the Free Software Foundation, either version 3 of the License, or         #
#   (at your option) any later version.                                       #
#                                                                             #
#   OpenBench is distributed in the hope that it will be useful,              #
#   but WITHOUT ANY WARRANTY; without even the implied warranty of            #
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             #
#   GNU General Public License for more details.                              #
#                                                                             #
#   You should have received a copy of the GNU General Public License         #
#   along with this program.  If not, see <http://www.gnu.org/licenses/>.     #
#                                                                             #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

"""Statistical core for Multi-Candidate Paired Gauntlet (GAUNTLET)."""

import math
import scipy.stats

from OpenBench.stats import logistic_elo, secular

_PAIR_SCORES = (0.0, 0.25, 0.5, 0.75, 1.0)
_DIFF_VALUES = tuple((i - 4) / 4.0 for i in range(9))


def empty_joint_5x5() -> list[list[int]]:
    """Return a fresh 5x5 integer zero matrix."""
    return [[0] * 5 for _ in range(5)]


def _normalize_joint_5x5(joint_5x5) -> list[list[int]]:
    if joint_5x5 is None or len(joint_5x5) == 0:
        return empty_joint_5x5()
    if len(joint_5x5) != 5 or any(len(row) != 5 for row in joint_5x5):
        raise ValueError('joint_5x5 must be a 5x5 matrix')
    return [[int(joint_5x5[i][j]) for j in range(5)] for i in range(5)]


def add_joint_5x5(a, b) -> list[list[int]]:
    """Return the element-wise sum of two 5x5 integer matrices."""
    mat_a = _normalize_joint_5x5(a)
    mat_b = _normalize_joint_5x5(b)
    return [[mat_a[i][j] + mat_b[i][j] for j in range(5)] for i in range(5)]


def joint_5x5_to_diff_9(joint_5x5) -> list[int]:
    """Collapse a 5x5 joint pair-score matrix into 9-nomial difference counts.

    ``joint_5x5[p_cand][p_base]`` indexes pair scores ``[0.0, 0.25, 0.5, 0.75, 1.0]``.
    Output bucket ``idx = p_cand - p_base + 4`` corresponds to
    ``D = S_cand - S_base in [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]``.
    """
    mat = _normalize_joint_5x5(joint_5x5)
    diff_9 = [0] * 9
    for p_cand in range(5):
        row = mat[p_cand]
        for p_base in range(5):
            diff_9[p_cand - p_base + 4] += row[p_base]
    return diff_9


def sprt_bounds(alpha: float, beta: float) -> tuple[float, float]:
    """Return Wald SPRT lower and upper log-likelihood-ratio bounds."""
    return (
        math.log(beta / (1.0 - alpha)),
        math.log((1.0 - beta) / alpha),
    )


def paired_diff_elo_stats(joint_5x5) -> dict:
    """Compute paired Elo difference, delta-method 95% CI, and correlation from a 5x5 joint matrix."""
    mat = _normalize_joint_5x5(joint_5x5)
    diff_9 = joint_5x5_to_diff_9(mat)
    n = sum(diff_9)

    if n <= 0:
        return {
            'pairs': 0,
            'delta_elo': 0.0,
            'delta_ci95': 0.0,
            'cand_elo': 0.0,
            'base_elo': 0.0,
            'rho': None,
            'diff_9': diff_9,
        }

    sum_c = 0.0
    sum_b = 0.0
    for p_cand in range(5):
        sc = _PAIR_SCORES[p_cand]
        row = mat[p_cand]
        for p_base in range(5):
            cnt = row[p_base]
            if cnt:
                sum_c += cnt * sc
                sum_b += cnt * _PAIR_SCORES[p_base]

    s_cand = sum_c / n
    s_base = sum_b / n

    cand_elo = float(logistic_elo(s_cand))
    base_elo = float(logistic_elo(s_base))
    delta_elo = cand_elo - base_elo

    var_c = 0.0
    var_b = 0.0
    cov_cb = 0.0
    for p_cand in range(5):
        dc = _PAIR_SCORES[p_cand] - s_cand
        row = mat[p_cand]
        for p_base in range(5):
            cnt = row[p_base]
            if cnt:
                db = _PAIR_SCORES[p_base] - s_base
                var_c += cnt * dc * dc
                var_b += cnt * db * db
                cov_cb += cnt * dc * db

    var_c /= n
    var_b /= n
    cov_cb /= n

    if var_c > 0.0 and var_b > 0.0:
        rho = cov_cb / math.sqrt(var_c * var_b)
        rho = float(max(-1.0, min(1.0, rho)))
    else:
        rho = None

    s_c_clamped = min(max(s_cand, 1e-3), 1.0 - 1e-3)
    s_b_clamped = min(max(s_base, 1e-3), 1.0 - 1e-3)
    ln10 = math.log(10.0)
    d_c = 400.0 / (ln10 * s_c_clamped * (1.0 - s_c_clamped))
    d_b = 400.0 / (ln10 * s_b_clamped * (1.0 - s_b_clamped))

    var_delta_elo = (
        d_c * d_c * var_c
        + d_b * d_b * var_b
        - 2.0 * d_c * d_b * cov_cb
    ) / n
    var_delta_elo = max(0.0, var_delta_elo)

    if n >= 2:
        t_crit = float(scipy.stats.t.ppf(0.975, n - 1))
        delta_ci95 = float(t_crit * math.sqrt(var_delta_elo))
    else:
        delta_ci95 = 0.0

    return {
        'pairs': int(n),
        'delta_elo': float(delta_elo),
        'delta_ci95': float(delta_ci95),
        'cand_elo': float(cand_elo),
        'base_elo': float(base_elo),
        'rho': rho,
        'diff_9': diff_9,
    }


def _target_score_diff(base_elo: float, s_base: float, delta_elo: float) -> float:
    exp_arg = -(base_elo + delta_elo) / 400.0
    if exp_arg > 300.0:
        s_target = 0.0
    elif exp_arg < -300.0:
        s_target = 1.0
    else:
        s_target = 1.0 / (1.0 + math.pow(10.0, exp_arg))
    return max(-0.95, min(0.95, s_target - s_base))


def _empirical_likelihood_probs(p: list[float], mu: float) -> list[float] | None:
    pdf = [(ai - mu, pi) for ai, pi in zip(_DIFF_VALUES, p)]
    try:
        x = secular(pdf)
    except (ValueError, AssertionError, ZeroDivisionError):
        return None
    q = []
    for ai, pi in zip(_DIFF_VALUES, p):
        denom = 1.0 + x * (ai - mu)
        if denom <= 0.0:
            return None
        qi = pi / denom
        if qi <= 0.0 or not math.isfinite(qi):
            return None
        q.append(qi)
    return q


def paired_gauntlet_llr(joint_5x5, elo0: float, elo1: float) -> float:
    """Compute exact empirical-likelihood / GSPRT LLR on the 9-nomial score difference."""
    mat = _normalize_joint_5x5(joint_5x5)
    diff_9 = joint_5x5_to_diff_9(mat)
    n = sum(diff_9)

    if n < 2 or elo0 == elo1:
        return 0.0

    sum_b = 0.0
    for p_cand in range(5):
        row = mat[p_cand]
        for p_base in range(5):
            cnt = row[p_base]
            if cnt:
                sum_b += cnt * _PAIR_SCORES[p_base]

    s_base = min(max(sum_b / n, 0.02), 0.98)
    base_elo = -400.0 * math.log10(1.0 / s_base - 1.0)

    mu0 = _target_score_diff(base_elo, s_base, elo0)
    mu1 = _target_score_diff(base_elo, s_base, elo1)
    if mu0 == mu1:
        return 0.0

    c = [max(1e-3, float(x)) for x in diff_9]
    n_eff = sum(c)
    p = [x / n_eff for x in c]

    q0 = _empirical_likelihood_probs(p, mu0)
    q1 = _empirical_likelihood_probs(p, mu1)
    if q0 is None or q1 is None:
        return 0.0

    llr = sum(
        diff_9[i] * (math.log(q1[i]) - math.log(q0[i]))
        for i in range(9)
    )
    return float(llr) if math.isfinite(llr) else 0.0
