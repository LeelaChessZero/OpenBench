import math

from django.test import SimpleTestCase

from OpenBench.gauntlet.stats import (
    add_joint_5x5,
    empty_joint_5x5,
    joint_5x5_to_diff_9,
    paired_diff_elo_stats,
    paired_gauntlet_llr,
    sprt_bounds,
)
from OpenBench.stats import logistic_elo


def _outer_5x5(m_cand, m_base):
    """Build an independent (zero-correlation) 5x5 integer matrix from two 5-vectors."""
    return [[int(m_cand[i] * m_base[j]) for j in range(5)] for i in range(5)]


class GauntletStatsMatrixTests(SimpleTestCase):

    def test_empty_joint_5x5_is_fresh_zero_matrix(self):
        m = empty_joint_5x5()
        self.assertEqual(len(m), 5)
        self.assertTrue(all(row == [0, 0, 0, 0, 0] for row in m))
        # Mutating one row must not alias other rows
        m[0][0] = 7
        self.assertEqual(m[1][0], 0)

    def test_add_joint_5x5_basic_and_empty_inputs(self):
        a = empty_joint_5x5()
        b = empty_joint_5x5()
        a[0][4] = 3
        a[2][2] = 5
        b[2][2] = 4
        b[4][1] = 2

        total = add_joint_5x5(a, b)
        self.assertEqual(total[0][4], 3)
        self.assertEqual(total[2][2], 9)
        self.assertEqual(total[4][1], 2)
        self.assertEqual(sum(sum(r) for r in total), 14)

        # None / empty handling
        self.assertEqual(add_joint_5x5(None, a), a)
        self.assertEqual(add_joint_5x5(a, None), a)
        self.assertEqual(add_joint_5x5([], b), b)
        self.assertEqual(add_joint_5x5(None, []), empty_joint_5x5())

        # Inputs are not mutated
        self.assertEqual(a[2][2], 5)
        self.assertEqual(b[2][2], 4)

    def test_joint_5x5_to_diff_9_mapping(self):
        m = empty_joint_5x5()
        m[0][4] = 2   # D = -1.0  -> idx 0
        m[1][4] = 3   # D = -0.75 -> idx 1
        m[0][2] = 5   # D = -0.5  -> idx 2
        m[1][2] = 7   # D = -0.25 -> idx 3
        m[2][2] = 11  # D =  0.0  -> idx 4
        m[3][3] = 13  # D =  0.0  -> idx 4
        m[3][2] = 17  # D = +0.25 -> idx 5
        m[4][2] = 19  # D = +0.5  -> idx 6
        m[4][1] = 23  # D = +0.75 -> idx 7
        m[4][0] = 29  # D = +1.0  -> idx 8

        diff_9 = joint_5x5_to_diff_9(m)
        self.assertEqual(diff_9, [2, 3, 5, 7, 24, 17, 19, 23, 29])
        self.assertEqual(sum(diff_9), sum(sum(r) for r in m))
        self.assertEqual(joint_5x5_to_diff_9(None), [0] * 9)
        self.assertEqual(joint_5x5_to_diff_9([]), [0] * 9)

    def test_sprt_bounds(self):
        lower, upper = sprt_bounds(0.05, 0.05)
        self.assertAlmostEqual(lower, math.log(0.05 / 0.95), places=12)
        self.assertAlmostEqual(upper, math.log(0.95 / 0.05), places=12)
        self.assertAlmostEqual(lower, -upper, places=12)

        lower2, upper2 = sprt_bounds(0.01, 0.10)
        self.assertAlmostEqual(lower2, math.log(0.10 / 0.99), places=12)
        self.assertAlmostEqual(upper2, math.log(0.90 / 0.01), places=12)
        self.assertLess(lower2, 0.0)
        self.assertGreater(upper2, 0.0)


class PairedDiffEloStatsTests(SimpleTestCase):

    def test_empty_and_single_pair(self):
        empty_stats = paired_diff_elo_stats(empty_joint_5x5())
        self.assertEqual(empty_stats, {
            'pairs': 0,
            'delta_elo': 0.0,
            'delta_ci95': 0.0,
            'cand_elo': 0.0,
            'base_elo': 0.0,
            'rho': None,
            'diff_9': [0] * 9,
        })

        single = empty_joint_5x5()
        single[3][2] = 1  # S_cand = 0.75, S_base = 0.50
        st = paired_diff_elo_stats(single)
        self.assertEqual(st['pairs'], 1)
        self.assertAlmostEqual(st['cand_elo'], logistic_elo(0.75), places=10)
        self.assertAlmostEqual(st['base_elo'], logistic_elo(0.50), places=10)
        self.assertAlmostEqual(st['delta_elo'], logistic_elo(0.75) - logistic_elo(0.50), places=10)
        self.assertEqual(st['delta_ci95'], 0.0)
        self.assertIsNone(st['rho'])
        self.assertEqual(st['diff_9'], [0, 0, 0, 0, 0, 1, 0, 0, 0])

    def test_perfect_positive_correlation_zero_diff_variance(self):
        # Strictly diagonal matrix: S_cand == S_base on every opening pair
        diag = [
            [10, 0, 0, 0, 0],
            [0, 20, 0, 0, 0],
            [0, 0, 40, 0, 0],
            [0, 0, 0, 20, 0],
            [0, 0, 0, 0, 10],
        ]
        st = paired_diff_elo_stats(diag)
        self.assertEqual(st['pairs'], 100)
        self.assertAlmostEqual(st['delta_elo'], 0.0, places=10)
        self.assertAlmostEqual(st['delta_ci95'], 0.0, places=10)
        self.assertAlmostEqual(st['rho'], 1.0, places=10)

    def test_transpose_antisymmetry(self):
        joint = [
            [2, 1, 3, 0, 1],
            [1, 6, 4, 2, 0],
            [0, 4, 15, 6, 2],
            [1, 2, 7, 10, 4],
            [0, 1, 2, 5, 8],
        ]
        joint_t = [[joint[j][i] for j in range(5)] for i in range(5)]

        s1 = paired_diff_elo_stats(joint)
        s2 = paired_diff_elo_stats(joint_t)

        self.assertEqual(s1['pairs'], s2['pairs'])
        self.assertAlmostEqual(s1['cand_elo'], s2['base_elo'], places=10)
        self.assertAlmostEqual(s1['base_elo'], s2['cand_elo'], places=10)
        self.assertAlmostEqual(s1['delta_elo'], -s2['delta_elo'], places=10)
        self.assertAlmostEqual(s1['delta_ci95'], s2['delta_ci95'], places=10)
        self.assertAlmostEqual(s1['rho'], s2['rho'], places=10)
        self.assertEqual(s1['diff_9'], list(reversed(s2['diff_9'])))

    def test_zero_correlation_independent_product(self):
        m_cand = [1, 3, 8, 5, 3]
        m_base = [2, 4, 8, 4, 2]
        joint = _outer_5x5(m_cand, m_base)
        st = paired_diff_elo_stats(joint)
        self.assertEqual(st['pairs'], sum(m_cand) * sum(m_base))
        self.assertAlmostEqual(st['rho'], 0.0, places=10)
        self.assertGreater(st['delta_elo'], 0.0)
        self.assertGreater(st['delta_ci95'], 0.0)

    def test_higher_correlation_reduces_delta_ci95_with_same_marginals(self):
        # Construct two matrices with IDENTICAL marginals (row sums and col sums),
        # one independent (rho = 0) and one strongly positively correlated (rho > 0).
        # Marginals: cand = [10, 20, 40, 25, 15] (sum 110), base = [15, 25, 40, 20, 10] (sum 110)
        # Scale by 110 for exact integer outer product.
        m_cand = [10, 20, 40, 25, 15]
        m_base = [15, 25, 40, 20, 10]
        indep = _outer_5x5(m_cand, m_base)  # N = 12100, rho = 0

        # Strongly correlated matrix with the exact same row sums (110 * m_cand)
        # and col sums (110 * m_base): greedily put mass on the diagonal, then shift
        # the 5*110=550 surplus from (3,4) to (0,1).
        corr = empty_joint_5x5()
        corr[0][0] = 10 * 110
        corr[1][1] = 20 * 110
        corr[2][2] = 40 * 110
        corr[3][3] = 20 * 110
        corr[4][4] = 10 * 110
        # Remaining row sums: row 3 needs 5*110, row 4 needs 5*110
        # Remaining col sums: col 0 needs 5*110, col 1 needs 5*110
        corr[3][1] = 5 * 110
        corr[4][0] = 5 * 110

        # Verify identical marginals
        self.assertEqual([sum(r) for r in indep], [sum(r) for r in corr])
        self.assertEqual(
            [sum(indep[i][j] for i in range(5)) for j in range(5)],
            [sum(corr[i][j] for i in range(5)) for j in range(5)],
        )

        st_indep = paired_diff_elo_stats(indep)
        st_corr = paired_diff_elo_stats(corr)

        self.assertAlmostEqual(st_indep['delta_elo'], st_corr['delta_elo'], places=10)
        self.assertAlmostEqual(st_indep['cand_elo'], st_corr['cand_elo'], places=10)
        self.assertAlmostEqual(st_indep['base_elo'], st_corr['base_elo'], places=10)
        self.assertAlmostEqual(st_indep['rho'], 0.0, places=10)
        self.assertGreater(st_corr['rho'], 0.5)
        self.assertLess(st_corr['delta_ci95'], st_indep['delta_ci95'])


class PairedGauntletLLRTests(SimpleTestCase):

    def test_edge_cases_return_zero(self):
        self.assertEqual(paired_gauntlet_llr(empty_joint_5x5(), 0.0, 5.0), 0.0)

        single = empty_joint_5x5()
        single[3][2] = 1
        self.assertEqual(paired_gauntlet_llr(single, 0.0, 5.0), 0.0)

        mat = [
            [1, 2, 3, 2, 1],
            [2, 5, 6, 4, 2],
            [1, 4, 10, 6, 2],
            [1, 3, 6, 8, 3],
            [0, 1, 3, 4, 5],
        ]
        self.assertEqual(paired_gauntlet_llr(mat, 2.0, 2.0), 0.0)

    def test_positive_delta_elo_yields_positive_llr_growing_linearly_with_n(self):
        # Candidate clearly stronger than baseline (~+25 Elo)
        base_mat = [
            [10, 4, 1, 0, 0],
            [8, 25, 8, 2, 0],
            [3, 18, 60, 12, 2],
            [1, 6, 24, 35, 6],
            [0, 2, 6, 15, 20],
        ]
        st = paired_diff_elo_stats(base_mat)
        self.assertGreater(st['delta_elo'], 10.0)

        elo0, elo1 = 0.0, 5.0
        llr_1x = paired_gauntlet_llr(base_mat, elo0, elo1)
        mat_2x = [[2 * x for x in row] for row in base_mat]
        mat_5x = [[5 * x for x in row] for row in base_mat]
        llr_2x = paired_gauntlet_llr(mat_2x, elo0, elo1)
        llr_5x = paired_gauntlet_llr(mat_5x, elo0, elo1)

        self.assertGreater(llr_1x, 0.0)
        self.assertGreater(llr_2x, llr_1x)
        self.assertGreater(llr_5x, llr_2x)
        # Asymptotically linear in N (exact up to the 1e-3 regularization floor)
        self.assertAlmostEqual(llr_2x / llr_1x, 2.0, delta=0.05)
        self.assertAlmostEqual(llr_5x / llr_1x, 5.0, delta=0.05)

    def test_negative_and_null_delta_elo_yields_negative_llr(self):
        # Equal strength (delta_elo = 0) tested against (elo0=0, elo1=10) -> midpoint is +5 > 0 -> negative LLR
        equal_mat = [
            [10, 5, 2, 0, 0],
            [5, 30, 10, 3, 0],
            [2, 10, 80, 10, 2],
            [0, 3, 10, 30, 5],
            [0, 0, 2, 5, 10],
        ]
        llr_null = paired_gauntlet_llr(equal_mat, 0.0, 10.0)
        self.assertLess(llr_null, 0.0)

        # Clearly weaker candidate (delta_elo < 0) tested against (elo0=0, elo1=5) -> negative LLR
        weaker_mat = [
            [15, 12, 5, 2, 0],
            [4, 30, 20, 6, 1],
            [1, 10, 60, 18, 4],
            [0, 2, 8, 25, 10],
            [0, 0, 1, 5, 10],
        ]
        self.assertLess(paired_diff_elo_stats(weaker_mat)['delta_elo'], -5.0)
        llr_neg = paired_gauntlet_llr(weaker_mat, 0.0, 5.0)
        self.assertLess(llr_neg, 0.0)

    def test_higher_positive_correlation_yields_larger_abs_llr_and_smaller_ci(self):
        # Two matrices with the EXACT same marginals:
        # s_cand > s_base (positive delta_elo > (elo0 + elo1)/2)
        # Matrix A: independent (rho = 0)
        # Matrix B: strongly correlated (mass concentrated near diagonal)
        m_cand = [10, 20, 40, 25, 15]
        m_base = [12, 22, 42, 22, 12]
        indep = _outer_5x5(m_cand, m_base)  # N = 12100, rho = 0

        # Build correlated matrix with identical marginals (row sums = 110*m_cand, col sums = 110*m_base)
        # Put min(m_cand[i], m_base[i]) * 110 on the diagonal:
        # diag = [10, 20, 40, 22, 12] * 110
        # Remaining row surplus: row 3 has +3*110, row 4 has +3*110
        # Remaining col surplus: col 0 has +2*110, col 1 has +2*110, col 2 has +2*110
        # Place surplus close to the diagonal to keep positive correlation high:
        corr = empty_joint_5x5()
        corr[0][0] = 10 * 110
        corr[1][1] = 20 * 110
        corr[2][2] = 40 * 110
        corr[3][3] = 22 * 110
        corr[4][4] = 12 * 110
        corr[3][2] = 2 * 110
        corr[3][1] = 1 * 110
        corr[4][1] = 1 * 110
        corr[4][0] = 2 * 110

        self.assertEqual([sum(r) for r in indep], [sum(r) for r in corr])
        self.assertEqual(
            [sum(indep[i][j] for i in range(5)) for j in range(5)],
            [sum(corr[i][j] for i in range(5)) for j in range(5)],
        )

        st_indep = paired_diff_elo_stats(indep)
        st_corr = paired_diff_elo_stats(corr)

        # Positive delta_elo case: delta_elo ~ +17 Elo, test H0=0 vs H1=5
        self.assertGreater(st_indep['delta_elo'], 10.0)
        self.assertAlmostEqual(st_indep['delta_elo'], st_corr['delta_elo'], places=10)
        self.assertGreater(st_corr['rho'], 0.7)
        self.assertLess(st_corr['delta_ci95'], st_indep['delta_ci95'])

        llr_indep_pos = paired_gauntlet_llr(indep, 0.0, 5.0)
        llr_corr_pos = paired_gauntlet_llr(corr, 0.0, 5.0)
        self.assertGreater(llr_indep_pos, 0.0)
        self.assertGreater(llr_corr_pos, llr_indep_pos)

        # Negative LLR case: same delta_elo ~ +17 Elo, test H0=30 vs H1=40 (midpoint 35 > 17)
        llr_indep_neg = paired_gauntlet_llr(indep, 30.0, 40.0)
        llr_corr_neg = paired_gauntlet_llr(corr, 30.0, 40.0)
        self.assertLess(llr_indep_neg, 0.0)
        self.assertLess(llr_corr_neg, 0.0)
        self.assertGreater(abs(llr_corr_neg), abs(llr_indep_neg))

    def test_swapping_elo0_and_elo1_negates_llr(self):
        mat = [
            [5, 3, 1, 0, 0],
            [4, 20, 8, 2, 0],
            [2, 12, 50, 15, 2],
            [0, 4, 18, 30, 6],
            [0, 1, 4, 10, 18],
        ]
        llr_fwd = paired_gauntlet_llr(mat, -2.0, 6.0)
        llr_rev = paired_gauntlet_llr(mat, 6.0, -2.0)
        self.assertAlmostEqual(llr_fwd, -llr_rev, places=10)

    def test_extreme_baseline_scores_remain_finite(self):
        # Baseline near 0.0 (all losses) or near 1.0 (all wins)
        near_zero = empty_joint_5x5()
        near_zero[0][0] = 50
        near_zero[1][0] = 10
        llr_low = paired_gauntlet_llr(near_zero, 0.0, 5.0)
        self.assertTrue(math.isfinite(llr_low))
        self.assertGreater(llr_low, 0.0)

        near_one = empty_joint_5x5()
        near_one[4][4] = 50
        near_one[3][4] = 10
        llr_high = paired_gauntlet_llr(near_one, 0.0, 5.0)
        self.assertTrue(math.isfinite(llr_high))
        self.assertLess(llr_high, 0.0)
