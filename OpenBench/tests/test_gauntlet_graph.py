import json
import re

from django.contrib.auth.models import User
from django.test import Client as DjangoClient
from django.test import TestCase

from OpenBench.elo_graph import (
    MAX_ELO_HISTORY_POINTS,
    get_elo_graph_data,
    get_gauntlet_elo_graph_data,
    record_elo_point,
)
from OpenBench.gauntlet.stats import empty_joint_5x5
from OpenBench.gauntlet.workloads import record_gauntlet_result
from OpenBench.models import (
    Book,
    EloHistory,
    Engine,
    EngineConfig,
    GauntletEntry,
    GauntletRun,
    Profile,
    Test,
)


def _make_joint(diag_dd=4, cand_better=2, base_better=1):
    """Build a small 5x5 joint pair-score matrix with controlled pair counts."""
    mat = empty_joint_5x5()
    mat[2][2] = diag_dd       # both DD/WL
    mat[3][2] = cand_better   # cand DW, base DD
    mat[2][3] = base_better   # cand DD, base DW
    return mat


class GauntletEloGraphTests(TestCase):

    def setUp(self):
        self.user = User.objects.create_user(username='graphtester', password='secret')
        self.profile = Profile.objects.create(
            user=self.user, approver=True, enabled=True, engine='Lc0'
        )
        EngineConfig.objects.get_or_create(
            name='Lc0',
            defaults={
                'private': False,
                'nps': 10000,
                'source': 'https://github.com/LeelaChessZero/lc0',
                'enabled': True,
                'build_path': 'src',
                'build_compilers': 'g++',
                'build_cpuflags': 'POPCNT',
                'build_systems': 'Linux',
            },
        )
        Book.objects.get_or_create(
            name='UHO_Lichess_4852_v1.epd',
            defaults={
                'source': 'https://raw.githubusercontent.com/AndyGrant/OpenBench/master/Books/UHO_Lichess_4852_v1.epd',
                'sha': '0' * 64,
                'enabled': True,
            },
        )
        self.client = DjangoClient()
        self.client.login(username='graphtester', password='secret')

    def _create_gauntlet_test(self, stopping_mode=GauntletRun.StoppingMode.SPRT):
        dev_eng = Engine.objects.create(
            name='master', source='https://github.com/LeelaChessZero/lc0', sha='1' * 40, bench=1
        )
        base_eng = Engine.objects.create(
            name='opp', source='https://github.com/LeelaChessZero/lc0', sha='2' * 40, bench=1
        )
        test = Test.objects.create(
            author='graphtester',
            dev=dev_eng,
            base=base_eng,
            dev_engine='Lc0',
            base_engine='Lc0',
            dev_repo='https://github.com/LeelaChessZero/lc0',
            base_repo='https://github.com/LeelaChessZero/lc0',
            dev_options='Threads=1 Hash=16',
            base_options='Threads=1 Hash=16',
            dev_time_control='10.0+0.1',
            base_time_control='10.0+0.1',
            book_name='UHO_Lichess_4852_v1.epd',
            test_mode='GAUNTLET',
            approved=True,
            workload_size=8,
            priority=0,
            throughput=1000,
        )
        run = GauntletRun.objects.create(
            test=test,
            stopping_mode=stopping_mode,
            elo0=-2.0,
            elo1=4.0,
            alpha=0.05,
            beta=0.05,
            max_pairs=1000,
        )
        baseline = GauntletEntry.objects.create(
            gauntlet_run=run,
            index=0,
            name='Baseline-Master',
            is_baseline=True,
            engine=dev_eng,
            engine_name='Lc0',
            repo=test.dev_repo,
            options=test.dev_options,
            time_control=test.dev_time_control,
            status=GauntletEntry.Status.ACTIVE,
            joint_counts=[],
        )
        cand1 = GauntletEntry.objects.create(
            gauntlet_run=run,
            index=1,
            name='Cand-Alpha',
            is_baseline=False,
            engine=dev_eng,
            engine_name='Lc0',
            repo=test.dev_repo,
            options=test.dev_options,
            time_control=test.dev_time_control,
            status=GauntletEntry.Status.ACTIVE,
            joint_counts=empty_joint_5x5(),
        )
        cand2 = GauntletEntry.objects.create(
            gauntlet_run=run,
            index=2,
            name='Cand-Beta',
            is_baseline=False,
            engine=dev_eng,
            engine_name='Lc0',
            repo=test.dev_repo,
            options=test.dev_options,
            time_control=test.dev_time_control,
            status=GauntletEntry.Status.ACTIVE,
            joint_counts=empty_joint_5x5(),
        )
        return test, run, baseline, cand1, cand2

    def test_record_elo_point_accumulates_deduplicates_and_thins(self):
        test, _run, baseline, cand1, cand2 = self._create_gauntlet_test()

        # Batch 1 via record_gauntlet_result (7 pairs each)
        batch1 = {
            'baseline': {
                'id': baseline.id,
                'trinomial': [2, 10, 2],
                'pentanomial': [0, 1, 5, 1, 0],
            },
            'candidates': [
                {
                    'id': cand1.id,
                    'trinomial': [1, 10, 3],
                    'pentanomial': [0, 0, 5, 2, 0],
                    'joint_5x5': _make_joint(diag_dd=4, cand_better=2, base_better=1),
                },
                {
                    'id': cand2.id,
                    'trinomial': [3, 10, 1],
                    'pentanomial': [0, 2, 5, 0, 0],
                    'joint_5x5': _make_joint(diag_dd=4, cand_better=1, base_better=2),
                },
            ],
        }
        record_gauntlet_result(test, batch1)

        history = EloHistory.objects.get(test=test)
        self.assertIsInstance(history.points, dict)
        arms = history.points['arms']
        self.assertEqual(len(arms[str(cand1.id)]), 1)
        self.assertEqual(len(arms[str(cand2.id)]), 1)
        self.assertEqual(arms[str(cand1.id)][0][0], 7)
        self.assertEqual(arms[str(cand2.id)][0][0], 7)
        self.assertNotIn(str(baseline.id), arms)

        # Calling record_elo_point again with identical pair counts deduplicates
        record_elo_point(test)
        history.refresh_from_db()
        self.assertEqual(len(history.points['arms'][str(cand1.id)]), 1)
        self.assertEqual(len(history.points['arms'][str(cand2.id)]), 1)

        # Batch 2 adds 7 more pairs -> 14 pairs
        record_gauntlet_result(test, batch1)
        history.refresh_from_db()
        c1_pts = history.points['arms'][str(cand1.id)]
        c2_pts = history.points['arms'][str(cand2.id)]
        self.assertEqual([p[0] for p in c1_pts], [7, 14])
        self.assertEqual([p[0] for p in c2_pts], [7, 14])
        # Verify [pairs, lower, delta_elo, upper] ordering
        for p in c1_pts + c2_pts:
            self.assertEqual(len(p), 4)
            self.assertLessEqual(p[1], p[2])
            self.assertLessEqual(p[2], p[3])

        # Seed MAX_ELO_HISTORY_POINTS entries and append one more -> thinning caps length
        history.points = {
            'arms': {
                str(cand1.id): [[i * 2, -10.0, 0.0, 10.0] for i in range(1, MAX_ELO_HISTORY_POINTS + 1)],
                str(cand2.id): c2_pts,
            }
        }
        history.save(update_fields=['points'])

        cand1.joint_counts = _make_joint(diag_dd=900, cand_better=50, base_better=30)
        cand1.save(update_fields=['joint_counts'])
        record_elo_point(test)

        history.refresh_from_db()
        thinned = history.points['arms'][str(cand1.id)]
        self.assertEqual(len(thinned), MAX_ELO_HISTORY_POINTS)
        self.assertEqual(thinned[0][0], 2)
        self.assertEqual(thinned[-1][0], 980)

    def test_get_gauntlet_elo_graph_data_fallback_without_history(self):
        test, _run, _baseline, cand1, cand2 = self._create_gauntlet_test(
            stopping_mode=GauntletRun.StoppingMode.FIXED
        )
        # Simulate an already-running gauntlet with joint counts in DB but no EloHistory row
        cand1.joint_counts = _make_joint(diag_dd=10, cand_better=5, base_better=2)
        cand1.save(update_fields=['joint_counts'])
        # cand2 has < 2 pairs -> should have empty points
        mat_small = empty_joint_5x5()
        mat_small[2][2] = 1
        cand2.joint_counts = mat_small
        cand2.save(update_fields=['joint_counts'])

        self.assertFalse(EloHistory.objects.filter(test=test).exists())

        payload = get_gauntlet_elo_graph_data(test)
        self.assertEqual(payload['test_mode'], 'GAUNTLET')
        self.assertEqual(payload['stopping_mode'], 'FIXED')
        self.assertIsNone(payload['elolower'])
        self.assertIsNone(payload['eloupper'])
        self.assertFalse(payload['finished'])
        self.assertEqual(len(payload['arms']), 2)

        arm1, arm2 = payload['arms']
        self.assertEqual(arm1['id'], cand1.id)
        self.assertEqual(arm1['name'], 'Cand-Alpha')
        self.assertEqual(len(arm1['points']), 1)
        self.assertEqual(arm1['points'][0][0], 17)
        self.assertGreater(arm1['points'][0][2], 0.0)

        self.assertEqual(arm2['id'], cand2.id)
        self.assertEqual(arm2['points'], [])

        # get_elo_graph_data delegates to get_gauntlet_elo_graph_data for GAUNTLET
        self.assertEqual(get_elo_graph_data(test), payload)

    def test_gauntlet_view_embeds_elo_graph_json(self):
        test, _run, baseline, cand1, cand2 = self._create_gauntlet_test(
            stopping_mode=GauntletRun.StoppingMode.SPRT
        )
        record_gauntlet_result(
            test,
            {
                'baseline': {
                    'id': baseline.id,
                    'trinomial': [2, 10, 2],
                    'pentanomial': [0, 1, 5, 1, 0],
                },
                'candidates': [
                    {
                        'id': cand1.id,
                        'trinomial': [1, 10, 3],
                        'pentanomial': [0, 0, 5, 2, 0],
                        'joint_5x5': _make_joint(diag_dd=4, cand_better=2, base_better=1),
                    },
                    {
                        'id': cand2.id,
                        'trinomial': [3, 10, 1],
                        'pentanomial': [0, 2, 5, 0, 0],
                        'joint_5x5': _make_joint(diag_dd=4, cand_better=1, base_better=2),
                    },
                ],
            },
        )

        resp = self.client.get('/gauntlet/%d/' % test.id)
        self.assertEqual(resp.status_code, 200)
        body = resp.content.decode('utf-8')

        self.assertNotIn('id="gauntlet-elo-graph"', body)
        self.assertIn('id="gauntlet-arm-graph-%d"' % cand1.id, body)
        self.assertIn('id="gauntlet-arm-graph-%d"' % cand2.id, body)
        self.assertIn('id="gauntlet-elo-graph-data"', body)
        self.assertIn('render_gauntlet_arm_elo_graph', body)

        match = re.search(
            r'<script id="gauntlet-elo-graph-data" type="application/json">(.*?)</script>',
            body,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        embedded = json.loads(match.group(1))
        self.assertEqual(embedded['test_mode'], 'GAUNTLET')
        self.assertEqual(embedded['stopping_mode'], 'SPRT')
        self.assertEqual(embedded['elolower'], -2.0)
        self.assertEqual(embedded['eloupper'], 4.0)
        self.assertEqual([a['name'] for a in embedded['arms']], ['Cand-Alpha', 'Cand-Beta'])
        self.assertEqual(len(embedded['arms'][0]['points']), 1)
        self.assertEqual(len(embedded['arms'][1]['points']), 1)
