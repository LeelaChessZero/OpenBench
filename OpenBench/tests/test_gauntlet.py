import json
import math
import sys
import types
from unittest.mock import patch

from django.contrib.auth.models import User
from django.test import Client as DjangoClient
from django.test import TestCase

from OpenBench.gauntlet.workloads import (
    assign_gauntlet_workload,
    create_gauntlet,
    record_gauntlet_result,
)
from OpenBench.models import (
    Book,
    Engine,
    EngineConfig,
    GauntletEntry,
    GauntletRun,
    Machine,
    Network,
    Profile,
    Result,
    Test,
)
from OpenBench.templatetags.mytags import (
    shortStatBlock,
    shortStatBlockHTML,
    workload_url,
)
from OpenBench.workloads.get_workload import workload_to_dictionary


def _ensure_gauntlet_stats_module():
    """Use real OpenBench.gauntlet.stats if merged, else install a faithful stub."""
    try:
        import OpenBench.gauntlet.stats as real_stats
        return real_stats, False
    except ImportError:
        pass

    stub = types.ModuleType('OpenBench.gauntlet.stats')

    def empty_joint_5x5():
        return [[0] * 5 for _ in range(5)]

    def add_joint_5x5(a, b):
        if not a:
            a = empty_joint_5x5()
        return [[int(a[r][c]) + int(b[r][c]) for c in range(5)] for r in range(5)]

    def sprt_bounds(alpha, beta):
        return (math.log(beta / (1.0 - alpha)), math.log((1.0 - beta) / alpha))

    def paired_diff_elo_stats(joint_5x5):
        if not joint_5x5:
            joint_5x5 = empty_joint_5x5()
        scores = [0.0, 0.25, 0.5, 0.75, 1.0]
        pairs = sum(sum(row) for row in joint_5x5)
        diff_9 = [0] * 9
        for r in range(5):
            for c in range(5):
                diff_9[r - c + 4] += int(joint_5x5[r][c])
        if pairs == 0:
            return {
                'pairs': 0,
                'delta_elo': 0.0,
                'delta_ci95': 0.0,
                'cand_elo': 0.0,
                'base_elo': 0.0,
                'rho': 0.0,
                'diff_9': diff_9,
            }
        mean_c = sum(scores[r] * sum(joint_5x5[r]) for r in range(5)) / pairs
        mean_b = sum(scores[c] * sum(joint_5x5[r][c] for r in range(5)) for c in range(5)) / pairs
        mean_d = mean_c - mean_b
        var_c = sum(((scores[r] - mean_c) ** 2) * sum(joint_5x5[r]) for r in range(5)) / pairs
        var_b = sum(((scores[c] - mean_b) ** 2) * sum(joint_5x5[r][c] for r in range(5)) for c in range(5)) / pairs
        cov = sum(
            (scores[r] - mean_c) * (scores[c] - mean_b) * joint_5x5[r][c]
            for r in range(5)
            for c in range(5)
        ) / pairs
        rho = cov / math.sqrt(var_c * var_b) if (var_c > 0 and var_b > 0) else 0.0
        var_d = max(var_c + var_b - 2.0 * cov, 1e-9)
        se_d = math.sqrt(var_d / pairs)
        # Approximate logistic slope at 0.5: 400 / (ln(10) * 0.25) ~= 694.87
        scale = 400.0 / (math.log(10.0) * 0.25)
        return {
            'pairs': pairs,
            'delta_elo': mean_d * scale,
            'delta_ci95': 1.96 * se_d * scale,
            'cand_elo': (mean_c - 0.5) * scale,
            'base_elo': (mean_b - 0.5) * scale,
            'rho': rho,
            'diff_9': diff_9,
        }

    def paired_gauntlet_llr(joint_5x5, elo0, elo1):
        st = paired_diff_elo_stats(joint_5x5)
        pairs = st['pairs']
        if pairs < 2:
            return 0.0
        delta = st['delta_elo']
        se = max(st['delta_ci95'] / 1.96, 1e-3)
        var = se * se
        return 0.5 * (((delta - elo0) ** 2 - (delta - elo1) ** 2) / var)

    stub.empty_joint_5x5 = empty_joint_5x5
    stub.add_joint_5x5 = add_joint_5x5
    stub.sprt_bounds = sprt_bounds
    stub.paired_diff_elo_stats = paired_diff_elo_stats
    stub.paired_gauntlet_llr = paired_gauntlet_llr

    sys.modules['OpenBench.gauntlet.stats'] = stub
    return stub, True


class GauntletServerUITests(TestCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._stats_mod, cls._installed_stub = _ensure_gauntlet_stats_module()

    @classmethod
    def tearDownClass(cls):
        if cls._installed_stub:
            sys.modules.pop('OpenBench.gauntlet.stats', None)
        super().tearDownClass()

    def setUp(self):
        self.user = User.objects.create_user(username='tester', password='secret')
        self.profile = Profile.objects.create(
            user=self.user, approver=True, enabled=True, engine='Lc0'
        )
        self.engine_cfg, _ = EngineConfig.objects.get_or_create(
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
        self.book, _ = Book.objects.get_or_create(
            name='UHO_Lichess_4852_v1.epd',
            defaults={
                'source': 'https://raw.githubusercontent.com/AndyGrant/OpenBench/master/Books/UHO_Lichess_4852_v1.epd',
                'sha': '0' * 64,
                'enabled': True,
            },
        )
        self.net_base = Network.objects.create(
            sha256='AAAABBBB',
            name='net-baseline',
            engine='Lc0',
            author='tester',
            default=True,
        )
        self.net_cand = Network.objects.create(
            sha256='CCCCDDDD',
            name='net-cand-2',
            engine='Lc0',
            author='tester',
            default=False,
        )
        self.machine = Machine.objects.create(
            user=self.user,
            secret='secret-token',
            info={
                'concurrency': 2,
                'sockets': 1,
                'physical_cores': 4,
                'os_name': 'Linux',
                'supported': ['Lc0'],
                'syzygy_max': 0,
            },
        )
        self.client = DjangoClient()
        self.client.login(username='tester', password='secret')

    def _base_post_data(self, **overrides):
        data = {
            'dev_engine': 'Lc0',
            'dev_repo': 'https://github.com/LeelaChessZero/lc0',
            'baseline_name': 'Baseline-Master',
            'dev_branch': 'master',
            'dev_bench': '1',
            'dev_network': 'AAAABBBB',
            'dev_options': 'Threads=1 Hash=16',
            'dev_time_control': '10.0+0.1',
            'base_engine': 'Lc0',
            'base_repo': 'https://github.com/LeelaChessZero/lc0',
            'base_branch': 'opponent-ref',
            'base_bench': '1',
            'base_network': 'AAAABBBB',
            'base_options': 'Threads=1 Hash=16',
            'base_time_control': '10.0+0.1',
            'gauntlet_stopping_mode': 'SPRT',
            'gauntlet_bounds': '[0.00, 5.00]',
            'gauntlet_confidence': '[0.05, 0.05]',
            'gauntlet_max_pairs': '1000',
            'gauntlet_pairs_per_batch': '8',
            'book_name': 'UHO_Lichess_4852_v1.epd',
            'upload_pgns': 'FALSE',
            'priority': '0',
            'throughput': '1000',
            'syzygy_wdl': 'DISABLED',
            'info': 'Paired gauntlet test run',
            'isa_regex': '.',
            'uarch_regex': '.',
            'gpu_regex': '.',
            'syzygy_adj': 'OPTIONAL',
            'win_adj': 'movecount=5 score=300',
            'draw_adj': 'movenumber=32 movecount=6 score=8',
            'scale_method': 'BASE',
            'scale_nps': '10000',
            'cand_name[]': ['Cand-SameBranch', 'Cand-NewBranch'],
            'cand_branch[]': ['', 'feature-x'],
            'cand_network[]': ['', 'CCCCDDDD'],
            'cand_options[]': ['Threads=1 Hash=16 CPuct=2.0', ''],
            'cand_tc[]': ['', ''],
        }
        data.update(overrides)
        return data

    def test_create_gauntlet_get_sidebar_and_search_option(self):
        resp = self.client.get('/gauntlet/new/')
        self.assertEqual(resp.status_code, 200)
        body = resp.content.decode('utf-8')
        # Sidebar link
        self.assertIn('href="/gauntlet/new/"', body)
        self.assertIn('Create Gauntlet', body)
        # Dynamic candidate inputs & settings
        self.assertIn('cand_name[]', body)
        self.assertIn('gauntlet_stopping_mode', body)

        search_resp = self.client.get('/search/')
        self.assertEqual(search_resp.status_code, 200)
        self.assertIn('<option value="GAUNTLET"', search_resp.content.decode('utf-8'))

    def test_create_gauntlet_post_inheritance_and_github_cache(self):
        calls = []

        def fake_github(errors, request, field):
            branch = request.POST['%s_branch' % field]
            calls.append((field, branch))
            sha = ('1' * 40) if branch == 'master' else (('2' * 40) if branch == 'opponent-ref' else ('3' * 40))
            return (
                'https://api.github.com/repos/LeelaChessZero/lc0/zipball/' + sha,
                branch,
                sha,
                1,
                'commit msg for ' + branch,
            )

        with patch('OpenBench.workloads.verify_workload.collect_github_info', side_effect=fake_github):
            resp = self.client.post('/gauntlet/new/', data=self._base_post_data())

        self.assertEqual(resp.status_code, 302)
        self.assertEqual(Test.objects.filter(test_mode='GAUNTLET').count(), 1)

        test = Test.objects.get(test_mode='GAUNTLET')
        self.assertEqual(test.workload_size, 8)
        self.assertEqual(test.dev.name, 'master')
        self.assertEqual(test.base.name, 'opponent-ref')

        # GitHub API called once for baseline ('master'), once for opponent ('opponent-ref'),
        # once for Cand-NewBranch ('feature-x'), and CACHED for Cand-SameBranch ('master')!
        self.assertEqual(len(calls), 3)
        self.assertEqual([b for _, b in calls], ['master', 'opponent-ref', 'feature-x'])

        run = test.gauntlet_run
        self.assertEqual(run.stopping_mode, GauntletRun.StoppingMode.SPRT)
        self.assertEqual(run.elo0, 0.0)
        self.assertEqual(run.elo1, 5.0)
        self.assertEqual(run.max_pairs, 1000)

        entries = list(run.entries.order_by('index'))
        self.assertEqual(len(entries), 3)

        # Baseline B at index 0
        self.assertTrue(entries[0].is_baseline)
        self.assertEqual(entries[0].index, 0)
        self.assertEqual(entries[0].name, 'Baseline-Master')
        self.assertEqual(entries[0].network, 'AAAABBBB')

        # Candidate 1 inherited branch, network, tc from Baseline, kept custom options
        self.assertFalse(entries[1].is_baseline)
        self.assertEqual(entries[1].index, 1)
        self.assertEqual(entries[1].name, 'Cand-SameBranch')
        self.assertEqual(entries[1].engine_id, entries[0].engine_id)
        self.assertEqual(entries[1].network, 'AAAABBBB')
        self.assertEqual(entries[1].options, 'Threads=1 Hash=16 CPuct=2.0')
        self.assertEqual(entries[1].time_control, '10.0+0.10')

        # Candidate 2 used distinct branch + network, inherited options & tc
        self.assertEqual(entries[2].index, 2)
        self.assertEqual(entries[2].name, 'Cand-NewBranch')
        self.assertEqual(entries[2].network, 'CCCCDDDD')
        self.assertEqual(entries[2].netname, 'net-cand-2')
        self.assertEqual(entries[2].options, 'Threads=1 Hash=16')
        self.assertEqual(entries[2].time_control, '10.0+0.10')

    def _create_sample_gauntlet(self, stopping_mode='SPRT', max_pairs=1000):
        eng_opp = Engine.objects.create(
            name='opp-C', source='https://api.github.com/repos/u/r/zipball/' + 'c' * 40, sha='c' * 40, bench=1
        )
        eng_base = Engine.objects.create(
            name='base-B', source='https://api.github.com/repos/u/r/zipball/' + 'b' * 40, sha='b' * 40, bench=1
        )
        eng_a1 = Engine.objects.create(
            name='cand-A1', source='https://api.github.com/repos/u/r/zipball/' + '1' * 40, sha='1' * 40, bench=1
        )
        eng_a2 = Engine.objects.create(
            name='cand-A2', source='https://api.github.com/repos/u/r/zipball/' + '2' * 40, sha='2' * 40, bench=1
        )

        test = Test.objects.create(
            author='tester',
            book_name=self.book.name,
            dev=eng_base,
            dev_repo='https://github.com/LeelaChessZero/lc0',
            dev_engine='Lc0',
            dev_options='Threads=1 Hash=16',
            dev_network='AAAABBBB',
            dev_netname='net-baseline',
            dev_time_control='10.0+0.10',
            base=eng_opp,
            base_repo='https://github.com/LeelaChessZero/lc0',
            base_engine='Lc0',
            base_options='Threads=1 Hash=16',
            base_network='AAAABBBB',
            base_netname='net-baseline',
            base_time_control='10.0+0.10',
            workload_size=8,
            test_mode='GAUNTLET',
            approved=True,
        )
        run = GauntletRun.objects.create(
            test=test,
            stopping_mode=stopping_mode,
            elo0=0.0,
            elo1=5.0,
            alpha=0.05,
            beta=0.05,
            max_pairs=max_pairs,
        )
        e_base = GauntletEntry.objects.create(
            gauntlet_run=run, index=0, name='Baseline-B', is_baseline=True,
            engine=eng_base, engine_name='Lc0', repo=test.dev_repo,
            network='AAAABBBB', netname='net-baseline',
            options='Threads=1 Hash=16', time_control='10.0+0.10',
        )
        e_a1 = GauntletEntry.objects.create(
            gauntlet_run=run, index=1, name='Candidate-A1', is_baseline=False,
            engine=eng_a1, engine_name='Lc0', repo=test.dev_repo,
            network='AAAABBBB', netname='net-baseline',
            options='Threads=1 Hash=16 CPuct=2.0', time_control='10.0+0.10',
            joint_counts=[[0] * 5 for _ in range(5)],
        )
        e_a2 = GauntletEntry.objects.create(
            gauntlet_run=run, index=2, name='Candidate-A2', is_baseline=False,
            engine=eng_a2, engine_name='Lc0', repo=test.dev_repo,
            network='CCCCDDDD', netname='net-cand-2',
            options='Threads=1 Hash=16 CPuct=3.0', time_control='10.0+0.10',
            joint_counts=[[0] * 5 for _ in range(5)],
        )
        return test, run, e_base, e_a1, e_a2

    def test_assign_gauntlet_workload_wire_payload_and_book_index(self):
        test, run, e_base, e_a1, e_a2 = self._create_sample_gauntlet()
        result = Result.objects.create(test=test, machine=self.machine)
        old_book_idx = test.book_index

        payload = workload_to_dictionary(test, result, self.machine)
        test.refresh_from_db()

        self.assertEqual(payload['test']['type'], 'GAUNTLET')
        self.assertEqual(payload['reporting_type'], 'BULK')
        self.assertEqual(payload['spsa'], {})
        self.assertEqual(payload['distribution']['runner-count'], 1)
        self.assertEqual(payload['test']['base']['name'], 'opp-C')
        self.assertEqual(test.book_index, old_book_idx + test.workload_size)

        entries = payload['gauntlet']['entries']
        self.assertEqual(len(entries), 3)
        self.assertTrue(entries[0]['is_baseline'])
        self.assertEqual(entries[0]['id'], e_base.id)
        self.assertEqual([e['id'] for e in entries[1:]], [e_a1.id, e_a2.id])

        required_keys = {
            'id', 'index', 'is_baseline', 'engine', 'name', 'source',
            'sha', 'bench', 'network', 'netname', 'options', 'time_control',
        }
        for entry in entries:
            self.assertTrue(required_keys.issubset(entry.keys()))

        # Eliminated candidate is excluded on subsequent assignment
        e_a2.status = GauntletEntry.Status.FAILED
        e_a2.save()
        payload2 = workload_to_dictionary(test, result, self.machine)
        self.assertEqual([e['id'] for e in payload2['gauntlet']['entries']], [e_base.id, e_a1.id])

    def test_record_gauntlet_result_early_elimination_and_completion(self):
        test, run, e_base, e_a1, e_a2 = self._create_sample_gauntlet(stopping_mode='SPRT')

        # Strong positive joint matrix for A1 (rows > cols -> A1 beats B strongly)
        joint_strong = [[0] * 5 for _ in range(5)]
        joint_strong[4][2] = 40  # A1=WW, B=DD
        joint_strong[3][2] = 20  # A1=DW, B=DD
        joint_strong[2][2] = 10  # A1=DD, B=DD

        # Strong negative joint matrix for A2 (rows < cols -> A2 loses to B strongly)
        joint_weak = [[0] * 5 for _ in range(5)]
        joint_weak[0][2] = 40  # A2=LL, B=DD
        joint_weak[1][2] = 20  # A2=LD, B=DD
        joint_weak[2][2] = 10  # A2=DD, B=DD

        # First batch: eliminate A2 (FAILED), keep A1 slightly positive (ACTIVE)
        joint_mild = [[0] * 5 for _ in range(5)]
        joint_mild[2][2] = 6
        joint_mild[3][2] = 2

        batch1 = {
            'baseline': {
                'id': e_base.id,
                'trinomial': [0, 140, 0],
                'pentanomial': [0, 0, 70, 0, 0],
            },
            'candidates': [
                {
                    'id': e_a1.id,
                    'trinomial': [0, 14, 2],
                    'pentanomial': [0, 0, 6, 2, 0],
                    'joint_5x5': joint_mild,
                },
                {
                    'id': e_a2.id,
                    'trinomial': [100, 40, 0],
                    'pentanomial': [40, 20, 10, 0, 0],
                    'joint_5x5': joint_weak,
                },
            ],
        }

        record_gauntlet_result(test, batch1)
        e_base.refresh_from_db()
        e_a1.refresh_from_db()
        e_a2.refresh_from_db()

        self.assertEqual(e_base.games, 140)
        self.assertEqual(e_base.DD, 70)
        self.assertEqual(e_a2.status, GauntletEntry.Status.FAILED)
        self.assertEqual(e_a1.status, GauntletEntry.Status.ACTIVE)
        self.assertFalse(test.finished)

        # Second batch: A1 passes -> no active candidates remain -> gauntlet finishes & passes
        batch2 = {
            'baseline': {
                'id': e_base.id,
                'trinomial': [0, 140, 0],
                'pentanomial': [0, 0, 70, 0, 0],
            },
            'candidates': [
                {
                    'id': e_a1.id,
                    'trinomial': [0, 40, 100],
                    'pentanomial': [0, 0, 10, 20, 40],
                    'joint_5x5': joint_strong,
                },
            ],
        }

        record_gauntlet_result(test, batch2)
        test.save()
        e_base.refresh_from_db()
        e_a1.refresh_from_db()

        self.assertEqual(e_a1.status, GauntletEntry.Status.PASSED)
        self.assertEqual(e_base.status, GauntletEntry.Status.FINISHED)
        self.assertTrue(test.finished)
        self.assertTrue(test.passed)
        self.assertFalse(test.failed)

    def test_record_gauntlet_result_fixed_mode_completion(self):
        test, run, e_base, e_a1, e_a2 = self._create_sample_gauntlet(
            stopping_mode='FIXED', max_pairs=10
        )
        joint_10 = [[0] * 5 for _ in range(5)]
        joint_10[2][2] = 10

        batch = {
            'baseline': {'id': e_base.id, 'trinomial': [0, 20, 0], 'pentanomial': [0, 0, 10, 0, 0]},
            'candidates': [
                {'id': e_a1.id, 'trinomial': [0, 20, 0], 'pentanomial': [0, 0, 10, 0, 0], 'joint_5x5': joint_10},
                {'id': e_a2.id, 'trinomial': [0, 20, 0], 'pentanomial': [0, 0, 10, 0, 0], 'joint_5x5': joint_10},
            ],
        }
        record_gauntlet_result(test, batch)
        e_base.refresh_from_db()
        e_a1.refresh_from_db()
        e_a2.refresh_from_db()

        self.assertEqual(e_a1.status, GauntletEntry.Status.FINISHED)
        self.assertEqual(e_a2.status, GauntletEntry.Status.FINISHED)
        self.assertEqual(e_base.status, GauntletEntry.Status.FINISHED)
        self.assertTrue(test.finished)

    def test_gauntlet_detail_page_and_template_tags(self):
        test, run, e_base, e_a1, e_a2 = self._create_sample_gauntlet()
        joint = [[0] * 5 for _ in range(5)]
        joint[3][2] = 12
        joint[2][2] = 8

        record_gauntlet_result(test, {
            'baseline': {'id': e_base.id, 'trinomial': [4, 32, 4], 'pentanomial': [0, 4, 12, 4, 0]},
            'candidates': [
                {'id': e_a1.id, 'trinomial': [2, 24, 14], 'pentanomial': [0, 2, 6, 10, 2], 'joint_5x5': joint},
            ],
        })
        test.save()

        self.assertEqual(workload_url(test), '/gauntlet/%d/' % test.id)
        self.assertIn('Gauntlet: 2 cands', shortStatBlock(test))
        self.assertIn('Gauntlet:', str(shortStatBlockHTML(test)))

        # Viewing as /test/<id>/ redirects to /gauntlet/<id>/
        redir = self.client.get('/test/%d/' % test.id)
        self.assertEqual(redir.status_code, 302)
        self.assertEqual(redir['Location'], '/gauntlet/%d/' % test.id)

        # Detail page renders standings, baseline, candidates, and 5x5 matrix toggle
        resp = self.client.get('/gauntlet/%d/' % test.id)
        self.assertEqual(resp.status_code, 200)
        body = resp.content.decode('utf-8')
        self.assertIn('Multi-Candidate Paired Gauntlet Standings', body)
        self.assertIn('Baseline-B', body)
        self.assertIn('Candidate-A1', body)
        self.assertIn('Candidate-A2', body)
        self.assertIn('toggle_gauntlet_matrix', body)
        self.assertIn('gauntlet-matrix-%d' % e_a1.id, body)

    def test_update_test_endpoint_all_failed_and_candidate_validation(self):
        from django.test import RequestFactory
        import OpenBench.utils

        # Validation: 0 candidates rejected
        with patch('OpenBench.workloads.verify_workload.collect_github_info', return_value=('src', 'master', '1' * 40, 1, 'msg')):
            resp0 = self.client.post('/gauntlet/new/', data=self._base_post_data(
                **{'cand_name[]': [''], 'cand_branch[]': [''], 'cand_network[]': [''], 'cand_options[]': [''], 'cand_tc[]': ['']}
            ))
            self.assertEqual(resp0.status_code, 302)
            self.assertEqual(resp0['Location'], '/gauntlet/new/')
            self.assertEqual(Test.objects.filter(test_mode='GAUNTLET').count(), 0)

            # Validation: >16 candidates rejected
            resp17 = self.client.post('/gauntlet/new/', data=self._base_post_data(
                **{
                    'cand_name[]': ['C%d' % i for i in range(17)],
                    'cand_branch[]': [''] * 17,
                    'cand_network[]': [''] * 17,
                    'cand_options[]': [''] * 17,
                    'cand_tc[]': [''] * 17,
                }
            ))
            self.assertEqual(resp17.status_code, 302)
            self.assertEqual(resp17['Location'], '/gauntlet/new/')
            self.assertEqual(Test.objects.filter(test_mode='GAUNTLET').count(), 0)

        # End-to-end OpenBench.utils.update_test with gauntlet_results JSON string where all fail
        test, run, e_base, e_a1, e_a2 = self._create_sample_gauntlet(stopping_mode='SPRT')
        result = Result.objects.create(test=test, machine=self.machine)

        joint_weak = [[0] * 5 for _ in range(5)]
        joint_weak[0][2] = 40
        joint_weak[1][2] = 20
        joint_weak[2][2] = 10

        gauntlet_payload = {
            'baseline': {'id': e_base.id, 'trinomial': [0, 140, 0], 'pentanomial': [0, 0, 70, 0, 0]},
            'candidates': [
                {'id': e_a1.id, 'trinomial': [100, 40, 0], 'pentanomial': [40, 20, 10, 0, 0], 'joint_5x5': joint_weak},
                {'id': e_a2.id, 'trinomial': [100, 40, 0], 'pentanomial': [40, 20, 10, 0, 0], 'joint_5x5': joint_weak},
            ],
        }

        rf = RequestFactory()
        req = rf.post('/clientSubmitResults/', data={
            'crashes': '0',
            'timelosses': '0',
            'illegals': '0',
            'machine_id': str(self.machine.id),
            'result_id': str(result.id),
            'test_id': str(test.id),
            'trinomial': '200 220 0',
            'pentanomial': '80 40 90 0 0',
            'gauntlet_results': json.dumps(gauntlet_payload),
        })

        ret = OpenBench.utils.update_test(req, self.machine)
        test.refresh_from_db()
        e_base.refresh_from_db()
        e_a1.refresh_from_db()
        e_a2.refresh_from_db()

        self.assertEqual(ret, {'stop': True})
        self.assertTrue(test.finished)
        self.assertFalse(test.passed)
        self.assertTrue(test.failed)
        self.assertEqual(e_base.status, GauntletEntry.Status.FINISHED)
        self.assertEqual(e_a1.status, GauntletEntry.Status.FAILED)
        self.assertEqual(e_a2.status, GauntletEntry.Status.FAILED)
        self.assertEqual(test.games, 420)

