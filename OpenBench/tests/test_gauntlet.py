import json
from unittest.mock import patch

from django.contrib.auth.models import User
from django.test import Client as DjangoClient
from django.test import TestCase

from OpenBench.gauntlet.workloads import (
    assign_gauntlet_workload,
    build_gauntlet_standings,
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
from OpenBench.workloads.get_workload import (
    _effective_throughput_map,
    compute_resource_distribution,
    select_workload,
    workload_to_dictionary,
)


class GauntletServerUITests(TestCase):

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

        # Strong positive joint matrix for A1 (500 pairs; rows > cols -> A1 beats B strongly)
        joint_strong = [[0] * 5 for _ in range(5)]
        joint_strong[4][2] = 300  # A1=WW, B=DD
        joint_strong[3][2] = 150  # A1=DW, B=DD
        joint_strong[2][2] = 50   # A1=DD, B=DD

        # Strong negative joint matrix for A2 (500 pairs; rows < cols -> A2 loses to B strongly)
        joint_weak = [[0] * 5 for _ in range(5)]
        joint_weak[0][2] = 300  # A2=LL, B=DD
        joint_weak[1][2] = 150  # A2=LD, B=DD
        joint_weak[2][2] = 50   # A2=DD, B=DD

        # First batch: eliminate A2 (FAILED), keep A1 slightly positive (ACTIVE)
        joint_mild = [[0] * 5 for _ in range(5)]
        joint_mild[2][2] = 6
        joint_mild[3][2] = 2

        batch1 = {
            'baseline': {
                'id': e_base.id,
                'trinomial': [0, 1000, 0],
                'pentanomial': [0, 0, 500, 0, 0],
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
                    'trinomial': [750, 250, 0],
                    'pentanomial': [300, 150, 50, 0, 0],
                    'joint_5x5': joint_weak,
                },
            ],
        }

        record_gauntlet_result(test, batch1)
        e_base.refresh_from_db()
        e_a1.refresh_from_db()
        e_a2.refresh_from_db()

        self.assertEqual(e_base.games, 1000)
        self.assertEqual(e_base.DD, 500)
        self.assertEqual(e_a2.status, GauntletEntry.Status.FAILED)
        self.assertEqual(e_a1.status, GauntletEntry.Status.ACTIVE)
        self.assertFalse(test.finished)

        # Second batch: A1 passes -> no active candidates remain -> gauntlet finishes & passes
        batch2 = {
            'baseline': {
                'id': e_base.id,
                'trinomial': [0, 1000, 0],
                'pentanomial': [0, 0, 500, 0, 0],
            },
            'candidates': [
                {
                    'id': e_a1.id,
                    'trinomial': [0, 250, 750],
                    'pentanomial': [0, 0, 50, 150, 300],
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

        # Detail page renders standings, baseline, candidates, and clickable 5x5 matrix drawer
        resp = self.client.get('/gauntlet/%d/' % test.id)
        self.assertEqual(resp.status_code, 200)
        body = resp.content.decode('utf-8')
        self.assertIn('Multi-Candidate Paired Gauntlet Standings', body)
        self.assertIn('Baseline-B', body)
        self.assertIn('Candidate-A1', body)
        self.assertIn('Candidate-A2', body)
        self.assertIn('toggle_gauntlet_matrix', body)
        self.assertIn('gauntlet-matrix-%d' % e_a1.id, body)
        # Compact multi-line headers & no separate 5x5 column button
        self.assertIn('Games<br/>(Pairs)', body)
        self.assertIn('Elo<br/>vs Opp', body)
        self.assertIn('ΔElo<br/>vs Base', body)
        self.assertNotIn('<th>5×5</th>', body)
        # Clickable row & chevron
        self.assertIn('class="gauntlet-cand-row"', body)
        self.assertIn('gauntlet-chevron-%d' % e_a1.id, body)
        # Matrix M header (not DD/WL), triangle & total classes
        self.assertIn('title="DD + WL (pair score 0.5)"', body)
        self.assertNotIn('DD/WL', body)
        self.assertIn('matrix-cell-better matrix-cell-nz', body)
        self.assertIn('matrix-cell-diag matrix-cell-nz', body)
        self.assertIn('matrix-cell-worse matrix-cell-zero', body)
        self.assertIn('matrix-total-col', body)
        self.assertIn('matrix-total-row', body)
        self.assertIn('matrix-grand-total', body)
        # Inline arm details drawer
        self.assertIn('Arm Configuration', body)
        self.assertIn('Marginal vs Opponent', body)
        self.assertIn('Paired Opening Balance', body)
        self.assertIn('CPuct=2.0', body)
        self.assertIn('title="Time Control">TC<', body)
        self.assertIn('title="Better / Tied / Worse openings">Balance<', body)
        self.assertIn('Efficiency', body)
        self.assertIn('gauntlet-nowrap', body)
        self.assertNotIn('effective games', body)

    def test_static_version_auto_detect_and_fallback(self):
        from OpenBench.config import OPENBENCH_STATIC_VERSION, _detect_static_version

        self.assertTrue(OPENBENCH_STATIC_VERSION)
        self.assertNotEqual(OPENBENCH_STATIC_VERSION, 'v36')
        with patch('OpenBench.config.subprocess.check_output', return_value='abc1234\n'):
            self.assertEqual(_detect_static_version(), 'abc1234')
        with patch('OpenBench.config.subprocess.check_output', side_effect=OSError('no git')):
            self.assertEqual(_detect_static_version(), 'v37')

    def test_build_gauntlet_standings_matrix_zones_and_drawer_fields(self):
        test, run, e_base, e_a1, e_a2 = self._create_sample_gauntlet()

        # Construct a 5x5 joint matrix with entries below diagonal (better),
        # on diagonal (tied), and above diagonal (worse), with positive correlation rho.
        joint = [[0] * 5 for _ in range(5)]
        joint[0][0] = 4   # diag (tied)
        joint[2][2] = 10  # diag (tied)
        joint[4][4] = 6   # diag (tied) -> tied_count = 20
        joint[3][2] = 7   # r=3 > c=2 (better)
        joint[4][1] = 2   # r=4 > c=1 (better) -> better_count = 9
        joint[1][3] = 3   # r=1 < c=3 (worse)
        joint[0][2] = 1   # r=0 < c=2 (worse) -> worse_count = 4

        record_gauntlet_result(test, {
            'baseline': {'id': e_base.id, 'trinomial': [10, 40, 16], 'pentanomial': [4, 2, 11, 3, 6]},
            'candidates': [
                {
                    'id': e_a1.id,
                    'trinomial': [12, 24, 30],
                    'pentanomial': [5, 3, 10, 7, 8],
                    'joint_5x5': joint,
                },
            ],
        })
        test.save()

        standings = build_gauntlet_standings(test)
        self.assertEqual(standings['bucket_headers'], ['LL', 'LD', 'M', 'DW', 'WW'])
        self.assertEqual(standings['bucket_columns'][2]['label'], 'M')
        self.assertEqual(standings['bucket_columns'][2]['title'], 'DD + WL (pair score 0.5)')

        row_a1 = standings['candidates'][0]
        self.assertEqual(row_a1['better_count'], 9)
        self.assertEqual(row_a1['tied_count'], 20)
        self.assertEqual(row_a1['worse_count'], 4)
        self.assertEqual(row_a1['grand_total'], 33)
        self.assertGreater(row_a1['rho'], 0.0)
        self.assertAlmostEqual(
            row_a1['eff_games_factor'], 1.0 / (1.0 - row_a1['rho']), places=6
        )

        # Arm metadata & diff flags vs baseline
        self.assertEqual(row_a1['options'], 'Threads=1 Hash=16 CPuct=2.0')
        self.assertEqual(row_a1['netname'], 'net-baseline')
        self.assertEqual(row_a1['branch_name'], 'cand-A1')
        self.assertEqual(row_a1['sha'], '1' * 40)
        self.assertEqual(row_a1['time_control'], '10.0+0.10')
        self.assertTrue(row_a1['differs']['branch'])
        self.assertFalse(row_a1['differs']['network'])
        self.assertTrue(row_a1['differs']['options'])
        self.assertFalse(row_a1['differs']['time_control'])

        # WDL and hexanomial fields
        self.assertEqual(row_a1['wdl'], {'wins': 30, 'draws': 24, 'losses': 12})
        self.assertEqual(sum(row_a1['hexa'].values()), 33)

        # Verify cell zone & nonzero classification
        mrows = row_a1['matrix_rows']
        self.assertEqual([r['label'] for r in mrows], ['LL', 'LD', 'M', 'DW', 'WW'])
        # Below diagonal (r=3, c=2): better, nonzero
        self.assertEqual(mrows[3]['cells'][2]['zone'], 'better')
        self.assertTrue(mrows[3]['cells'][2]['nonzero'])
        # Above diagonal (r=1, c=3): worse, nonzero
        self.assertEqual(mrows[1]['cells'][3]['zone'], 'worse')
        self.assertTrue(mrows[1]['cells'][3]['nonzero'])
        # Above diagonal zero cell (r=0, c=4): worse, zero
        self.assertEqual(mrows[0]['cells'][4]['zone'], 'worse')
        self.assertFalse(mrows[0]['cells'][4]['nonzero'])
        # Diagonal (r=2, c=2): diag, nonzero
        self.assertEqual(mrows[2]['cells'][2]['zone'], 'diag')
        self.assertTrue(mrows[2]['cells'][2]['nonzero'])
        self.assertTrue(mrows[2]['cells'][2]['is_diag'])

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
        joint_weak[0][2] = 300
        joint_weak[1][2] = 150
        joint_weak[2][2] = 50

        gauntlet_payload = {
            'baseline': {'id': e_base.id, 'trinomial': [0, 1000, 0], 'pentanomial': [0, 0, 500, 0, 0]},
            'candidates': [
                {'id': e_a1.id, 'trinomial': [750, 250, 0], 'pentanomial': [300, 150, 50, 0, 0], 'joint_5x5': joint_weak},
                {'id': e_a2.id, 'trinomial': [750, 250, 0], 'pentanomial': [300, 150, 50, 0, 0], 'joint_5x5': joint_weak},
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
            'trinomial': '1500 1500 0',
            'pentanomial': '600 300 600 0 0',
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
        self.assertEqual(test.games, 3000)

    def test_create_gauntlet_default_pairs_per_batch(self):
        import re

        resp = self.client.get('/gauntlet/new/')
        self.assertEqual(resp.status_code, 200)
        body = resp.content.decode('utf-8')
        m = re.search(r'<input[^>]*name="gauntlet_pairs_per_batch"[^>]*>', body)
        self.assertIsNotNone(m, 'gauntlet_pairs_per_batch input missing')
        self.assertIn('value="2"', m.group(0))
        self.assertIn('active candidates', body)

    def test_select_workload_gauntlet_effective_throughput_scales_with_active_candidates(self):
        from django.test import RequestFactory

        # Create a 4-candidate GAUNTLET and an equal-priority, equal-throughput SPRT test
        gauntlet_test, run, e_base, e_a1, e_a2 = self._create_sample_gauntlet(stopping_mode='SPRT')
        gauntlet_test.priority = 0
        gauntlet_test.throughput = 1000
        gauntlet_test.save()

        e_a3 = GauntletEntry.objects.create(
            gauntlet_run=run, index=3, name='Candidate-A3', is_baseline=False,
            engine=e_a1.engine, engine_name='Lc0', repo=gauntlet_test.dev_repo,
            network='AAAABBBB', netname='net-baseline',
            options='Threads=1 Hash=16 CPuct=4.0', time_control='10.0+0.10',
            joint_counts=[[0] * 5 for _ in range(5)],
        )
        e_a4 = GauntletEntry.objects.create(
            gauntlet_run=run, index=4, name='Candidate-A4', is_baseline=False,
            engine=e_a1.engine, engine_name='Lc0', repo=gauntlet_test.dev_repo,
            network='AAAABBBB', netname='net-baseline',
            options='Threads=1 Hash=16 CPuct=5.0', time_control='10.0+0.10',
            joint_counts=[[0] * 5 for _ in range(5)],
        )

        sprt_test = Test.objects.create(
            author='tester',
            book_name=self.book.name,
            dev=e_a1.engine,
            dev_repo='https://github.com/LeelaChessZero/lc0',
            dev_engine='Lc0',
            dev_options='Threads=1 Hash=16',
            dev_network='AAAABBBB',
            dev_netname='net-baseline',
            dev_time_control='10.0+0.10',
            base=gauntlet_test.base,
            base_repo='https://github.com/LeelaChessZero/lc0',
            base_engine='Lc0',
            base_options='Threads=1 Hash=16',
            base_network='AAAABBBB',
            base_netname='net-baseline',
            base_time_control='10.0+0.10',
            workload_size=8,
            priority=0,
            throughput=1000,
            test_mode='SPRT',
            approved=True,
        )

        def make_machine(secret, workload_id=0):
            return Machine.objects.create(
                user=self.user,
                secret=secret,
                workload=workload_id,
                info={
                    'concurrency': 2,
                    'sockets': 1,
                    'physical_cores': 4,
                    'os_name': 'Linux',
                    'supported': ['Lc0'],
                    'syzygy_max': 0,
                },
            )

        # 1 machine on SPRT, 1 machine on GAUNTLET (equal concurrency=2)
        make_machine('worker-sprt-1', workload_id=sprt_test.id)
        make_machine('worker-gauntlet-1', workload_id=gauntlet_test.id)
        next_machine = make_machine('worker-next', workload_id=0)

        rf = RequestFactory()
        req = rf.post('/clientGetWorkload/', data={})

        # Single bulk query for _effective_throughput_map (no N+1)
        with self.assertNumQueries(1):
            eff_map = _effective_throughput_map([sprt_test, gauntlet_test])
        self.assertEqual(eff_map[sprt_test.id], 1000)
        self.assertEqual(eff_map[gauntlet_test.id], 4000)

        worker_dist, _ = compute_resource_distribution([sprt_test, gauntlet_test], next_machine, False)
        self.assertEqual(worker_dist[sprt_test.id]['throughput'], 1000)
        self.assertEqual(worker_dist[gauntlet_test.id]['throughput'], 4000)

        # Next machine goes to GAUNTLET because (2+2)/4000 = 0.001 < (2+2)/1000 = 0.004
        chosen = select_workload(req, next_machine)
        self.assertEqual(chosen.id, gauntlet_test.id)

        # Assign that second machine to GAUNTLET too
        next_machine.workload = gauntlet_test.id
        next_machine.save(update_fields=['workload', 'updated'])

        # Eliminate 3 candidates (2 FAILED, 1 PASSED) -> 1 active candidate remains -> scales down to 1x
        e_a2.status = GauntletEntry.Status.FAILED
        e_a2.save(update_fields=['status'])
        e_a3.status = GauntletEntry.Status.FAILED
        e_a3.save(update_fields=['status'])
        e_a4.status = GauntletEntry.Status.PASSED
        e_a4.save(update_fields=['status'])

        eff_map_after = _effective_throughput_map([sprt_test, gauntlet_test])
        self.assertEqual(eff_map_after[sprt_test.id], 1000)
        self.assertEqual(eff_map_after[gauntlet_test.id], 1000)

        # Now GAUNTLET has 2 machines (threads=4, throughput=1000) and SPRT has 1 machine (threads=2, throughput=1000),
        # so the next machine goes to SPRT
        fourth_machine = make_machine('worker-fourth', workload_id=0)
        chosen_after = select_workload(req, fourth_machine)
        self.assertEqual(chosen_after.id, sprt_test.id)

        # Edge case: 0 active candidates still floors multiplier at 1x (never 0 / ZeroDivisionError)
        e_a1.status = GauntletEntry.Status.FAILED
        e_a1.save(update_fields=['status'])
        self.assertEqual(_effective_throughput_map([gauntlet_test])[gauntlet_test.id], 1000)

