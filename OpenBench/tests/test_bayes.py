import math
import random

import numpy as np
from django.contrib.auth.models import User
from django.test import Client as DjangoClient
from django.test import TestCase
from django.utils import timezone

from OpenBench.bayes.optimizer import (
    MAX_BAYES_PARAMS,
    compute_model_and_plot_data,
    format_bayes_inputs,
    merge_uci_options,
    parse_bayes_inputs,
    suggest_next_points,
)
from OpenBench.bayes.stats import (
    bayesian_elo_and_variance,
    paired_bayesian_elo_and_cov,
    reconstruct_hexanomial,
)
from OpenBench.bayes.watcher import process_bayes_run, reclaim_stale_evaluations, serialize_param_specs
from OpenBench.bayes.workloads import assign_bayes_workload, record_bayes_result
from OpenBench.models import (
    BayesEvaluation,
    BayesParameter,
    BayesRun,
    Engine,
    EngineConfig,
    Machine,
    Profile,
    Test,
)
from OpenBench.templatetags.mytags import shortStatBlock, shortStatBlockHTML


class BayesStatsTests(TestCase):

    def test_reconstruct_hexanomial_randomized(self):
        rng = random.Random(12345)
        for _ in range(100):
            LL = rng.randint(0, 30)
            LD = rng.randint(0, 30)
            DD = rng.randint(0, 50)
            WL = rng.randint(0, 50)
            DW = rng.randint(0, 30)
            WW = rng.randint(0, 30)

            losses = 2 * LL + LD + WL
            draws = LD + 2 * DD + DW
            wins = WL + DW + 2 * WW
            M = DD + WL

            got = reconstruct_hexanomial(losses, draws, wins, LL, LD, M, DW, WW)
            self.assertEqual(got, (LL, LD, DD, WL, DW, WW))

    def test_reconstruct_hexanomial_edges(self):
        # All DD vs all WL with identical pentanomial M=20
        self.assertEqual(reconstruct_hexanomial(0, 40, 0, 0, 0, 20, 0, 0), (0, 0, 20, 0, 0, 0))
        self.assertEqual(reconstruct_hexanomial(20, 0, 20, 0, 0, 0, 20, 0)[:3], (0, 0, 0))
        self.assertEqual(reconstruct_hexanomial(20, 0, 20, 0, 0, 20, 0, 0), (0, 0, 0, 20, 0, 0))

    def test_bayesian_elo_and_variance(self):
        # Extreme 100% wins and 100% losses remain finite with positive variance
        elo_w, var_w = bayesian_elo_and_variance((0, 0, 0, 0, 0, 50), model='HEXANOMIAL')
        elo_l, var_l = bayesian_elo_and_variance((50, 0, 0, 0, 0, 0), model='HEXANOMIAL')
        self.assertTrue(math.isfinite(elo_w) and elo_w > 100.0 and var_w > 0)
        self.assertTrue(math.isfinite(elo_l) and elo_l < -100.0 and var_l > 0)
        self.assertAlmostEqual(elo_w, -elo_l, places=3)

        # More pairs -> strictly smaller variance
        _, var_small = bayesian_elo_and_variance((2, 4, 8, 2, 4, 2), model='HEXANOMIAL')
        _, var_large = bayesian_elo_and_variance((20, 40, 80, 20, 40, 20), model='HEXANOMIAL')
        self.assertLess(var_large, var_small)

        # Pentanomial mode also works
        elo_p, var_p = bayesian_elo_and_variance((5, 10, 20, 15, 10), model='PENTANOMIAL')
        self.assertTrue(math.isfinite(elo_p) and elo_p > 0 and var_p > 0)


class BayesOptimizerTests(TestCase):

    def test_parse_and_format_inputs_and_cap(self):
        raw = (
            'CPuct, float, 0.5, 4.0, log-uniform, 1.745\n'
            'FpuValue, float, 0.0, 1.0, uniform, 0.33\n'
            'MaxCollisionEvents, int, 1, 128, log-uniform, 32\n'
            'ScoreType, categorical, centipawn | win_percentage | Q, centipawn\n'
        )
        specs, errors = parse_bayes_inputs(raw)
        self.assertEqual(errors, [])
        self.assertEqual(len(specs), 4)
        self.assertEqual(specs[0]['prior'], 'log-uniform')
        self.assertEqual(specs[3]['categories'], ['centipawn', 'win_percentage', 'Q'])

        roundtrip, rt_errors = parse_bayes_inputs(format_bayes_inputs(specs))
        self.assertEqual(rt_errors, [])
        self.assertEqual(len(roundtrip), 4)

        # Exceeding 20-parameter cap is rejected
        too_many = '\n'.join(f'P{i}, float, 0.0, 1.0' for i in range(MAX_BAYES_PARAMS + 1))
        _, cap_errors = parse_bayes_inputs(too_many)
        self.assertTrue(len(cap_errors) > 0)

    def test_merge_uci_options(self):
        merged = merge_uci_options('Threads=1 Hash=64 CPuct=1.0', {'CPuct': 2.5, 'FpuValue': 0.2})
        self.assertIn('Threads=1', merged)
        self.assertIn('Hash=64', merged)
        self.assertIn('CPuct=2.5', merged)
        self.assertNotIn('CPuct=1.0', merged)
        self.assertIn('FpuValue=0.2', merged)

    def test_pvrs_convergence_and_kriging_believer(self):
        specs, errors = parse_bayes_inputs(
            'x, float, 0.0, 10.0, uniform, 2.0\n'
            'y, float, 1.0, 16.0, log-uniform, 2.0\n'
            'mode, categorical, bad | good, bad\n'
        )
        self.assertEqual(errors, [])

        rng = np.random.default_rng(7)

        def noisy_elo(pt):
            true_elo = (
                40.0
                - 1.8 * (pt['x'] - 6.5) ** 2
                - 25.0 * (math.log(pt['y']) - math.log(4.0)) ** 2
                + (20.0 if pt['mode'] == 'good' else 0.0)
            )
            return float(true_elo + rng.normal(0.0, 4.0)), 16.0

        completed = []
        for step in range(22):
            pts = suggest_next_points(
                specs, completed, [], n_needed=1, n_initial_points=8, acq_function='PVRS', seed=7
            )
            elo, var = noisy_elo(pts[0])
            completed.append({
                'params': pts[0], 'elo': elo, 'elo_var': var, 'games': 100,
                'LL': 5, 'LD': 10, 'DD': 15, 'WL': 5, 'DW': 10, 'WW': 5,
            })

        summary, plot_data = compute_model_and_plot_data(specs, completed, seed=7)
        self.assertTrue(summary['gp_ready'])
        best = summary['best_gp']['params']
        self.assertEqual(best['mode'], 'good')
        self.assertAlmostEqual(best['x'], 6.5, delta=1.5)
        self.assertTrue(2.0 <= best['y'] <= 8.0)
        self.assertEqual(len(plot_data['slices_1d']), 3)
        self.assertEqual(len(plot_data['grids_2d']), 1)

        # Kriging Believer produces 4 distinct points for 4 concurrent workers
        batch = suggest_next_points(
            specs, completed, [], n_needed=4, n_initial_points=8, acq_function='PVRS', seed=7
        )
        self.assertEqual(len(batch), 4)
        unique_pts = {tuple(sorted(p.items())) for p in batch}
        self.assertGreaterEqual(len(unique_pts), 3)


class BayesEndToEndWorkflowTests(TestCase):

    def setUp(self):
        self.user = User.objects.create_user(username='tester', password='secret')
        self.profile = Profile.objects.create(user=self.user, approver=True, enabled=True)
        self.machine = Machine.objects.create(
            user=self.user,
            info={'concurrency': 1, 'sockets': 1, 'physical_cores': 4, 'osname': 'Linux'},
        )
        self.dev_eng = Engine.objects.create(name='dev-branch', source='https://api.github.com/repos/u/r/commits/aaa', sha='a' * 40, bench=1)
        self.base_eng = Engine.objects.create(name='base-branch', source='https://api.github.com/repos/u/r/commits/bbb', sha='b' * 40, bench=1)

        self.test_obj = Test.objects.create(
            author='tester',
            dev=self.dev_eng,
            base=self.base_eng,
            dev_engine='Lc0',
            base_engine='Lc0',
            dev_options='Threads=1 Hash=16 CPuct=1.0',
            base_options='Threads=1 Hash=16 CPuct=1.745',
            dev_time_control='10.0+0.1',
            base_time_control='10.0+0.1',
            workload_size=20,
            test_mode='BAYES',
            approved=True,
        )
        self.bayes_run = BayesRun.objects.create(
            tune=self.test_obj,
            iterations=10,
            n_initial_points=4,
            acq_function='PVRS',
            outcome_model='HEXANOMIAL',
            random_seed=42,
        )
        BayesParameter.objects.bulk_create([
            BayesParameter(bayes_run=self.bayes_run, name='CPuct', index=0, param_type='float', min_value=0.5, max_value=4.0, prior='log-uniform', default_value='1.745'),
            BayesParameter(bayes_run=self.bayes_run, name='FpuValue', index=1, param_type='float', min_value=0.0, max_value=1.0, prior='uniform', default_value='0.33'),
        ])
        self.machine.workload = self.test_obj.id
        self.machine.save()

    def test_zero_client_change_dispatch_ingest_watcher_and_api(self):
        # Run 4 evaluations through the exact wire contract
        for i in range(4):
            workload = {
                'test': {
                    'id': self.test_obj.id,
                    'type': 'BAYES',
                    'dev': {'options': self.test_obj.dev_options},
                    'base': {'options': self.test_obj.base_options},
                },
                'distribution': {'runner-count': 1, 'pairs-per-runner': 20},
                'spsa': None,
                'reporting_type': '',
            }
            assign_bayes_workload(self.test_obj, self.machine, workload)

            # Verify wire compatibility with unmodified Client/worker.py
            self.assertEqual(workload['test']['type'], 'SPSA')
            self.assertEqual(workload['reporting_type'], 'BULK')
            self.assertEqual(workload['spsa'], {})
            self.assertEqual(workload['distribution']['runner-count'], 1)
            self.assertIn('FpuValue=', workload['test']['dev']['options'])

            # Submit results with distinct DD vs WL counts
            LL, LD, DD, WL, DW, WW = 1, 2, 6, 3, 4 + i, 4
            losses = 2 * LL + LD + WL
            draws = LD + 2 * DD + DW
            wins = WL + DW + 2 * WW
            record_bayes_result(
                self.test_obj, self.machine,
                losses, draws, wins,
                LL, LD, DD + WL, DW, WW,
            )

        self.assertEqual(
            BayesEvaluation.objects.filter(bayes_run=self.bayes_run, status='COMPLETED').count(), 4
        )
        last_ev = BayesEvaluation.objects.filter(bayes_run=self.bayes_run, status='COMPLETED').order_by('-id').first()
        self.assertEqual((last_ev.LL, last_ev.LD, last_ev.DD, last_ev.WL, last_ev.DW, last_ev.WW), (1, 2, 6, 3, 7, 4))

        # Run BayesWatcher cycle -> populates model_summary, plot_data, and refills queue
        did_work = process_bayes_run(self.bayes_run.id)
        self.assertTrue(did_work)
        self.bayes_run.refresh_from_db()
        self.assertFalse(self.bayes_run.dirty)
        self.assertTrue(self.bayes_run.model_summary.get('gp_ready'))
        self.assertTrue(self.bayes_run.plot_data.get('gp_ready'))
        self.assertGreater(
            BayesEvaluation.objects.filter(bayes_run=self.bayes_run, status='QUEUED').count(), 0
        )

        # Verify API endpoints and workload page
        client = DjangoClient()
        for q in ('inputs', 'outputs', 'summary', 'plots', 'evaluations'):
            resp = client.get(f'/api/bayes/{self.test_obj.id}/{q}/')
            self.assertEqual(resp.status_code, 200, f'Failed on query={q}')

        summary_json = client.get(f'/api/bayes/{self.test_obj.id}/summary/').json()
        self.assertEqual(summary_json['pairing_mode'], 'STANDARD')
        self.assertIsNone(summary_json['mean_rho'])
        self.assertEqual(summary_json['n_pairs_with_rho'], 0)

        evals_json = client.get(f'/api/bayes/{self.test_obj.id}/evaluations/').json()
        self.assertEqual(evals_json['pairing_mode'], 'STANDARD')
        self.assertTrue(len(evals_json['evaluations']) >= 4)
        for ev_item in evals_json['evaluations']:
            self.assertIsNone(ev_item['elo_rho'])
            self.assertIsNone(ev_item['joint_counts'])

        pair_resp = client.get(f'/api/bayes/{self.test_obj.id}/plots/?pair=0,1')
        self.assertEqual(pair_resp.status_code, 200)
        self.assertIn('grid', pair_resp.json())

        page_resp = client.get(f'/tune/{self.test_obj.id}/')
        self.assertEqual(page_resp.status_code, 200)
        self.assertContains(page_resp, 'bayes-dashboard')
        self.assertContains(page_resp, 'Copy Best Params')
        self.assertNotContains(page_resp, 'bayes-rho-pill')

    def test_live_edit_bounds_and_iterations(self):
        # Complete 4 evaluations across original bounds [0.5, 4.0] x [0.0, 1.0]
        sample_pts = [
            {'CPuct': 0.6, 'FpuValue': 0.1},
            {'CPuct': 1.5, 'FpuValue': 0.4},
            {'CPuct': 2.5, 'FpuValue': 0.7},
            {'CPuct': 3.8, 'FpuValue': 0.9},
        ]
        for idx, pt in enumerate(sample_pts):
            BayesEvaluation.objects.create(
                bayes_run=self.bayes_run,
                status=BayesEvaluation.Status.COMPLETED,
                params=pt,
                LL=2, LD=3, DD=5, WL=2, DW=4, WW=4,
                losses=9, draws=17, wins=14, games=40,
                elo=10.0 + idx * 5.0,
                elo_var=25.0,
            )
        # Seed one ASSIGNED and two QUEUED evaluations
        assigned_ev = BayesEvaluation.objects.create(
            bayes_run=self.bayes_run,
            status=BayesEvaluation.Status.ASSIGNED,
            machine=self.machine,
            params={'CPuct': 1.2, 'FpuValue': 0.5},
        )
        BayesEvaluation.objects.create(
            bayes_run=self.bayes_run,
            status=BayesEvaluation.Status.QUEUED,
            params={'CPuct': 0.55, 'FpuValue': 0.05},
        )

        # Mark finished at old budget
        self.test_obj.finished = True
        self.test_obj.save(update_fields=['finished'])

        client = DjangoClient()
        url = f'/api/bayes/{self.test_obj.id}/edit/'

        # Unauthenticated rejected
        r_unauth = client.post(url, data='{"iterations": 20}', content_type='application/json')
        self.assertEqual(r_unauth.status_code, 403)

        # Non-author non-approver rejected
        other = User.objects.create_user(username='other', password='pw')
        Profile.objects.create(user=other, approver=False, enabled=True)
        client.force_login(other)
        r_forbid = client.post(url, data='{"iterations": 20}', content_type='application/json')
        self.assertEqual(r_forbid.status_code, 403)

        # Author can edit: invalid log-uniform min <= 0 rejected
        client.force_login(self.user)
        r_bad = client.post(
            url,
            data='{"params": {"CPuct": {"min_value": 0.0, "max_value": 6.0}}}',
            content_type='application/json',
        )
        self.assertEqual(r_bad.status_code, 400)

        # Valid edit: shrink CPuct to [1.0, 3.0], expand FpuValue to [0.0, 2.0], bump iterations to 25
        r_ok = client.post(
            url,
            data=(
                '{"iterations": 25, "params": {'
                '"CPuct": {"min_value": 1.0, "max_value": 3.0}, '
                '"FpuValue": {"min_value": 0.0, "max_value": 2.0}}}'
            ),
            content_type='application/json',
        )
        self.assertEqual(r_ok.status_code, 200)

        self.test_obj.refresh_from_db()
        self.bayes_run.refresh_from_db()
        self.assertFalse(self.test_obj.finished)
        self.assertEqual(self.bayes_run.iterations, 25)
        self.assertTrue(self.bayes_run.dirty)

        # COMPLETED and ASSIGNED preserved; stale QUEUED flushed
        self.assertEqual(BayesEvaluation.objects.filter(bayes_run=self.bayes_run, status='COMPLETED').count(), 4)
        self.assertTrue(BayesEvaluation.objects.filter(id=assigned_ev.id, status='ASSIGNED').exists())
        self.assertEqual(BayesEvaluation.objects.filter(bayes_run=self.bayes_run, status='QUEUED').count(), 0)

        # Watcher refits GP with unclamped historical points and queues new points inside [1.0, 3.0] x [0.0, 2.0]
        self.assertTrue(process_bayes_run(self.bayes_run.id))
        self.bayes_run.refresh_from_db()
        best_gp = self.bayes_run.model_summary['best_gp']['params']
        self.assertTrue(1.0 <= best_gp['CPuct'] <= 3.0)
        self.assertTrue(0.0 <= best_gp['FpuValue'] <= 2.0)

        queued = list(BayesEvaluation.objects.filter(bayes_run=self.bayes_run, status='QUEUED'))
        self.assertGreater(len(queued), 0)
        for q in queued:
            self.assertTrue(1.0 <= q.params['CPuct'] <= 3.0)
            self.assertTrue(0.0 <= q.params['FpuValue'] <= 2.0)


class BayesMenuSplitTests(TestCase):

    def setUp(self):
        self.user = User.objects.create_user(username='tester', password='secret')
        self.profile = Profile.objects.create(user=self.user, approver=True, enabled=True, engine='Lc0')
        self.engine_cfg = EngineConfig.objects.create(
            name='Lc0', nps=100000, source='https://github.com/LeelaChessZero/lc0', enabled=True,
        )
        self.dev_eng = Engine.objects.create(
            name='dev-bayes', source='https://api.github.com/repos/u/r/commits/aaa', sha='a' * 40, bench=1,
        )
        self.base_eng = Engine.objects.create(
            name='base-bayes', source='https://api.github.com/repos/u/r/commits/bbb', sha='b' * 40, bench=1,
        )
        self.bayes_test = Test.objects.create(
            author='tester',
            dev=self.dev_eng,
            base=self.base_eng,
            dev_engine='Lc0',
            base_engine='Lc0',
            dev_options='Threads=1 Hash=16 CPuct=1.0',
            base_options='Threads=1 Hash=16 CPuct=1.745',
            dev_time_control='10.0+0.1',
            base_time_control='10.0+0.1',
            workload_size=20,
            test_mode='BAYES',
            approved=True,
        )
        self.bayes_run = BayesRun.objects.create(
            tune=self.bayes_test,
            iterations=6,
            n_initial_points=4,
            acq_function='PVRS',
            outcome_model='HEXANOMIAL',
            random_seed=99,
        )

    def test_menu_split_routes_and_search_filter(self):
        client = DjangoClient()
        client.force_login(self.user)

        # Sidebar has split SPSA and Bayesian links
        idx_resp = client.get('/index/')
        self.assertEqual(idx_resp.status_code, 200)
        self.assertContains(idx_resp, 'href="/tune/new/"')
        self.assertContains(idx_resp, 'Create SPSA Tune')
        self.assertContains(idx_resp, 'href="/bayes/new/"')
        self.assertContains(idx_resp, 'Create Bayesian Tune')

        # /bayes/new/ renders Bayesian form directly with scale_method choices and no tune_mode dropdown
        bayes_resp = client.get('/bayes/new/')
        self.assertEqual(bayes_resp.status_code, 200)
        self.assertContains(bayes_resp, 'action="/bayes/new/"')
        self.assertContains(bayes_resp, 'name="bayes_inputs"')
        self.assertContains(bayes_resp, 'value="BOTH"')
        self.assertNotContains(bayes_resp, 'name="spsa_inputs"')
        self.assertNotContains(bayes_resp, 'name="tune_mode"')

        # /tune/new/ renders SPSA form directly without Bayesian inputs
        tune_resp = client.get('/tune/new/')
        self.assertEqual(tune_resp.status_code, 200)
        self.assertContains(tune_resp, 'action="/tune/new/"')
        self.assertContains(tune_resp, 'name="spsa_inputs"')
        self.assertContains(tune_resp, 'Create SPSA Tune')
        self.assertNotContains(tune_resp, 'name="bayes_inputs"')

        # /search/ has BAYES option and filters by BAYES
        search_resp = client.get('/search/')
        self.assertEqual(search_resp.status_code, 200)
        self.assertContains(search_resp, 'value="BAYES"')

        spsa_test = Test.objects.create(
            author='tester', dev=self.dev_eng, base=self.base_eng,
            dev_engine='Lc0', base_engine='Lc0',
            dev_options='Threads=1', base_options='Threads=1',
            dev_time_control='10.0+0.1', base_time_control='10.0+0.1',
            test_mode='SPSA', approved=True,
        )
        filtered_resp = client.get('/search/?go=1&workload-type=BAYES')
        self.assertEqual(filtered_resp.status_code, 200)
        self.assertContains(filtered_resp, f'/tune/{self.bayes_test.id}/')
        self.assertNotContains(filtered_resp, f'/tune/{spsa_test.id}/')


class BayesPairedTests(TestCase):

    def setUp(self):
        self.user = User.objects.create_user(username='tester', password='secret')
        self.profile = Profile.objects.create(user=self.user, approver=True, enabled=True, engine='Lc0')
        self.engine_cfg = EngineConfig.objects.create(
            name='Lc0', nps=100000, source='https://github.com/LeelaChessZero/lc0', enabled=True,
        )
        self.machine = Machine.objects.create(
            user=self.user,
            info={'concurrency': 1, 'sockets': 1, 'physical_cores': 4, 'osname': 'Linux'},
        )
        self.dev_eng = Engine.objects.create(
            name='dev-paired', source='https://api.github.com/repos/u/r/commits/aaa', sha='a' * 40, bench=1,
        )
        self.base_eng = Engine.objects.create(
            name='base-paired', source='https://api.github.com/repos/u/r/commits/bbb', sha='b' * 40, bench=1,
        )
        self.paired_test = Test.objects.create(
            author='tester',
            dev=self.dev_eng,
            base=self.base_eng,
            dev_engine='Lc0',
            base_engine='Lc0',
            dev_options='Threads=1 Hash=16 CPuct=1.0',
            base_options='Threads=1 Hash=16 CPuct=1.745',
            dev_time_control='10.0+0.1',
            base_time_control='10.0+0.1',
            workload_size=20,
            test_mode='BAYES',
            approved=True,
        )
        self.paired_run = BayesRun.objects.create(
            tune=self.paired_test,
            iterations=6,
            n_initial_points=4,
            acq_function='PVRS',
            outcome_model='HEXANOMIAL',
            pairing_mode=BayesRun.PairingMode.PAIRED_4GAME,
            random_seed=99,
        )
        BayesParameter.objects.bulk_create([
            BayesParameter(
                bayes_run=self.paired_run, name='CPuct', index=0, param_type='float',
                min_value=0.5, max_value=4.0, prior='log-uniform', default_value='1.745',
            ),
            BayesParameter(
                bayes_run=self.paired_run, name='FpuValue', index=1, param_type='float',
                min_value=0.0, max_value=1.0, prior='uniform', default_value='0.33',
            ),
        ])
        self.machine.workload = self.paired_test.id
        self.machine.save()

    def test_paired_badges_and_api_fields(self):
        # Stat blocks and workload page show Paired 4-Game label
        self.assertIn('Paired 4-Game', shortStatBlock(self.paired_test))
        self.assertIn('Paired 4-Game', shortStatBlockHTML(self.paired_test))

        client = DjangoClient()
        page = client.get(f'/tune/{self.paired_test.id}/')
        self.assertEqual(page.status_code, 200)
        self.assertContains(page, 'Paired 4-Game')
        self.assertContains(page, 'bayes-rho-pill')

        summary_json = client.get(f'/api/bayes/{self.paired_test.id}/summary/').json()
        self.assertEqual(summary_json['pairing_mode'], 'PAIRED_4GAME')
        self.assertIsNone(summary_json['mean_rho'])
        self.assertEqual(summary_json['n_pairs_with_rho'], 0)

        sample_matrix = [
            [1, 0, 0, 0, 0],
            [0, 2, 1, 0, 0],
            [0, 1, 4, 1, 0],
            [0, 0, 1, 3, 1],
            [0, 0, 0, 1, 4],
        ]
        ev0 = BayesEvaluation.objects.create(
            bayes_run=self.paired_run,
            status=BayesEvaluation.Status.COMPLETED,
            params={'CPuct': 1.5, 'FpuValue': 0.2},
            pair_group=1,
            pair_slot=0,
            elo=12.5,
            elo_var=16.0,
            elo_cov=4.25,
            games=40,
            joint_counts=sample_matrix,
        )
        # Missing sibling -> elo_rho must be None, mean_rho still None
        evals_json = client.get(f'/api/bayes/{self.paired_test.id}/evaluations/').json()
        self.assertEqual(evals_json['pairing_mode'], 'PAIRED_4GAME')
        self.assertEqual(evals_json['evaluations'][0]['id'], ev0.id)
        self.assertEqual(evals_json['evaluations'][0]['pair_group'], 1)
        self.assertEqual(evals_json['evaluations'][0]['pair_slot'], 0)
        self.assertAlmostEqual(evals_json['evaluations'][0]['elo_cov'], 4.25, places=4)
        self.assertIsNone(evals_json['evaluations'][0]['elo_rho'])
        self.assertEqual(evals_json['evaluations'][0]['joint_counts'], sample_matrix)
        summary_missing_sib = client.get(f'/api/bayes/{self.paired_test.id}/summary/').json()
        self.assertIsNone(summary_missing_sib['mean_rho'])
        self.assertEqual(summary_missing_sib['n_pairs_with_rho'], 0)

        # Add sibling (pair 1 slot 1) -> rho1 = 4.25 / sqrt(16 * 25) = 4.25 / 20 = 0.2125 -> 0.212 or 0.213
        ev1 = BayesEvaluation.objects.create(
            bayes_run=self.paired_run,
            status=BayesEvaluation.Status.COMPLETED,
            params={'CPuct': 2.0, 'FpuValue': 0.5},
            pair_group=1,
            pair_slot=1,
            elo=8.0,
            elo_var=25.0,
            elo_cov=4.25,
            games=40,
            joint_counts=[],
        )
        expected_rho1 = round(4.25 / math.sqrt(16.0 * 25.0), 3)

        # Add pair 2 -> rho2 = 6.0 / sqrt(9 * 16) = 6.0 / 12 = 0.5
        BayesEvaluation.objects.create(
            bayes_run=self.paired_run,
            status=BayesEvaluation.Status.COMPLETED,
            params={'CPuct': 1.2, 'FpuValue': 0.1},
            pair_group=2,
            pair_slot=0,
            elo=5.0,
            elo_var=9.0,
            elo_cov=6.0,
            games=40,
            joint_counts=sample_matrix,
        )
        BayesEvaluation.objects.create(
            bayes_run=self.paired_run,
            status=BayesEvaluation.Status.COMPLETED,
            params={'CPuct': 2.4, 'FpuValue': 0.7},
            pair_group=2,
            pair_slot=1,
            elo=2.0,
            elo_var=16.0,
            elo_cov=6.0,
            games=40,
            joint_counts=[],
        )
        expected_rho2 = round(6.0 / math.sqrt(9.0 * 16.0), 3)

        # Add pair 3 with zero variance -> guarded, must yield elo_rho=None and not count in mean_rho
        ev_zero0 = BayesEvaluation.objects.create(
            bayes_run=self.paired_run,
            status=BayesEvaluation.Status.COMPLETED,
            params={'CPuct': 1.0, 'FpuValue': 0.3},
            pair_group=3,
            pair_slot=0,
            elo=0.0,
            elo_var=0.0,
            elo_cov=1.0,
            games=40,
        )
        BayesEvaluation.objects.create(
            bayes_run=self.paired_run,
            status=BayesEvaluation.Status.COMPLETED,
            params={'CPuct': 3.0, 'FpuValue': 0.8},
            pair_group=3,
            pair_slot=1,
            elo=0.0,
            elo_var=10.0,
            elo_cov=1.0,
            games=40,
        )

        evals_by_id = {
            e['id']: e
            for e in client.get(f'/api/bayes/{self.paired_test.id}/evaluations/').json()['evaluations']
        }
        self.assertEqual(evals_by_id[ev0.id]['elo_rho'], expected_rho1)
        self.assertEqual(evals_by_id[ev1.id]['elo_rho'], expected_rho1)
        self.assertEqual(evals_by_id[ev0.id]['joint_counts'], sample_matrix)
        self.assertIsNone(evals_by_id[ev1.id]['joint_counts'])
        self.assertIsNone(evals_by_id[ev_zero0.id]['elo_rho'])

        summary_full = client.get(f'/api/bayes/{self.paired_test.id}/summary/').json()
        self.assertEqual(summary_full['n_pairs_with_rho'], 2)
        self.assertEqual(summary_full['mean_rho'], round((expected_rho1 + expected_rho2) / 2, 3))

    def test_paired_dispatch_ingest_reclaim_and_watcher_refill(self):
        # Pre-seed 2 queued pairs (pair_group 1 and 2)
        BayesEvaluation.objects.bulk_create([
            BayesEvaluation(bayes_run=self.paired_run, status='QUEUED', params={'CPuct': 1.1, 'FpuValue': 0.2}, pair_group=1, pair_slot=0),
            BayesEvaluation(bayes_run=self.paired_run, status='QUEUED', params={'CPuct': 2.2, 'FpuValue': 0.8}, pair_group=1, pair_slot=1),
            BayesEvaluation(bayes_run=self.paired_run, status='QUEUED', params={'CPuct': 1.5, 'FpuValue': 0.4}, pair_group=2, pair_slot=0),
            BayesEvaluation(bayes_run=self.paired_run, status='QUEUED', params={'CPuct': 3.0, 'FpuValue': 0.6}, pair_group=2, pair_slot=1),
        ])

        workload = {
            'test': {
                'id': self.paired_test.id,
                'type': 'BAYES',
                'dev': {'options': self.paired_test.dev_options},
                'base': {'options': self.paired_test.base_options},
            },
            'distribution': {'runner-count': 1, 'pairs-per-runner': 20},
            'spsa': None,
            'reporting_type': '',
        }
        assign_bayes_workload(self.paired_test, self.machine, workload)

        # Verify exact BAYES_PAIRED wire contract
        self.assertEqual(workload['test']['type'], 'BAYES_PAIRED')
        self.assertEqual(workload['reporting_type'], 'BULK')
        self.assertEqual(workload['spsa'], {})
        self.assertEqual(workload['distribution']['runner-count'], 1)
        self.assertIn('bayes_paired', workload)
        dev_opts = workload['bayes_paired']['dev_options']
        self.assertEqual(len(dev_opts), 2)
        self.assertEqual(workload['test']['dev']['options'], dev_opts[0])
        self.assertIn('CPuct=1.1', dev_opts[0])
        self.assertIn('CPuct=2.2', dev_opts[1])

        assigned = list(
            BayesEvaluation.objects.filter(bayes_run=self.paired_run, status='ASSIGNED').order_by('pair_slot')
        )
        self.assertEqual(len(assigned), 2)
        self.assertEqual((assigned[0].pair_group, assigned[0].pair_slot), (1, 0))
        self.assertEqual((assigned[1].pair_group, assigned[1].pair_slot), (1, 1))

        # Construct a 5x5 paired matrix:
        # Row sums (cand 0 penta): [1, 2, 5, 6, 6] (20 pairs, 40 games)
        # Col sums (cand 1 penta): [2, 3, 6, 5, 4] (20 pairs, 40 games)
        paired_matrix = [
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [0, 2, 3, 0, 0],
            [0, 0, 3, 3, 0],
            [0, 0, 0, 2, 4],
        ]
        # Cand 0: LL=1, LD=2, DD=3, WL=2 (M=5), DW=6, WW=6 -> L=6, D=14, W=20
        # Cand 1: LL=2, LD=3, DD=5, WL=1 (M=6), DW=5, WW=4 -> L=8, D=18, W=14
        paired_trinomial = [[6, 14, 20], [8, 18, 14]]

        expected_elo_a, expected_elo_b, expected_var_a, expected_var_b, expected_cov_ab = (
            paired_bayesian_elo_and_cov(paired_matrix)
        )
        record_bayes_result(
            self.paired_test, self.machine,
            14, 32, 34,  # summed L, D, W
            3, 5, 11, 11, 10,  # summed penta
            paired_matrix=paired_matrix,
            paired_trinomial=paired_trinomial,
        )

        completed = list(
            BayesEvaluation.objects.filter(bayes_run=self.paired_run, status='COMPLETED').order_by('pair_slot')
        )
        self.assertEqual(len(completed), 2)
        ev0, ev1 = completed
        self.assertEqual((ev0.LL, ev0.LD, ev0.DD, ev0.WL, ev0.DW, ev0.WW), (1, 2, 3, 2, 6, 6))
        self.assertEqual((ev1.LL, ev1.LD, ev1.DD, ev1.WL, ev1.DW, ev1.WW), (2, 3, 5, 1, 5, 4))
        self.assertEqual((ev0.losses, ev0.draws, ev0.wins, ev0.games), (6, 14, 20, 40))
        self.assertEqual((ev1.losses, ev1.draws, ev1.wins, ev1.games), (8, 18, 14, 40))
        self.assertAlmostEqual(ev0.elo, expected_elo_a)
        self.assertAlmostEqual(ev1.elo, expected_elo_b)
        self.assertAlmostEqual(ev0.elo_var, expected_var_a)
        self.assertAlmostEqual(ev1.elo_var, expected_var_b)
        self.assertAlmostEqual(ev0.elo_cov, expected_cov_ab)
        self.assertAlmostEqual(ev1.elo_cov, expected_cov_ab)
        self.assertGreater(ev0.elo, ev1.elo)
        self.assertGreater(ev0.elo_cov, 0.0)
        self.assertEqual(ev0.joint_counts, paired_matrix)
        self.assertEqual(ev1.joint_counts, [])
        self.assertFalse(self.paired_test.finished)

        # Reclaiming a stale evaluation abandons both rows in the pair_group together
        old_time = timezone.now() - timezone.timedelta(minutes=30)
        stale0 = BayesEvaluation.objects.create(
            bayes_run=self.paired_run, status='ASSIGNED', params={'CPuct': 1.2, 'FpuValue': 0.1},
            pair_group=9, pair_slot=0, machine=None, assigned_at=old_time,
        )
        stale1 = BayesEvaluation.objects.create(
            bayes_run=self.paired_run, status='ASSIGNED', params={'CPuct': 2.5, 'FpuValue': 0.9},
            pair_group=9, pair_slot=1, machine=self.machine, assigned_at=timezone.now(),
        )
        reclaimed = reclaim_stale_evaluations(self.paired_run, stale_minutes=15)
        self.assertEqual(reclaimed, 2)
        stale0.refresh_from_db()
        stale1.refresh_from_db()
        self.assertEqual(stale0.status, BayesEvaluation.Status.ABANDONED)
        self.assertEqual(stale1.status, BayesEvaluation.Status.ABANDONED)

        # Watcher refills paired queue using unmocked suggest_next_points(..., paired=True)
        did_work = process_bayes_run(self.paired_run.id)
        self.assertTrue(did_work)
        queued = list(
            BayesEvaluation.objects.filter(bayes_run=self.paired_run, status='QUEUED').order_by('pair_group', 'pair_slot')
        )
        self.assertEqual(len(queued), 4)  # 2 pairs = 4 evaluations (remaining budget = 4)
        self.assertEqual(queued[0].pair_group, 10)
        self.assertEqual(queued[0].pair_slot, 0)
        self.assertEqual(queued[1].pair_group, 10)
        self.assertEqual(queued[1].pair_slot, 1)
        self.assertEqual(queued[2].pair_group, 11)
        self.assertEqual(queued[2].pair_slot, 0)
        self.assertEqual(queued[3].pair_group, 11)
        self.assertEqual(queued[3].pair_slot, 1)
        for q in queued:
            self.assertTrue(0.5 <= q.params['CPuct'] <= 4.0)
            self.assertTrue(0.0 <= q.params['FpuValue'] <= 1.0)
