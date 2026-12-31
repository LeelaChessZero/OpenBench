import math
import random

import numpy as np
from django.contrib.auth.models import User
from django.test import Client as DjangoClient
from django.test import TestCase

from OpenBench.bayes.optimizer import (
    MAX_BAYES_PARAMS,
    compute_model_and_plot_data,
    format_bayes_inputs,
    merge_uci_options,
    parse_bayes_inputs,
    suggest_next_points,
)
from OpenBench.bayes.stats import bayesian_elo_and_variance, reconstruct_hexanomial
from OpenBench.bayes.watcher import process_bayes_run, serialize_param_specs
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

        pair_resp = client.get(f'/api/bayes/{self.test_obj.id}/plots/?pair=0,1')
        self.assertEqual(pair_resp.status_code, 200)
        self.assertIn('grid', pair_resp.json())

        page_resp = client.get(f'/tune/{self.test_obj.id}/')
        self.assertEqual(page_resp.status_code, 200)
        self.assertContains(page_resp, 'bayes-dashboard')
        self.assertContains(page_resp, 'Copy Best Params')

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
