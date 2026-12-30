import json

from django.contrib.auth.models import User
from django.test import Client as DjangoClient
from django.test import RequestFactory, TestCase

from OpenBench.config import OPENBENCH_CONFIG
from OpenBench.gpu.bench import build_bench_matrix, get_pending_bench_workload
from OpenBench.gpu.scaling import (
    annotate_machine,
    annotate_machines,
    get_workload_gpu_info,
    parse_gpu_scales_input,
    resolve_gpu_speed,
    resolve_scale_factor,
    save_test_gpu_scale,
    valid_gpu_regex,
    verify_gpu_scale_fields,
)
from OpenBench.models import (
    BenchJob,
    BenchResult,
    Book,
    Engine,
    EngineConfig,
    GPUScale,
    Machine,
    Network,
    Profile,
    Result,
    ServerState,
    Test,
    TestGPUScale,
)
from OpenBench.workloads.get_workload import (
    get_workload,
    valid_machine_regexes,
    workload_to_dictionary,
)
from OpenBench.workloads.verify_workload import verify_test_creation
from OpenBench.workloads.view_workload import fetch_result_summaries


def _make_machine_info(gpu_name='NVIDIA GeForce RTX 4090', cpu_name='AMD Ryzen 9', supported=None):
    return {
        'client_ver': OPENBENCH_CONFIG['client_version'],
        'OPENBENCH_CONFIG_CHECKSUM': ServerState.checksum(),
        'concurrency': 2,
        'physical_cores': 2,
        'sockets': 1,
        'syzygy_max': 6,
        'supported': supported if supported is not None else ['lc0'],
        'cpu_name': cpu_name,
        'isa_name': 'AVX2',
        'uarch_name': 'Zen4',
        'gpu_name': gpu_name,
        'os_name': 'Linux',
        'cpu_flags': ['POPCNT', 'AVX2'],
        'compilers': {'lc0': 'g++'},
        'tokens': {},
    }


class GPUScalingUnitTests(TestCase):

    def setUp(self):
        self.user = User.objects.create_user('tester', 't@example.com', 'pass123')
        self.profile = Profile.objects.create(user=self.user, enabled=True, approver=True)
        self.engine_cfg = EngineConfig.objects.create(
            name='lc0',
            source='https://github.com/LeelaChessZero/lc0',
            nps=10000,
            build_path='src',
            build_compilers='g++',
            build_cpuflags='POPCNT',
            build_systems='Linux',
        )
        self.book = Book.objects.create(
            name='UHO.epd',
            source='https://example.com/UHO.epd',
            sha='abc123',
        )
        self.dev = Engine.objects.create(name='dev-br', source='https://api.github.com/repos/u/r/zipball/111', sha='1' * 40, bench=1234)
        self.base = Engine.objects.create(name='base-br', source='https://api.github.com/repos/u/r/zipball/222', sha='2' * 40, bench=1234)

    def _create_test(self, scale_method='GPU', scale_nps=0):
        return Test.objects.create(
            author='tester',
            book_name='UHO.epd',
            dev=self.dev,
            dev_repo='https://github.com/LeelaChessZero/lc0',
            dev_engine='lc0',
            dev_options='Threads=1 Hash=64',
            dev_time_control='10.0+0.10',
            base=self.base,
            base_repo='https://github.com/LeelaChessZero/lc0',
            base_engine='lc0',
            base_options='Threads=1 Hash=64',
            base_time_control='10.0+0.10',
            workload_size=8,
            priority=0,
            throughput=100,
            scale_method=scale_method,
            scale_nps=scale_nps,
            approved=True,
        )

    def test_parse_gpu_scales_input(self):
        self.assertEqual(parse_gpu_scales_input(''), {})
        self.assertEqual(
            parse_gpu_scales_input('# comment\nRTX 4090 = 1.0\nRTX 3090=0.52\n\n'),
            {'RTX 4090': 1.0, 'RTX 3090': 0.52},
        )
        self.assertEqual(
            parse_gpu_scales_input('{"RTX 4090": 1.0, "A100": 1.4}'),
            {'RTX 4090': 1.0, 'A100': 1.4},
        )
        for bad in ('no_equals_here', 'RTX 4090=0', 'RTX 4090=-1.5', 'RTX 4090=abc', '{"A": -2}', '[1, 2]', '=1.0'):
            with self.assertRaises(ValueError):
                parse_gpu_scales_input(bad)

    def test_resolve_gpu_speed_priority_length_and_fallback(self):
        GPUScale.objects.create(pattern='RTX 40', speed=0.8, priority=0)
        GPUScale.objects.create(pattern='RTX 4090', speed=1.0, priority=0)
        GPUScale.objects.create(pattern='GeForce', speed=0.5, priority=10)

        # Higher priority wins over longer pattern
        speed, matched, pat = resolve_gpu_speed('NVIDIA GeForce RTX 4090')
        self.assertTrue(matched)
        self.assertAlmostEqual(speed, 0.5)
        self.assertEqual(pat, 'GeForce')

        # Without the high-priority rule, longest pattern wins
        GPUScale.objects.filter(pattern='GeForce').delete()
        speed, matched, pat = resolve_gpu_speed('NVIDIA GeForce RTX 4090')
        self.assertTrue(matched)
        self.assertAlmostEqual(speed, 1.0)
        self.assertEqual(pat, 'RTX 4090')

        # Case-insensitive & regex matching
        GPUScale.objects.create(pattern=r'A100.*80GB', speed=1.5, priority=5)
        speed, matched, pat = resolve_gpu_speed('nvidia a100-sxm4-80gb')
        self.assertTrue(matched)
        self.assertAlmostEqual(speed, 1.5)
        self.assertEqual(pat, r'A100.*80GB')

        # Per-test overrides beat DB rules (longest override first)
        speed, matched, pat = resolve_gpu_speed(
            'NVIDIA GeForce RTX 4090',
            overrides={'RTX 40': 0.75, 'RTX 4090': 1.25},
        )
        self.assertTrue(matched)
        self.assertAlmostEqual(speed, 1.25)
        self.assertEqual(pat, 'RTX 4090')

        # Unmatched falls back to 1.0 with matched=False
        speed, matched, pat = resolve_gpu_speed('Intel Arc A770')
        self.assertFalse(matched)
        self.assertAlmostEqual(speed, 1.0)
        self.assertEqual(pat, '')

    def test_resolve_scale_factor_and_workload_to_dictionary(self):
        GPUScale.objects.create(pattern='RTX 4090', speed=2.0, priority=1)
        test = self._create_test(scale_method='GPU', scale_nps=0)
        TestGPUScale.objects.create(test=test, overrides={'RTX 3090': 0.5}, gpu_regex='RTX')

        m_4090 = Machine.objects.create(user=self.user, info=_make_machine_info('NVIDIA GeForce RTX 4090'))
        m_3090 = Machine.objects.create(user=self.user, info=_make_machine_info('NVIDIA GeForce RTX 3090'))
        m_uncal = Machine.objects.create(user=self.user, info=_make_machine_info('NVIDIA RTX A5000'))
        m_other = Machine.objects.create(user=self.user, info=_make_machine_info('AMD Radeon RX 7900'))

        # GPU regex filtering
        self.assertTrue(valid_gpu_regex(test, m_4090))
        self.assertTrue(valid_machine_regexes(test, m_4090))
        self.assertFalse(valid_gpu_regex(test, m_other))
        self.assertFalse(valid_machine_regexes(test, m_other))

        # Calibrated via DB
        sf, fb = resolve_scale_factor(test, m_4090)
        self.assertAlmostEqual(sf, 0.5)
        self.assertFalse(fb)

        # Calibrated via per-test override
        sf, fb = resolve_scale_factor(test, m_3090)
        self.assertAlmostEqual(sf, 2.0)
        self.assertFalse(fb)

        # Uncalibrated fallback
        sf, fb = resolve_scale_factor(test, m_uncal)
        self.assertAlmostEqual(sf, 1.0)
        self.assertTrue(fb)

        # workload_to_dictionary populates scale_factor & gpu_scale_fallback
        res_4090 = Result.objects.create(test=test, machine=m_4090)
        wl = workload_to_dictionary(test, res_4090, m_4090)
        self.assertAlmostEqual(wl['test']['scale_factor'], 0.5)
        self.assertFalse(wl['test']['gpu_scale_fallback'])

        res_uncal = Result.objects.create(test=test, machine=m_uncal)
        wl_uncal = workload_to_dictionary(test, res_uncal, m_uncal)
        self.assertAlmostEqual(wl_uncal['test']['scale_factor'], 1.0)
        self.assertTrue(wl_uncal['test']['gpu_scale_fallback'])

        # Non-GPU scale method returns (None, False) and omits scale_factor
        base_test = self._create_test(scale_method='BASE', scale_nps=10000)
        self.assertEqual(resolve_scale_factor(base_test, m_4090), (None, False))
        res_base = Result.objects.create(test=base_test, machine=m_4090)
        wl_base = workload_to_dictionary(base_test, res_base, m_4090)
        self.assertNotIn('scale_factor', wl_base['test'])

    def test_gpu_vs_cpu_workload_to_dictionary(self):
        GPUScale.objects.create(pattern='RTX 4090', speed=2.0, priority=1)
        leela_cfg = EngineConfig.objects.create(
            name='Leela',
            source='https://github.com/LeelaChessZero/lc0',
            nps=0,
            build_path='src',
            build_compilers='g++',
            build_cpuflags='POPCNT',
            build_systems='Linux',
        )
        sf_cfg = EngineConfig.objects.create(
            name='Stockfish',
            source='https://github.com/AndyGrant/Stockfish',
            nps=793267,
            build_path='src',
            build_compilers='g++',
            build_cpuflags='POPCNT',
            build_systems='Linux',
        )
        test = Test.objects.create(
            author='tester',
            book_name='UHO.epd',
            dev=self.dev,
            dev_repo=leela_cfg.source,
            dev_engine='Leela',
            dev_options='Threads=1 Hash=64',
            dev_time_control='10.0+0.10',
            base=self.base,
            base_repo=sf_cfg.source,
            base_engine='Stockfish',
            base_options='Threads=1 Hash=64',
            base_time_control='10.0+0.10',
            workload_size=8,
            priority=0,
            throughput=100,
            scale_method='GPU',
            scale_nps=0,
            approved=True,
        )
        m_4090 = Machine.objects.create(
            user=self.user,
            info=_make_machine_info('NVIDIA GeForce RTX 4090', supported=['Leela', 'Stockfish']),
        )
        res = Result.objects.create(test=test, machine=m_4090)
        wl = workload_to_dictionary(test, res, m_4090)

        self.assertEqual(wl['test']['scale_method'], 'GPU')
        self.assertAlmostEqual(wl['test']['scale_factor'], 0.5)
        self.assertFalse(wl['test']['gpu_scale_fallback'])
        self.assertEqual(wl['test']['dev']['scale_nps'], 0)
        self.assertEqual(wl['test']['base']['scale_nps'], 793267)

    def test_verify_gpu_scale_skips_scale_nps(self):
        rf = RequestFactory()
        post_data = {
            'dev_engine': 'lc0',
            'dev_repo': 'https://github.com/LeelaChessZero/lc0',
            'dev_network': '',
            'dev_options': 'Threads=1 Hash=64',
            'dev_time_control': '10.0+0.1',
            'base_engine': 'lc0',
            'base_repo': 'https://github.com/LeelaChessZero/lc0',
            'base_network': '',
            'base_options': 'Threads=1 Hash=64',
            'base_time_control': '10.0+0.1',
            'book_name': 'UHO.epd',
            'upload_pgns': 'FALSE',
            'test_mode': 'SPRT',
            'test_bounds': '[0.00, 5.00]',
            'test_confidence': '[0.05, 0.05]',
            'test_max_games': '0',
            'priority': '0',
            'throughput': '100',
            'syzygy_wdl': 'OPTIONAL',
            'workload_size': '8',
            'scale_method': 'GPU',
            'scale_nps': '',
            'gpu_regex': 'RTX.*',
            'gpu_scales': 'RTX 4090=1.0\nRTX 3090=0.5',
            'isa_regex': '.',
            'uarch_regex': '.',
            'syzygy_adj': 'OPTIONAL',
            'win_adj': 'None',
            'draw_adj': 'None',
        }
        req = rf.post('/test/new/', post_data)
        errors = []
        verify_test_creation(errors, req)
        self.assertEqual(errors, [])

        # Invalid gpu_scales produces an error
        bad_post = dict(post_data, gpu_scales='RTX 4090=-1.0', gpu_regex='[invalid')
        bad_req = rf.post('/test/new/', bad_post)
        bad_errors = []
        verify_gpu_scale_fields(bad_errors, bad_req)
        self.assertEqual(len(bad_errors), 2)

        # save_test_gpu_scale persists TestGPUScale
        test = self._create_test(scale_method='GPU', scale_nps=0)
        save_test_gpu_scale(test, req)
        cfg = TestGPUScale.objects.get(test=test)
        self.assertEqual(cfg.gpu_regex, 'RTX.*')
        self.assertEqual(cfg.overrides, {'RTX 4090': 1.0, 'RTX 3090': 0.5})

    def test_annotate_machines_and_workload_gpu_info_and_summaries(self):
        GPUScale.objects.create(pattern='RTX 4090', speed=1.25)
        m1 = Machine.objects.create(user=self.user, info=_make_machine_info('NVIDIA RTX 4090'))
        m2 = Machine.objects.create(user=self.user, info=_make_machine_info('NVIDIA RTX 2060'))

        annotated = annotate_machines([m1, m2])
        self.assertEqual(annotated[0].gpu_name, 'NVIDIA RTX 4090')
        self.assertAlmostEqual(annotated[0].gpu_speed, 1.25)
        self.assertFalse(annotated[0].gpu_uncalibrated)
        self.assertEqual(annotated[1].gpu_name, 'NVIDIA RTX 2060')
        self.assertAlmostEqual(annotated[1].gpu_speed, 1.0)
        self.assertTrue(annotated[1].gpu_uncalibrated)

        single = annotate_machine(Machine.objects.get(id=m2.id))
        self.assertTrue(single.gpu_uncalibrated)

        test = self._create_test(scale_method='GPU', scale_nps=0)
        Result.objects.create(test=test, machine=m1, games=10, DD=5)
        Result.objects.create(test=test, machine=m2, games=10, DW=5)

        info = get_workload_gpu_info(test)
        self.assertTrue(info['is_gpu_scaled'])
        self.assertEqual(info['uncalibrated_gpus'], ['NVIDIA RTX 2060'])

        summaries = fetch_result_summaries(test)
        self.assertIn('gpu_name', summaries)
        gpu_keys = {row['key'] for row in summaries['gpu_name']}
        self.assertEqual(gpu_keys, {'NVIDIA RTX 4090', 'NVIDIA RTX 2060'})


class GPUBenchmarkTests(TestCase):

    def setUp(self):
        self.user = User.objects.create_user('benchuser', 'b@example.com', 'pass123')
        self.profile = Profile.objects.create(user=self.user, enabled=True, approver=True)
        self.engine_cfg = EngineConfig.objects.create(
            name='lc0',
            source='https://github.com/LeelaChessZero/lc0',
            nps=10000,
            build_path='src',
            build_compilers='g++',
            build_cpuflags='POPCNT',
            build_systems='Linux',
        )
        self.network = Network.objects.create(
            name='BT4-1024',
            sha256='deadbeef',
            engine='lc0',
            author='benchuser',
            default=True,
        )
        self.machine1 = Machine.objects.create(
            user=self.user,
            secret='sec1',
            info=_make_machine_info('NVIDIA RTX 4090', 'AMD EPYC 7763'),
        )
        self.machine2 = Machine.objects.create(
            user=self.user,
            secret='sec2',
            info=_make_machine_info('NVIDIA RTX 4090', 'AMD EPYC 7763'),
        )
        self.machine3 = Machine.objects.create(
            user=self.user,
            secret='sec3',
            info=_make_machine_info('NVIDIA RTX 3090', 'Intel Xeon'),
        )

    def test_bench_dispatch_dedup_and_client_submission(self):
        job = BenchJob.objects.create(
            label='BT4 Startpos',
            author='benchuser',
            engine='lc0',
            repo='https://github.com/LeelaChessZero/lc0',
            branch='master',
            sha='a' * 40,
            network='deadbeef',
            netname='BT4-1024',
            options='Backend=cuda-fp16',
            fen='',
            moves='e2e4 e7e5',
            go_args='movetime 5000',
            warmup_go_args='nodes 500',
            gpu_regex='RTX',
            cpu_regex='.',
            per_hardware=True,
            active=True,
        )

        # Dispatch via get_pending_bench_workload and get_workload
        wl = get_pending_bench_workload(self.machine1)
        self.assertIsNotNone(wl)
        self.assertEqual(wl['test']['type'], 'GPU_BENCH')
        self.assertEqual(wl['test']['dev']['sha'], 'a' * 40)
        self.assertEqual(wl['test']['dev']['network'], 'deadbeef')
        self.assertEqual(wl['bench_job']['id'], job.id)
        self.assertEqual(wl['bench_job']['moves'], 'e2e4 e7e5')

        rf = RequestFactory()
        gw = get_workload(rf.post('/clientGetWorkload/'), self.machine1)
        self.assertEqual(gw['workload']['test']['type'], 'GPU_BENCH')

        # Submit result via clientSubmitGPUBench
        client = DjangoClient()
        resp = client.post('/clientSubmitGPUBench/', {
            'machine_id': self.machine1.id,
            'secret': 'sec1',
            'job_id': job.id,
            'nps': 40000,
            'nodes': 200000,
            'time_ms': 5000,
            'gpu_name': 'NVIDIA RTX 4090',
            'cpu_name': 'AMD EPYC 7763',
            'error': '',
        })
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {'status': 'ok'})
        self.assertEqual(BenchResult.objects.count(), 1)

        # per_hardware=True skips machine2 with identical (gpu_name, cpu_name), but still dispatches to machine3
        self.assertIsNone(get_pending_bench_workload(self.machine2))
        self.assertIsNotNone(get_pending_bench_workload(self.machine3))

        # per_hardware=False dispatches to machine2 (different machine id)
        job.per_hardware = False
        job.save()
        self.assertIsNone(get_pending_bench_workload(self.machine1))
        self.assertIsNotNone(get_pending_bench_workload(self.machine2))

    def test_build_bench_matrix(self):
        job = BenchJob.objects.create(
            label='BT4 Midgame',
            author='benchuser',
            engine='lc0',
            repo='https://github.com/LeelaChessZero/lc0',
            branch='master',
            sha='b' * 40,
            active=True,
        )
        BenchResult.objects.create(job=job, gpu_name='RTX 4090', cpu_name='CPU-A', nps=38000, nodes=380000, time_ms=10000)
        BenchResult.objects.create(job=job, gpu_name='RTX 4090', cpu_name='CPU-B', nps=42000, nodes=420000, time_ms=10000)
        BenchResult.objects.create(job=job, gpu_name='RTX 3090', cpu_name='CPU-A', nps=20000, nodes=200000, time_ms=10000)
        BenchResult.objects.create(job=job, gpu_name='RTX 3090', cpu_name='CPU-A', nps=0, error='OOM')

        matrix = build_bench_matrix([job], split_by_cpu=False, ref_gpu='RTX 4090')
        self.assertEqual(matrix['ref_gpu'], 'RTX 4090')
        self.assertEqual(len(matrix['rows']), 2)

        row_map = {r['key']: r for r in matrix['rows']}
        self.assertEqual(row_map['RTX 4090']['cells'][0]['nps'], 40000)
        self.assertAlmostEqual(row_map['RTX 4090']['cells'][0]['rel_speed'], 1.0)
        self.assertEqual(row_map['RTX 3090']['cells'][0]['nps'], 20000)
        self.assertAlmostEqual(row_map['RTX 3090']['cells'][0]['rel_speed'], 0.5)
        self.assertEqual(row_map['RTX 3090']['cells'][0]['errors'], 1)
        self.assertEqual(row_map['RTX 3090']['cells'][0]['last_error'], 'OOM')
        self.assertIn('RTX 4090=1.0000', matrix['columns'][0]['snippet'])
        self.assertIn('RTX 3090=0.5000', matrix['columns'][0]['snippet'])

        # Transposed aliases: job_rows x gpu_columns
        self.assertEqual(len(matrix['job_rows']), 1)
        self.assertEqual(len(matrix['gpu_columns']), 2)
        jr_cells = {c['gpu_name']: c for c in matrix['job_rows'][0]['cells']}
        self.assertEqual(jr_cells['RTX 4090']['nps'], 40000)
        self.assertTrue(jr_cells['RTX 4090']['is_ref'])
        self.assertAlmostEqual(jr_cells['RTX 3090']['rel_speed'], 0.5)
        self.assertEqual(jr_cells['RTX 3090']['errors'], 1)

        # split_by_cpu separates RTX 4090 on CPU-A vs CPU-B
        split_matrix = build_bench_matrix([job], split_by_cpu=True)
        self.assertEqual(len(split_matrix['rows']), 3)


class GPUViewsTests(TestCase):

    def setUp(self):
        self.user = User.objects.create_user('approver', 'a@example.com', 'pass123')
        self.profile = Profile.objects.create(user=self.user, enabled=True, approver=True)
        self.regular = User.objects.create_user('regular', 'r@example.com', 'pass123')
        Profile.objects.create(user=self.regular, enabled=True, approver=False)

        self.engine_cfg = EngineConfig.objects.create(
            name='lc0',
            source='https://github.com/LeelaChessZero/lc0',
            nps=10000,
            build_path='src',
            build_compilers='g++',
            build_cpuflags='POPCNT',
            build_systems='Linux',
        )
        Book.objects.create(name='UHO.epd', source='https://example.com/UHO.epd', sha='abc123')
        self.machine = Machine.objects.create(
            user=self.user,
            info=_make_machine_info('NVIDIA RTX 4080'),
        )
        self.client = DjangoClient()
        self.client.login(username='approver', password='pass123')

    def test_gpu_scales_crud_and_permissions(self):
        resp = self.client.get('/gpu/scales/')
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'NVIDIA RTX 4080')

        # Add
        resp = self.client.post('/gpu/scales/', {
            'action': 'add',
            'pattern': 'RTX 4080',
            'speed': '0.85',
            'priority': '5',
            'notes': 'Initial calibration',
        })
        self.assertEqual(resp.status_code, 302)
        scale = GPUScale.objects.get(pattern='RTX 4080')
        self.assertAlmostEqual(scale.speed, 0.85)
        self.assertEqual(scale.priority, 5)

        # Update
        resp = self.client.post('/gpu/scales/', {
            'action': 'update',
            'scale_id': scale.id,
            'pattern': 'RTX 4080',
            'speed': '0.9',
            'priority': '10',
            'notes': 'Updated',
        })
        self.assertEqual(resp.status_code, 302)
        scale.refresh_from_db()
        self.assertAlmostEqual(scale.speed, 0.9)
        self.assertEqual(scale.priority, 10)

        # Non-approver cannot delete
        non_approver = DjangoClient()
        non_approver.login(username='regular', password='pass123')
        non_approver.post('/gpu/scales/', {'action': 'delete', 'scale_id': scale.id})
        self.assertTrue(GPUScale.objects.filter(id=scale.id).exists())

        # Approver deletes
        self.client.post('/gpu/scales/', {'action': 'delete', 'scale_id': scale.id})
        self.assertFalse(GPUScale.objects.filter(id=scale.id).exists())

    def test_gpu_benchmarks_views_and_sync_scales(self):
        # Create job with explicit SHA (avoids external GitHub call)
        resp = self.client.post('/gpu/benchmarks/', {
            'action': 'create',
            'label': 'T80 Bench',
            'engine': 'lc0',
            'repo': 'https://github.com/LeelaChessZero/lc0',
            'branch': 'master',
            'sha': 'c' * 40,
            'network': '',
            'options': 'Backend=cuda-fp16',
            'fen': '',
            'moves': 'e2e4',
            'go_args': 'movetime 5000',
            'warmup_go_args': 'nodes 500',
            'gpu_regex': '.',
            'cpu_regex': '.',
            'per_hardware': 'on',
        })
        self.assertEqual(resp.status_code, 302)
        job = BenchJob.objects.get(label='T80 Bench')
        self.assertTrue(job.active)

        BenchResult.objects.create(job=job, gpu_name='RTX 4090', cpu_name='EPYC', nps=50000, nodes=250000, time_ms=5000)
        BenchResult.objects.create(job=job, gpu_name='RTX 3090', cpu_name='EPYC', nps=25000, nodes=125000, time_ms=5000)

        # GET matrix page
        resp = self.client.get('/gpu/benchmarks/?split_by_cpu=0&ref_gpu=RTX+4090')
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'T80 Bench')
        self.assertContains(resp, 'RTX 4090')

        # Sync scales from job
        resp = self.client.post('/gpu/benchmarks/', {
            'action': 'sync_scales',
            'job_id': job.id,
            'ref_gpu': 'RTX 4090',
        })
        self.assertEqual(resp.status_code, 302)
        self.assertAlmostEqual(GPUScale.objects.get(pattern='RTX 4090').speed, 1.0)
        self.assertAlmostEqual(GPUScale.objects.get(pattern='RTX 3090').speed, 0.5)

        # Sync scales when ref_gpu carries split_by_cpu "<gpu> | <cpu>" suffix
        resp = self.client.post('/gpu/benchmarks/', {
            'action': 'sync_scales',
            'job_id': job.id,
            'ref_gpu': 'RTX 3090 | EPYC',
        })
        self.assertEqual(resp.status_code, 302)
        self.assertAlmostEqual(GPUScale.objects.get(pattern='RTX 3090').speed, 1.0)
        self.assertAlmostEqual(GPUScale.objects.get(pattern='RTX 4090').speed, 2.0)

        # Toggle & delete
        self.client.post('/gpu/benchmarks/', {'action': 'toggle', 'job_id': job.id})
        job.refresh_from_db()
        self.assertFalse(job.active)

        self.client.post('/gpu/benchmarks/', {'action': 'delete', 'job_id': job.id})
        self.assertFalse(BenchJob.objects.filter(id=job.id).exists())

    def test_upstream_pages_render_with_gpu_context(self):
        # Include a legacy v57 machine whose info dict has no 'gpu_name' key
        legacy_info = _make_machine_info('NVIDIA RTX 4080')
        legacy_info.pop('gpu_name', None)
        legacy_machine = Machine.objects.create(user=self.user, info=legacy_info)

        # /machines/ and /machines/<id>/
        self.assertEqual(self.client.get('/machines/').status_code, 200)
        resp_m = self.client.get('/machines/%d/' % self.machine.id)
        self.assertEqual(resp_m.status_code, 200)
        self.assertContains(resp_m, 'NVIDIA RTX 4080')
        resp_legacy = self.client.get('/machines/%d/' % legacy_machine.id)
        self.assertEqual(resp_legacy.status_code, 200)
        self.assertContains(resp_legacy, 'Unknown')

        # /test/new/ and /tune/new/
        resp_tn = self.client.get('/test/new/')
        self.assertEqual(resp_tn.status_code, 200)
        self.assertContains(resp_tn, 'GPU Relative Speed')
        self.assertEqual(self.client.get('/tune/new/').status_code, 200)

        # /test/<id>/ with GPU scaling and uncalibrated GPU warning
        dev = Engine.objects.create(name='dev', source='https://api.github.com/repos/u/r/zipball/1', sha='1' * 40, bench=1)
        base = Engine.objects.create(name='base', source='https://api.github.com/repos/u/r/zipball/2', sha='2' * 40, bench=1)
        test = Test.objects.create(
            author='approver',
            book_name='UHO.epd',
            dev=dev,
            dev_repo='https://github.com/LeelaChessZero/lc0',
            dev_engine='lc0',
            dev_options='Threads=1 Hash=64',
            dev_time_control='10.0+0.10',
            base=base,
            base_repo='https://github.com/LeelaChessZero/lc0',
            base_engine='lc0',
            base_options='Threads=1 Hash=64',
            base_time_control='10.0+0.10',
            workload_size=8,
            priority=0,
            throughput=100,
            scale_method='GPU',
            scale_nps=0,
            approved=True,
        )
        Result.objects.create(test=test, machine=self.machine, games=4, DD=2)
        resp_w = self.client.get('/test/%d/' % test.id)
        self.assertEqual(resp_w.status_code, 200)
        self.assertContains(resp_w, 'GPU Relative Speed')
        self.assertContains(resp_w, 'NVIDIA RTX 4080')
