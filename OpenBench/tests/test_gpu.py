from django.contrib.auth.models import User
from django.test import Client as DjangoClient
from django.test import RequestFactory, TestCase

from OpenBench.config import OPENBENCH_CONFIG
from OpenBench.gpu.bench import build_bench_matrix, get_pending_bench_workload
from OpenBench.gpu.scaling import (
    attach_gpu_name,
    attach_gpu_names,
    get_workload_gpu_regex,
    save_test_gpu_regex,
    valid_gpu_regex,
    verify_gpu_regex,
)
from OpenBench.models import (
    BenchJob,
    BenchResult,
    Book,
    Engine,
    EngineConfig,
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


class GPURegexAndScalingTests(TestCase):

    def setUp(self):
        self.user = User.objects.create_user('tester', 't@example.com', 'pass123')
        self.profile = Profile.objects.create(user=self.user, enabled=True, approver=True)
        self.engine_cfg = EngineConfig.objects.create(
            name='lc0',
            source='https://github.com/LeelaChessZero/lc0',
            nps=0,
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

    def _create_test(self, scale_method='BASE', scale_nps=0):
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

    def test_gpu_regex_filtering_and_validation(self):
        test = self._create_test(scale_method='BASE', scale_nps=0)
        self.assertEqual(get_workload_gpu_regex(test), '.')

        TestGPUScale.objects.create(test=test, gpu_regex='RTX')
        self.assertEqual(get_workload_gpu_regex(test), 'RTX')

        m_rtx = Machine.objects.create(user=self.user, info=_make_machine_info('NVIDIA GeForce RTX 4090'))
        m_amd = Machine.objects.create(user=self.user, info=_make_machine_info('AMD Radeon RX 7900'))

        self.assertTrue(valid_gpu_regex(test, m_rtx))
        self.assertTrue(valid_machine_regexes(test, m_rtx))
        self.assertFalse(valid_gpu_regex(test, m_amd))
        self.assertFalse(valid_machine_regexes(test, m_amd))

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
            'scale_method': 'BASE',
            'scale_nps': '0',
            'gpu_regex': 'RTX.*',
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

        # Invalid gpu_regex produces an error
        bad_req = rf.post('/test/new/', dict(post_data, gpu_regex='[invalid'))
        bad_errors = []
        verify_gpu_regex(bad_errors, bad_req)
        self.assertEqual(len(bad_errors), 1)

        # save_test_gpu_regex persists TestGPUScale
        test2 = self._create_test(scale_method='BASE', scale_nps=0)
        save_test_gpu_regex(test2, req)
        self.assertEqual(TestGPUScale.objects.get(test=test2).gpu_regex, 'RTX.*')

    def test_gpu_vs_cpu_workload_to_dictionary_network_scale_nps(self):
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
        Network.objects.create(
            name='t3d-net',
            sha256='baa56002',
            engine='Leela',
            author='tester',
            scale_nps=45000,
        )
        test = Test.objects.create(
            author='tester',
            book_name='UHO.epd',
            dev=self.dev,
            dev_repo=leela_cfg.source,
            dev_engine='Leela',
            dev_options='Threads=1 Hash=64',
            dev_network='baa56002',
            dev_netname='t3d-net',
            dev_time_control='10.0+0.10',
            base=self.base,
            base_repo=sf_cfg.source,
            base_engine='Stockfish',
            base_options='Threads=1 Hash=64',
            base_time_control='10.0+0.10',
            workload_size=8,
            priority=0,
            throughput=100,
            scale_method='BASE',
            scale_nps=45000,
            approved=True,
        )
        m_4090 = Machine.objects.create(
            user=self.user,
            info=_make_machine_info('NVIDIA GeForce RTX 4090', supported=['Leela', 'Stockfish']),
        )
        res = Result.objects.create(test=test, machine=m_4090)
        wl = workload_to_dictionary(test, res, m_4090)

        self.assertEqual(wl['test']['scale_method'], 'BASE')
        self.assertEqual(wl['test']['scale_nps'], 45000)
        self.assertNotIn('scale_factor', wl['test'])
        self.assertEqual(wl['test']['dev']['scale_nps'], 45000)
        self.assertEqual(wl['test']['base']['scale_nps'], 793267)

    def test_attach_gpu_names_and_result_summaries(self):
        m1 = Machine.objects.create(user=self.user, info=_make_machine_info('NVIDIA RTX 4090'))
        legacy_info = _make_machine_info('NVIDIA RTX 2060')
        legacy_info.pop('gpu_name', None)
        m2 = Machine.objects.create(user=self.user, info=legacy_info)

        annotated = attach_gpu_names([m1, m2])
        self.assertEqual(annotated[0].gpu_name, 'NVIDIA RTX 4090')
        self.assertEqual(annotated[1].gpu_name, 'Unknown')
        self.assertEqual(attach_gpu_name(Machine.objects.get(id=m2.id)).gpu_name, 'Unknown')

        test = self._create_test(scale_method='BASE', scale_nps=0)
        Result.objects.create(test=test, machine=m1, games=10, DD=5)
        Result.objects.create(test=test, machine=m2, games=10, DW=5)

        summaries = fetch_result_summaries(test)
        self.assertIn('gpu_name', summaries)
        gpu_keys = {row['key'] for row in summaries['gpu_name']}
        self.assertEqual(gpu_keys, {'NVIDIA RTX 4090', 'Unknown'})


class GPUBenchmarkTests(TestCase):

    def setUp(self):
        self.user = User.objects.create_user('benchuser', 'b@example.com', 'pass123')
        self.profile = Profile.objects.create(user=self.user, enabled=True, approver=True)
        self.engine_cfg = EngineConfig.objects.create(
            name='lc0',
            source='https://github.com/LeelaChessZero/lc0',
            nps=0,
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

        # per_hardware=True skips machine2 with identical (gpu_name, cpu_name), still dispatches to machine3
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
            network='deadbeef',
            netname='BT4-1024',
            active=True,
        )
        self.network.scale_nps = 35000
        self.network.save(update_fields=['scale_nps'])
        BenchResult.objects.create(job=job, gpu_name='RTX 4090', cpu_name='CPU-A', nps=38000, nodes=380000, time_ms=10000)
        BenchResult.objects.create(job=job, gpu_name='RTX 4090', cpu_name='CPU-B', nps=42000, nodes=420000, time_ms=10000)
        BenchResult.objects.create(job=job, gpu_name='RTX 3090', cpu_name='CPU-A', nps=20000, nodes=200000, time_ms=10000)
        BenchResult.objects.create(job=job, gpu_name='RTX 3090', cpu_name='CPU-A', nps=0, error='OOM')

        matrix = build_bench_matrix([job], split_by_cpu=False, ref_gpu='RTX 4090')
        self.assertEqual(matrix['ref_gpu'], 'RTX 4090')
        self.assertEqual(len(matrix['rows']), 2)
        self.assertEqual(len(matrix['job_rows']), 1)
        self.assertEqual(matrix['job_rows'][0]['network_scale_nps'], 35000)
        self.assertEqual(len(matrix['gpu_columns']), 2)

        jr_cells = {c['gpu_name']: c for c in matrix['job_rows'][0]['cells']}
        self.assertEqual(jr_cells['RTX 4090']['nps'], 40000)
        self.assertTrue(jr_cells['RTX 4090']['is_ref'])
        self.assertAlmostEqual(jr_cells['RTX 3090']['rel_speed'], 0.5)
        self.assertEqual(jr_cells['RTX 3090']['errors'], 1)
        self.assertEqual(jr_cells['RTX 3090']['last_error'], 'OOM')

        split_matrix = build_bench_matrix([job], split_by_cpu=True)
        self.assertEqual(len(split_matrix['gpu_columns']), 3)


class GPUViewsTests(TestCase):

    def setUp(self):
        self.user = User.objects.create_user('approver', 'a@example.com', 'pass123')
        self.profile = Profile.objects.create(user=self.user, enabled=True, approver=True)
        self.engine_cfg = EngineConfig.objects.create(
            name='lc0',
            source='https://github.com/LeelaChessZero/lc0',
            nps=0,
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

    def test_gpu_benchmarks_views(self):
        net = Network.objects.create(
            name='T80-net',
            sha256='feedface',
            engine='lc0',
            author='approver',
            scale_nps=0,
        )
        regular = User.objects.create_user('regular', 'r@example.com', 'pass123')
        Profile.objects.create(user=regular, enabled=True, approver=False)

        resp = self.client.post('/gpu/benchmarks/', {
            'action': 'create',
            'label': 'T80 Bench',
            'engine': 'lc0',
            'repo': 'https://github.com/LeelaChessZero/lc0',
            'branch': 'master',
            'sha': 'c' * 40,
            'network': 'feedface',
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

        resp = self.client.get('/gpu/benchmarks/?split_by_cpu=0&ref_gpu=RTX+4090')
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, 'T80 Bench')
        self.assertContains(resp, 'RTX 4090')

        # Non-manager cannot set network target NPS
        reg_client = DjangoClient()
        reg_client.login(username='regular', password='pass123')
        reg_resp = reg_client.post('/gpu/benchmarks/', {
            'action': 'set_network_nps',
            'job_id': job.id,
            'nps': '50000',
        })
        self.assertEqual(reg_resp.status_code, 302)
        net.refresh_from_db()
        self.assertEqual(net.scale_nps, 0)

        # Approver sets network target NPS and preserves query params on redirect
        mgr_resp = self.client.post('/gpu/benchmarks/', {
            'action': 'set_network_nps',
            'job_id': job.id,
            'nps': '50000',
            'split_by_cpu': '1',
            'ref_gpu': 'RTX 4090',
        })
        self.assertEqual(mgr_resp.status_code, 302)
        self.assertIn('split_by_cpu=1', mgr_resp['Location'])
        self.assertIn('ref_gpu=RTX+4090', mgr_resp['Location'])
        net.refresh_from_db()
        self.assertEqual(net.scale_nps, 50000)

        self.client.post('/gpu/benchmarks/', {'action': 'toggle', 'job_id': job.id})
        job.refresh_from_db()
        self.assertFalse(job.active)

        self.client.post('/gpu/benchmarks/', {'action': 'delete', 'job_id': job.id})
        self.assertFalse(BenchJob.objects.filter(id=job.id).exists())

        # Create native engine bench mode job (normalizes UCI fields)
        bench_resp = self.client.post('/gpu/benchmarks/', {
            'action': 'create',
            'bench_mode': 'bench',
            'label': 'Native Bench',
            'engine': 'lc0',
            'repo': 'https://github.com/LeelaChessZero/lc0',
            'branch': 'master',
            'sha': 'd' * 40,
            'network': 'feedface',
            'options': 'Threads=2',
            'fen': '8/8/8/8/8/8/8/8 w - - 0 1',
            'moves': 'e2e4',
            'go_args': 'movetime 5000',
            'warmup_go_args': 'nodes 500',
            'gpu_regex': '.',
            'cpu_regex': '.',
            'per_hardware': 'on',
        })
        self.assertEqual(bench_resp.status_code, 302)
        native_job = BenchJob.objects.get(label='Native Bench')
        self.assertEqual(native_job.go_args, 'bench')
        self.assertEqual(native_job.warmup_go_args, '')
        self.assertEqual(native_job.fen, '')
        self.assertEqual(native_job.moves, '')
        self.assertEqual(native_job.options, '')

        wl = get_pending_bench_workload(self.machine)
        self.assertIsNotNone(wl)
        self.assertEqual(wl['bench_job']['id'], native_job.id)
        self.assertEqual(wl['bench_job']['go_args'], 'bench')

    def test_upstream_pages_render_with_gpu_context(self):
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
        self.assertContains(resp_tn, 'gpu_regex')
        self.assertEqual(self.client.get('/tune/new/').status_code, 200)

        # /test/<id>/ with GPU regex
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
            scale_method='BASE',
            scale_nps=0,
            approved=True,
        )
        TestGPUScale.objects.create(test=test, gpu_regex='RTX 40.*')
        Result.objects.create(test=test, machine=self.machine, games=4, DD=2)
        resp_w = self.client.get('/test/%d/' % test.id)
        self.assertEqual(resp_w.status_code, 200)
        self.assertContains(resp_w, 'RTX 40.*')
        self.assertContains(resp_w, 'Dev Engine')
        self.assertContains(resp_w, 'Base Engine')
        self.assertContains(resp_w, 'Unscaled (0 NPS)')

        # Same-engine scaled test
        test.scale_nps = 23000
        test.save(update_fields=['scale_nps'])
        resp_same_scaled = self.client.get('/test/%d/' % test.id)
        self.assertEqual(resp_same_scaled.status_code, 200)
        self.assertContains(resp_same_scaled, 'BASE 23000 NPS')

        # Mixed-engine test (Leela-dag-preview vs Stockfish): unscaled dev & scaled dev
        EngineConfig.objects.create(
            name='Leela-dag-preview',
            source='https://github.com/LeelaChessZero/lc0',
            nps=0,
            build_path='src',
            build_compilers='g++',
            build_cpuflags='POPCNT',
            build_systems='Linux',
        )
        EngineConfig.objects.create(
            name='Stockfish',
            source='https://github.com/AndyGrant/Stockfish',
            nps=793267,
            build_path='src',
            build_compilers='g++',
            build_cpuflags='POPCNT',
            build_systems='Linux',
        )
        mixed_test = Test.objects.create(
            author='approver',
            book_name='UHO.epd',
            dev=dev,
            dev_repo='https://github.com/LeelaChessZero/lc0',
            dev_engine='Leela-dag-preview',
            dev_options='Threads=1 Hash=64',
            dev_time_control='10.0+0.10',
            base=base,
            base_repo='https://github.com/AndyGrant/Stockfish',
            base_engine='Stockfish',
            base_options='Threads=1 Hash=64',
            base_time_control='10.0+0.10',
            workload_size=8,
            priority=0,
            throughput=100,
            scale_method='BASE',
            scale_nps=0,
            approved=True,
        )
        resp_mixed_unscaled = self.client.get('/test/%d/' % mixed_test.id)
        self.assertEqual(resp_mixed_unscaled.status_code, 200)
        self.assertContains(resp_mixed_unscaled, 'Leela-dag-preview')
        self.assertContains(resp_mixed_unscaled, 'Stockfish')
        self.assertContains(resp_mixed_unscaled, 'Dev: Unscaled | Base: 793267 NPS')

        mixed_test.scale_nps = 23000
        mixed_test.save(update_fields=['scale_nps'])
        resp_mixed_scaled = self.client.get('/test/%d/' % mixed_test.id)
        self.assertEqual(resp_mixed_scaled.status_code, 200)
        self.assertContains(resp_mixed_scaled, 'Dev: 23000 NPS | Base: 793267 NPS')
