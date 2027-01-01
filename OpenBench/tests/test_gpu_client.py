import os
import stat
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

_CLIENT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'Client')
)
if _CLIENT_DIR not in sys.path:
    sys.path.insert(0, _CLIENT_DIR)

import gpu_bench
import gpu_detector

try:
    import worker
except ImportError:
    worker = None


def _completed(stdout='', returncode=0):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr='')


class GPUDetectorTests(unittest.TestCase):

    def test_nvidia_default_first_gpu(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
            with mock.patch('gpu_detector.subprocess.run') as run_mock:
                run_mock.return_value = _completed('NVIDIA GeForce RTX 4090\nNVIDIA GeForce RTX 3090\n')
                self.assertEqual(gpu_detector.detect_gpu(), 'NVIDIA GeForce RTX 4090')
                run_mock.assert_called_once_with(
                    ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=5,
                    text=True,
                )

    def test_nvidia_cuda_visible_devices_index(self):
        with mock.patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '1,2'}):
            with mock.patch('gpu_detector.subprocess.run') as run_mock:
                run_mock.return_value = _completed('NVIDIA GeForce RTX 4090\nNVIDIA RTX A6000\nNVIDIA L40\n')
                self.assertEqual(gpu_detector.detect_gpu(), 'NVIDIA RTX A6000')

    def test_nvidia_cuda_visible_devices_uuid(self):
        uuid_target = 'GPU-12345678-aaaa-bbbb-cccc-1234567890ab'
        with mock.patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': uuid_target}):
            with mock.patch('gpu_detector.subprocess.run') as run_mock:
                run_mock.return_value = _completed(
                    'GPU-00000000-0000-0000-0000-000000000000, NVIDIA GeForce RTX 3090\n'
                    f'{uuid_target}, NVIDIA H100 PCIe\n'
                )
                self.assertEqual(gpu_detector.detect_gpu(), 'NVIDIA H100 PCIe')
                run_mock.assert_called_once_with(
                    ['nvidia-smi', '--query-gpu=uuid,name', '--format=csv,noheader'],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=5,
                    text=True,
                )

    def test_nvidia_cuda_visible_devices_disabled_falls_back(self):
        with mock.patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '-1'}):
            with mock.patch('gpu_detector.subprocess.run', side_effect=FileNotFoundError):
                self.assertEqual(gpu_detector.detect_gpu(), 'Unknown')

    def test_rocm_csv_fallback(self):
        def fake_run(cmd, **kwargs):
            if cmd[0] == 'nvidia-smi':
                raise FileNotFoundError()
            if cmd[0] == 'rocm-smi' and '--csv' in cmd:
                return _completed('device,Card series,Card model\ncard0,AMD Instinct MI250X,0x740c\n')
            raise FileNotFoundError()

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
            with mock.patch('gpu_detector.subprocess.run', side_effect=fake_run):
                self.assertEqual(gpu_detector.detect_gpu(), 'AMD Instinct MI250X')

    def test_macos_fallback(self):
        def fake_run(cmd, **kwargs):
            if cmd[0] == 'system_profiler':
                return _completed(
                    'Graphics/Displays:\n'
                    '    Apple M3 Max:\n'
                    '      Chipset Model: Apple M3 Max\n'
                    '      Type: GPU\n'
                )
            raise FileNotFoundError()

        with mock.patch('gpu_detector.platform.system', return_value='Darwin'), \
             mock.patch('gpu_detector.subprocess.run', side_effect=fake_run):
            self.assertEqual(gpu_detector.detect_gpu(), 'Apple M3 Max')

    def test_windows_fallback_skips_basic_display(self):
        def fake_run(cmd, **kwargs):
            if cmd[0] == 'powershell':
                return _completed('Microsoft Basic Display Adapter\nNVIDIA GeForce RTX 4080\n')
            raise FileNotFoundError()

        with mock.patch('gpu_detector.platform.system', return_value='Windows'), \
             mock.patch('gpu_detector.subprocess.run', side_effect=fake_run):
            self.assertEqual(gpu_detector.detect_gpu(), 'NVIDIA GeForce RTX 4080')

    def test_linux_lspci_fallback_prefers_real_gpu(self):
        def fake_run(cmd, **kwargs):
            if cmd[0] == 'lspci':
                return _completed(
                    '03:00.0 VGA compatible controller: ASPEED Technology, Inc. ASPEED Graphics Family (rev 41)\n'
                    '81:00.0 3D controller: NVIDIA Corporation AD102 [GeForce RTX 4090] (rev a1)\n'
                )
            raise FileNotFoundError()

        with mock.patch('gpu_detector.platform.system', return_value='Linux'), \
             mock.patch('gpu_detector.subprocess.run', side_effect=fake_run):
            self.assertEqual(
                gpu_detector.detect_gpu(),
                'NVIDIA Corporation AD102 [GeForce RTX 4090]',
            )

    def test_all_missing_returns_unknown(self):
        with mock.patch('gpu_detector.subprocess.run', side_effect=FileNotFoundError):
            self.assertEqual(gpu_detector.detect_gpu(), 'Unknown')


_FAKE_UCI_SCRIPT = """#!{python}
import json
import os
import sys

log_path = os.environ.get('FAKE_UCI_LOG')
commands = []
go_count = 0

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    commands.append(line)
    if line == 'uci':
        print('id name FakeLc0', flush=True)
        print('uciok', flush=True)
    elif line == 'isready':
        print('readyok', flush=True)
    elif line.startswith('go '):
        go_count += 1
        if os.environ.get('FAKE_UCI_MODE') == 'warmup_and_measure' and go_count == 1:
            print('info depth 1 nodes 500 time 100 nps 5000 pv e2e4', flush=True)
            print('bestmove e2e4', flush=True)
        elif os.environ.get('FAKE_UCI_MODE') == 'omit_nps':
            print('info string nodes 999999 time 1 nps 999999999', flush=True)
            print('info depth 5 nodes 25000 time 2000 pv e2e4 e7e5', flush=True)
            print('bestmove e2e4', flush=True)
        elif os.environ.get('FAKE_UCI_MODE') == 'crash':
            sys.exit(1)
        else:
            print('info depth 8 nodes 40000 time 2000 nps 20000 pv d2d4', flush=True)
            print('bestmove d2d4', flush=True)
    elif line == 'quit':
        break

if log_path:
    with open(log_path, 'w') as fout:
        json.dump(commands, fout)
"""


class GPUBenchTests(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.engine_path = os.path.join(self.tmpdir.name, 'fake_uci.py')
        with open(self.engine_path, 'w') as fout:
            fout.write(_FAKE_UCI_SCRIPT.format(python=sys.executable))
        os.chmod(self.engine_path, os.stat(self.engine_path).st_mode | stat.S_IEXEC)
        self.log_path = os.path.join(self.tmpdir.name, 'uci_commands.json')

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_parse_uci_options(self):
        opts = gpu_bench.parse_uci_options('Threads=2 Backend=cuda-fp16 "BackendOptions=gpu=0, max_batch=64" Foo="bar"')
        self.assertEqual(opts, [
            ('Threads', '2'),
            ('Backend', 'cuda-fp16'),
            ('BackendOptions', 'gpu=0, max_batch=64'),
            ('Foo', 'bar'),
        ])
        self.assertEqual(gpu_bench.parse_uci_options(''), [])

    def test_run_uci_bench_fen_moves_options_and_warmup(self):
        import json

        fen = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1'
        moves = 'e7e5 g1f3'
        net_path = '/tmp/test-net.pb.gz'

        with mock.patch.dict(os.environ, {
            'FAKE_UCI_LOG': self.log_path,
            'FAKE_UCI_MODE': 'warmup_and_measure',
        }):
            res = gpu_bench.run_uci_bench(
                binary=self.engine_path,
                network_path=net_path,
                options_str='Threads=2 Backend="cuda-fp16"',
                fen=fen,
                moves=moves,
                go_args='movetime 2000',
                warmup_go_args='nodes 500',
                timeout=30,
            )

        self.assertEqual(res, {'nps': 20000, 'nodes': 40000, 'time_ms': 2000})

        with open(self.log_path) as fin:
            cmds = json.load(fin)

        expected_pos = f'position fen {fen} moves {moves}'
        self.assertEqual(cmds, [
            'uci',
            f'setoption name WeightsFile value {net_path}',
            'setoption name Threads value 2',
            'setoption name Backend value cuda-fp16',
            'isready',
            expected_pos,
            'go nodes 500',
            'ucinewgame',
            'isready',
            expected_pos,
            'go movetime 2000',
            'quit',
        ])

    def test_run_uci_bench_startpos_omitted_nps_and_ignores_info_string(self):
        import json

        with mock.patch.dict(os.environ, {
            'FAKE_UCI_LOG': self.log_path,
            'FAKE_UCI_MODE': 'omit_nps',
        }):
            res = gpu_bench.run_uci_bench(
                binary=self.engine_path,
                network_path=None,
                options_str='',
                fen='',
                moves='',
                go_args='movetime 2000',
                warmup_go_args='',
                timeout=30,
            )

        self.assertEqual(res, {'nps': 12500, 'nodes': 25000, 'time_ms': 2000})

        with open(self.log_path) as fin:
            cmds = json.load(fin)

        self.assertEqual(cmds, [
            'uci',
            'isready',
            'position startpos',
            'go movetime 2000',
            'quit',
        ])

    def test_run_uci_bench_premature_exit_raises(self):
        with mock.patch.dict(os.environ, {'FAKE_UCI_MODE': 'crash'}):
            with self.assertRaises(RuntimeError):
                gpu_bench.run_uci_bench(
                    binary=self.engine_path,
                    network_path=None,
                    options_str='',
                    fen='',
                    moves='',
                    go_args='nodes 100',
                    warmup_go_args='',
                    timeout=10,
                )

    def test_complete_bench_job_success_and_error_reporting(self):
        config = SimpleNamespace(
            gpu_name='NVIDIA GeForce RTX 4090',
            cpu_name='AMD Ryzen 9 7950X',
            workload={
                'test': {'type': 'GPU_BENCH'},
                'bench_job': {
                    'id': 42,
                    'label': 'T80-cuda',
                    'options': 'Threads=2',
                    'fen': '',
                    'moves': 'e2e4',
                    'go_args': 'movetime 1000',
                    'warmup_go_args': '',
                },
            },
        )
        reporter = mock.MagicMock()

        with mock.patch('gpu_bench.run_uci_bench', return_value={'nps': 35000, 'nodes': 35000, 'time_ms': 1000}):
            gpu_bench.complete_bench_job(
                config,
                lambda cfg, br: 'Networks/abc123',
                lambda cfg, br, net: 'lc0-dev',
                reporter,
            )

        reporter.report.assert_called_once_with(config, 'clientSubmitGPUBench', {
            'job_id': 42,
            'nps': 35000,
            'nodes': 35000,
            'time_ms': 1000,
            'gpu_name': 'NVIDIA GeForce RTX 4090',
            'cpu_name': 'AMD Ryzen 9 7950X',
            'error': '',
        })

        # Failure path still reports error to server
        reporter.reset_mock()
        with mock.patch('gpu_bench.run_uci_bench', side_effect=RuntimeError('CUDA OOM')):
            gpu_bench.complete_bench_job(
                config,
                lambda cfg, br: None,
                lambda cfg, br, net: 'lc0-dev',
                reporter,
            )

        reporter.report.assert_called_once()
        _, endpoint, payload = reporter.report.call_args[0]
        self.assertEqual(endpoint, 'clientSubmitGPUBench')
        self.assertEqual(payload['job_id'], 42)
        self.assertEqual(payload['nps'], 0)
        self.assertIn('CUDA OOM', payload['error'])

    def test_complete_bench_job_native_bench_mode(self):
        config = SimpleNamespace(
            gpu_name='NVIDIA GeForce RTX 4090',
            cpu_name='AMD Ryzen 9 7950X',
            workload={
                'test': {'type': 'GPU_BENCH'},
                'bench_job': {
                    'id': 99,
                    'label': 'T80-native-bench',
                    'options': '',
                    'fen': '',
                    'moves': '',
                    'go_args': 'bench',
                    'warmup_go_args': '',
                },
            },
        )
        reporter = mock.MagicMock()
        fake_bench = SimpleNamespace(run_benchmark=mock.MagicMock(return_value=(40000, 120000)))

        with mock.patch.dict(sys.modules, {'bench': fake_bench}), \
             mock.patch('gpu_bench.run_uci_bench') as uci_mock:
            gpu_bench.complete_bench_job(
                config,
                lambda cfg, br: 'Networks/abc123',
                lambda cfg, br, net: 'lc0-dev',
                reporter,
            )

        uci_mock.assert_not_called()
        fake_bench.run_benchmark.assert_called_once_with(os.path.join('Engines', 'lc0-dev'), 1, 1)
        reporter.report.assert_called_once_with(config, 'clientSubmitGPUBench', {
            'job_id': 99,
            'nps': 40000,
            'nodes': 120000,
            'time_ms': 3000,
            'gpu_name': 'NVIDIA GeForce RTX 4090',
            'cpu_name': 'AMD Ryzen 9 7950X',
            'error': '',
        })


@unittest.skipIf(worker is None, 'Client worker dependencies not installed')
class WorkerGPUScalingTests(unittest.TestCase):

    def test_client_version_bumped(self):
        self.assertEqual(worker.CLIENT_VERSION, 65)

    def test_complete_workload_dispatches_gpu_bench(self):
        config = SimpleNamespace(
            workload={
                'test': {'type': 'GPU_BENCH'},
                'bench_job': {'id': 7},
            }
        )
        with mock.patch.object(worker.gpu_bench, 'complete_bench_job') as bench_job_mock, \
             mock.patch.object(worker.utils, 'download_opening_book') as book_mock:
            worker.complete_workload(config)

        bench_job_mock.assert_called_once_with(
            config,
            worker.safe_download_network_weights,
            worker.safe_download_engine,
            worker.ServerReporter,
        )
        book_mock.assert_not_called()

    def test_determine_gpu_override_and_detect(self):
        cfg = object.__new__(worker.Configuration)
        cfg.gpu_override = 'Custom RTX 5090'
        cfg.gpu_name = ''
        cfg.determine_gpu()
        self.assertEqual(cfg.gpu_name, 'Custom RTX 5090')

        cfg.gpu_override = None
        with mock.patch.object(worker.gpu_detector, 'detect_gpu', return_value='NVIDIA L40S'):
            cfg.determine_gpu()
        self.assertEqual(cfg.gpu_name, 'NVIDIA L40S')

    def _make_workload(self, dev_engine, dev_ref, base_engine, base_ref, scale_nps, scale_method='BASE'):
        return {
            'test': {
                'scale_nps': scale_nps,
                'scale_method': scale_method,
                'dev': {'engine': dev_engine, 'scale_nps': dev_ref},
                'base': {'engine': base_engine, 'scale_nps': base_ref},
            }
        }

    def test_compute_scale_factors_same_engine_cpu(self):
        wl = self._make_workload('Stockfish', 793267, 'Stockfish', 793267, scale_nps=793267, scale_method='BASE')
        dev_f, base_f = worker.compute_scale_factors(wl, 1500000, 1000000)
        self.assertAlmostEqual(dev_f, 793267 / 1000000)
        self.assertAlmostEqual(base_f, 793267 / 1000000)

    def test_compute_scale_factors_same_engine_gpu_unscaled(self):
        wl = self._make_workload('Leela', 0, 'Leela', 0, scale_nps=0, scale_method='BASE')
        self.assertEqual(worker.compute_scale_factors(wl, 10000, 12500), (1.0, 1.0))

    def test_compute_scale_factors_same_engine_gpu_scaled(self):
        # BASE
        wl_base = self._make_workload('Leela', 0, 'Leela', 0, scale_nps=45000, scale_method='BASE')
        dev_f, base_f = worker.compute_scale_factors(wl_base, 30000, 90000)
        self.assertAlmostEqual(dev_f, 0.5)
        self.assertAlmostEqual(base_f, 0.5)

        # DEV
        wl_dev = self._make_workload('Leela', 0, 'Leela', 0, scale_nps=45000, scale_method='DEV')
        dev_f, base_f = worker.compute_scale_factors(wl_dev, 30000, 90000)
        self.assertAlmostEqual(dev_f, 1.5)
        self.assertAlmostEqual(base_f, 1.5)

        # BOTH
        wl_both = self._make_workload('Leela', 0, 'Leela', 0, scale_nps=45000, scale_method='BOTH')
        dev_f, base_f = worker.compute_scale_factors(wl_both, 30000, 90000)
        self.assertAlmostEqual(dev_f, 1.0)
        self.assertAlmostEqual(base_f, 1.0)

    def test_compute_scale_factors_leela_lc5_vs_leela_shared_factor(self):
        wl = self._make_workload('Leela-lc5', 6250, 'Leela', 6250, scale_nps=45000, scale_method='BASE')
        dev_f, base_f = worker.compute_scale_factors(wl, 30000, 90000)
        self.assertAlmostEqual(dev_f, 0.5)
        self.assertAlmostEqual(base_f, 0.5)

    def test_compute_scale_factors_leela_vs_stockfish(self):
        # Leela (dev_ref=0) with form scale_nps=45000 vs Stockfish (793267)
        wl = self._make_workload('Leela', 0, 'Stockfish', 793267, scale_nps=45000, scale_method='BASE')
        dev_f, base_f = worker.compute_scale_factors(wl, 90000, 1000000)
        self.assertAlmostEqual(dev_f, 45000 / 90000)
        self.assertAlmostEqual(base_f, 793267 / 1000000)

        # Leela (dev_ref=6250) with form override scale_nps=45000 vs Stockfish (793267)
        wl_override = self._make_workload('Leela', 6250, 'Stockfish', 793267, scale_nps=45000, scale_method='BASE')
        dev_f, base_f = worker.compute_scale_factors(wl_override, 90000, 1000000)
        self.assertAlmostEqual(dev_f, 45000 / 90000)
        self.assertAlmostEqual(base_f, 793267 / 1000000)

        # Leela unscaled (form scale_nps=0) vs Stockfish (793267)
        wl_unscaled = self._make_workload('Leela', 0, 'Stockfish', 793267, scale_nps=0, scale_method='BASE')
        dev_f, base_f = worker.compute_scale_factors(wl_unscaled, 90000, 1000000)
        self.assertEqual(dev_f, 1.0)
        self.assertAlmostEqual(base_f, 793267 / 1000000)

    def test_compute_scale_factors_stockfish_vs_leela(self):
        # Stockfish (793267) vs Leela (0 -> unscaled)
        wl = self._make_workload('Stockfish', 793267, 'Leela', 0, scale_nps=793267, scale_method='BASE')
        dev_f, base_f = worker.compute_scale_factors(wl, 1000000, 50000)
        self.assertAlmostEqual(dev_f, 793267 / 1000000)
        self.assertEqual(base_f, 1.0)

        # Stockfish (793267) vs Leela (base_ref=45000 from network/config)
        wl_net = self._make_workload('Stockfish', 793267, 'Leela', 45000, scale_nps=793267, scale_method='BASE')
        dev_f, base_f = worker.compute_scale_factors(wl_net, 1000000, 90000)
        self.assertAlmostEqual(dev_f, 793267 / 1000000)
        self.assertAlmostEqual(base_f, 45000 / 90000)

    def test_determine_scale_factor_skips_unscaled_dev_vs_scaled_base(self):
        config = SimpleNamespace(
            workload=self._make_workload('Leela-dag-preview', 0, 'Stockfish', 793267, scale_nps=0, scale_method='BASE')
        )
        with mock.patch.object(worker, 'safe_run_benchmarks', return_value=1000000) as bench_mock, \
             mock.patch.object(worker.ServerReporter, 'report_nps') as report_mock:
            dev_f, base_f = worker.determine_scale_factor(config, 'lc0-bin', 'sf-bin')

        self.assertEqual(dev_f, 1.0)
        self.assertAlmostEqual(base_f, 793267 / 1000000)
        bench_mock.assert_called_once_with(config, 'base', 'sf-bin')
        report_mock.assert_called_once_with(config, 0, 1000000)

    def test_determine_scale_factor_skips_both_when_both_unscaled(self):
        config = SimpleNamespace(
            workload=self._make_workload('Leela', 0, 'Leela', 0, scale_nps=0, scale_method='BASE')
        )
        with mock.patch.object(worker, 'safe_run_benchmarks') as bench_mock, \
             mock.patch.object(worker.ServerReporter, 'report_nps') as report_mock:
            dev_f, base_f = worker.determine_scale_factor(config, 'dev-bin', 'base-bin')

        self.assertEqual((dev_f, base_f), (1.0, 1.0))
        bench_mock.assert_not_called()
        report_mock.assert_not_called()

    def test_determine_scale_factor_runs_both_when_scaled(self):
        config = SimpleNamespace(
            workload=self._make_workload('Leela', 0, 'Leela', 0, scale_nps=6250, scale_method='BASE')
        )
        with mock.patch.object(worker, 'safe_run_benchmarks', side_effect=[10000, 12500]) as bench_mock, \
             mock.patch.object(worker.ServerReporter, 'report_nps') as report_mock:
            dev_f, base_f = worker.determine_scale_factor(config, 'dev-bin', 'base-bin')

        self.assertAlmostEqual(dev_f, 0.5)
        self.assertAlmostEqual(base_f, 0.5)
        self.assertEqual(bench_mock.call_args_list, [
            mock.call(config, 'dev', 'dev-bin'),
            mock.call(config, 'base', 'base-bin'),
        ])
        report_mock.assert_called_once_with(config, 10000, 12500)


if __name__ == '__main__':
    unittest.main()
