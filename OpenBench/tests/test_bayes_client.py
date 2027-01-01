import json
import os
import queue
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

_CLIENT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'Client')
)
if _CLIENT_DIR not in sys.path:
    sys.path.insert(0, _CLIENT_DIR)

try:
    import worker
except ImportError:
    worker = None


def _make_config(test_type='BAYES_PAIRED', syzygy_wdl='DISABLED', syzygy_max=0, upload_pgns='FALSE'):
    workload = {
        'test': {
            'id': 123,
            'type': test_type,
            'book': {'name': 'UHO_Lichess_4852_v1.epd', 'sha': 'abc', 'source': 'http://example/book'},
            'book_index': 42,
            'book_seed': 987654,
            'syzygy_wdl': syzygy_wdl,
            'syzygy_adj': 'DISABLED',
            'win_adj': 'None',
            'draw_adj': 'None',
            'scale_nps': 0,
            'scale_method': 'BASE',
            'upload_pgns': upload_pgns,
            'dev': {
                'engine': 'Leela',
                'name': 'dev-branch',
                'options': 'Threads=2 Cpuct=1.745',
                'time_control': 'N=800',
                'scale_nps': 0,
            },
            'base': {
                'engine': 'Leela',
                'name': 'base-branch',
                'options': 'Threads=2 Cpuct=1.745',
                'time_control': 'N=800',
                'scale_nps': 0,
            },
        },
        'result': {'id': 456},
        'reporting_type': 'BULK' if test_type == 'BAYES_PAIRED' else 'BATCHED',
        'spsa': {},
        'distribution': {
            'runner-count': 1,
            'concurrency-per': 2,
            'pairs-per-runner': 16,
        },
    }
    if test_type == 'BAYES_PAIRED':
        workload['bayes_paired'] = {
            'dev_options': [
                'Threads=2 Cpuct=1.500 FpuValue=0.330',
                'Threads=2 Cpuct=2.100 FpuValue=0.410',
            ],
        }
    return SimpleNamespace(
        machine_id=7,
        secret_token='tok',
        server='http://127.0.0.1:8000',
        syzygy_max=syzygy_max,
        syzygy_path='/syzygy',
        workload=workload,
    )


def _finished_line(game_num, result_str, reason='Adjudication'):
    return 'Finished game %d (Leela-dev vs Leela-base): %s {%s}' % (game_num, result_str, reason)


@unittest.skipIf(worker is None, 'Client worker dependencies not installed')
class BayesPairedClientTests(unittest.TestCase):

    def test_client_version_is_64(self):
        self.assertGreaterEqual(worker.CLIENT_VERSION, 64)

    def test_book_settings_identical_for_bayes_paired_and_offset_for_normal(self):
        paired_cfg = _make_config('BAYES_PAIRED')
        book_0 = worker.MatchRunner.book_settings(paired_cfg, 0)
        book_1 = worker.MatchRunner.book_settings(paired_cfg, 1)

        self.assertEqual(book_0, book_1)
        self.assertIn('start=42', book_0)
        self.assertIn('-srand 987654', book_0)

        normal_cfg = _make_config('SPRT')
        norm_0 = worker.MatchRunner.book_settings(normal_cfg, 0)
        norm_1 = worker.MatchRunner.book_settings(normal_cfg, 1)

        self.assertIn('start=42', norm_0)
        self.assertIn('start=58', norm_1)  # 42 + 1 * 16
        self.assertIn('-srand 987654', norm_0)
        self.assertIn('-srand 987654', norm_1)

    def test_engine_settings_uses_dev_options_per_candidate_and_leaves_base_untouched(self):
        cfg = _make_config('BAYES_PAIRED')

        dev_0 = worker.MatchRunner.engine_settings(cfg, 'lc0-dev', 'dev', 1.0, 0)
        dev_1 = worker.MatchRunner.engine_settings(cfg, 'lc0-dev', 'dev', 1.0, 1)
        base_0 = worker.MatchRunner.engine_settings(cfg, 'lc0-base', 'base', 1.0, 0)
        base_1 = worker.MatchRunner.engine_settings(cfg, 'lc0-base', 'base', 1.0, 1)

        self.assertIn('option.Cpuct=1.500', dev_0)
        self.assertIn('option.FpuValue=0.330', dev_0)
        self.assertNotIn('option.Cpuct=2.100', dev_0)

        self.assertIn('option.Cpuct=2.100', dev_1)
        self.assertIn('option.FpuValue=0.410', dev_1)
        self.assertNotIn('option.Cpuct=1.500', dev_1)

        self.assertEqual(base_0, base_1)
        self.assertIn('option.Cpuct=1.745', base_0)
        self.assertNotIn('FpuValue', base_0)

    def test_update_results_tracks_pairs_and_drops_hw_crash(self):
        cfg = _make_config('BAYES_PAIRED')
        results = {
            'trinomial': [0, 0, 0],
            'pentanomial': [0, 0, 0, 0, 0],
            'games': {},
            'pairs': [],
            'crashes': 0,
            'timelosses': 0,
            'illegals': 0,
        }

        # Pair 0 (games 1, 2): WW -> dev wins as White (1-0) and Black (0-1) => penta=4, tri=[0, 0, 2]
        worker.MatchRunner.update_results(cfg, results, _finished_line(1, '1-0'), 'lc0-base')
        worker.MatchRunner.update_results(cfg, results, _finished_line(2, '0-1'), 'lc0-base')

        # Pair 1 (games 3, 4): WL -> dev wins White (1-0), loses Black (1-0) => penta=2, tri=[1, 0, 1]
        worker.MatchRunner.update_results(cfg, results, _finished_line(4, '1-0'), 'lc0-base')
        worker.MatchRunner.update_results(cfg, results, _finished_line(3, '1-0'), 'lc0-base')

        # Pair 2 (games 5, 6): hw_crash on game 5 -> pair 2 must be dropped cleanly
        with mock.patch.object(worker, 'safe_run_benchmarks', side_effect=worker.utils.OpenBenchBadBenchException('gpu dead')):
            worker.MatchRunner.update_results(cfg, results, _finished_line(5, '0-1', 'disconnect'), 'lc0-base')
        worker.MatchRunner.update_results(cfg, results, _finished_line(6, '1/2-1/2'), 'lc0-base')

        # Pair 3 (games 7, 8): DD -> draws both => penta=2, tri=[0, 2, 0]
        worker.MatchRunner.update_results(cfg, results, _finished_line(7, '1/2-1/2'), 'lc0-base')
        worker.MatchRunner.update_results(cfg, results, _finished_line(8, '1/2-1/2'), 'lc0-base')

        self.assertEqual(results['pairs'], [
            {'pair_idx': 0, 'penta': 4, 'trinomial': [0, 0, 2]},
            {'pair_idx': 1, 'penta': 2, 'trinomial': [1, 0, 1]},
            {'pair_idx': 3, 'penta': 2, 'trinomial': [0, 2, 0]},
        ])
        self.assertEqual(results['trinomial'], [1, 2, 3])
        self.assertEqual(results['pentanomial'], [0, 0, 2, 0, 1])

    def test_report_results_inner_joins_pairs_and_drops_unmatched(self):
        cfg = _make_config('BAYES_PAIRED')

        # Cand 0 completed pairs 0, 1, 2, 3 (pair 4 dropped due to hw_crash)
        # Cand 1 completed pairs 0, 1, 3, 4 (pair 2 dropped due to hw_crash)
        # Inner join should keep ONLY pairs 0, 1, 3!
        batches = [
            {
                'runner_idx': 0,
                'trinomial': [0, 0, 2],
                'pentanomial': [0, 0, 0, 0, 1],
                'pairs': [{'pair_idx': 0, 'penta': 4, 'trinomial': [0, 0, 2]}],
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
            {
                'runner_idx': 0,
                'trinomial': [1, 0, 1],
                'pentanomial': [0, 0, 1, 0, 0],
                'pairs': [{'pair_idx': 1, 'penta': 2, 'trinomial': [1, 0, 1]}],
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
            {
                'runner_idx': 0,
                'trinomial': [2, 0, 0],
                'pentanomial': [1, 0, 0, 0, 0],
                'pairs': [{'pair_idx': 2, 'penta': 0, 'trinomial': [2, 0, 0]}],  # unmatched in cand 1
                'crashes': 1, 'timelosses': 0, 'illegals': 0,
            },
            {
                'runner_idx': 0,
                'trinomial': [0, 2, 0],
                'pentanomial': [0, 0, 1, 0, 0],
                'pairs': [{'pair_idx': 3, 'penta': 2, 'trinomial': [0, 2, 0]}],
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
            {
                'runner_idx': 1,
                'trinomial': [0, 1, 1],
                'pentanomial': [0, 0, 0, 1, 0],
                'pairs': [{'pair_idx': 0, 'penta': 3, 'trinomial': [0, 1, 1]}],
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
            {
                'runner_idx': 1,
                'trinomial': [0, 2, 0],
                'pentanomial': [0, 0, 1, 0, 0],
                'pairs': [{'pair_idx': 1, 'penta': 2, 'trinomial': [0, 2, 0]}],
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
            {
                'runner_idx': 1,
                'trinomial': [1, 1, 0],
                'pentanomial': [0, 1, 0, 0, 0],
                'pairs': [{'pair_idx': 3, 'penta': 1, 'trinomial': [1, 1, 0]}],
                'crashes': 0, 'timelosses': 1, 'illegals': 0,
            },
            {
                'runner_idx': 1,
                'trinomial': [0, 0, 2],
                'pentanomial': [0, 0, 0, 0, 1],
                'pairs': [{'pair_idx': 4, 'penta': 4, 'trinomial': [0, 0, 2]}],  # unmatched in cand 0
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
        ]

        with mock.patch.object(worker.ServerReporter, 'report') as report_mock:
            worker.ServerReporter.report_results(cfg, batches, final_report=True)

        report_mock.assert_called_once()
        _, endpoint, payload = report_mock.call_args[0]
        self.assertEqual(endpoint, 'clientSubmitResults')

        expected_matrix = [[0] * 5 for _ in range(5)]
        expected_matrix[4][3] = 1  # pair 0: p0=4, p1=3
        expected_matrix[2][2] = 1  # pair 1: p0=2, p1=2
        expected_matrix[2][1] = 1  # pair 3: p0=2, p1=1

        # Cand 0 joined trinomial: [0,0,2] + [1,0,1] + [0,2,0] = [1, 2, 3]
        # Cand 1 joined trinomial: [0,1,1] + [0,2,0] + [1,1,0] = [1, 4, 1]
        expected_paired_tri = [[1, 2, 3], [1, 4, 1]]

        self.assertEqual(json.loads(payload['paired_matrix']), expected_matrix)
        self.assertEqual(json.loads(payload['paired_trinomial']), expected_paired_tri)
        # Summed trinomial across joined pairs: [2, 6, 4]
        self.assertEqual(payload['trinomial'], '2 6 4')
        # Summed pentanomial across joined pairs: p0={4,2,2}, p1={3,2,1} => [0, 1, 3, 1, 1]
        self.assertEqual(payload['pentanomial'], '0 1 3 1 1')
        self.assertEqual(payload['crashes'], 1)
        self.assertEqual(payload['timelosses'], 1)
        self.assertEqual(payload['illegals'], 0)

    def test_run_and_parse_runner_skips_when_abort_flag_set(self):
        cfg = _make_config('BAYES_PAIRED')
        abort_flag = threading.Event()
        abort_flag.set()
        q = queue.Queue()

        with mock.patch.object(worker, 'Popen') as popen_mock:
            worker.run_and_parse_runner_(cfg, './fastchess-ob -testEnv', 1, q, abort_flag, 'lc0-base')

        popen_mock.assert_not_called()
        self.assertTrue(q.empty())

    def test_results_reporter_uses_bulk_mode_for_bayes_paired(self):
        cfg = _make_config('BAYES_PAIRED')
        items = [
            {
                'runner_idx': 0,
                'trinomial': [0, 0, 2],
                'pentanomial': [0, 0, 0, 0, 1],
                'pairs': [{'pair_idx': 0, 'penta': 4, 'trinomial': [0, 0, 2]}],
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
            {
                'runner_idx': 1,
                'trinomial': [0, 2, 0],
                'pentanomial': [0, 0, 1, 0, 0],
                'pairs': [{'pair_idx': 0, 'penta': 2, 'trinomial': [0, 2, 0]}],
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
        ]

        class FastQueue:
            def get(self, timeout=None):
                if items:
                    return items.pop(0)
                raise queue.Empty()

        abort_flag = threading.Event()
        task0 = mock.MagicMock()
        task1 = mock.MagicMock()
        # Iteration 1: task0 not done (short-circuits any()); Iteration 2: both done
        task0.done.side_effect = [False, True]
        task1.done.side_effect = [True]

        hb_resp = mock.MagicMock()
        hb_resp.json.return_value = {}
        res_resp = mock.MagicMock()
        res_resp.json.return_value = {}

        rr = worker.ResultsReporter(cfg, [task0, task1], FastQueue(), abort_flag)
        with mock.patch.object(worker.ServerReporter, 'report_heartbeat', return_value=hb_resp) as hb_mock, \
             mock.patch.object(worker.ServerReporter, 'report_results', return_value=res_resp) as res_mock:
            rr.process_until_finished()

        self.assertTrue(rr.bulk)
        hb_mock.assert_called_once_with(cfg)
        res_mock.assert_called_once()
        args, kwargs = res_mock.call_args
        self.assertEqual(args[0], cfg)
        self.assertEqual(len(args[1]), 2)
        self.assertTrue(kwargs.get('final_report'))

    def test_complete_workload_runs_two_sequential_tasks_for_bayes_paired(self):
        cfg = _make_config('BAYES_PAIRED', upload_pgns='COMPACT')
        execution_order = []
        active_lock = threading.Lock()
        active_count = [0]
        max_concurrent = [0]

        def fake_run(config, cmd, runner_idx, results_queue, abort_flag, base_name):
            with active_lock:
                active_count[0] += 1
                max_concurrent[0] = max(max_concurrent[0], active_count[0])
            execution_order.append((runner_idx, cmd))
            with active_lock:
                active_count[0] -= 1

        with mock.patch.object(worker.utils, 'download_opening_book'), \
             mock.patch.object(worker, 'safe_download_network_weights', return_value='Networks/net'), \
             mock.patch.object(worker, 'safe_download_engine', side_effect=['lc0-dev', 'lc0-base']), \
             mock.patch.object(worker, 'determine_scale_factor', return_value=(1.0, 1.0)), \
             mock.patch.object(worker, 'run_and_parse_runner', side_effect=fake_run), \
             mock.patch.object(worker.ResultsReporter, 'process_until_finished'), \
             mock.patch.object(worker.ResultsReporter, 'send_errors') as send_errors_mock, \
             mock.patch.object(worker.MatchRunner, 'kill_everything'), \
             mock.patch.object(worker.pgn_util, 'compress_pgn_files', return_value=b'pgn') as compress_mock, \
             mock.patch.object(worker.ServerReporter, 'report_pgn') as report_pgn_mock:
            worker.complete_workload(cfg)

        self.assertEqual(max_concurrent[0], 1)
        self.assertEqual([idx for idx, _ in execution_order], [0, 1])
        self.assertIn('option.Cpuct=1.500', execution_order[0][1])
        self.assertIn('option.Cpuct=2.100', execution_order[1][1])
        # send_errors called with task_cnt == 2
        self.assertEqual(send_errors_mock.call_args[0][1], 2)
        # compress_pgn_files called with 2 PGN files
        pgn_files_arg = compress_mock.call_args[0][0]
        self.assertEqual(len(pgn_files_arg), 2)
        self.assertTrue(pgn_files_arg[0].endswith('.0.pgn'))
        self.assertTrue(pgn_files_arg[1].endswith('.1.pgn'))
        report_pgn_mock.assert_called_once()


if __name__ == '__main__':
    unittest.main()
