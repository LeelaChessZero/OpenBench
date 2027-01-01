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


def _make_gauntlet_entries():
    return [
        {
            'id': 100,
            'index': 0,
            'is_baseline': True,
            'engine': 'Leela',
            'name': 'baseline-branch',
            'source': 'https://example/leela-base.zip',
            'sha': 'aaaa1111bbbb2222',
            'bench': 12345,
            'network': '11111111aaaaaaaa',
            'netname': 'net-base',
            'options': 'Threads=2 Cpuct=1.745',
            'time_control': 'N=800',
        },
        {
            'id': 101,
            'index': 1,
            'is_baseline': False,
            'engine': 'Leela',
            'name': 'cand-1-opts',
            'source': 'https://example/leela-base.zip',
            'sha': 'aaaa1111bbbb2222',
            'bench': 12345,
            'network': '11111111aaaaaaaa',
            'netname': 'net-base',
            'options': 'Threads=2 Cpuct=2.100 FpuValue=0.410',
            'time_control': 'N=800',
        },
        {
            'id': 102,
            'index': 2,
            'is_baseline': False,
            'engine': 'Leela',
            'name': 'cand-2-net',
            'source': 'https://example/leela-base.zip',
            'sha': 'aaaa1111bbbb2222',
            'bench': 12345,
            'network': '22222222bbbbbbbb',
            'netname': 'net-cand2',
            'options': 'Threads=2 Cpuct=1.900',
            'time_control': 'N=1600',
        },
        {
            'id': 103,
            'index': 3,
            'is_baseline': False,
            'engine': 'Leela-lc5',
            'name': 'cand-3-sha',
            'source': 'https://example/leela-cand3.zip',
            'sha': 'cccc3333dddd4444',
            'bench': 54321,
            'network': '11111111aaaaaaaa',
            'netname': 'net-base',
            'options': 'Threads=2 Cpuct=1.500',
            'time_control': '10.0+0.1',
        },
    ]


def _make_config(test_type='GAUNTLET', entries=None, upload_pgns='FALSE'):
    if entries is None:
        entries = _make_gauntlet_entries()

    workload = {
        'test': {
            'id': 777,
            'type': test_type,
            'book': {'name': 'UHO_Lichess_4852_v1.epd', 'sha': 'abc', 'source': 'http://example/book'},
            'book_index': 42,
            'book_seed': 987654,
            'syzygy_wdl': 'DISABLED',
            'syzygy_adj': 'DISABLED',
            'win_adj': 'None',
            'draw_adj': 'None',
            'scale_nps': 0,
            'scale_method': 'BASE',
            'upload_pgns': upload_pgns,
            'dev': {
                'engine': 'Leela',
                'name': 'baseline-branch',
                'source': 'https://example/leela-base.zip',
                'sha': 'aaaa1111bbbb2222',
                'bench': 12345,
                'network': '11111111aaaaaaaa',
                'netname': 'net-base',
                'options': 'Threads=2 Cpuct=1.745',
                'time_control': 'N=800',
                'build': {'path': 'src'},
                'private': False,
                'scale_nps': 0,
            },
            'base': {
                'engine': 'Stockfish',
                'name': 'opponent-C',
                'source': 'https://example/sf.zip',
                'sha': 'eeee5555ffff6666',
                'bench': 99999,
                'network': None,
                'netname': None,
                'options': 'Threads=1 Hash=64',
                'time_control': '10.0+0.1',
                'build': {'path': 'src'},
                'private': False,
                'scale_nps': 0,
            },
        },
        'result': {'id': 888},
        'reporting_type': 'BULK' if test_type == 'GAUNTLET' else 'BATCHED',
        'spsa': {},
        'distribution': {
            'runner-count': 1,
            'concurrency-per': 2,
            'pairs-per-runner': 16,
        },
    }
    if test_type == 'GAUNTLET':
        workload['gauntlet'] = {'entries': entries}

    return SimpleNamespace(
        machine_id=7,
        secret_token='tok',
        server='http://127.0.0.1:8000',
        syzygy_max=0,
        syzygy_path='/syzygy',
        workload=workload,
    )


@unittest.skipIf(worker is None, 'Client worker dependencies not installed')
class GauntletClientTests(unittest.TestCase):

    def test_client_version_is_65(self):
        self.assertEqual(worker.CLIENT_VERSION, 65)

    def test_book_settings_identical_across_all_gauntlet_runners(self):
        cfg = _make_config('GAUNTLET')
        books = [worker.MatchRunner.book_settings(cfg, idx) for idx in range(4)]

        self.assertEqual(len(set(books)), 1)
        self.assertIn('start=42', books[0])
        self.assertIn('-srand 987654', books[0])

        # Normal SPRT still offsets start by runner_idx * pairs
        normal_cfg = _make_config('SPRT')
        self.assertIn('start=42', worker.MatchRunner.book_settings(normal_cfg, 0))
        self.assertIn('start=58', worker.MatchRunner.book_settings(normal_cfg, 1))
        self.assertIn('start=74', worker.MatchRunner.book_settings(normal_cfg, 2))

    def test_engine_settings_applies_entry_options_tc_binary_and_leaves_base_untouched(self):
        cfg = _make_config('GAUNTLET')
        cfg.gauntlet_resolved = [
            ('Leela-pro-AAAA1111-aaaaaaaa', 'Networks/11111111aaaaaaaa'),
            ('Leela-pro-AAAA1111-aaaaaaaa', 'Networks/11111111aaaaaaaa'),
            ('Leela-pro-AAAA1111-bbbbbbbb', 'Networks/22222222bbbbbbbb'),
            ('Leela-lc5-pro-CCCC3333-aaaaaaaa', 'Networks/11111111aaaaaaaa'),
        ]

        dev_0 = worker.MatchRunner.engine_settings(cfg, 'fallback-dev', 'dev', 1.0, 0)
        dev_1 = worker.MatchRunner.engine_settings(cfg, 'fallback-dev', 'dev', 1.0, 1)
        dev_2 = worker.MatchRunner.engine_settings(cfg, 'fallback-dev', 'dev', 1.0, 2)
        dev_3 = worker.MatchRunner.engine_settings(cfg, 'fallback-dev', 'dev', 0.5, 3)

        self.assertIn('cmd=./Leela-pro-AAAA1111-aaaaaaaa', dev_0)
        self.assertIn('option.Cpuct=1.745', dev_0)
        self.assertIn('tc=inf nodes=800', dev_0)
        self.assertIn('name=Leela-dev', dev_0)

        self.assertIn('cmd=./Leela-pro-AAAA1111-aaaaaaaa', dev_1)
        self.assertIn('option.Cpuct=2.100', dev_1)
        self.assertIn('option.FpuValue=0.410', dev_1)
        self.assertIn('tc=inf nodes=800', dev_1)

        self.assertIn('cmd=./Leela-pro-AAAA1111-bbbbbbbb', dev_2)
        self.assertIn('option.Cpuct=1.900', dev_2)
        self.assertIn('tc=inf nodes=1600', dev_2)

        self.assertIn('cmd=./Leela-lc5-pro-CCCC3333-aaaaaaaa', dev_3)
        self.assertIn('option.Cpuct=1.500', dev_3)
        self.assertIn('tc=5.00+0.05 timemargin=250', dev_3)
        self.assertIn('name=Leela-lc5-dev', dev_3)

        # Base (opponent C) must be completely untouched across all runner indices
        bases = [worker.MatchRunner.engine_settings(cfg, 'sf-base', 'base', 1.0, idx) for idx in range(4)]
        self.assertEqual(len(set(bases)), 1)
        self.assertIn('cmd=./sf-base', bases[0])
        self.assertIn('option.Threads=1', bases[0])
        self.assertIn('option.Hash=64', bases[0])
        self.assertIn('tc=10.00+0.10 timemargin=250', bases[0])
        self.assertIn('name=Stockfish-base', bases[0])
        self.assertNotIn('Cpuct', bases[0])

    def test_prepare_gauntlet_entries_deduplicates_downloads_and_builds(self):
        cfg = _make_config('GAUNTLET')
        orig_dev = dict(cfg.workload['test']['dev'])

        net_calls = []
        eng_calls = []

        def fake_download_net(config, branch):
            net_sha = config.workload['test'][branch]['network']
            net_calls.append((config.workload['test'][branch]['engine'], net_sha))
            return 'Networks/%s' % net_sha if net_sha else None

        def fake_download_eng(config, branch, net_path):
            d = config.workload['test'][branch]
            eng_calls.append((d['engine'], d['sha'], net_path))
            return '%s-%s-%s' % (d['engine'], d['sha'][:8], net_path[-8:] if net_path else 'nonet')

        with mock.patch.object(worker, 'safe_download_network_weights', side_effect=fake_download_net), \
             mock.patch.object(worker, 'safe_download_engine', side_effect=fake_download_eng):
            resolved = worker.prepare_gauntlet_entries(cfg)

        # Entries 0 and 1 share (Leela, aaaa1111bbbb2222, 11111111aaaaaaaa) -> only 3 unique builds
        self.assertEqual(len(net_calls), 3)
        self.assertEqual(len(eng_calls), 3)
        self.assertEqual(len(resolved), 4)
        self.assertEqual(resolved[0], resolved[1])
        self.assertNotEqual(resolved[0], resolved[2])
        self.assertNotEqual(resolved[0], resolved[3])
        self.assertEqual(cfg.gauntlet_resolved, resolved)
        # Original workload['test']['dev'] restored
        self.assertEqual(cfg.workload['test']['dev'], orig_dev)

    def test_results_reporter_uses_bulk_mode_for_gauntlet(self):
        cfg = _make_config('GAUNTLET')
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

    def test_report_results_gauntlet_join_and_drops_unmatched_pairs(self):
        # 3 entries: baseline (id=100), cand1 (id=101), cand2 (id=102)
        entries = _make_gauntlet_entries()[:3]
        cfg = _make_config('GAUNTLET', entries=entries)

        # Baseline (runner_idx=0) completed pairs: 0 (p=4), 1 (p=2), 2 (p=0), 3 (p=3)
        #   (pair 4 dropped due to hw_crash)
        # Cand 1 (runner_idx=1) completed pairs: 0 (p=3), 1 (p=2), 3 (p=1), 4 (p=4)
        #   -> inner join with baseline keeps ONLY {0, 1, 3} (drops 2 and 4)
        # Cand 2 (runner_idx=2) completed pairs: 1 (p=4), 2 (p=1), 3 (p=3), 4 (p=0)
        #   -> inner join with baseline keeps ONLY {1, 2, 3} (drops 0 and 4)
        batches = [
            # Baseline batches
            {
                'runner_idx': 0,
                'trinomial': [0, 0, 2], 'pentanomial': [0, 0, 0, 0, 1],
                'pairs': [{'pair_idx': 0, 'penta': 4, 'trinomial': [0, 0, 2]}],
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
            {
                'runner_idx': 0,
                'trinomial': [1, 0, 1], 'pentanomial': [0, 0, 1, 0, 0],
                'pairs': [{'pair_idx': 1, 'penta': 2, 'trinomial': [1, 0, 1]}],
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
            {
                'runner_idx': 0,
                'trinomial': [2, 0, 0], 'pentanomial': [1, 0, 0, 0, 0],
                'pairs': [{'pair_idx': 2, 'penta': 0, 'trinomial': [2, 0, 0]}],
                'crashes': 1, 'timelosses': 0, 'illegals': 0,
            },
            {
                'runner_idx': 0,
                'trinomial': [0, 1, 1], 'pentanomial': [0, 0, 0, 1, 0],
                'pairs': [{'pair_idx': 3, 'penta': 3, 'trinomial': [0, 1, 1]}],
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
            # Candidate 1 batches
            {
                'runner_idx': 1,
                'trinomial': [0, 1, 1], 'pentanomial': [0, 0, 0, 1, 0],
                'pairs': [{'pair_idx': 0, 'penta': 3, 'trinomial': [0, 1, 1]}],
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
            {
                'runner_idx': 1,
                'trinomial': [0, 2, 0], 'pentanomial': [0, 0, 1, 0, 0],
                'pairs': [{'pair_idx': 1, 'penta': 2, 'trinomial': [0, 2, 0]}],
                'crashes': 0, 'timelosses': 1, 'illegals': 0,
            },
            {
                'runner_idx': 1,
                'trinomial': [1, 1, 0], 'pentanomial': [0, 1, 0, 0, 0],
                'pairs': [{'pair_idx': 3, 'penta': 1, 'trinomial': [1, 1, 0]}],
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
            {
                'runner_idx': 1,
                'trinomial': [0, 0, 2], 'pentanomial': [0, 0, 0, 0, 1],
                'pairs': [{'pair_idx': 4, 'penta': 4, 'trinomial': [0, 0, 2]}],  # unmatched in baseline
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
            # Candidate 2 batches
            {
                'runner_idx': 2,
                'trinomial': [0, 0, 2], 'pentanomial': [0, 0, 0, 0, 1],
                'pairs': [{'pair_idx': 1, 'penta': 4, 'trinomial': [0, 0, 2]}],
                'crashes': 0, 'timelosses': 0, 'illegals': 1,
            },
            {
                'runner_idx': 2,
                'trinomial': [1, 1, 0], 'pentanomial': [0, 1, 0, 0, 0],
                'pairs': [{'pair_idx': 2, 'penta': 1, 'trinomial': [1, 1, 0]}],
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
            {
                'runner_idx': 2,
                'trinomial': [0, 1, 1], 'pentanomial': [0, 0, 0, 1, 0],
                'pairs': [{'pair_idx': 3, 'penta': 3, 'trinomial': [0, 1, 1]}],
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
            {
                'runner_idx': 2,
                'trinomial': [2, 0, 0], 'pentanomial': [1, 0, 0, 0, 0],
                'pairs': [{'pair_idx': 4, 'penta': 0, 'trinomial': [2, 0, 0]}],  # unmatched in baseline
                'crashes': 0, 'timelosses': 0, 'illegals': 0,
            },
        ]

        with mock.patch.object(worker.ServerReporter, 'report') as report_mock:
            worker.ServerReporter.report_results(cfg, batches, final_report=True)

        report_mock.assert_called_once()
        _, endpoint, payload = report_mock.call_args[0]
        self.assertEqual(endpoint, 'clientSubmitResults')

        gr = json.loads(payload['gauntlet_results'])

        # Baseline marginal over {0, 1, 2, 3}:
        # tri: [0,0,2] + [1,0,1] + [2,0,0] + [0,1,1] = [3, 1, 4]
        # penta: p={4, 2, 0, 3} => [1, 0, 1, 1, 1]
        self.assertEqual(gr['baseline'], {
            'id': 100,
            'trinomial': [3, 1, 4],
            'pentanomial': [1, 0, 1, 1, 1],
        })

        self.assertEqual(len(gr['candidates']), 2)

        # Candidate 1 joined over {0, 1, 3}:
        # joint[p_cand][p_base]: (3, 4), (2, 2), (1, 3)
        expected_j1 = [[0] * 5 for _ in range(5)]
        expected_j1[3][4] = 1
        expected_j1[2][2] = 1
        expected_j1[1][3] = 1
        # tri: [0,1,1] + [0,2,0] + [1,1,0] = [1, 4, 1]
        # penta: p={3, 2, 1} => [0, 1, 1, 1, 0]
        self.assertEqual(gr['candidates'][0], {
            'id': 101,
            'trinomial': [1, 4, 1],
            'pentanomial': [0, 1, 1, 1, 0],
            'joint_5x5': expected_j1,
        })

        # Candidate 2 joined over {1, 2, 3}:
        # joint[p_cand][p_base]: (4, 2), (1, 0), (3, 3)
        expected_j2 = [[0] * 5 for _ in range(5)]
        expected_j2[4][2] = 1
        expected_j2[1][0] = 1
        expected_j2[3][3] = 1
        # tri: [0,0,2] + [1,1,0] + [0,1,1] = [1, 2, 3]
        # penta: p={4, 1, 3} => [0, 1, 0, 1, 1]
        self.assertEqual(gr['candidates'][1], {
            'id': 102,
            'trinomial': [1, 2, 3],
            'pentanomial': [0, 1, 0, 1, 1],
            'joint_5x5': expected_j2,
        })

        # Summed top-level trinomial: [3,1,4] + [1,4,1] + [1,2,3] = [5, 7, 8]
        # Summed top-level pentanomial: [1,0,1,1,1] + [0,1,1,1,0] + [0,1,0,1,1] = [1, 2, 2, 3, 2]
        self.assertEqual(payload['trinomial'], '5 7 8')
        self.assertEqual(payload['pentanomial'], '1 2 2 3 2')
        self.assertEqual(payload['crashes'], 1)
        self.assertEqual(payload['timelosses'], 1)
        self.assertEqual(payload['illegals'], 1)

    def test_complete_workload_runs_m_sequential_tasks_for_gauntlet(self):
        cfg = _make_config('GAUNTLET', upload_pgns='COMPACT')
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

        def fake_download_net(config, branch):
            net = config.workload['test'][branch]['network']
            return 'Networks/%s' % net if net else None

        def fake_download_eng(config, branch, net_path):
            d = config.workload['test'][branch]
            return '%s-%s-%s' % (d['engine'], d['sha'][:8], net_path[-8:] if net_path else 'nonet')

        with mock.patch.object(worker.utils, 'download_opening_book'), \
             mock.patch.object(worker, 'safe_download_network_weights', side_effect=fake_download_net), \
             mock.patch.object(worker, 'safe_download_engine', side_effect=fake_download_eng), \
             mock.patch.object(worker, 'determine_scale_factor', return_value=(1.0, 1.0)) as scale_mock, \
             mock.patch.object(worker, 'run_and_parse_runner', side_effect=fake_run), \
             mock.patch.object(worker.ResultsReporter, 'process_until_finished'), \
             mock.patch.object(worker.ResultsReporter, 'send_errors') as send_errors_mock, \
             mock.patch.object(worker.MatchRunner, 'kill_everything') as kill_all_mock, \
             mock.patch.object(worker.utils, 'kill_process_by_name') as kill_proc_mock, \
             mock.patch.object(worker.pgn_util, 'compress_pgn_files', return_value=b'pgn') as compress_mock, \
             mock.patch.object(worker.ServerReporter, 'report_pgn') as report_pgn_mock:
            worker.complete_workload(cfg)

        # Sequential execution (max_workers=1) across all 4 entries
        self.assertEqual(max_concurrent[0], 1)
        self.assertEqual([idx for idx, _ in execution_order], [0, 1, 2, 3])

        # Verify each runner's command has its own options/tc/binary and identical opening book start/srand
        self.assertIn('cmd=./Leela-aaaa1111-aaaaaaaa', execution_order[0][1])
        self.assertIn('option.Cpuct=1.745', execution_order[0][1])

        self.assertIn('cmd=./Leela-aaaa1111-aaaaaaaa', execution_order[1][1])
        self.assertIn('option.Cpuct=2.100', execution_order[1][1])

        self.assertIn('cmd=./Leela-aaaa1111-bbbbbbbb', execution_order[2][1])
        self.assertIn('tc=inf nodes=1600', execution_order[2][1])

        self.assertIn('cmd=./Leela-lc5-cccc3333-aaaaaaaa', execution_order[3][1])
        self.assertIn('option.Cpuct=1.500', execution_order[3][1])

        for _, cmd in execution_order:
            self.assertIn('start=42 -srand 987654', cmd)
            self.assertIn('cmd=./Stockfish-eeee5555-nonet', cmd)

        # determine_scale_factor called with baseline binary and base binary
        scale_mock.assert_called_once_with(cfg, 'Leela-aaaa1111-aaaaaaaa', 'Stockfish-eeee5555-nonet')

        # send_errors called with task_cnt == 4
        self.assertEqual(send_errors_mock.call_args[0][1], 4)

        # kill_everything called with baseline + base, and extra distinct dev binaries killed too
        kill_all_mock.assert_called_once_with('Leela-aaaa1111-aaaaaaaa', 'Stockfish-eeee5555-nonet')
        killed_extras = {c[0][0] for c in kill_proc_mock.call_args_list}
        self.assertEqual(killed_extras, {'Leela-aaaa1111-bbbbbbbb', 'Leela-lc5-cccc3333-aaaaaaaa'})

        # compress_pgn_files called with 4 PGN files
        pgn_files_arg = compress_mock.call_args[0][0]
        self.assertEqual(len(pgn_files_arg), 4)
        for i in range(4):
            self.assertTrue(pgn_files_arg[i].endswith('.%d.pgn' % i))
        report_pgn_mock.assert_called_once()


if __name__ == '__main__':
    unittest.main()
