import os
import sys
import unittest
from types import SimpleNamespace

from django.conf import settings
from django.test import SimpleTestCase

_CLIENT_DIR = os.path.join(settings.BASE_DIR, 'Client')
if _CLIENT_DIR not in sys.path:
    sys.path.insert(0, _CLIENT_DIR)

try:
    from worker import MatchRunner
except ImportError:
    MatchRunner = None
from OpenBench.templatetags.mytags import (
    longStatBlock,
    longStatBlockHTML,
    test_is_smp,
    test_is_smp_odds,
)
from OpenBench.workloads.get_workload import game_distribution
from OpenBench.workloads.verify_workload import verify_options


class OptionalThreadsAndHashTests(SimpleTestCase):

    def _make_request(self, **post_data):
        return SimpleNamespace(POST=post_data)

    def _make_test(self, dev_options='', base_options='', test_mode='SPRT'):
        return SimpleNamespace(
            dev_options=dev_options,
            base_options=base_options,
            dev_time_control='8.0+0.08',
            base_time_control='8.0+0.08',
            test_mode=test_mode,
            workload_size=8,
            currentllr=0.5,
            lowerllr=-2.94,
            upperllr=2.94,
            elolower=0.0,
            eloupper=3.0,
            use_penta=True,
            results=lambda: (2, 10, 20, 15, 3),
            as_nwld=lambda: (100, 35, 25, 40),
            as_penta=lambda: (2, 10, 20, 15, 3),
        )

    def _make_machine(self, concurrency=8, physical_cores=4, sockets=1):
        return SimpleNamespace(
            info={
                'concurrency': concurrency,
                'physical_cores': physical_cores,
                'sockets': sockets,
            }
        )

    def test_verify_options_allows_missing_threads_and_hash(self):
        for opts in ('', 'CPuct=1.745 FpuValue=0.33', 'Threads=2', 'Hash=1', 'Threads=2 Hash=1'):
            req = self._make_request(dev_options=opts)
            errors = []
            verify_options(errors, req, 'dev_options', 'Threads', 'Dev Options')
            verify_options(errors, req, 'dev_options', 'Hash', 'Dev Options')
            self.assertEqual(errors, [], f'Unexpected errors for {opts!r}: {errors}')

    def test_verify_options_rejects_invalid_explicit_threads_or_hash(self):
        for opt, opts in [
            ('Threads', 'Threads=0'),
            ('Threads', 'Threads=abc'),
            ('Hash', 'Hash=0'),
            ('Hash', 'Hash=-4'),
            ('Hash', 'Hash=abc'),
        ]:
            req = self._make_request(dev_options=opts)
            errors = []
            verify_options(errors, req, 'dev_options', opt, 'Dev Options')
            self.assertEqual(len(errors), 1, f'Expected error for {opt} with {opts!r}')

    def test_game_distribution_without_threads(self):
        machine = self._make_machine()
        for dev_opts, base_opts in [
            ('', ''),
            ('CPuct=1.745', 'CPuct=1.5'),
            ('Threads=2 Hash=1', 'Threads=2 Hash=1'),
            ('Threads=4', ''),
        ]:
            test = self._make_test(dev_options=dev_opts, base_options=base_opts)
            dist = game_distribution(test, machine)
            self.assertEqual(dist['concurrency-per'], 1)
            self.assertEqual(dist['rounds-per-runner'], 8)
            self.assertGreaterEqual(dist['runner-count'], 1)

    def test_long_stat_blocks_omit_absent_threads_and_hash(self):
        test_empty = self._make_test(dev_options='')
        text = longStatBlock(test_empty)
        html_out = str(longStatBlockHTML(test_empty))
        self.assertIn('SPRT  | 8.0+0.08s\n', text)
        self.assertNotIn('Threads=', text)
        self.assertNotIn('Hash=', text)
        self.assertNotIn('Threads=', html_out)
        self.assertNotIn('Hash=', html_out)

        test_hash_only = self._make_test(dev_options='Hash=16 CPuct=1.5')
        text = longStatBlock(test_hash_only)
        html_out = str(longStatBlockHTML(test_hash_only))
        self.assertIn('SPRT  | 8.0+0.08s Hash=16MB\n', text)
        self.assertNotIn('Threads=', text)
        self.assertNotIn('Threads=', html_out)
        self.assertIn('Hash=', html_out)

        test_legacy = self._make_test(dev_options='Threads=2 Hash=1')
        text = longStatBlock(test_legacy)
        html_out = str(longStatBlockHTML(test_legacy))
        self.assertIn('SPRT  | 8.0+0.08s Threads=2 Hash=1MB\n', text)
        self.assertIn('Threads=', html_out)
        self.assertIn('Hash=', html_out)

    def test_smp_badges_always_false(self):
        for dev_opts, base_opts in [
            ('', ''),
            ('Threads=2 Hash=1', 'Threads=2 Hash=1'),
            ('Threads=4 Hash=1', 'Threads=1 Hash=1'),
            ('Threads=2', ''),
        ]:
            test = self._make_test(dev_options=dev_opts, base_options=base_opts)
            self.assertFalse(test_is_smp(test))
            self.assertFalse(test_is_smp_odds(test))

    @unittest.skipIf(MatchRunner is None, 'Client dependencies not installed')
    def test_client_engine_settings_handles_empty_and_custom_options(self):
        def make_config(opts):
            return SimpleNamespace(
                syzygy_max=0,
                syzygy_path='',
                workload={
                    'test': {
                        'type': 'SPRT',
                        'syzygy_wdl': 'DISABLED',
                        'dev': {
                            'engine': 'Leela',
                            'options': opts,
                            'time_control': 'N=1000',
                        },
                    }
                },
            )

        cmd_empty = MatchRunner.engine_settings(make_config(''), 'lc0', 'dev', 1.0, 0)
        self.assertNotIn('option.', cmd_empty)
        self.assertEqual(cmd_empty, '-engine dir=Engines/ cmd=./lc0 proto=uci tc=inf nodes=1000 name=Leela-dev')

        cmd_custom = MatchRunner.engine_settings(
            make_config('CPuct=1.745 FpuValue=0.33'), 'lc0', 'dev', 1.0, 0
        )
        self.assertNotIn('option.Threads', cmd_custom)
        self.assertNotIn('option.Hash', cmd_custom)
        self.assertIn('option.CPuct=1.745 option.FpuValue=0.33', cmd_custom)
