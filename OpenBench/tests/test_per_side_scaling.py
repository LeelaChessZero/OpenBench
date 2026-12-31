import importlib.util
import os
import sys

from django.test import SimpleTestCase

# Load Client/worker.py's compute_scale_factors without needing full worker runtime
_CLIENT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'Client')


def _load_compute_scale_factors():
    if _CLIENT_DIR not in sys.path:
        sys.path.insert(0, _CLIENT_DIR)
    spec = importlib.util.spec_from_file_location(
        'ob_client_worker_for_test', os.path.join(_CLIENT_DIR, 'worker.py')
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compute_scale_factors


class PerSideScalingTests(SimpleTestCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.compute_scale_factors = staticmethod(_load_compute_scale_factors())

    def _workload(self, dev_ref, base_ref, scale_nps=793267, scale_method='BASE',
                  dev_engine='Leela', base_engine='Leela'):
        return {
            'test': {
                'scale_nps': scale_nps,
                'scale_method': scale_method,
                'dev': {'engine': dev_engine, 'scale_nps': dev_ref},
                'base': {'engine': base_engine, 'scale_nps': base_ref},
            }
        }

    def test_gpu_vs_cpu_unscaled_dev_scaled_base(self):
        wl = self._workload(
            dev_ref=0, base_ref=793267, scale_nps=0, scale_method='DEV',
            dev_engine='Leela', base_engine='Stockfish',
        )
        dev_f, base_f = self.compute_scale_factors(wl, dev_nps=25000, base_nps=1000000)
        self.assertEqual(dev_f, 1.0)
        self.assertAlmostEqual(base_f, 793267 / 1000000)

    def test_gpu_vs_cpu_scaled_dev_and_base(self):
        wl = self._workload(
            dev_ref=6250, base_ref=793267, scale_nps=45000, scale_method='BASE',
            dev_engine='Leela', base_engine='Stockfish',
        )
        dev_f, base_f = self.compute_scale_factors(wl, dev_nps=50000, base_nps=1000000)
        self.assertAlmostEqual(dev_f, 45000 / 50000)
        self.assertAlmostEqual(base_f, 793267 / 1000000)

    def test_gpu_vs_gpu_unscaled_and_scaled(self):
        wl_unscaled = self._workload(dev_ref=0, base_ref=0, scale_nps=0, scale_method='BASE')
        dev_f, base_f = self.compute_scale_factors(wl_unscaled, dev_nps=30000, base_nps=10000)
        self.assertEqual((dev_f, base_f), (1.0, 1.0))

        wl_scaled = self._workload(dev_ref=0, base_ref=0, scale_nps=45000, scale_method='BASE')
        dev_f, base_f = self.compute_scale_factors(wl_scaled, dev_nps=30000, base_nps=25000)
        self.assertAlmostEqual(dev_f, 45000 / 25000)
        self.assertAlmostEqual(base_f, 45000 / 25000)

    def test_cpu_vs_gpu_scaled_dev_unscaled_base(self):
        wl = self._workload(
            dev_ref=793267, base_ref=0, scale_nps=793267, scale_method='BASE',
            dev_engine='Stockfish', base_engine='Leela',
        )
        dev_f, base_f = self.compute_scale_factors(wl, dev_nps=1000000, base_nps=20000)
        self.assertAlmostEqual(dev_f, 793267 / 1000000)
        self.assertEqual(base_f, 1.0)

    def test_cpu_vs_cpu_preserves_shared_scale_method(self):
        wl_base = self._workload(
            dev_ref=793267, base_ref=793267, scale_nps=800000, scale_method='BASE',
            dev_engine='Stockfish', base_engine='Stockfish',
        )
        dev_f, base_f = self.compute_scale_factors(wl_base, dev_nps=1200000, base_nps=1000000)
        self.assertAlmostEqual(dev_f, 0.8)
        self.assertAlmostEqual(base_f, 0.8)

        wl_dev = self._workload(
            dev_ref=793267, base_ref=793267, scale_nps=600000, scale_method='DEV',
            dev_engine='Stockfish', base_engine='Stockfish',
        )
        dev_f, base_f = self.compute_scale_factors(wl_dev, dev_nps=1200000, base_nps=1000000)
        self.assertAlmostEqual(dev_f, 0.5)
        self.assertAlmostEqual(base_f, 0.5)
