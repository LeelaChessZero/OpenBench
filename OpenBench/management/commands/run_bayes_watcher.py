import signal
import threading

from django.core.management.base import BaseCommand

from OpenBench.bayes.watcher import BayesWatcher


class Command(BaseCommand):
    help = 'Run the Bayesian Optimization background watcher loop (alternative to in-process WSGI thread).'

    def handle(self, *args, **options):
        stop_event = threading.Event()

        def _handle_sig(signum, frame):
            stop_event.set()

        signal.signal(signal.SIGINT, _handle_sig)
        signal.signal(signal.SIGTERM, _handle_sig)

        self.stdout.write(self.style.SUCCESS('Starting OpenBench BayesWatcher...'))
        watcher = BayesWatcher(stop_event, daemon=False)
        watcher.start()
        while watcher.is_alive():
            watcher.join(timeout=1.0)
        self.stdout.write('BayesWatcher stopped.')
