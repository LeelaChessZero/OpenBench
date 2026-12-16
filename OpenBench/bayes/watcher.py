import datetime
import logging
import threading

from django.db import close_old_connections, transaction
from django.utils import timezone

from OpenBench.bayes.optimizer import compute_model_and_plot_data, suggest_next_points

logger = logging.getLogger(__name__)

STALE_ASSIGNMENT_MINUTES = 15
POLL_INTERVAL_SECONDS = 3.0
MIN_QUEUE_BUFFER = 4
MAX_QUEUE_BUFFER = 16

_WAKE_EVENT = threading.Event()


def wake_bayes_watcher():
    """Signal the in-process BayesWatcher to run immediately."""
    _WAKE_EVENT.set()


def serialize_param_specs(bayes_run):
    return [
        {
            'name': p.name,
            'index': p.index,
            'param_type': p.param_type,
            'min_value': p.min_value,
            'max_value': p.max_value,
            'prior': p.prior,
            'categories': list(p.categories or []),
            'default_value': p.default_value,
        }
        for p in bayes_run.parameters.order_by('index')
    ]


def _serialize_eval(ev):
    return {
        'id': ev.id,
        'params': dict(ev.params or {}),
        'elo': ev.elo,
        'elo_var': ev.elo_var,
        'games': ev.games,
        'LL': ev.LL,
        'LD': ev.LD,
        'DD': ev.DD,
        'WL': ev.WL,
        'DW': ev.DW,
        'WW': ev.WW,
    }


def reclaim_stale_evaluations(bayes_run, stale_minutes=STALE_ASSIGNMENT_MINUTES):
    """Mark ASSIGNED evaluations as ABANDONED if their machine went offline or switched tests."""
    from OpenBench.models import BayesEvaluation

    cutoff = timezone.now() - datetime.timedelta(minutes=stale_minutes)
    assigned = list(
        BayesEvaluation.objects
        .select_related('machine')
        .filter(bayes_run=bayes_run, status=BayesEvaluation.Status.ASSIGNED)
    )
    stale_ids = []
    for ev in assigned:
        if ev.machine is None:
            if ev.assigned_at and ev.assigned_at < cutoff:
                stale_ids.append(ev.id)
        else:
            switched = ev.machine.workload != bayes_run.tune_id
            offline = ev.machine.updated < cutoff
            if switched or offline:
                stale_ids.append(ev.id)

    if stale_ids:
        BayesEvaluation.objects.filter(id__in=stale_ids).update(status=BayesEvaluation.Status.ABANDONED)
    return len(stale_ids)


def process_bayes_run(bayes_run_id):
    """Run one refit + queue refill cycle for a single BayesRun.

    All heavy GP fitting and plot-grid computation happens outside any DB transaction
    so SQLite write locks are held only for a few milliseconds.
    """
    from OpenBench.models import BayesEvaluation, BayesRun, Machine

    try:
        bayes_run = BayesRun.objects.select_related('tune').get(id=bayes_run_id)
    except BayesRun.DoesNotExist:
        return False

    reclaim_stale_evaluations(bayes_run)

    # Snapshot current state (read-only)
    param_specs = serialize_param_specs(bayes_run)
    if not param_specs:
        return False

    completed = list(
        bayes_run.evaluations
        .filter(status=BayesEvaluation.Status.COMPLETED)
        .order_by('completed_at', 'id')
    )
    assigned = list(
        bayes_run.evaluations
        .filter(status=BayesEvaluation.Status.ASSIGNED)
        .order_by('id')
    )
    queued = list(
        bayes_run.evaluations
        .filter(status=BayesEvaluation.Status.QUEUED)
        .order_by('id')
    )

    # Estimate active workers on this tune to size the pre-computed queue buffer
    recent_cutoff = timezone.now() - datetime.timedelta(minutes=2)
    active_workers = Machine.objects.filter(
        workload=bayes_run.tune_id, updated__gte=recent_cutoff
    ).count()
    target_buffer = min(MAX_QUEUE_BUFFER, max(MIN_QUEUE_BUFFER, active_workers + 2))

    remaining_budget = max(0, bayes_run.iterations - len(completed) - len(assigned))
    desired_queued = 0 if (bayes_run.tune.finished or bayes_run.tune.deleted) else min(target_buffer, remaining_budget)
    need_refill = len(queued) < desired_queued

    if not bayes_run.dirty and not need_refill:
        return False

    completed_data = [_serialize_eval(e) for e in completed]
    pending_data = [_serialize_eval(e) for e in (assigned + queued)]

    # --- Heavy compute OUTSIDE any DB transaction ---
    summary, plot_data = (
        compute_model_and_plot_data(param_specs, completed_data, seed=bayes_run.random_seed)
        if completed_data else ({}, {})
    )

    # If the GP just updated after new observations, replace stale QUEUED points
    # when we are in the BO phase so workers get the freshest acquisition points.
    replace_queued = bayes_run.dirty and len(completed_data) >= max(bayes_run.n_initial_points, 3) and desired_queued > 0
    if replace_queued:
        pending_for_kb = [_serialize_eval(e) for e in assigned]
        n_to_generate = desired_queued
    else:
        pending_for_kb = pending_data
        n_to_generate = max(0, desired_queued - len(queued))

    new_points = []
    if n_to_generate > 0:
        new_points = suggest_next_points(
            param_specs=param_specs,
            completed_evals=completed_data,
            pending_evals=pending_for_kb,
            n_needed=n_to_generate,
            n_initial_points=bayes_run.n_initial_points,
            acq_function=bayes_run.acq_function,
            seed=bayes_run.random_seed,
        )

    # --- Short atomic write transaction ---
    with transaction.atomic():
        locked = BayesRun.objects.select_for_update().get(id=bayes_run_id)
        if replace_queued:
            BayesEvaluation.objects.filter(
                bayes_run=locked, status=BayesEvaluation.Status.QUEUED
            ).delete()
        if new_points:
            BayesEvaluation.objects.bulk_create([
                BayesEvaluation(
                    bayes_run=locked,
                    status=BayesEvaluation.Status.QUEUED,
                    params=pt,
                )
                for pt in new_points
            ])
        locked.model_summary = summary
        locked.plot_data = plot_data
        locked.dirty = False
        locked.save(update_fields=['model_summary', 'plot_data', 'dirty'])

    return True


def run_bayes_watcher_once():
    """Process all active or dirty BayesRuns once."""
    from OpenBench.models import BayesRun
    from django.db.models import Q

    runs = list(
        BayesRun.objects
        .filter(
            Q(dirty=True)
            | Q(tune__approved=True, tune__finished=False, tune__deleted=False)
        )
        .values_list('id', flat=True)
    )
    processed = 0
    for run_id in runs:
        try:
            if process_bayes_run(run_id):
                processed += 1
        except Exception:
            logger.exception('BayesWatcher failed for BayesRun id=%s', run_id)
    return processed


class BayesWatcher(threading.Thread):
    """Background daemon thread that refits GPs and refills evaluation queues for BAYES tunes."""

    def __init__(self, stop_event, daemon=True):
        super().__init__(name='BayesWatcher', daemon=daemon)
        self.stop_event = stop_event

    def run(self):
        while not self.stop_event.is_set():
            try:
                close_old_connections()
                run_bayes_watcher_once()
            except Exception:
                logger.exception('BayesWatcher loop error')
            finally:
                close_old_connections()

            _WAKE_EVENT.wait(timeout=POLL_INTERVAL_SECONDS)
            _WAKE_EVENT.clear()
