import datetime
import logging
import threading

from django.db import close_old_connections, transaction
from django.db.models import Max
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
        'elo_cov': ev.elo_cov,
        'pair_group': ev.pair_group,
        'pair_slot': ev.pair_slot,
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
    stale_ids = set()
    for ev in assigned:
        if ev.machine is None:
            if ev.assigned_at and ev.assigned_at < cutoff:
                stale_ids.add(ev.id)
        else:
            switched = ev.machine.workload != bayes_run.tune_id
            offline = ev.machine.updated < cutoff
            if switched or offline:
                stale_ids.add(ev.id)

    # Abandon paired ASSIGNED evaluations together so half-pairs are never left dangling
    stale_groups = {
        ev.pair_group for ev in assigned
        if ev.id in stale_ids and ev.pair_group is not None
    }
    if stale_groups:
        for ev in assigned:
            if ev.pair_group in stale_groups:
                stale_ids.add(ev.id)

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

    is_paired = (bayes_run.pairing_mode == BayesRun.PairingMode.PAIRED_4GAME)
    remaining_budget = max(0, bayes_run.iterations - len(completed) - len(assigned))
    is_closed = bayes_run.tune.finished or bayes_run.tune.deleted

    if is_paired:
        target_pairs = min(MAX_QUEUE_BUFFER // 2, max(MIN_QUEUE_BUFFER // 2, active_workers + 2))
        remaining_pairs = (remaining_budget + 1) // 2 if remaining_budget > 0 else 0
        desired_pairs = 0 if is_closed else min(target_pairs, remaining_pairs)
        queued_groups = {}
        for qev in queued:
            if qev.pair_group is not None:
                queued_groups.setdefault(qev.pair_group, set()).add(qev.pair_slot)
        complete_queued_pairs = sum(1 for slots in queued_groups.values() if 0 in slots and 1 in slots)
        need_refill = complete_queued_pairs < desired_pairs
    else:
        target_buffer = min(MAX_QUEUE_BUFFER, max(MIN_QUEUE_BUFFER, active_workers + 2))
        desired_queued = 0 if is_closed else min(target_buffer, remaining_budget)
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

    # When dirty (new observation or live bounds edit), replace stale QUEUED points
    # so workers immediately receive candidates from the updated GP / bounds.
    new_points = []
    new_pairs = []
    if is_paired:
        replace_queued = bayes_run.dirty and desired_pairs > 0
        if replace_queued:
            pending_for_kb = [_serialize_eval(e) for e in assigned]
            n_pairs_to_generate = desired_pairs
        else:
            pending_for_kb = pending_data
            n_pairs_to_generate = max(0, desired_pairs - complete_queued_pairs)

        if n_pairs_to_generate > 0:
            new_pairs = suggest_next_points(
                param_specs=param_specs,
                completed_evals=completed_data,
                pending_evals=pending_for_kb,
                n_needed=n_pairs_to_generate,
                n_initial_points=bayes_run.n_initial_points,
                acq_function=bayes_run.acq_function,
                seed=bayes_run.random_seed,
                paired=True,
            )
    else:
        replace_queued = bayes_run.dirty and desired_queued > 0
        if replace_queued:
            pending_for_kb = [_serialize_eval(e) for e in assigned]
            n_to_generate = desired_queued
        else:
            pending_for_kb = pending_data
            n_to_generate = max(0, desired_queued - len(queued))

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
        if is_paired and new_pairs:
            next_group = (locked.evaluations.aggregate(m=Max('pair_group'))['m'] or 0) + 1
            rows = []
            for pt0, pt1 in new_pairs:
                rows.append(BayesEvaluation(
                    bayes_run=locked,
                    status=BayesEvaluation.Status.QUEUED,
                    params=pt0,
                    pair_group=next_group,
                    pair_slot=0,
                ))
                rows.append(BayesEvaluation(
                    bayes_run=locked,
                    status=BayesEvaluation.Status.QUEUED,
                    params=pt1,
                    pair_group=next_group,
                    pair_slot=1,
                ))
                next_group += 1
            BayesEvaluation.objects.bulk_create(rows)
        elif new_points:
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
