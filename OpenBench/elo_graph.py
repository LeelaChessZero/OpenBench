import math

from OpenBench.models import EloHistory, GauntletRun
from OpenBench.stats import Elo

MAX_ELO_HISTORY_POINTS = 400


def _thin_points(points, max_points=MAX_ELO_HISTORY_POINTS):
    """Drop interior points with the smallest neighbor game span to stay bounded."""
    while len(points) > max_points:
        drop_idx = min(
            range(1, len(points) - 1),
            key=lambda i: points[i + 1][0] - points[i - 1][0],
        )
        points.pop(drop_idx)


def _gauntlet_entry_point(entry):
    """Compute [pairs, lower, delta_elo, upper] for a non-baseline GauntletEntry, or None."""
    from OpenBench.gauntlet.stats import paired_diff_elo_stats

    st = paired_diff_elo_stats(entry.joint_counts)
    pairs = int(st.get('pairs', 0))
    if pairs < 2:
        return None

    delta_elo = st['delta_elo']
    delta_ci95 = st['delta_ci95']
    lower = delta_elo - delta_ci95
    upper = delta_elo + delta_ci95

    if not (math.isfinite(lower) and math.isfinite(delta_elo) and math.isfinite(upper)):
        return None

    return [pairs, round(lower, 2), round(delta_elo, 2), round(upper, 2)]


def record_gauntlet_elo_points(test):
    """Record per-arm paired ΔElo and 95% CI snapshots for a GAUNTLET test."""
    try:
        run = test.gauntlet_run
    except GauntletRun.DoesNotExist:
        return

    entries = list(run.entries.filter(is_baseline=False).order_by('index'))
    updates = {}
    for entry in entries:
        point = _gauntlet_entry_point(entry)
        if point is not None:
            updates[str(entry.id)] = point

    if not updates:
        return

    history, _ = EloHistory.objects.get_or_create(test=test)
    raw = history.points
    arms = dict(raw.get('arms') or {}) if isinstance(raw, dict) else {}

    changed = not isinstance(raw, dict)
    for key, point in updates.items():
        series = list(arms.get(key) or [])
        if series and series[-1][0] == point[0]:
            if series[-1] != point:
                series[-1] = point
                changed = True
        else:
            series.append(point)
            _thin_points(series)
            changed = True
        arms[key] = series

    if changed:
        history.points = {'arms': arms}
        history.save(update_fields=['points'])


def record_elo_point(test):
    """Record the current Elo and 95% CI snapshot for SPRT/GAMES/GAUNTLET tests."""
    if test.test_mode == 'GAUNTLET':
        record_gauntlet_elo_points(test)
        return

    if test.test_mode not in ('SPRT', 'GAMES'):
        return

    results = test.results()
    if test.games <= 0 or sum(results) < 2:
        return

    lower, elo, upper = Elo(results)
    if not (math.isfinite(lower) and math.isfinite(elo) and math.isfinite(upper)):
        return

    point = [int(test.games), round(lower, 2), round(elo, 2), round(upper, 2)]

    history, _ = EloHistory.objects.get_or_create(test=test)
    points = list(history.points or [])

    if points and points[-1][0] == point[0]:
        points[-1] = point
    else:
        points.append(point)
        _thin_points(points)

    history.points = points
    history.save(update_fields=['points'])


def get_gauntlet_elo_graph_data(workload):
    """Return JSON-serializable multi-arm Elo graph payload for a GAUNTLET workload."""
    try:
        run = workload.gauntlet_run
    except GauntletRun.DoesNotExist:
        return {
            'test_mode': 'GAUNTLET',
            'stopping_mode': 'FIXED',
            'elolower': None,
            'eloupper': None,
            'arms': [],
            'finished': workload.finished,
        }

    try:
        raw = workload.elo_history.points
        stored_arms = dict(raw.get('arms') or {}) if isinstance(raw, dict) else {}
    except EloHistory.DoesNotExist:
        stored_arms = {}

    arms = []
    for entry in run.entries.filter(is_baseline=False).order_by('index'):
        series = list(stored_arms.get(str(entry.id)) or [])
        if not series:
            fallback_point = _gauntlet_entry_point(entry)
            if fallback_point is not None:
                series = [fallback_point]
        arms.append({
            'id': entry.id,
            'index': entry.index,
            'name': entry.name,
            'status': entry.status,
            'points': series,
        })

    is_sprt = (run.stopping_mode == GauntletRun.StoppingMode.SPRT)
    return {
        'test_mode': 'GAUNTLET',
        'stopping_mode': run.stopping_mode,
        'elolower': run.elo0 if is_sprt else None,
        'eloupper': run.elo1 if is_sprt else None,
        'arms': arms,
        'finished': workload.finished,
    }


def get_elo_graph_data(workload):
    """Return JSON-serializable Elo graph payload for a TEST or GAUNTLET workload."""
    if workload.test_mode == 'GAUNTLET':
        return get_gauntlet_elo_graph_data(workload)

    try:
        points = list(workload.elo_history.points or [])
    except EloHistory.DoesNotExist:
        points = []

    is_sprt = workload.test_mode == 'SPRT'
    return {
        'points': points,
        'test_mode': workload.test_mode,
        'elolower': workload.elolower if is_sprt else None,
        'eloupper': workload.eloupper if is_sprt else None,
        'passed': workload.passed,
        'failed': workload.failed,
        'finished': workload.finished,
    }
