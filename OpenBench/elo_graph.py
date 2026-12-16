import math

from OpenBench.models import EloHistory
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


def record_elo_point(test):
    """Record the current Elo and 95% CI snapshot for SPRT/GAMES tests."""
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


def get_elo_graph_data(workload):
    """Return JSON-serializable Elo graph payload for a TEST workload."""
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
