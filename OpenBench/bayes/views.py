import math

from django.http import HttpResponse, JsonResponse

from OpenBench.models import BayesEvaluation, Test
from OpenBench.bayes.optimizer import compute_model_and_plot_data, format_bayes_inputs
from OpenBench.bayes.watcher import serialize_param_specs


def api_bayes(request, workload_id, query):
    workload = Test.objects.select_related('bayes_run').filter(id=int(workload_id)).first()
    if not workload or workload.test_mode != 'BAYES':
        return JsonResponse({'error': 'No such Bayesian Tune exists'}, status=404)

    bayes_run = workload.bayes_run
    param_specs = serialize_param_specs(bayes_run)

    if query == 'inputs':
        return HttpResponse(format_bayes_inputs(param_specs), content_type='text/plain')

    if query == 'outputs':
        summary = bayes_run.model_summary or {}
        best = summary.get('best_gp') or summary.get('best_observed') or {}
        best_params = best.get('params') or {}
        lines = [f'{p["name"]}={best_params.get(p["name"], "")}' for p in param_specs if p['name'] in best_params]
        return HttpResponse(' '.join(lines), content_type='text/plain')

    if query == 'summary':
        counts = {
            'completed': bayes_run.evaluations.filter(status=BayesEvaluation.Status.COMPLETED).count(),
            'assigned': bayes_run.evaluations.filter(status=BayesEvaluation.Status.ASSIGNED).count(),
            'queued': bayes_run.evaluations.filter(status=BayesEvaluation.Status.QUEUED).count(),
            'iterations': bayes_run.iterations,
        }
        return JsonResponse({
            'params': param_specs,
            'summary': bayes_run.model_summary or {},
            'counts': counts,
        })

    if query == 'plots':
        pair_arg = request.GET.get('pair', '').strip()
        if pair_arg:
            try:
                ix, iy = map(int, pair_arg.split(','))
                assert 0 <= ix < len(param_specs) and 0 <= iy < len(param_specs) and ix != iy
                assert param_specs[ix]['param_type'] != 'categorical'
                assert param_specs[iy]['param_type'] != 'categorical'
            except Exception:
                return JsonResponse({'error': 'Invalid pair parameter'}, status=400)

            completed = [
                {
                    'params': dict(e.params or {}),
                    'elo': e.elo,
                    'elo_var': e.elo_var,
                    'games': e.games,
                }
                for e in bayes_run.evaluations.filter(
                    status=BayesEvaluation.Status.COMPLETED
                ).order_by('completed_at', 'id')
            ]
            if len(completed) < 3:
                return JsonResponse({'error': 'Need at least 3 completed evaluations'}, status=400)
            grid = compute_model_and_plot_data(
                param_specs, completed, seed=bayes_run.random_seed, selected_pair=(ix, iy)
            )
            return JsonResponse({'grid': grid})

        return JsonResponse(bayes_run.plot_data or {'gp_ready': False, 'params': param_specs, 'convergence': [], 'points': []})

    if query == 'evaluations':
        evals = bayes_run.evaluations.select_related('machine').order_by('-id')[:500]
        rows = []
        for ev in evals:
            elo_std = math.sqrt(ev.elo_var) if ev.elo_var is not None and ev.elo_var >= 0 else None
            rows.append({
                'id': ev.id,
                'status': ev.status,
                'params': ev.params,
                'machine_id': ev.machine_id,
                'games': ev.games,
                'hexa': [ev.LL, ev.LD, ev.DD, ev.WL, ev.DW, ev.WW],
                'elo': round(ev.elo, 2) if ev.elo is not None else None,
                'ci95': round(1.96 * elo_std, 2) if elo_std is not None else None,
            })
        return JsonResponse({'params': [p['name'] for p in param_specs], 'evaluations': rows})

    return JsonResponse({'error': 'Unknown query'}, status=400)
