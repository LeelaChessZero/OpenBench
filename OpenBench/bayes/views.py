import json
import math

from django.db import transaction
from django.http import HttpResponse, JsonResponse

from OpenBench.models import BayesEvaluation, BayesParameter, BayesRun, Profile, Test
from OpenBench.bayes.optimizer import compute_model_and_plot_data, format_bayes_inputs
from OpenBench.bayes.watcher import serialize_param_specs, wake_bayes_watcher


def _handle_bayes_edit(request, workload, bayes_run):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    if not request.user.is_authenticated:
        return JsonResponse({'error': 'Authentication required'}, status=403)

    profile = Profile.objects.filter(user=request.user).first()
    if not profile or (not profile.approver and request.user.username != workload.author):
        return JsonResponse({'error': 'Only the tune author or an approver can edit bounds'}, status=403)

    try:
        if request.content_type and 'application/json' in request.content_type:
            payload = json.loads(request.body.decode('utf-8') or '{}')
        else:
            raw_params = request.POST.get('params', '')
            payload = {
                'iterations': request.POST.get('iterations'),
                'params': json.loads(raw_params) if raw_params else {},
            }
    except Exception:
        return JsonResponse({'error': 'Invalid JSON payload'}, status=400)

    new_iterations = payload.get('iterations')
    if new_iterations is not None and str(new_iterations).strip() != '':
        try:
            new_iterations = int(new_iterations)
            if new_iterations <= 0:
                raise ValueError()
        except ValueError:
            return JsonResponse({'error': 'iterations must be a positive integer'}, status=400)
    else:
        new_iterations = None

    param_updates = payload.get('params') or {}
    if isinstance(param_updates, list):
        param_updates = {item['name']: item for item in param_updates if isinstance(item, dict) and 'name' in item}
    if not isinstance(param_updates, dict):
        return JsonResponse({'error': 'params must be an object or list'}, status=400)

    existing_params = {p.name: p for p in bayes_run.parameters.order_by('index')}
    errors = []
    updated_objs = []

    for name, upd in param_updates.items():
        if name not in existing_params:
            errors.append(f'Unknown parameter "{name}".')
            continue
        p = existing_params[name]
        if p.param_type == 'categorical':
            cats = upd.get('categories')
            if isinstance(cats, str):
                cats = [c.strip() for c in cats.split('|') if c.strip()]
            if not isinstance(cats, list) or len(cats) < 2 or len(set(cats)) != len(cats):
                errors.append(f'{name}: categorical parameter requires at least 2 unique choices.')
                continue
            p.categories = [str(c) for c in cats]
            updated_objs.append(p)
        else:
            try:
                lo = float(upd['min_value'])
                hi = float(upd['max_value'])
            except (KeyError, TypeError, ValueError):
                errors.append(f'{name}: min_value and max_value must be numbers.')
                continue
            if lo >= hi:
                errors.append(f'{name}: max ({hi}) must be strictly greater than min ({lo}).')
                continue
            if p.param_type == 'int' and (int(round(lo)) != lo or int(round(hi)) != hi):
                errors.append(f'{name}: int parameter bounds must be integers.')
                continue
            if p.prior == 'log-uniform' and lo <= 0.0:
                errors.append(f'{name}: log-uniform prior requires min > 0.')
                continue
            p.min_value = lo
            p.max_value = hi
            updated_objs.append(p)

    if errors:
        return JsonResponse({'error': ' '.join(errors)}, status=400)

    if new_iterations is None and not updated_objs:
        return JsonResponse({'error': 'No changes provided'}, status=400)

    with transaction.atomic():
        locked_test = Test.objects.select_for_update().get(id=workload.id)
        locked_run = BayesRun.objects.select_for_update().get(id=bayes_run.id)

        if updated_objs:
            BayesParameter.objects.bulk_update(updated_objs, ['min_value', 'max_value', 'categories'])
            # Flush stale QUEUED points so workers immediately sample the new bounds
            BayesEvaluation.objects.filter(
                bayes_run=locked_run, status=BayesEvaluation.Status.QUEUED
            ).delete()

        if new_iterations is not None:
            old_iterations = locked_run.iterations
            locked_run.iterations = new_iterations
            completed = locked_run.evaluations.filter(status=BayesEvaluation.Status.COMPLETED).count()
            if completed >= new_iterations:
                locked_test.finished = True
            elif new_iterations > old_iterations and locked_test.finished and not locked_test.deleted:
                locked_test.finished = False
            locked_test.save(update_fields=['finished'])

        locked_run.dirty = True
        locked_run.save(update_fields=['iterations', 'dirty'])
        transaction.on_commit(wake_bayes_watcher)

    return JsonResponse({
        'ok': True,
        'iterations': locked_run.iterations,
        'params': serialize_param_specs(locked_run),
    })


def _compute_pair_rhos(bayes_run):
    """Return {pair_group: elo_rho} for every completed pair with valid variances."""
    by_group = {}
    rows = bayes_run.evaluations.filter(
        status=BayesEvaluation.Status.COMPLETED,
        pair_group__isnull=False,
    ).values_list('pair_group', 'pair_slot', 'elo_var', 'elo_cov')
    for pair_group, pair_slot, elo_var, elo_cov in rows:
        if pair_slot in (0, 1):
            by_group.setdefault(pair_group, {})[pair_slot] = (elo_var, elo_cov)

    pair_rhos = {}
    for pair_group, slots in by_group.items():
        if 0 not in slots or 1 not in slots:
            continue
        var0, cov0 = slots[0]
        var1, cov1 = slots[1]
        cov = cov0 if cov0 is not None else cov1
        if cov is None or var0 is None or var1 is None or var0 <= 0 or var1 <= 0:
            continue
        rho = cov / math.sqrt(var0 * var1)
        if math.isfinite(rho):
            pair_rhos[pair_group] = round(rho, 3)
    return pair_rhos


def api_bayes(request, workload_id, query):
    workload = Test.objects.select_related('bayes_run').filter(id=int(workload_id)).first()
    if not workload or workload.test_mode != 'BAYES':
        return JsonResponse({'error': 'No such Bayesian Tune exists'}, status=404)

    bayes_run = workload.bayes_run
    if query == 'edit':
        return _handle_bayes_edit(request, workload, bayes_run)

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
        mean_rho = None
        n_pairs_with_rho = 0
        if bayes_run.pairing_mode == 'PAIRED_4GAME':
            pair_rhos = _compute_pair_rhos(bayes_run)
            n_pairs_with_rho = len(pair_rhos)
            if n_pairs_with_rho > 0:
                mean_rho = round(sum(pair_rhos.values()) / n_pairs_with_rho, 3)
        return JsonResponse({
            'params': param_specs,
            'summary': bayes_run.model_summary or {},
            'counts': counts,
            'pairing_mode': bayes_run.pairing_mode,
            'mean_rho': mean_rho,
            'n_pairs_with_rho': n_pairs_with_rho,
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
                    'elo_cov': e.elo_cov,
                    'pair_group': e.pair_group,
                    'pair_slot': e.pair_slot,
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
        is_paired = bayes_run.pairing_mode == 'PAIRED_4GAME'
        pair_rhos = _compute_pair_rhos(bayes_run) if is_paired else {}
        evals = bayes_run.evaluations.select_related('machine').order_by('-id')[:500]
        rows = []
        for ev in evals:
            elo_std = math.sqrt(ev.elo_var) if ev.elo_var is not None and ev.elo_var >= 0 else None
            joint_counts = (
                ev.joint_counts
                if is_paired and ev.pair_slot == 0 and ev.joint_counts
                else None
            )
            elo_rho = (
                pair_rhos.get(ev.pair_group)
                if is_paired
                and ev.status == BayesEvaluation.Status.COMPLETED
                and ev.pair_group is not None
                else None
            )
            rows.append({
                'id': ev.id,
                'status': ev.status,
                'params': ev.params,
                'machine_id': ev.machine_id,
                'games': ev.games,
                'hexa': [ev.LL, ev.LD, ev.DD, ev.WL, ev.DW, ev.WW],
                'elo': round(ev.elo, 2) if ev.elo is not None else None,
                'ci95': round(1.96 * elo_std, 2) if elo_std is not None else None,
                'pair_group': ev.pair_group,
                'pair_slot': ev.pair_slot,
                'elo_cov': round(ev.elo_cov, 4) if ev.elo_cov is not None else None,
                'elo_rho': elo_rho,
                'joint_counts': joint_counts,
            })
        return JsonResponse({
            'params': [p['name'] for p in param_specs],
            'pairing_mode': bayes_run.pairing_mode,
            'evaluations': rows,
        })

    return JsonResponse({'error': 'Unknown query'}, status=400)
