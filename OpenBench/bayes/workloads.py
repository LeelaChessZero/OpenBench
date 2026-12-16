from django.db import transaction
from django.utils import timezone

import Client.isa_detector
import Client.uarch_detector
import OpenBench.utils
from OpenBench.models import (
    BayesEvaluation,
    BayesParameter,
    BayesRun,
    Engine,
    Network,
    Profile,
    Test,
)
from OpenBench.bayes.optimizer import (
    merge_uci_options,
    parse_bayes_inputs,
    suggest_next_points,
)
from OpenBench.bayes.stats import bayesian_elo_and_variance, reconstruct_hexanomial
from OpenBench.bayes.watcher import (
    MIN_QUEUE_BUFFER,
    serialize_param_specs,
    wake_bayes_watcher,
)


def _uses_custom_base(request):
    return request.POST.get('bayes_custom_base') in ('on', 'true', '1', 'YES')


def verify_bayes_tune(request):
    """Validate Bayesian Optimization tune creation POST fields and fetch GitHub info."""
    from OpenBench.workloads import verify_workload as vw

    errors = []
    custom_base = _uses_custom_base(request)

    param_specs, param_errors = parse_bayes_inputs(request.POST.get('bayes_inputs', ''))
    errors.extend(param_errors)

    verifications = [
        # Dev engine
        (vw.verify_engine, 'dev_engine', 'Dev Engine'),
        (vw.verify_github_repo, 'dev_repo'),
        (vw.verify_network, 'dev_network', 'Dev Network', 'dev_engine'),
        (vw.verify_options, 'dev_options', 'Threads', 'Dev Options'),
        (vw.verify_options, 'dev_options', 'Hash', 'Dev Options'),
        (vw.verify_time_control, 'dev_time_control', 'Dev Time Control'),

        # Book & General
        (vw.verify_book, 'book_name', 'Book'),
        (vw.verify_upload_pgns, 'upload_pgns', 'Upload PGNs'),
        (vw.verify_integer, 'priority', 'Priority'),
        (vw.verify_greater_than, 'throughput', 'Throughput', 0),
        (vw.verify_syzygy_field, 'syzygy_wdl', 'Syzygy WDL'),

        # Scaling
        (vw.verify_scale_method, 'scale_method'),
        (vw.verify_integer, 'scale_nps', 'Scale NPS'),
        (vw.verify_greater_than, 'scale_nps', 'Scale NPS', 0),

        # Machine regexes
        (vw.verify_machine_regex, 'isa_regex', 'ISA', Client.isa_detector.ISA_NAMES),
        (vw.verify_machine_regex, 'uarch_regex', 'Microarch', Client.uarch_detector.UARCH_NAMES),

        # Adjudication
        (vw.verify_syzygy_field, 'syzygy_adj', 'Syzygy Adjudication'),
        (vw.verify_win_adj, 'win_adj'),
        (vw.verify_draw_adj, 'draw_adj'),

        # Bayesian Optimization settings
        (vw.verify_integer, 'bayes_iterations', 'Evaluations'),
        (vw.verify_greater_than, 'bayes_iterations', 'Evaluations', 0),
        (vw.verify_integer, 'bayes_pairs_per', 'Pairs Per Eval'),
        (vw.verify_greater_than, 'bayes_pairs_per', 'Pairs Per Eval', 0),
        (vw.verify_integer, 'bayes_n_initial', 'Initial Points'),
        (vw.verify_greater_than, 'bayes_n_initial', 'Initial Points', 0),
    ]

    if custom_base:
        verifications.extend([
            (vw.verify_engine, 'base_engine', 'Base Engine'),
            (vw.verify_github_repo, 'base_repo'),
            (vw.verify_network, 'base_network', 'Base Network', 'base_engine'),
            (vw.verify_options, 'base_options', 'Threads', 'Base Options'),
            (vw.verify_options, 'base_options', 'Hash', 'Base Options'),
            (vw.verify_time_control, 'base_time_control', 'Base Time Control'),
        ])

    for verification in verifications:
        verification[0](errors, request, *verification[1:])

    acq = request.POST.get('bayes_acq_function', 'PVRS')
    if acq not in ('PVRS', 'EI', 'LCB'):
        errors.append('Acquisition function must be PVRS, EI, or LCB.')

    outcome_model = request.POST.get('bayes_outcome_model', 'HEXANOMIAL')
    if outcome_model not in ('HEXANOMIAL', 'PENTANOMIAL'):
        errors.append('Outcome model must be HEXANOMIAL or PENTANOMIAL.')

    dev_info = vw.collect_github_info(errors, request, 'dev')
    base_info = vw.collect_github_info(errors, request, 'base') if custom_base else dev_info

    return errors, param_specs, dev_info, base_info, custom_base


def create_bayes_tune(request):
    """Create a Test(test_mode='BAYES'), its BayesRun, BayesParameters, and initial QUEUED points."""
    errors, param_specs, dev_info, base_info, custom_base = verify_bayes_tune(request)
    if errors:
        return None, errors

    test = Test()
    test.author = request.user.username
    test.book_name = request.POST['book_name']
    test.upload_pgns = request.POST['upload_pgns']
    test.info = request.POST.get('info', '')

    dev_engine_obj = Engine.objects.create(
        name=dev_info[1], source=dev_info[0], sha=dev_info[2], bench=dev_info[3]
    )
    test.dev = dev_engine_obj
    test.dev_repo = request.POST['dev_repo']
    test.dev_engine = request.POST['dev_engine']
    test.dev_options = request.POST['dev_options']
    test.dev_network = request.POST['dev_network']
    test.dev_time_control = OpenBench.utils.TimeControl.parse(request.POST['dev_time_control'])

    if custom_base:
        base_engine_obj = Engine.objects.create(
            name=base_info[1], source=base_info[0], sha=base_info[2], bench=base_info[3]
        )
        test.base = base_engine_obj
        test.base_repo = request.POST['base_repo']
        test.base_engine = request.POST['base_engine']
        test.base_options = request.POST['base_options']
        test.base_network = request.POST['base_network']
        test.base_time_control = OpenBench.utils.TimeControl.parse(request.POST['base_time_control'])
    else:
        test.base = dev_engine_obj
        test.base_repo = test.dev_repo
        test.base_engine = test.dev_engine
        test.base_options = test.dev_options
        test.base_network = test.dev_network
        test.base_time_control = test.dev_time_control

    iterations = int(request.POST['bayes_iterations'])
    pairs_per = int(request.POST['bayes_pairs_per'])
    n_initial = min(int(request.POST['bayes_n_initial']), iterations)
    acq_function = request.POST.get('bayes_acq_function', 'PVRS')
    outcome_model = request.POST.get('bayes_outcome_model', 'HEXANOMIAL')

    test.workload_size = pairs_per
    test.priority = int(request.POST['priority'])
    test.throughput = int(request.POST['throughput'])

    test.syzygy_wdl = request.POST['syzygy_wdl']
    test.syzygy_adj = request.POST['syzygy_adj']
    test.win_adj = request.POST['win_adj']
    test.draw_adj = request.POST['draw_adj']

    test.scale_method = request.POST['scale_method']
    test.scale_nps = int(request.POST['scale_nps'])

    test.isa_regex = request.POST['isa_regex']
    test.uarch_regex = request.POST['uarch_regex']
    test.test_mode = 'BAYES'

    if test.dev_network:
        test.dev_netname = Network.objects.get(engine=test.dev_engine, sha256=test.dev_network).name
    if test.base_network:
        test.base_netname = Network.objects.get(engine=test.base_engine, sha256=test.base_network).name

    # Pre-seed initial Sobol / default candidate points so workers can start immediately
    initial_batch = min(max(MIN_QUEUE_BUFFER, n_initial), iterations)
    initial_points = suggest_next_points(
        param_specs=param_specs,
        completed_evals=[],
        pending_evals=[],
        n_needed=initial_batch,
        n_initial_points=n_initial,
        acq_function=acq_function,
        seed=0,
    )

    with transaction.atomic():
        test.save()
        bayes_run = BayesRun.objects.create(
            tune=test,
            iterations=iterations,
            n_initial_points=n_initial,
            acq_function=acq_function,
            outcome_model=outcome_model,
            random_seed=test.id,
            dirty=False,
        )
        BayesParameter.objects.bulk_create([
            BayesParameter(
                bayes_run=bayes_run,
                name=p['name'],
                index=p['index'],
                param_type=p['param_type'],
                min_value=p['min_value'],
                max_value=p['max_value'],
                prior=p['prior'],
                categories=p['categories'],
                default_value=p['default_value'],
            )
            for p in param_specs
        ])
        BayesEvaluation.objects.bulk_create([
            BayesEvaluation(
                bayes_run=bayes_run,
                status=BayesEvaluation.Status.QUEUED,
                params=pt,
            )
            for pt in initial_points
        ])

    profile = Profile.objects.get(user=request.user)
    profile.tests += 1
    profile.save()

    wake_bayes_watcher()
    return test, None


def assign_bayes_workload(test, machine, workload):
    """Claim a QUEUED BayesEvaluation and patch the wire workload for unchanged Client/worker.py."""
    with transaction.atomic():
        bayes_run = BayesRun.objects.select_for_update().get(tune=test)

        # If this machine somehow still has a dangling ASSIGNED eval on this run, abandon it
        BayesEvaluation.objects.filter(
            bayes_run=bayes_run,
            machine=machine,
            status=BayesEvaluation.Status.ASSIGNED,
        ).update(status=BayesEvaluation.Status.ABANDONED)

        ev = (
            BayesEvaluation.objects
            .filter(bayes_run=bayes_run, status=BayesEvaluation.Status.QUEUED)
            .order_by('id')
            .first()
        )

        if ev is None:
            # Fast inline fallback (Sobol) if queue was momentarily empty
            param_specs = serialize_param_specs(bayes_run)
            n_existing = bayes_run.evaluations.count()
            pts = suggest_next_points(
                param_specs=param_specs,
                completed_evals=[],
                pending_evals=[{'params': {}} for _ in range(n_existing)],
                n_needed=1,
                n_initial_points=n_existing + 2,
                acq_function=bayes_run.acq_function,
                seed=bayes_run.random_seed,
            )
            ev = BayesEvaluation.objects.create(
                bayes_run=bayes_run,
                status=BayesEvaluation.Status.QUEUED,
                params=pts[0] if pts else {},
            )

        ev.status = BayesEvaluation.Status.ASSIGNED
        ev.machine = machine
        ev.assigned_at = timezone.now()
        ev.save(update_fields=['status', 'machine', 'assigned_at'])

    # Inject candidate UCI parameters into dev options without touching Client/worker.py
    workload['test']['dev']['options'] = merge_uci_options(
        workload['test']['dev']['options'], ev.params
    )
    # Use the existing SPSA + BULK wire contract with empty spsa={} so Client/worker.py
    # plays the entire batch of rounds-per-runner pairs and submits one atomic report.
    workload['test']['type'] = 'SPSA'
    workload['reporting_type'] = 'BULK'
    workload['spsa'] = {}
    workload['distribution']['runner-count'] = 1

    wake_bayes_watcher()
    return workload


def record_bayes_result(test, machine, losses, draws, wins, LL, LD, DD_plus_WL, DW, WW):
    """Ingest a completed evaluation inside update_test()'s transaction.atomic() block."""
    bayes_run = BayesRun.objects.select_for_update().get(tune=test)

    ev = (
        BayesEvaluation.objects
        .filter(
            bayes_run=bayes_run,
            machine=machine,
            status=BayesEvaluation.Status.ASSIGNED,
        )
        .order_by('-assigned_at', '-id')
        .first()
    )

    if ev is not None:
        h_LL, h_LD, h_DD, h_WL, h_DW, h_WW = reconstruct_hexanomial(
            losses, draws, wins, LL, LD, DD_plus_WL, DW, WW
        )
        elo_mean, elo_var = bayesian_elo_and_variance(
            (h_LL, h_LD, h_DD, h_WL, h_DW, h_WW),
            model=bayes_run.outcome_model,
        )
        ev.status = BayesEvaluation.Status.COMPLETED
        ev.completed_at = timezone.now()
        ev.LL, ev.LD, ev.DD, ev.WL, ev.DW, ev.WW = h_LL, h_LD, h_DD, h_WL, h_DW, h_WW
        ev.losses, ev.draws, ev.wins = losses, draws, wins
        ev.games = losses + draws + wins
        ev.elo = elo_mean
        ev.elo_var = elo_var
        ev.save(update_fields=[
            'status', 'completed_at',
            'LL', 'LD', 'DD', 'WL', 'DW', 'WW',
            'losses', 'draws', 'wins', 'games',
            'elo', 'elo_var',
        ])

    bayes_run.dirty = True
    bayes_run.save(update_fields=['dirty'])

    completed_count = bayes_run.evaluations.filter(
        status=BayesEvaluation.Status.COMPLETED
    ).count()
    test.finished = completed_count >= bayes_run.iterations

    transaction.on_commit(wake_bayes_watcher)
