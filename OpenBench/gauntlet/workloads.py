import math
import re
from types import SimpleNamespace

from django.db import transaction

import Client.isa_detector
import Client.uarch_detector
import OpenBench.gpu.scaling
import OpenBench.stats
import OpenBench.utils
from OpenBench.bayes.stats import reconstruct_hexanomial
from OpenBench.models import (
    Engine,
    EngineConfig,
    GauntletEntry,
    GauntletRun,
    Network,
    Profile,
    Test,
)

MAX_GAUNTLET_CANDIDATES = 16


def _gauntlet_stats():
    import OpenBench.gauntlet.stats as gstats
    return gstats


def _getlist(post, key):
    vals = post.getlist(key)
    if not vals and key.endswith('[]'):
        vals = post.getlist(key[:-2])
    return vals


def _parse_bounds(raw):
    pattern = r'^\[(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)\]$'
    match = re.match(pattern, (raw or '').strip())
    if not match:
        return None
    lo, hi = float(match.group(1)), float(match.group(2))
    if lo >= hi:
        return None
    return lo, hi


def _parse_confidence(raw):
    pattern = r'^\[(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)\]$'
    match = re.match(pattern, (raw or '').strip())
    if not match:
        return None
    beta, alpha = float(match.group(1)), float(match.group(2))
    if not (0.0 < beta < 1.0 and 0.0 < alpha < 1.0):
        return None
    return beta, alpha


def _verify_option_if_present(errors, options_str, option, label):
    value = OpenBench.utils.extract_option(options_str, option)
    if value is None and option in ('Threads', 'Hash'):
        return
    try:
        assert int(value) >= 1
    except Exception:
        errors.append('"%s" needs to be at least 1 for %s' % (option, label))


def verify_gauntlet(request):
    """Validate Multi-Candidate Paired Gauntlet creation POST fields and fetch GitHub info."""
    from OpenBench.workloads import verify_workload as vw

    errors = []

    verifications = [
        # Baseline (B) -> stored on dev_*
        (vw.verify_engine, 'dev_engine', 'Baseline Engine'),
        (vw.verify_github_repo, 'dev_repo'),
        (vw.verify_network, 'dev_network', 'Baseline Network', 'dev_engine'),
        (vw.verify_options, 'dev_options', 'Threads', 'Baseline Options'),
        (vw.verify_options, 'dev_options', 'Hash', 'Baseline Options'),
        (vw.verify_time_control, 'dev_time_control', 'Baseline Time Control'),

        # Opponent (C) -> stored on base_*
        (vw.verify_engine, 'base_engine', 'Opponent Engine'),
        (vw.verify_github_repo, 'base_repo'),
        (vw.verify_network, 'base_network', 'Opponent Network', 'base_engine'),
        (vw.verify_options, 'base_options', 'Threads', 'Opponent Options'),
        (vw.verify_options, 'base_options', 'Hash', 'Opponent Options'),
        (vw.verify_time_control, 'base_time_control', 'Opponent Time Control'),

        # Book & General
        (vw.verify_book, 'book_name', 'Book'),
        (vw.verify_upload_pgns, 'upload_pgns', 'Upload PGNs'),
        (vw.verify_integer, 'priority', 'Priority'),
        (vw.verify_greater_than, 'throughput', 'Throughput', 0),
        (vw.verify_syzygy_field, 'syzygy_wdl', 'Syzygy WDL'),

        # Scaling
        (vw.verify_scale_method, 'scale_method'),
        (vw.verify_integer, 'scale_nps', 'Scale NPS'),
        (vw.verify_greater_than, 'scale_nps', 'Scale NPS', -1),

        # Machine regexes
        (vw.verify_machine_regex, 'isa_regex', 'ISA', Client.isa_detector.ISA_NAMES),
        (vw.verify_machine_regex, 'uarch_regex', 'Microarch', Client.uarch_detector.UARCH_NAMES),
        (OpenBench.gpu.scaling.verify_gpu_regex,),

        # Adjudication
        (vw.verify_syzygy_field, 'syzygy_adj', 'Syzygy Adjudication'),
        (vw.verify_win_adj, 'win_adj'),
        (vw.verify_draw_adj, 'draw_adj'),

        # Gauntlet batch size
        (vw.verify_integer, 'gauntlet_pairs_per_batch', 'Pairs Per Batch'),
        (vw.verify_greater_than, 'gauntlet_pairs_per_batch', 'Pairs Per Batch', 0),
    ]

    for verification in verifications:
        verification[0](errors, request, *verification[1:])

    stopping_mode = request.POST.get('gauntlet_stopping_mode', GauntletRun.StoppingMode.SPRT)
    if stopping_mode not in (GauntletRun.StoppingMode.SPRT, GauntletRun.StoppingMode.FIXED):
        errors.append('Stopping mode must be SPRT or FIXED.')

    elo0, elo1 = 0.0, 5.0
    alpha, beta = 0.05, 0.05
    if stopping_mode == GauntletRun.StoppingMode.SPRT:
        bounds = _parse_bounds(request.POST.get('gauntlet_bounds', '[0.00, 5.00]'))
        if bounds is None:
            errors.append('SPRT Bounds must be formatted as [float1, float2] with float1 < float2')
        else:
            elo0, elo1 = bounds

        conf = _parse_confidence(request.POST.get('gauntlet_confidence', '[0.05, 0.05]'))
        if conf is None:
            errors.append('Confidence Bounds must be formatted as [float1, float2], within (0.00, 1.00)')
        else:
            beta, alpha = conf

    try:
        max_pairs = int(request.POST.get('gauntlet_max_pairs', '1000'))
        if stopping_mode == GauntletRun.StoppingMode.FIXED and max_pairs <= 0:
            errors.append('Max Pairs must be greater than 0 in FIXED mode')
        elif stopping_mode == GauntletRun.StoppingMode.SPRT and max_pairs < 0:
            errors.append('Max Pairs must be 0 (unlimited) or a positive integer')
    except Exception:
        max_pairs = 0
        errors.append('"Max Pairs" is not an Integer')

    # Parse dynamic candidates (1..16)
    names    = _getlist(request.POST, 'cand_name[]')
    branches = _getlist(request.POST, 'cand_branch[]')
    benches  = _getlist(request.POST, 'cand_bench[]')
    networks = _getlist(request.POST, 'cand_network[]')
    options  = _getlist(request.POST, 'cand_options[]')
    tcs      = _getlist(request.POST, 'cand_tc[]')

    row_count = max(len(names), len(branches), len(networks), len(options), len(tcs))

    base_dev_engine  = request.POST.get('dev_engine', '')
    base_dev_repo    = request.POST.get('dev_repo', '')
    base_dev_branch  = request.POST.get('dev_branch', '').strip()
    base_dev_bench   = request.POST.get('dev_bench', '').strip()
    base_dev_network = request.POST.get('dev_network', '').strip()
    base_dev_options = request.POST.get('dev_options', '').strip()
    base_dev_tc      = request.POST.get('dev_time_control', '').strip()

    raw_candidates = []
    for i in range(row_count):
        c_name   = names[i].strip()    if i < len(names)    else ''
        c_branch = branches[i].strip() if i < len(branches) else ''
        c_bench  = benches[i].strip()  if i < len(benches)  else ''
        c_net    = networks[i].strip() if i < len(networks) else ''
        c_opts   = options[i].strip()  if i < len(options)  else ''
        c_tc     = tcs[i].strip()      if i < len(tcs)      else ''

        if not any((c_name, c_branch, c_net, c_opts, c_tc)):
            continue

        eff_branch = c_branch or base_dev_branch
        eff_bench  = c_bench or (base_dev_bench if eff_branch == base_dev_branch else '')
        eff_net    = c_net if c_net != '' else base_dev_network
        eff_opts   = c_opts if c_opts != '' else base_dev_options
        eff_tc_raw = c_tc if c_tc != '' else base_dev_tc
        eff_name   = c_name or eff_branch or ('Candidate %d' % (len(raw_candidates) + 1))

        idx_label = 'Candidate #%d (%s)' % (len(raw_candidates) + 1, eff_name)

        if eff_net:
            if not Network.objects.filter(engine=base_dev_engine, sha256=eff_net).exists():
                errors.append('Unknown Network Provided for %s' % (idx_label))

        _verify_option_if_present(errors, eff_opts, 'Threads', idx_label)
        _verify_option_if_present(errors, eff_opts, 'Hash', idx_label)

        try:
            parsed_tc = OpenBench.utils.TimeControl.parse(eff_tc_raw)
        except Exception:
            parsed_tc = eff_tc_raw
            errors.append('%s Time Control is not parsable' % (idx_label))

        raw_candidates.append({
            'name'         : eff_name,
            'branch'       : eff_branch,
            'bench'        : eff_bench,
            'network'      : eff_net,
            'options'      : eff_opts,
            'time_control' : parsed_tc,
        })

    if len(raw_candidates) < 1:
        errors.append('Gauntlet requires at least 1 candidate.')
    elif len(raw_candidates) > MAX_GAUNTLET_CANDIDATES:
        errors.append('Gauntlet supports at most %d candidates.' % (MAX_GAUNTLET_CANDIDATES))

    # Collect GitHub info with caching across Baseline, Opponent, and Candidates
    github_cache = {}

    dev_info = vw.collect_github_info(errors, request, 'dev')
    if dev_info:
        github_cache[(base_dev_engine, base_dev_repo, base_dev_branch)] = dev_info

    opp_key = (
        request.POST.get('base_engine', ''),
        request.POST.get('base_repo', ''),
        request.POST.get('base_branch', '').strip(),
    )
    if opp_key in github_cache:
        base_info = github_cache[opp_key]
    else:
        base_info = vw.collect_github_info(errors, request, 'base')
        if base_info:
            github_cache[opp_key] = base_info

    for cand in raw_candidates:
        ckey = (base_dev_engine, base_dev_repo, cand['branch'])
        if ckey in github_cache:
            cand['github_info'] = github_cache[ckey]
        else:
            sub_req = SimpleNamespace(POST={
                'cand_engine' : base_dev_engine,
                'cand_repo'   : base_dev_repo,
                'cand_branch' : cand['branch'],
                'cand_bench'  : cand['bench'],
            })
            cinfo = vw.collect_github_info(errors, sub_req, 'cand')
            cand['github_info'] = cinfo
            if cinfo:
                github_cache[ckey] = cinfo

    settings = {
        'stopping_mode'   : stopping_mode,
        'elo0'            : elo0,
        'elo1'            : elo1,
        'alpha'           : alpha,
        'beta'            : beta,
        'max_pairs'       : max_pairs,
        'pairs_per_batch' : int(request.POST.get('gauntlet_pairs_per_batch', '2')) if not errors else 2,
    }

    return errors, dev_info, base_info, raw_candidates, settings


def create_gauntlet(request):
    """Create a Test(test_mode='GAUNTLET'), its GauntletRun, and GauntletEntry rows."""
    errors, dev_info, base_info, raw_candidates, settings = verify_gauntlet(request)
    if errors:
        return None, errors

    gstats = _gauntlet_stats()

    test                   = Test()
    test.author            = request.user.username
    test.book_name         = request.POST['book_name']
    test.upload_pgns       = request.POST['upload_pgns']
    test.info              = request.POST.get('info', '')

    # Baseline B on test.dev, Opponent C on test.base
    dev_engine_obj         = Engine.objects.create(name=dev_info[1], source=dev_info[0], sha=dev_info[2], bench=dev_info[3])
    test.dev               = dev_engine_obj
    test.dev_repo          = request.POST['dev_repo']
    test.dev_engine        = request.POST['dev_engine']
    test.dev_options       = request.POST['dev_options']
    test.dev_network       = request.POST['dev_network']
    test.dev_time_control  = OpenBench.utils.TimeControl.parse(request.POST['dev_time_control'])

    base_engine_obj        = Engine.objects.create(name=base_info[1], source=base_info[0], sha=base_info[2], bench=base_info[3])
    test.base              = base_engine_obj
    test.base_repo         = request.POST['base_repo']
    test.base_engine       = request.POST['base_engine']
    test.base_options      = request.POST['base_options']
    test.base_network      = request.POST['base_network']
    test.base_time_control = OpenBench.utils.TimeControl.parse(request.POST['base_time_control'])

    test.workload_size     = settings['pairs_per_batch']
    test.priority          = int(request.POST['priority'])
    test.throughput        = int(request.POST['throughput'])

    test.syzygy_wdl        = request.POST['syzygy_wdl']
    test.syzygy_adj        = request.POST['syzygy_adj']
    test.win_adj           = request.POST['win_adj']
    test.draw_adj          = request.POST['draw_adj']

    test.scale_method      = request.POST['scale_method']
    test.scale_nps         = int(request.POST['scale_nps'])

    test.isa_regex         = request.POST['isa_regex']
    test.uarch_regex       = request.POST['uarch_regex']

    test.test_mode         = 'GAUNTLET'

    if settings['stopping_mode'] == GauntletRun.StoppingMode.SPRT:
        lower_llr, upper_llr = gstats.sprt_bounds(settings['alpha'], settings['beta'])
        test.elolower = settings['elo0']
        test.eloupper = settings['elo1']
        test.alpha    = settings['alpha']
        test.beta     = settings['beta']
        test.lowerllr = lower_llr
        test.upperllr = upper_llr

    if test.dev_network:
        test.dev_netname = Network.objects.get(engine=test.dev_engine, sha256=test.dev_network).name
    if test.base_network:
        test.base_netname = Network.objects.get(engine=test.base_engine, sha256=test.base_network).name

    baseline_label = request.POST.get('baseline_name', '').strip() or dev_info[1]

    with transaction.atomic():
        test.save()
        OpenBench.gpu.scaling.save_test_gpu_regex(test, request)

        run = GauntletRun.objects.create(
            test=test,
            stopping_mode=settings['stopping_mode'],
            elo0=settings['elo0'],
            elo1=settings['elo1'],
            alpha=settings['alpha'],
            beta=settings['beta'],
            max_pairs=settings['max_pairs'],
        )

        # Index 0: Baseline B
        GauntletEntry.objects.create(
            gauntlet_run=run,
            index=0,
            name=baseline_label,
            is_baseline=True,
            engine=dev_engine_obj,
            engine_name=test.dev_engine,
            repo=test.dev_repo,
            network=test.dev_network,
            netname=test.dev_netname,
            options=test.dev_options,
            time_control=test.dev_time_control,
            status=GauntletEntry.Status.ACTIVE,
            joint_counts=[],
        )

        # Index 1..K: Candidates A1..AK
        engine_cache = {(dev_info[0], dev_info[2], dev_info[3]): dev_engine_obj}
        for idx, cand in enumerate(raw_candidates, start=1):
            cinfo = cand['github_info']
            ekey = (cinfo[0], cinfo[2], cinfo[3])
            if ekey in engine_cache:
                cand_engine_obj = engine_cache[ekey]
            else:
                cand_engine_obj = Engine.objects.create(
                    name=cinfo[1], source=cinfo[0], sha=cinfo[2], bench=cinfo[3]
                )
                engine_cache[ekey] = cand_engine_obj

            cand_netname = ''
            if cand['network']:
                cand_netname = Network.objects.get(
                    engine=test.dev_engine, sha256=cand['network']
                ).name

            GauntletEntry.objects.create(
                gauntlet_run=run,
                index=idx,
                name=cand['name'],
                is_baseline=False,
                engine=cand_engine_obj,
                engine_name=test.dev_engine,
                repo=test.dev_repo,
                network=cand['network'],
                netname=cand_netname,
                options=cand['options'],
                time_control=cand['time_control'],
                status=GauntletEntry.Status.ACTIVE,
                joint_counts=gstats.empty_joint_5x5(),
            )

    profile = Profile.objects.get(user=request.user)
    profile.tests += 1
    profile.save()

    return test, None


def assign_gauntlet_workload(test, machine, workload):
    """Populate the wire workload dict for a GAUNTLET assignment."""
    run = GauntletRun.objects.get(test=test)
    baseline = run.entries.select_related('engine').filter(is_baseline=True).first()
    active_candidates = list(
        run.entries.select_related('engine')
        .filter(is_baseline=False, status=GauntletEntry.Status.ACTIVE)
        .order_by('index')
    )

    entries = []
    if baseline is not None:
        entries.append(baseline)
    entries.extend(active_candidates)

    wire_entries = [
        {
            'id'           : entry.id,
            'index'        : entry.index,
            'is_baseline'  : entry.is_baseline,
            'engine'       : entry.engine_name,
            'name'         : entry.name,
            'source'       : entry.engine.source,
            'sha'          : entry.engine.sha,
            'bench'        : entry.engine.bench,
            'network'      : entry.network,
            'netname'      : entry.netname,
            'options'      : entry.options,
            'time_control' : entry.time_control,
        }
        for entry in entries
    ]

    workload['test']['type'] = 'GAUNTLET'
    workload['reporting_type'] = 'BULK'
    workload['spsa'] = {}
    workload['distribution']['runner-count'] = 1
    workload['gauntlet'] = {'entries': wire_entries}


def _accumulate_entry_marginals(entry, trinomial, pentanomial):
    L, D, W = map(int, trinomial)
    LL, LD, M, DW, WW = map(int, pentanomial)
    hLL, hLD, hDD, hWL, hDW, hWW = reconstruct_hexanomial(L, D, W, LL, LD, M, DW, WW)

    entry.losses += L
    entry.draws  += D
    entry.wins   += W
    entry.games  += L + D + W

    entry.LL += hLL
    entry.LD += hLD
    entry.DD += hDD
    entry.WL += hWL
    entry.DW += hDW
    entry.WW += hWW


def record_gauntlet_result(test, gauntlet_results):
    """Ingest per-entry marginals and 5x5 joint counts, apply early stopping & completion."""
    if not gauntlet_results:
        return

    gstats = _gauntlet_stats()
    run = GauntletRun.objects.select_for_update().get(test=test)
    entries = list(run.entries.select_for_update().order_by('index'))
    by_id = {e.id: e for e in entries}

    # 1. Accumulate baseline marginals
    base_data = gauntlet_results.get('baseline')
    if base_data and base_data.get('id') in by_id:
        base_entry = by_id[base_data['id']]
        _accumulate_entry_marginals(
            base_entry, base_data['trinomial'], base_data['pentanomial']
        )
        base_entry.save()

    # 2. Accumulate candidates, merge 5x5 joint counts, update LLR & stopping status
    is_sprt = (run.stopping_mode == GauntletRun.StoppingMode.SPRT)
    lower_llr, upper_llr = gstats.sprt_bounds(run.alpha, run.beta) if is_sprt else (0.0, 0.0)

    for cand_data in gauntlet_results.get('candidates', []):
        entry = by_id.get(cand_data.get('id'))
        if entry is None or entry.is_baseline:
            continue

        _accumulate_entry_marginals(
            entry, cand_data['trinomial'], cand_data['pentanomial']
        )

        joint_delta = cand_data.get('joint_5x5')
        if joint_delta:
            prev_joint = entry.joint_counts if entry.joint_counts else gstats.empty_joint_5x5()
            entry.joint_counts = gstats.add_joint_5x5(prev_joint, joint_delta)

        cand_pairs = (
            sum(sum(row) for row in entry.joint_counts)
            if entry.joint_counts
            else entry.pairs()
        )

        if is_sprt:
            entry.llr = float(
                gstats.paired_gauntlet_llr(entry.joint_counts, run.elo0, run.elo1)
            )
            if entry.status == GauntletEntry.Status.ACTIVE:
                if entry.llr >= upper_llr:
                    entry.status = GauntletEntry.Status.PASSED
                elif entry.llr <= lower_llr:
                    entry.status = GauntletEntry.Status.FAILED
                elif run.max_pairs > 0 and cand_pairs >= run.max_pairs:
                    entry.status = GauntletEntry.Status.FINISHED
        else:
            if (
                entry.status == GauntletEntry.Status.ACTIVE
                and run.max_pairs > 0
                and cand_pairs >= run.max_pairs
            ):
                entry.status = GauntletEntry.Status.FINISHED

        entry.save()

    # 3. Check overall gauntlet completion
    candidates = [e for e in entries if not e.is_baseline]
    baseline = next((e for e in entries if e.is_baseline), None)

    active_cands = [c for c in candidates if c.status == GauntletEntry.Status.ACTIVE]

    if is_sprt:
        pool = active_cands if active_cands else candidates
        test.currentllr = max((c.llr for c in pool), default=0.0)

    if candidates and not active_cands:
        if baseline is not None and baseline.status == GauntletEntry.Status.ACTIVE:
            baseline.status = GauntletEntry.Status.FINISHED
            baseline.save(update_fields=['status'])

        test.finished = True
        if any(c.status == GauntletEntry.Status.PASSED for c in candidates):
            test.passed = True
        elif all(c.status == GauntletEntry.Status.FAILED for c in candidates):
            test.failed = True

    from OpenBench.elo_graph import record_elo_point
    record_elo_point(test)


def _marginal_elo_str(entry):
    penta = entry.as_penta()
    if sum(penta) < 2:
        return None
    lower, mu, upper = OpenBench.stats.Elo(penta)
    if not (math.isfinite(lower) and math.isfinite(mu) and math.isfinite(upper)):
        return None
    return (mu, max(upper - mu, mu - lower))


def build_gauntlet_standings(test):
    """Build standings view context for Templates/OpenBench/Blocks/gauntlet_workload.html."""
    gstats = _gauntlet_stats()
    run = test.gauntlet_run
    entries = list(run.entries.select_related('engine').order_by('index'))

    baseline = next((e for e in entries if e.is_baseline), None)
    candidates = [e for e in entries if not e.is_baseline]

    is_sprt = (run.stopping_mode == GauntletRun.StoppingMode.SPRT)
    lower_llr, upper_llr = gstats.sprt_bounds(run.alpha, run.beta) if is_sprt else (0.0, 0.0)

    baseline_row = None
    if baseline is not None:
        elo_pair = _marginal_elo_str(baseline)
        baseline_row = {
            'entry'      : baseline,
            'pairs'      : baseline.pairs(),
            'elo'        : elo_pair[0] if elo_pair else None,
            'elo_err'    : elo_pair[1] if elo_pair else None,
        }

    candidate_rows = []
    bucket_meta = [
        ('LL', 'LL (pair score 0.0)'),
        ('LD', 'LD (pair score 0.25)'),
        ('M',  'DD + WL (pair score 0.5)'),
        ('DW', 'DW (pair score 0.75)'),
        ('WW', 'WW (pair score 1.0)'),
    ]
    for cand in candidates:
        joint = cand.joint_counts if cand.joint_counts else gstats.empty_joint_5x5()
        pstats = gstats.paired_diff_elo_stats(joint)
        elo_pair = _marginal_elo_str(cand)

        row_totals = [sum(r) for r in joint]
        col_totals = [sum(joint[r][c] for r in range(5)) for c in range(5)]
        max_cell = max((cell for r in joint for cell in r), default=0)

        better_count = 0
        tied_count = 0
        worse_count = 0

        matrix_rows = []
        for r_idx, row in enumerate(joint):
            cells = []
            for c_idx, val in enumerate(row):
                if r_idx > c_idx:
                    zone = 'better'
                    better_count += val
                elif r_idx < c_idx:
                    zone = 'worse'
                    worse_count += val
                else:
                    zone = 'diag'
                    tied_count += val

                nonzero = (val > 0)
                if nonzero:
                    ratio = (val / max_cell) if max_cell > 0 else 0.0
                    if zone == 'diag':
                        alpha_bg = 0.08 + 0.14 * ratio
                    else:
                        dist = abs(r_idx - c_idx)
                        alpha_bg = min(0.50, 0.18 + 0.24 * ratio + 0.04 * (dist - 1))
                else:
                    alpha_bg = 0.03 if zone == 'diag' else 0.05

                cells.append({
                    'val'      : val,
                    'zone'     : zone,
                    'nonzero'  : nonzero,
                    'is_diag'  : (zone == 'diag'),
                    'alpha_bg' : '%.2f' % alpha_bg,
                })
            matrix_rows.append({
                'label' : bucket_meta[r_idx][0],
                'title' : bucket_meta[r_idx][1],
                'cells' : cells,
                'total' : row_totals[r_idx],
            })

        rho = pstats.get('rho')
        eff_games_factor = (
            1.0 / (1.0 - rho)
            if (rho is not None and math.isfinite(rho) and 0.0 < rho < 1.0)
            else None
        )

        differs = {
            'branch'       : (baseline is not None and (cand.engine.sha != baseline.engine.sha or cand.engine.name != baseline.engine.name)),
            'network'      : (baseline is not None and cand.network != baseline.network),
            'options'      : (baseline is not None and cand.options != baseline.options),
            'time_control' : (baseline is not None and cand.time_control != baseline.time_control),
        }

        candidate_rows.append({
            'entry'            : cand,
            'pairs'            : pstats.get('pairs', cand.pairs()),
            'elo'              : elo_pair[0] if elo_pair else pstats.get('cand_elo'),
            'elo_err'          : elo_pair[1] if elo_pair else None,
            'delta_elo'        : pstats.get('delta_elo'),
            'delta_ci95'       : pstats.get('delta_ci95'),
            'rho'              : rho,
            'eff_games_factor' : eff_games_factor,
            'llr'              : cand.llr,
            'matrix_rows'      : matrix_rows,
            'col_totals'       : col_totals,
            'grand_total'      : sum(row_totals),
            'better_count'     : better_count,
            'tied_count'       : tied_count,
            'worse_count'      : worse_count,
            'wdl'              : {
                'wins'   : cand.wins,
                'draws'  : cand.draws,
                'losses' : cand.losses,
            },
            'hexa'             : {
                'LL' : cand.LL,
                'LD' : cand.LD,
                'DD' : cand.DD,
                'WL' : cand.WL,
                'DW' : cand.DW,
                'WW' : cand.WW,
            },
            'options'          : cand.options,
            'netname'          : cand.netname,
            'branch_name'      : cand.engine.name,
            'sha'              : cand.engine.sha,
            'time_control'     : cand.time_control,
            'differs'          : differs,
        })

    return {
        'run'            : run,
        'is_sprt'        : is_sprt,
        'lower_llr'      : lower_llr,
        'upper_llr'      : upper_llr,
        'baseline'       : baseline_row,
        'candidates'     : candidate_rows,
        'bucket_headers' : [b[0] for b in bucket_meta],
        'bucket_columns' : [{'label': b[0], 'title': b[1]} for b in bucket_meta],
    }
