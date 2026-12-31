import re
import statistics
from collections import defaultdict

import OpenBench.utils
from OpenBench.models import BenchJob, BenchResult, EngineConfig, Network


def _regex_matches(pattern, value):
    if not pattern or pattern == '.':
        return True
    try:
        return bool(re.search(pattern, value))
    except re.error:
        return True


def _zipball_source(repo, sha):
    base = repo.rstrip('/').replace('github.com', 'api.github.com/repos')
    return OpenBench.utils.path_join(base, 'zipball', sha)


def get_pending_bench_workload(machine):
    """Return a GPU_BENCH workload dict for `machine`, or None if no job applies."""
    info = machine.info or {}
    supported = info.get('supported', [])
    if not supported:
        return None

    only = info.get('only', [])
    gpu_name = info.get('gpu_name') or 'Unknown'
    cpu_name = info.get('cpu_name') or 'Unknown'

    jobs = BenchJob.objects.filter(active=True, engine__in=supported).order_by('id')
    if only:
        jobs = jobs.filter(engine__in=only)

    for job in jobs:
        if not _regex_matches(job.gpu_regex, gpu_name):
            continue
        if not _regex_matches(job.cpu_regex, cpu_name):
            continue

        if job.per_hardware:
            already_done = BenchResult.objects.filter(
                job=job, gpu_name=gpu_name, cpu_name=cpu_name
            ).exists()
        else:
            already_done = BenchResult.objects.filter(
                job=job, machine=machine
            ).exists()

        if already_done:
            continue

        engine_config = EngineConfig.objects.filter(name=job.engine).first()
        if engine_config is None:
            continue

        engine_spec = {
            'id': job.id,
            'name': job.branch,
            'source': _zipball_source(job.repo, job.sha),
            'sha': job.sha,
            'bench': 0,
            'engine': job.engine,
            'options': job.options,
            'network': job.network,
            'netname': job.netname,
            'time_control': '',
            'build': engine_config.build(),
            'private': engine_config.private,
        }

        return {
            'test': {
                'id': job.id,
                'type': 'GPU_BENCH',
                'dev': engine_spec,
                'base': dict(engine_spec),
            },
            'bench_job': {
                'id': job.id,
                'label': job.label,
                'options': job.options,
                'fen': job.fen,
                'moves': job.moves,
                'go_args': job.go_args,
                'warmup_go_args': job.warmup_go_args,
            },
        }

    return None


def build_bench_matrix(jobs, split_by_cpu=False, ref_gpu=None):
    """Build a GPU (or GPU x CPU) x BenchJob NPS matrix with relative speeds and override snippets."""
    job_list = list(jobs)
    job_ids = [j.id for j in job_list]

    results = BenchResult.objects.filter(job_id__in=job_ids).order_by('id')

    # Map row_key -> (gpu_name, cpu_name)
    row_meta = {}
    # Map (row_key, job_id) -> {'nps': [int], 'errors': [str]}
    buckets = defaultdict(lambda: {'nps': [], 'errors': []})

    for res in results:
        gpu = res.gpu_name or 'Unknown'
        cpu = res.cpu_name or 'Unknown'
        if split_by_cpu:
            row_key = '%s | %s' % (gpu, cpu)
            row_meta[row_key] = (gpu, cpu)
        else:
            row_key = gpu
            row_meta[row_key] = (gpu, '')

        cell = buckets[(row_key, res.job_id)]
        if res.error:
            cell['errors'].append(res.error)
        elif res.nps > 0:
            cell['nps'].append(res.nps)

    # Compute median NPS per (row_key, job_id)
    medians = {}
    for key, data in buckets.items():
        if data['nps']:
            medians[key] = int(round(statistics.median(data['nps'])))
        else:
            medians[key] = None

    # Sort rows by highest observed median NPS descending, then alphabetically
    def row_sort_key(rk):
        row_nps = [medians.get((rk, j.id)) for j in job_list if medians.get((rk, j.id)) is not None]
        best = max(row_nps) if row_nps else -1
        return (-best, rk)

    row_keys = sorted(row_meta.keys(), key=row_sort_key)

    # Choose reference row key
    if ref_gpu and ref_gpu in row_meta:
        resolved_ref = ref_gpu
    elif row_keys:
        resolved_ref = row_keys[0]
    else:
        resolved_ref = ''

    # Compute reference NPS per job column
    col_ref_nps = {}
    for job in job_list:
        ref_val = medians.get((resolved_ref, job.id)) if resolved_ref else None
        if ref_val is None:
            # Fallback for this column: highest median NPS in this column
            col_vals = [medians.get((rk, job.id)) for rk in row_keys if medians.get((rk, job.id)) is not None]
            ref_val = max(col_vals) if col_vals else None
        col_ref_nps[job.id] = ref_val

    # Lookup current Network.scale_nps for jobs that specify a network
    net_shas = {j.network for j in job_list if j.network}
    net_scale_map = {}
    if net_shas:
        for eng, sha, snps in Network.objects.filter(sha256__in=net_shas).values_list(
            'engine', 'sha256', 'scale_nps'
        ):
            net_scale_map[(eng, sha)] = snps

    # Build columns (one per BenchJob) with per-GPU cells
    columns = []
    for job in job_list:
        ref_val = col_ref_nps[job.id]
        job_cells = []
        for rk in row_keys:
            gpu_name, cpu_name = row_meta[rk]
            b = buckets.get((rk, job.id))
            nps_val = medians.get((rk, job.id))
            rel_speed = (nps_val / ref_val) if (nps_val is not None and ref_val and ref_val > 0) else None
            errors_list = b['errors'] if b else []

            job_cells.append({
                'job_id': job.id,
                'gpu_name': gpu_name,
                'cpu_name': cpu_name,
                'is_ref': (rk == resolved_ref),
                'nps': nps_val,
                'rel_speed': rel_speed,
                'count': len(b['nps']) if b else 0,
                'errors': len(errors_list),
                'last_error': errors_list[-1] if errors_list else '',
            })

        columns.append({
            'job': job,
            'ref_nps': float(ref_val) if ref_val is not None else None,
            'network_scale_nps': net_scale_map.get((job.engine, job.network)) if job.network else None,
            'cells': job_cells,
        })

    # Build rows (one per GPU or GPU x CPU)
    rows = []
    for row_idx, rk in enumerate(row_keys):
        gpu_name, cpu_name = row_meta[rk]
        cells = [col['cells'][row_idx] for col in columns]
        rows.append({
            'key': rk,
            'gpu_name': gpu_name,
            'cpu_name': cpu_name,
            'is_ref': (rk == resolved_ref),
            'cells': cells,
        })

    return {
        'columns': columns,
        'rows': rows,
        'job_rows': columns,
        'gpu_columns': rows,
        'ref_gpu': resolved_ref,
        'row_keys': row_keys,
    }
