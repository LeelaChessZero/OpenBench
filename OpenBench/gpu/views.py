import json
import re
import urllib.parse
import requests

from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

import OpenBench.utils
import OpenBench.views

from OpenBench.gpu.bench import build_bench_matrix
from OpenBench.models import BenchJob, BenchResult, EngineConfig, Network, Profile


def _user_profile(request):
    if not request.user.is_authenticated:
        return None
    return Profile.objects.filter(user=request.user).first()


def _can_manage_bench(request):
    profile = _user_profile(request)
    return bool(profile and (profile.approver or profile.superuser))


def _can_create_bench(request):
    profile = _user_profile(request)
    return bool(profile and profile.enabled)


def _resolve_github_sha(repo, branch, engine):
    """Resolve a branch/tag/sha on GitHub to a 40-char commit SHA."""
    if re.match(r'^[0-9a-fA-F]{40}$', branch):
        return branch

    base = repo.rstrip('/').replace('github.com', 'api.github.com/repos')
    if not base.startswith('https://api.github.com/'):
        raise ValueError('Repository must be on https://github.com/<User>/<Repo>')

    headers = OpenBench.utils.read_git_credentials(engine) or {}
    url = OpenBench.utils.path_join(base, 'branches', branch)
    data = requests.get(url, headers=headers, timeout=15).json()

    if 'commit' not in data:
        url = OpenBench.utils.path_join(base, 'commits', branch)
        data = requests.get(url, headers=headers, timeout=15).json()
    else:
        data = data['commit']

    if 'sha' not in data:
        raise ValueError('Could not resolve branch "%s" in %s' % (branch, repo))

    return data['sha']


def gpu_benchmarks(request):
    can_create = _can_create_bench(request)
    can_manage = _can_manage_bench(request)

    if request.method == 'POST':
        action = request.POST.get('action', '').strip()

        if action == 'create':
            if not can_create:
                return OpenBench.views.redirect(
                    request, '/gpu/benchmarks/', error='Only enabled users can create benchmark jobs'
                )

            label = request.POST.get('label', '').strip()
            engine = request.POST.get('engine', '').strip()
            repo = request.POST.get('repo', '').strip()
            branch = request.POST.get('branch', '').strip()
            sha = request.POST.get('sha', '').strip()
            network_sha = request.POST.get('network', '').strip()
            options = request.POST.get('options', '').strip()
            fen = request.POST.get('fen', '').strip()
            moves = request.POST.get('moves', '').strip()
            go_args = (request.POST.get('go_args') or 'movetime 10000').strip()
            warmup_go_args = request.POST.get('warmup_go_args', 'nodes 1000').strip()
            if request.POST.get('bench_mode') == 'bench' or go_args.lower() == 'bench':
                go_args = 'bench'
                warmup_go_args = ''
                fen = ''
                moves = ''
                options = ''
            gpu_regex = (request.POST.get('gpu_regex') or '.').strip() or '.'
            cpu_regex = (request.POST.get('cpu_regex') or '.').strip() or '.'
            per_hardware = request.POST.get('per_hardware') in ('on', '1', 'true', 'True', 'YES')

            if not label:
                return OpenBench.views.redirect(request, '/gpu/benchmarks/', error='Label is required')

            if not EngineConfig.objects.filter(name=engine, enabled=True).exists():
                return OpenBench.views.redirect(request, '/gpu/benchmarks/', error='Unknown or disabled engine')

            if not re.match(r'^https://github\.com/[A-Za-z0-9-]+/[A-Za-z0-9_.-]+/?$', repo):
                return OpenBench.views.redirect(
                    request, '/gpu/benchmarks/', error='Repository must be https://github.com/<User>/<Repo>'
                )

            if not branch and not sha:
                return OpenBench.views.redirect(request, '/gpu/benchmarks/', error='Branch or commit SHA is required')

            for regex_label, regex_val in (('GPU', gpu_regex), ('CPU', cpu_regex)):
                try:
                    assert len(regex_val) <= 128
                    re.compile(regex_val)
                except Exception:
                    return OpenBench.views.redirect(
                        request, '/gpu/benchmarks/', error='Invalid %s regex' % regex_label
                    )

            netname = ''
            if network_sha:
                net = Network.objects.filter(engine=engine, sha256=network_sha).first()
                if not net:
                    return OpenBench.views.redirect(
                        request, '/gpu/benchmarks/', error='Unknown network for engine %s' % engine
                    )
                netname = net.name

            if not sha:
                try:
                    sha = _resolve_github_sha(repo, branch, engine)
                except Exception as exc:
                    return OpenBench.views.redirect(request, '/gpu/benchmarks/', error=str(exc))
            elif not branch:
                branch = sha[:12]

            BenchJob.objects.create(
                label=label,
                author=request.user.username,
                engine=engine,
                repo=repo,
                branch=branch,
                sha=sha,
                network=network_sha,
                netname=netname,
                options=options,
                fen=fen,
                moves=moves,
                go_args=go_args,
                warmup_go_args=warmup_go_args,
                gpu_regex=gpu_regex,
                cpu_regex=cpu_regex,
                per_hardware=per_hardware,
                active=True,
            )
            return OpenBench.views.redirect(
                request, '/gpu/benchmarks/', status='Created benchmark job "%s"' % label
            )

        if action in ('toggle', 'delete'):
            try:
                job = BenchJob.objects.get(id=int(request.POST.get('job_id', '0')))
            except Exception:
                return OpenBench.views.redirect(request, '/gpu/benchmarks/', error='Benchmark job not found')

            is_author = request.user.is_authenticated and job.author == request.user.username
            if not (can_manage or is_author):
                return OpenBench.views.redirect(
                    request, '/gpu/benchmarks/', error='Permission denied'
                )

            if action == 'toggle':
                job.active = not job.active
                job.save(update_fields=['active'])
                state = 'activated' if job.active else 'paused'
                return OpenBench.views.redirect(
                    request, '/gpu/benchmarks/', status='Benchmark job "%s" %s' % (job.label, state)
                )

            label = job.label
            job.delete()
            return OpenBench.views.redirect(
                request, '/gpu/benchmarks/', status='Deleted benchmark job "%s"' % label
            )

        if action == 'set_network_nps':
            params = {}
            split_param = (request.POST.get('split_by_cpu') or request.GET.get('split_by_cpu') or '').strip()
            ref_param = (request.POST.get('ref_gpu') or request.GET.get('ref_gpu') or '').strip()
            if split_param:
                params['split_by_cpu'] = split_param
            if ref_param:
                params['ref_gpu'] = ref_param
            dest = '/gpu/benchmarks/' + (('?' + urllib.parse.urlencode(params)) if params else '')

            if not can_manage:
                return OpenBench.views.redirect(
                    request, dest, error='Approver or superuser permissions required'
                )

            try:
                job = BenchJob.objects.get(id=int(request.POST.get('job_id', '0')))
            except Exception:
                return OpenBench.views.redirect(request, dest, error='Benchmark job not found')

            if not job.network:
                return OpenBench.views.redirect(
                    request, dest, error='Benchmark job has no associated network'
                )

            try:
                nps = int(request.POST.get('nps', ''))
                assert nps >= 0
            except Exception:
                return OpenBench.views.redirect(
                    request, dest, error='Target NPS must be a non-negative integer'
                )

            updated = Network.objects.filter(engine=job.engine, sha256=job.network).update(scale_nps=nps)
            if not updated:
                return OpenBench.views.redirect(
                    request, dest, error='Network %s not found for engine %s' % (job.network, job.engine)
                )

            return OpenBench.views.redirect(
                request,
                dest,
                status='Set target NPS for %s (%s) to %d' % (job.netname or job.network, job.engine, nps),
            )

        return OpenBench.views.redirect(request, '/gpu/benchmarks/', error='Unknown action')

    split_by_cpu = request.GET.get('split_by_cpu') in ('1', 'true', 'True', 'on')
    ref_gpu = request.GET.get('ref_gpu', '').strip() or None

    jobs = list(BenchJob.objects.all().order_by('-active', '-created'))
    matrix = build_bench_matrix(jobs, split_by_cpu=split_by_cpu, ref_gpu=ref_gpu)

    engines = EngineConfig.objects.filter(enabled=True).order_by('name')
    engine_repos = {e.name: e.source for e in engines}

    networks_by_engine = {}
    for net in Network.objects.all().order_by('-default', '-id'):
        networks_by_engine.setdefault(net.engine, []).append({
            'sha256': net.sha256,
            'name': net.name,
            'default': net.default,
        })

    data = {
        'jobs': jobs,
        'matrix': matrix,
        'engines': engines,
        'engine_repos_json': json.dumps(engine_repos),
        'networks': json.dumps(networks_by_engine),
        'split_by_cpu': split_by_cpu,
        'ref_gpu': matrix['ref_gpu'],
        'can_create': can_create,
        'can_manage': can_manage,
    }
    return OpenBench.views.render(request, 'gpu_benchmarks.html', data)


@csrf_exempt
@OpenBench.views.verify_worker
def client_submit_gpu_bench(request, machine):
    try:
        job = BenchJob.objects.get(id=int(request.POST['job_id']))
    except Exception:
        return JsonResponse({'error': 'Invalid job_id'})

    info = machine.info or {}
    gpu_name = (request.POST.get('gpu_name') or info.get('gpu_name') or 'Unknown')[:128]
    cpu_name = (request.POST.get('cpu_name') or info.get('cpu_name') or 'Unknown')[:128]
    error = (request.POST.get('error') or '')[:512]

    try:
        nps = int(request.POST.get('nps', 0) or 0)
        nodes = int(request.POST.get('nodes', 0) or 0)
        time_ms = int(request.POST.get('time_ms', 0) or 0)
    except (TypeError, ValueError):
        return JsonResponse({'error': 'Invalid numeric benchmark fields'})

    BenchResult.objects.create(
        job=job,
        machine=machine,
        gpu_name=gpu_name,
        cpu_name=cpu_name,
        nps=nps,
        nodes=nodes,
        time_ms=time_ms,
        error=error,
    )

    return JsonResponse({'status': 'ok'})
