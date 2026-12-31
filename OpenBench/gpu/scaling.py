import re

from OpenBench.models import EngineConfig, Network, TestGPUScale


def _get_gpu_config(test):
    try:
        return test.gpu_scale_config
    except (TestGPUScale.DoesNotExist, AttributeError):
        return None


def get_workload_gpu_regex(workload):
    """Return the configured GPU regex for `workload`, or '.' if unrestricted."""
    config = _get_gpu_config(workload)
    return config.gpu_regex if (config and config.gpu_regex) else '.'


def valid_gpu_regex(workload, machine):
    """Check `TestGPUScale.gpu_regex` (if configured) against machine's `gpu_name`."""
    gpu_regex = get_workload_gpu_regex(workload)
    if gpu_regex == '.':
        return True

    gpu_name = (machine.info or {}).get('gpu_name') or 'Unknown'
    try:
        return bool(re.search(gpu_regex, gpu_name))
    except re.error:
        return True


def verify_gpu_regex(errors, request):
    """Validate optional `gpu_regex` field on workload creation."""
    gpu_regex = request.POST.get('gpu_regex')
    if gpu_regex is not None and gpu_regex != '':
        if len(gpu_regex) > 128:
            errors.append('GPU regex must be at most 128 characters')
        else:
            try:
                re.compile(gpu_regex)
            except re.error:
                errors.append('GPU is not a valid regular expression')


def save_test_gpu_regex(test, request):
    """Persist `TestGPUScale` when a non-default `gpu_regex` is provided."""
    gpu_regex = (request.POST.get('gpu_regex') or '.').strip() or '.'
    if gpu_regex != '.':
        TestGPUScale.objects.update_or_create(
            test=test,
            defaults={'gpu_regex': gpu_regex},
        )


def attach_gpu_name(machine):
    """Attach safe `gpu_name` attribute for template rendering (handles legacy v57 machines)."""
    machine.gpu_name = (machine.info or {}).get('gpu_name') or 'Unknown'
    return machine


def attach_gpu_names(machines):
    """Attach safe `gpu_name` attribute to an iterable of Machines."""
    machine_list = list(machines)
    for machine in machine_list:
        attach_gpu_name(machine)
    return machine_list


def _effective_side_scale_nps(engine_name, network_sha):
    if network_sha:
        net_nps = Network.objects.filter(
            engine=engine_name, sha256=network_sha
        ).values_list('scale_nps', flat=True).first()
        if net_nps and net_nps > 0:
            return net_nps
    return EngineConfig.objects.filter(name=engine_name).values_list('nps', flat=True).first()


def format_scaling_display(workload):
    """Format scaling summary mirroring get_workload.py + compute_scale_factors()."""
    dev_ref = _effective_side_scale_nps(workload.dev_engine, workload.dev_network)
    base_ref = _effective_side_scale_nps(workload.base_engine, workload.base_network)

    if (
        workload.dev_engine != workload.base_engine
        and dev_ref is not None
        and base_ref is not None
        and dev_ref != base_ref
    ):
        dev_str = '%d NPS' % workload.scale_nps if workload.scale_nps > 0 else 'Unscaled'
        base_str = '%d NPS' % base_ref if base_ref > 0 else 'Unscaled'
        return 'Dev: %s | Base: %s' % (dev_str, base_str)

    if workload.scale_nps <= 0:
        return 'Unscaled (0 NPS)'

    return '%s %d NPS' % (workload.scale_method, workload.scale_nps)
