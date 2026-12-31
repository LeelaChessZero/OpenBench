import re

from OpenBench.models import TestGPUScale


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
