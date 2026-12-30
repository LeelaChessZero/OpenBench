import json
import math
import re

from OpenBench.models import GPUScale, Result, TestGPUScale


def parse_gpu_scales_input(raw):
    """Parse JSON dict or `pattern=speed` lines into {pattern: float}.

    Raises ValueError on malformed syntax or non-positive/non-finite floats.
    """
    if not raw or not str(raw).strip():
        return {}

    text = str(raw).strip()
    overrides = {}

    if text.startswith('{'):
        try:
            data = json.loads(text)
        except Exception as exc:
            raise ValueError('Invalid JSON format: %s' % exc)

        if not isinstance(data, dict):
            raise ValueError('JSON GPU scales must be an object mapping pattern to speed')

        for key, val in data.items():
            pattern = str(key).strip()
            if not pattern:
                raise ValueError('GPU pattern cannot be empty')
            try:
                speed = float(val)
            except (TypeError, ValueError):
                raise ValueError('Invalid speed value for "%s": %r' % (pattern, val))
            if not math.isfinite(speed) or speed <= 0.0:
                raise ValueError('Speed for "%s" must be a positive finite number' % pattern)
            overrides[pattern] = speed

        return overrides

    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        if '=' not in stripped:
            raise ValueError('Line %d: expected "pattern=speed", got "%s"' % (lineno, stripped))

        pattern, speed_str = stripped.rsplit('=', 1)
        pattern = pattern.strip()
        speed_str = speed_str.strip()

        if not pattern:
            raise ValueError('Line %d: GPU pattern cannot be empty' % lineno)

        try:
            speed = float(speed_str)
        except ValueError:
            raise ValueError('Line %d: invalid speed "%s" for "%s"' % (lineno, speed_str, pattern))

        if not math.isfinite(speed) or speed <= 0.0:
            raise ValueError('Line %d: speed for "%s" must be > 0' % (lineno, pattern))

        overrides[pattern] = speed

    return overrides


def _pattern_matches(pattern, gpu_name):
    if not pattern:
        return False
    if pattern.lower() in gpu_name.lower():
        return True
    try:
        return bool(re.search(pattern, gpu_name, re.IGNORECASE))
    except re.error:
        return False


def _get_gpu_scale_config(test):
    try:
        return test.gpu_scale_config
    except TestGPUScale.DoesNotExist:
        return None
    except AttributeError:
        return None


def resolve_gpu_speed(gpu_name, overrides=None, scales=None):
    """Resolve relative GPU speed for `gpu_name`.

    Checks per-test `overrides` first (longest pattern first), then global
    `GPUScale` entries ordered by (-priority, -len(pattern), pattern).
    Returns `(speed: float, matched: bool, matched_pattern: str)`.
    Unmatched GPUs fall back to `(1.0, False, '')`.
    """
    name = (gpu_name or '').strip() or 'Unknown'

    if overrides:
        ordered_overrides = sorted(
            overrides.items(),
            key=lambda item: (-len(item[0]), item[0]),
        )
        for pattern, speed in ordered_overrides:
            if _pattern_matches(pattern, name):
                val = float(speed)
                if math.isfinite(val) and val > 0.0:
                    return (val, True, pattern)

    if scales is None:
        scales = list(GPUScale.objects.all())

    ordered_scales = sorted(
        scales,
        key=lambda entry: (-entry.priority, -len(entry.pattern), entry.pattern),
    )
    for entry in ordered_scales:
        if _pattern_matches(entry.pattern, name):
            val = float(entry.speed)
            if math.isfinite(val) and val > 0.0:
                return (val, True, entry.pattern)

    return (1.0, False, '')


def resolve_scale_factor(test, machine):
    """Return `(scale_factor, is_fallback)` for a workload/machine pair.

    Returns `(None, False)` if `test.scale_method != 'GPU'`.
    Otherwise computes `scale_factor = 1.0 / speed` and `is_fallback = not matched`.
    """
    if test.scale_method != 'GPU':
        return (None, False)

    config = _get_gpu_scale_config(test)
    overrides = config.overrides if (config and config.overrides) else None
    gpu_name = (machine.info or {}).get('gpu_name') or 'Unknown'

    speed, matched, _ = resolve_gpu_speed(gpu_name, overrides=overrides)
    return (1.0 / speed, not matched)


def valid_gpu_regex(workload, machine):
    """Check `TestGPUScale.gpu_regex` (if configured) against machine's `gpu_name`."""
    config = _get_gpu_scale_config(workload)
    if config is None or not config.gpu_regex or config.gpu_regex == '.':
        return True

    gpu_name = (machine.info or {}).get('gpu_name') or 'Unknown'
    try:
        return bool(re.search(config.gpu_regex, gpu_name))
    except re.error:
        return True


def uses_gpu_scaling(request):
    return request.POST.get('scale_method') == 'GPU'


def verify_gpu_scale_fields(errors, request):
    """Validate optional `gpu_regex` and `gpu_scales` fields on workload creation."""
    gpu_regex = request.POST.get('gpu_regex')
    if gpu_regex is not None and gpu_regex != '':
        if len(gpu_regex) > 128:
            errors.append('GPU regex must be at most 128 characters')
        else:
            try:
                re.compile(gpu_regex)
            except re.error:
                errors.append('GPU is not a valid regular expression')

    raw_scales = request.POST.get('gpu_scales')
    if raw_scales is not None and raw_scales.strip():
        try:
            parse_gpu_scales_input(raw_scales)
        except ValueError as exc:
            errors.append('GPU Scales: %s' % exc)


def save_test_gpu_scale(test, request):
    """Persist `TestGPUScale` when GPU scaling, overrides, or a custom gpu_regex are set."""
    gpu_regex = (request.POST.get('gpu_regex') or '.').strip() or '.'
    raw_scales = request.POST.get('gpu_scales', '')
    overrides = parse_gpu_scales_input(raw_scales) if raw_scales and raw_scales.strip() else {}

    if test.scale_method == 'GPU' or overrides or gpu_regex != '.':
        TestGPUScale.objects.update_or_create(
            test=test,
            defaults={
                'overrides': overrides,
                'gpu_regex': gpu_regex,
            },
        )


def annotate_machine(machine, scales=None):
    """Attach `gpu_name`, `gpu_speed`, and `gpu_uncalibrated` to a single Machine."""
    if scales is None:
        scales = list(GPUScale.objects.all())

    gpu_name = (machine.info or {}).get('gpu_name') or 'Unknown'
    speed, matched, _ = resolve_gpu_speed(gpu_name, scales=scales)
    machine.gpu_name = gpu_name
    machine.gpu_speed = speed
    machine.gpu_uncalibrated = not matched
    return machine


def annotate_machines(machines):
    """Attach `gpu_name`, `gpu_speed`, and `gpu_uncalibrated` to an iterable of Machines."""
    scales = list(GPUScale.objects.all())
    machine_list = list(machines)
    for machine in machine_list:
        annotate_machine(machine, scales=scales)
    return machine_list


def get_workload_gpu_info(workload):
    """Return GPU scaling metadata and uncalibrated GPU names for a workload."""
    config = _get_gpu_scale_config(workload)
    is_gpu_scaled = (workload.scale_method == 'GPU')
    overrides = dict(config.overrides) if (config and config.overrides) else {}
    gpu_regex = config.gpu_regex if (config and config.gpu_regex) else '.'

    uncalibrated = set()
    if is_gpu_scaled:
        scales = list(GPUScale.objects.all())
        infos = Result.objects.filter(test=workload).select_related('machine').values_list(
            'machine__info', flat=True
        )
        for info in infos:
            gpu_name = (info or {}).get('gpu_name') or 'Unknown'
            _, matched, _ = resolve_gpu_speed(gpu_name, overrides=overrides, scales=scales)
            if not matched:
                uncalibrated.add(gpu_name)

    return {
        'is_gpu_scaled': is_gpu_scaled,
        'overrides': overrides,
        'gpu_regex': gpu_regex,
        'uncalibrated_gpus': sorted(uncalibrated),
    }
