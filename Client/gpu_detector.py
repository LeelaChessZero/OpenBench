# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
#                                                                           #
#   OpenBench is a chess engine testing framework by Andrew Grant.          #
#   <https://github.com/AndyGrant/OpenBench>  <andrew@grantnet.us>          #
#                                                                           #
#   OpenBench is free software: you can redistribute it and/or modify       #
#   it under the terms of the GNU General Public License as published by    #
#   the Free Software Foundation, either version 3 of the License, or       #
#   (at your option) any later version.                                     #
#                                                                           #
#   OpenBench is distributed in the hope that it will be useful,            #
#   but WITHOUT ANY WARRANTY; without even the implied warranty of          #
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the           #
#   GNU General Public License for more details.                            #
#                                                                           #
#   You should have received a copy of the GNU General Public License       #
#   along with this program.  If not, see <http://www.gnu.org/licenses/>.   #
#                                                                           #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

# Best-effort GPU model detection across NVIDIA, AMD ROCm, macOS, Windows,
# and Linux lspci. Always returns a clean string or 'Unknown', never raises.

import csv
import io
import os
import platform
import re
import subprocess


def _run_cmd(cmd, timeout=5):
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            text=True,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _clean_name(name):
    if not name:
        return None
    cleaned = re.sub(r'\s+', ' ', name).strip()
    return cleaned if cleaned else None


def _detect_nvidia():
    cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES')

    if cuda_visible is not None:
        tokens = [t.strip() for t in cuda_visible.split(',') if t.strip()]
        if not tokens or tokens[0] in ('-1', 'NoDevFiles', 'void'):
            return None
        target = tokens[0]

        if target.isdigit():
            out = _run_cmd(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'])
            if not out:
                return None
            lines = [line.strip() for line in out.splitlines() if line.strip()]
            idx = int(target)
            if 0 <= idx < len(lines):
                return _clean_name(lines[idx])
            return None

        # UUID or MIG identifier
        out = _run_cmd(['nvidia-smi', '--query-gpu=uuid,name', '--format=csv,noheader'])
        if not out:
            return None
        for line in out.splitlines():
            if ',' not in line:
                continue
            gpu_uuid, gpu_name = line.split(',', 1)
            gpu_uuid = gpu_uuid.strip()
            if gpu_uuid == target or gpu_uuid.startswith(target):
                return _clean_name(gpu_name)
        return None

    out = _run_cmd(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'])
    if not out:
        return None
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    return _clean_name(lines[0]) if lines else None


def _detect_rocm():
    # Try CSV output first
    out = _run_cmd(['rocm-smi', '--showproductname', '--csv'])
    if out:
        rows = list(csv.DictReader(io.StringIO(out.strip())))
        for row in rows:
            for key in row:
                if key and any(k in key.lower() for k in ('card series', 'card model', 'product name')):
                    val = _clean_name(row[key])
                    if val and val.lower() not in ('n/a', 'unknown'):
                        return val

    # Fall back to plain text output
    out = _run_cmd(['rocm-smi', '--showproductname'])
    if out:
        for line in out.splitlines():
            match = re.search(r'(?:Card series|Card model|Product Name)\s*:\s*(.+)', line, re.IGNORECASE)
            if match:
                val = _clean_name(match.group(1))
                if val and val.lower() not in ('n/a', 'unknown'):
                    return val

    return None


def _detect_macos():
    out = _run_cmd(['system_profiler', 'SPDisplaysDataType'])
    if not out:
        return None
    for line in out.splitlines():
        match = re.search(r'Chipset Model\s*:\s*(.+)', line)
        if match:
            val = _clean_name(match.group(1))
            if val:
                return val
    return None


def _detect_windows():
    out = _run_cmd([
        'powershell', '-NoProfile', '-Command',
        '(Get-CimInstance Win32_VideoController).Name',
    ])
    if not out:
        return None
    names = [_clean_name(line) for line in out.splitlines()]
    names = [n for n in names if n]
    if not names:
        return None
    for name in names:
        if 'microsoft basic display' not in name.lower():
            return name
    return names[0]


def _detect_linux_lspci():
    out = _run_cmd(['lspci'])
    if not out:
        return None
    candidates = []
    for line in out.splitlines():
        match = re.search(r'(?:3D controller|VGA compatible controller|Display controller)\s*:\s*(.+)', line, re.IGNORECASE)
        if not match:
            continue
        desc = re.sub(r'\s*\(rev [^)]+\)\s*$', '', match.group(1))
        desc = _clean_name(desc)
        if desc:
            candidates.append(desc)
    if not candidates:
        return None

    # Prefer discrete/real GPUs over virtual or BMC adapters when multiple exist
    low_priority = ('aspeed', 'matrox', 'vmware', 'virtio', 'qxl', 'cirrus', 'bochs', 'hyper-v')
    for desc in candidates:
        if not any(tag in desc.lower() for tag in low_priority):
            return desc
    return candidates[0]


def detect_gpu():
    try:
        name = _detect_nvidia()
        if name:
            return name

        name = _detect_rocm()
        if name:
            return name

        system = platform.system()
        if system == 'Darwin':
            name = _detect_macos()
        elif system == 'Windows':
            name = _detect_windows()
        elif system == 'Linux':
            name = _detect_linux_lspci()

        return name if name else 'Unknown'

    except Exception:
        return 'Unknown'


if __name__ == '__main__':
    print(detect_gpu())
