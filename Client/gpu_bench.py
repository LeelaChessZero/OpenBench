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

# Runs server-assigned UCI GPU benchmark jobs and reports NPS back to the server.

import collections
import os
import platform
import queue
import re
import subprocess
import threading
import time
import traceback


def parse_uci_options(options_str):
    if not options_str:
        return []
    parsed = []
    for token in re.findall(r'"[^"]*"|\S+', options_str):
        if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
            token = token[1:-1]
        if '=' not in token:
            continue
        key, val = token.split('=', 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
            val = val[1:-1]
        if key:
            parsed.append((key, val))
    return parsed


def _build_position_cmd(fen, moves):
    fen = (fen or '').strip()
    moves = (moves or '').strip()
    cmd = 'position fen %s' % fen if fen else 'position startpos'
    if moves:
        cmd += ' moves %s' % moves
    return cmd


def _parse_info_line(line):
    tokens = line.split()
    if not tokens or tokens[0] != 'info':
        return None, None, None
    if len(tokens) > 1 and tokens[1] == 'string':
        return None, None, None

    nodes = time_ms = nps = None
    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if tok in ('pv', 'string'):
            break
        if tok == 'nodes' and i + 1 < len(tokens) and tokens[i + 1].isdigit():
            nodes = int(tokens[i + 1])
            i += 2
            continue
        if tok == 'time' and i + 1 < len(tokens) and tokens[i + 1].isdigit():
            time_ms = int(tokens[i + 1])
            i += 2
            continue
        if tok == 'nps' and i + 1 < len(tokens) and tokens[i + 1].isdigit():
            nps = int(tokens[i + 1])
            i += 2
            continue
        i += 1

    return nodes, time_ms, nps


def _binary_to_cmd(binary):
    if isinstance(binary, (list, tuple)):
        return list(binary)
    if (
        os.path.isabs(binary)
        or binary.startswith('./')
        or binary.startswith('.\\')
        or platform.system() == 'Windows'
    ):
        return [binary]
    return ['./%s' % binary]


def run_uci_bench(binary, network_path, options_str, fen, moves, go_args, warmup_go_args, timeout=180):
    cmd = _binary_to_cmd(binary)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors='replace',
        bufsize=1,
    )

    line_queue = queue.Queue()
    recent_lines = collections.deque(maxlen=20)

    def _reader():
        try:
            for raw in proc.stdout:
                line_queue.put(raw.rstrip('\r\n'))
        finally:
            line_queue.put(None)

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()

    deadline = time.monotonic() + timeout

    def _send(text):
        proc.stdin.write(text + '\n')
        proc.stdin.flush()

    def _read_until(predicate, on_line=None):
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('UCI bench timed out after %ds' % timeout)
            try:
                line = line_queue.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError('UCI bench timed out after %ds' % timeout)
            if line is None:
                tail = ' | '.join(recent_lines)
                raise RuntimeError('Engine exited prematurely (output: %s)' % tail)
            recent_lines.append(line)
            if on_line is not None:
                on_line(line)
            if predicate(line):
                return line

    try:
        _send('uci')
        _read_until(lambda s: s.strip() == 'uciok')

        if network_path:
            _send('setoption name WeightsFile value %s' % network_path)

        for key, val in parse_uci_options(options_str):
            _send('setoption name %s value %s' % (key, val))

        _send('isready')
        _read_until(lambda s: s.strip() == 'readyok')

        pos_cmd = _build_position_cmd(fen, moves)

        if warmup_go_args and warmup_go_args.strip():
            _send(pos_cmd)
            _send('go %s' % warmup_go_args.strip())
            _read_until(lambda s: s.strip().startswith('bestmove'))
            _send('ucinewgame')
            _send('isready')
            _read_until(lambda s: s.strip() == 'readyok')

        stats = {'nodes': None, 'time_ms': None, 'nps': None}

        def _collect_info(line):
            n, t, p = _parse_info_line(line)
            if n is not None:
                stats['nodes'] = n
            if t is not None:
                stats['time_ms'] = t
            if p is not None:
                stats['nps'] = p

        start_wall = time.monotonic()
        _send(pos_cmd)
        _send('go %s' % (go_args or 'movetime 10000').strip())
        _read_until(lambda s: s.strip().startswith('bestmove'), on_line=_collect_info)
        elapsed_ms = int((time.monotonic() - start_wall) * 1000)

        try:
            _send('quit')
        except OSError:
            pass

        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

        nodes = stats['nodes']
        time_ms = stats['time_ms'] if stats['time_ms'] is not None else elapsed_ms
        nps = stats['nps']

        if nodes is None and nps is None:
            raise RuntimeError('Engine did not report nodes or nps during benchmark')

        if nodes is not None and time_ms > 0:
            nps = int(nodes * 1000 / time_ms)
        elif nps is None:
            nps = 0

        return {
            'nps': int(nps),
            'nodes': int(nodes or 0),
            'time_ms': int(time_ms),
        }

    finally:
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        reader_thread.join(timeout=2)
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


def complete_bench_job(config, download_net_fn, download_engine_fn, reporter_cls):
    bj = config.workload['bench_job']
    label = bj.get('label', str(bj['id']))
    print('\nRunning GPU Benchmark [%s] (job #%s)...' % (label, bj['id']))

    payload = {
        'job_id': bj['id'],
        'nps': 0,
        'nodes': 0,
        'time_ms': 0,
        'gpu_name': config.gpu_name,
        'cpu_name': config.cpu_name,
        'error': '',
    }

    try:
        net_path = download_net_fn(config, 'dev')
        engine_name = download_engine_fn(config, 'dev', net_path)
        binary = os.path.join('Engines', engine_name)
        go_args = (bj.get('go_args') or 'movetime 10000').strip()

        if go_args.lower() == 'bench':
            import bench
            speed, nodes = bench.run_benchmark(binary, 1, 1)
            time_ms = int(round(nodes * 1000 / speed)) if speed and speed > 0 else 0
            result = {'nps': int(speed), 'nodes': int(nodes), 'time_ms': time_ms}
        else:
            abs_net = os.path.abspath(net_path) if net_path else None
            result = run_uci_bench(
                binary,
                abs_net,
                bj.get('options', ''),
                bj.get('fen', ''),
                bj.get('moves', ''),
                go_args,
                bj.get('warmup_go_args', ''),
            )

        payload['nps'] = result['nps']
        payload['nodes'] = result['nodes']
        payload['time_ms'] = result['time_ms']
        print('GPU Bench [%s]: %d nps (%d nodes in %d ms)' % (
            label, result['nps'], result['nodes'], result['time_ms'],
        ))

    except Exception as error:
        traceback.print_exc()
        payload['error'] = str(error)[:500]
        print('[Error] GPU Bench [%s] failed: %s' % (label, payload['error']))

    return reporter_cls.report(config, 'clientSubmitGPUBench', payload)
