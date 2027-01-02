# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
#                                                                             #
#   OpenBench is a chess engine testing framework authored by Andrew Grant.   #
#   <https://github.com/AndyGrant/OpenBench>           <andrew@grantnet.us>   #
#                                                                             #
#   OpenBench is free software: you can redistribute it and/or modify         #
#   it under the terms of the GNU General Public License as published by      #
#   the Free Software Foundation, either version 3 of the License, or         #
#   (at your option) any later version.                                       #
#                                                                             #
#   OpenBench is distributed in the hope that it will be useful,              #
#   but WITHOUT ANY WARRANTY; without even the implied warranty of            #
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             #
#   GNU General Public License for more details.                              #
#                                                                             #
#   You should have received a copy of the GNU General Public License         #
#   along with this program.  If not, see <http://www.gnu.org/licenses/>.     #
#                                                                             #
# # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

import django
import html
import re

import OpenBench.config
import OpenBench.gauntlet.stats
import OpenBench.models
import OpenBench.spsa_utils
import OpenBench.stats
import OpenBench.utils

from django.utils.safestring import mark_safe

def oneDigitPrecision(value):
    try:
        value = round(value, 1)
        if '.' not in str(value):
            return str(value) + '.0'
        pre, post = str(value).split('.')
        post += '0'
        return pre + '.' + post[0:1]
    except:
        return value

def twoDigitPrecision(value):
    try:
        value = round(value, 2)
        if '.' not in str(value):
            return str(value) + '.00'
        pre, post = str(value).split('.')
        post += '00'
        return pre + '.' + post[0:2]
    except:
        return value

def gitDiffLink(test):

    repo = OpenBench.utils.path_join(*test.dev.source.split('/')[:-2])
    repo = repo.replace('://api.github.com', '://github.com').replace('/repos/', '/')

    if test.test_mode == 'SPSA' or (test.test_mode == 'BAYES' and test.dev_id == test.base_id):
        return OpenBench.utils.path_join(repo, 'compare', test.dev.sha[:8])

    return OpenBench.utils.path_join(repo, 'compare',
        '{0}..{1}'.format(test.base.sha[:8], test.dev.sha[:8]))

_GAUNTLET_STATUS_TAGS = {
    'ACTIVE'  : '',
    'PASSED'  : '[PASS]',
    'FAILED'  : '[FAIL]',
    'FINISHED': '[DONE]',
}

def _gauntlet_statblock_rows(test):
    run = test.gauntlet_run
    # Use .all() so prefetch_related('gauntlet_run__entries') is respected
    cands = sorted(
        (e for e in run.entries.all() if not e.is_baseline),
        key=lambda c: c.index,
    )
    name_width = min(max((len(c.name) for c in cands), default=1), 16)
    arm_rows = []
    for c in cands:
        stats = OpenBench.gauntlet.stats.paired_diff_elo_stats(c.joint_counts)
        arm_rows.append({
            'name'      : c.name[:16],
            'pairs'     : stats['pairs'],
            'delta_elo' : stats['delta_elo'],
            'delta_ci95': stats['delta_ci95'],
            'llr'       : c.llr,
            'tag'       : _GAUNTLET_STATUS_TAGS.get(c.status, ''),
        })
    return run, cands, name_width, arm_rows

def shortStatBlock(test):

    tri_line   = 'Games: %d W: %d L: %d D: %d' % test.as_nwld()
    penta_line = 'Ptnml(0-2): %d, %d, %d, %d, %d' % test.as_penta()

    if test.test_mode == 'SPSA':
        spsa_run = test.spsa_run # Avoid extra database accesses
        statlines = [
            'Tuning %d Parameters' % (spsa_run.parameters.count()),
            '%d/%d Iterations' % (test.games / (2 * spsa_run.pairs_per), spsa_run.iterations),
            '%d/%d Games Played' % (test.games, 2 * spsa_run.iterations * spsa_run.pairs_per)]

    elif test.test_mode == 'BAYES':
        bayes_run = test.bayes_run
        completed = bayes_run.evaluations.filter(status='COMPLETED').count()
        summary = bayes_run.model_summary or {}
        best = summary.get('best_gp') or summary.get('best_observed')
        best_line = (
            'Best: %+.2f +- %.2f Elo' % (best['elo'], 1.96 * best['elo_std'])
            if best else 'Best: N/A'
        )
        mode_tag = (
            '%s, Paired 4-Game' % (bayes_run.acq_function)
            if bayes_run.pairing_mode == 'PAIRED_4GAME'
            else bayes_run.acq_function
        )
        statlines = [
            'BO Tuning %d Parameters (%s)' % (bayes_run.parameters.count(), mode_tag),
            '%d/%d Evaluations | %s' % (completed, bayes_run.iterations, best_line),
            '%d/%d Games Played' % (test.games, 2 * bayes_run.iterations * test.workload_size),
        ]

    elif test.test_mode == 'SPRT':
        llr_line = 'LLR: %0.2f (%0.2f, %0.2f) [%0.2f, %0.2f]' % (
            test.currentllr, test.lowerllr, test.upperllr, test.elolower, test.eloupper)
        lower, elo, upper = OpenBench.stats.Elo(test.results())
        elo_line = 'Elo: %0.2f +- %0.2f (95%%)' % (elo, max(upper - elo, elo - lower))
        statlines = [llr_line, elo_line, tri_line, penta_line] if test.use_penta else [llr_line, elo_line, tri_line]

    elif test.test_mode == 'GAMES':
        lower, elo, upper = OpenBench.stats.Elo(test.results())
        elo_line = 'Elo: %0.2f +- %0.2f (95%%) [N=%d]' % (elo, max(upper - elo, elo - lower), test.max_games)
        statlines = [elo_line, tri_line, penta_line] if test.use_penta else [elo_line, tri_line]

    elif test.test_mode == 'GAUNTLET':
        run, cands, name_width, arm_rows = _gauntlet_statblock_rows(test)
        mode_str = (
            'SPRT [%.2f, %.2f]' % (run.elo0, run.elo1)
            if run.stopping_mode == 'SPRT'
            else 'Fixed %dp' % (run.max_pairs)
        )
        statlines = [
            'Gauntlet: %d cands | %s | %d Games' % (len(cands), mode_str, test.games),
        ]
        for row in arm_rows:
            name_str = '%-*s' % (name_width, row['name'])
            if row['pairs'] >= 2:
                elo_str = '%-15s' % ('%+.2f +- %.2f' % (row['delta_elo'], row['delta_ci95']))
            else:
                elo_str = '%-15s' % ('—')
            line = '%s : %s' % (name_str, elo_str)
            if run.stopping_mode == 'SPRT':
                line += ' | LLR: %+.2f' % (row['llr'])
            line += ' (%dp)' % (row['pairs'])
            if row['tag']:
                line += ' %s' % (row['tag'])
            statlines.append(line)

    elif test.test_mode == 'DATAGEN':
        status_line = 'Generated %d/%d Games' % (test.games, test.max_games)
        lower, elo, upper = OpenBench.stats.Elo(test.results())
        elo_line = 'Elo: %0.2f +- %0.2f (95%%) [N=%d]' % (elo, max(upper - elo, elo - lower), test.max_games)
        statlines = [status_line, elo_line, penta_line] if test.use_penta else [status_line, elo_line, tri_line]

    return '\n'.join(statlines)

def longStatBlock(test):

    assert test.test_mode != 'SPSA'

    threads     = OpenBench.utils.extract_option(test.dev_options, 'Threads')
    hashmb      = OpenBench.utils.extract_option(test.dev_options, 'Hash')
    opts_str    = ('' if threads is None else ' Threads=%d' % (int(threads))) \
                + ('' if hashmb  is None else ' Hash=%dMB'  % (int(hashmb)))
    timecontrol = test.dev_time_control + ['s', '']['=' in test.dev_time_control]
    type_text   = 'SPRT' if test.test_mode == 'SPRT' else 'Conf'

    lower, elo, upper = OpenBench.stats.Elo(test.results())

    lines = [
        'Elo   | %0.2f +- %0.2f (95%%)' % (elo, max(upper - elo, elo - lower)),
        '%-5s | %s%s' % (type_text, timecontrol, opts_str),
    ]

    if test.test_mode == 'SPRT':
        lines.append('LLR   | %0.2f (%0.2f, %0.2f) [%0.2f, %0.2f]' % (
            test.currentllr, test.lowerllr, test.upperllr, test.elolower, test.eloupper))

    lines.append('Games | N: %d W: %d L: %d D: %d' % test.as_nwld())

    if test.use_penta:
        lines.append('Penta | [%d, %d, %d, %d, %d]' % test.as_penta())

    return '\n'.join(lines)

## Stat blocks as HTML, for the workload page. The text is identical to
## longStatBlock() / shortStatBlock(), so innerText copies the same thing as
## before, but each piece is wrapped in a span so the stylesheet can colour the
## labels, the figures, and the supporting text separately.

def _sb(css_class, text):
    return '<span class="%s">%s</span>' % (css_class, html.escape(text))

def _sb_row(label, body):
    return _sb('sb-label', '%-5s' % (label)) + _sb('sb-dim', ' | ') + body

def _sb_pairs(prefix, pairs):
    # "N: 100 W: 30 ..." -- unit-toned names followed by value-toned figures
    return ''.join(_sb('sb-unit', '%s%s: ' % (' ' if i or prefix else '', name))
                 + _sb('sb-value', '%d' % (value)) for i, (name, value) in enumerate(pairs))

def longStatBlockHTML(test):

    assert test.test_mode != 'SPSA'

    threads     = OpenBench.utils.extract_option(test.dev_options, 'Threads')
    hashmb      = OpenBench.utils.extract_option(test.dev_options, 'Hash')
    timecontrol = test.dev_time_control + ['s', '']['=' in test.dev_time_control]
    type_text   = 'SPRT' if test.test_mode == 'SPRT' else 'Conf'

    lower, elo, upper = OpenBench.stats.Elo(test.results())

    lines = [
        _sb_row('Elo',
            _sb('sb-value', '%0.2f' % (elo))
          + _sb('sb-dim'  , ' +- ')
          + _sb('sb-value', '%0.2f' % (max(upper - elo, elo - lower)))
          + _sb('sb-unit' , ' (95%)')),

        _sb_row(type_text,
            _sb('sb-value', timecontrol)
          + (_sb('sb-unit' , ' Threads=') + _sb('sb-value', '%d' % (int(threads))) if threads is not None else '')
          + (_sb('sb-unit' , ' Hash=')    + _sb('sb-value', '%d' % (int(hashmb))) + _sb('sb-unit', 'MB') if hashmb is not None else '')),
    ]

    if test.test_mode == 'SPRT':
        lines.append(_sb_row('LLR',
            _sb('sb-value', '%0.2f' % (test.currentllr))
          + _sb('sb-dim'  , ' (%0.2f, %0.2f)' % (test.lowerllr, test.upperllr))
          + _sb('sb-dim'  , ' [%0.2f, %0.2f]' % (test.elolower, test.eloupper))))

    games, wins, losses, draws = test.as_nwld()
    lines.append(_sb_row('Games', _sb_pairs('', [('N', games), ('W', wins), ('L', losses), ('D', draws)])))

    if test.use_penta:
        penta = _sb('sb-dim', '[')
        for i, value in enumerate(test.as_penta()):
            if i: penta += _sb('sb-dim', ', ')
            penta += _sb('sb-value', '%d' % (value))
        lines.append(_sb_row('Penta', penta + _sb('sb-dim', ']')))

    return mark_safe('\n'.join(lines))

def shortStatBlockHTML(test):

    if test.test_mode == 'BAYES':
        bayes_run = test.bayes_run
        completed = bayes_run.evaluations.filter(status='COMPLETED').count()
        summary = bayes_run.model_summary or {}
        best = summary.get('best_gp') or summary.get('best_observed')
        best_html = (
            _sb('sb-label', 'Best: ')
          + _sb('sb-value', '%+.2f' % (best['elo']))
          + _sb('sb-dim', ' ± ')
          + _sb('sb-value', '%.2f' % (1.96 * best['elo_std']))
          + _sb('sb-label', ' Elo')
            if best else _sb('sb-dim', 'Best: N/A')
        )
        mode_suffix = (
            _sb('sb-dim', ', ') + _sb('sb-value', 'Paired 4-Game')
            if bayes_run.pairing_mode == 'PAIRED_4GAME' else ''
        )
        lines = [
            _sb('sb-label', 'BO Tuning ') + _sb('sb-value', '%d' % (bayes_run.parameters.count()))
          + _sb('sb-label', ' Parameters (') + _sb('sb-value', bayes_run.acq_function) + mode_suffix + _sb('sb-label', ')'),
            _sb('sb-value', '%d' % (completed)) + _sb('sb-dim', '/') + _sb('sb-value', '%d' % (bayes_run.iterations))
          + _sb('sb-label', ' Evals  |  ') + best_html,
            _sb('sb-value', '%d' % (test.games)) + _sb('sb-dim', '/')
          + _sb('sb-value', '%d' % (2 * bayes_run.iterations * test.workload_size))
          + _sb('sb-label', ' Games Played'),
        ]
        return mark_safe('\n'.join(lines))

    if test.test_mode == 'GAUNTLET':
        run, cands, name_width, arm_rows = _gauntlet_statblock_rows(test)
        mode_html = (
            _sb('sb-value', 'SPRT') + _sb('sb-dim', ' [%.2f, %.2f]' % (run.elo0, run.elo1))
            if run.stopping_mode == 'SPRT'
            else _sb('sb-value', 'Fixed') + _sb('sb-dim', ' %dp' % (run.max_pairs))
        )
        lines = [
            _sb('sb-label', 'Gauntlet: ')
            + _sb('sb-value', '%d' % len(cands))
            + _sb('sb-label', ' cands')
            + _sb('sb-dim', ' | ')
            + mode_html
            + _sb('sb-dim', ' | ')
            + _sb('sb-value', '%d' % test.games)
            + _sb('sb-label', ' Games'),
        ]
        for row in arm_rows:
            name_str = '%-*s' % (name_width, row['name'])
            if row['pairs'] >= 2:
                elo_plain = '%+.2f +- %.2f' % (row['delta_elo'], row['delta_ci95'])
                pad = ' ' * max(0, 15 - len(elo_plain))
                elo_html = (
                    _sb('sb-value', '%+.2f' % row['delta_elo'])
                    + _sb('sb-dim', ' +- ')
                    + _sb('sb-value', '%.2f' % row['delta_ci95'])
                    + pad
                )
            else:
                elo_html = _sb('sb-dim', '%-15s' % '—')
            row_html = _sb('sb-label', name_str) + _sb('sb-dim', ' : ') + elo_html
            if run.stopping_mode == 'SPRT':
                row_html += (
                    _sb('sb-dim', ' | ')
                    + _sb('sb-label', 'LLR: ')
                    + _sb('sb-value', '%+.2f' % row['llr'])
                )
            row_html += _sb('sb-dim', ' (%dp)' % row['pairs'])
            if row['tag']:
                row_html += ' ' + _sb('sb-value', row['tag'])
            lines.append(row_html)
        return mark_safe('\n'.join(lines))

    # Only tunes get the coloured treatment; anything else is the plain text
    if test.test_mode != 'SPSA':
        return shortStatBlock(test)

    spsa_run = test.spsa_run # Avoid extra database accesses

    lines = [
        _sb('sb-label', 'Tuning ') + _sb('sb-value', '%d' % (spsa_run.parameters.count()))
      + _sb('sb-label', ' Parameters'),

        _sb('sb-value', '%d' % (test.games / (2 * spsa_run.pairs_per)))
      + _sb('sb-dim'  , '/')
      + _sb('sb-value', '%d' % (spsa_run.iterations))
      + _sb('sb-label', ' Iterations'),

        _sb('sb-value', '%d' % (test.games))
      + _sb('sb-dim'  , '/')
      + _sb('sb-value', '%d' % (2 * spsa_run.iterations * spsa_run.pairs_per))
      + _sb('sb-label', ' Games Played'),
    ]

    return mark_safe('\n'.join(lines))

def testResultColour(test):

    if test.passed:
        if test.elolower + test.eloupper < 0: return 'blue'
        return 'green'
    if test.failed:
        if test.wins >= test.losses: return 'yellow'
        return 'red'
    return ''

def sumAttributes(iterable, attribute):
    try: return sum([getattr(f, attribute) for f in iterable])
    except: return 0

def insertCommas(value):
    return '{:,}'.format(int(value))

def prettyName(name):
    if re.search('^[0-9a-fA-F]{40}$', name):
        return name[:16].upper()
    return name

def prettyDevName(test):

    # If engines are different, use the base name + branch
    if test.dev_engine != test.base_engine:
        return '[%s] %s' % (test.base_engine, test.base.name)

    # If testing different Networks, possibly use the Network name
    if test.dev.name == test.base.name and test.dev_netname != '':

        # Nets match as well, so revert back to the branch name
        if test.dev_network == test.base_network:
            return prettyName(test.dev.name)

        # Use the network's name, if we still have it saved
        try: return OpenBench.models.Network.objects.get(sha256=test.dev_network).name
        except: return test.dev_netname # File has since been deleted ?

    return prettyName(test.dev.name)

def testIdToPrettyName(test_id):
    return prettyName(OpenBench.models.Test.objects.get(id=test_id).dev.name)

def testIdToTimeControl(test_id):
    return OpenBench.models.Test.objects.get(id=test_id).dev_time_control

def cpuflagsBlock(machine, N=8):

    reported = []
    flags    = machine.info['cpu_flags']

    general_flags   = ['BMI2', 'POPCNT']
    broad_avx_flags = ['AVX2', 'AVX', 'SSE42', 'SSE41', 'SSSE3']

    for flag in general_flags:
        if flag in flags:
            reported.append(flag)
            break

    for flag in broad_avx_flags:
        if flag in flags:
            reported.append(flag)
            break

    for flag in flags:
        if flag not in general_flags and flag not in broad_avx_flags:
            reported.append(flag)

    return ' '.join(reported)

def compilerBlock(machine):
    string = ''
    for engine, info in machine.info['compilers'].items():
        string += '%-16s %-8s (%s)\n' % (engine, info[0], info[1])
    return string

def removePrefix(value, prefix):
    return value.removeprefix(prefix)

def machine_name(machine_id):
    try:
        machine = OpenBench.models.Machine.objects.get(id=machine_id)
        return machine.info['machine_name']
    except: return 'None'


register = django.template.Library()
register.filter('oneDigitPrecision', oneDigitPrecision)
register.filter('twoDigitPrecision', twoDigitPrecision)
register.filter('gitDiffLink', gitDiffLink)
register.filter('shortStatBlock', shortStatBlock)
register.filter('longStatBlock', longStatBlock)
register.filter('shortStatBlockHTML', shortStatBlockHTML)
register.filter('longStatBlockHTML', longStatBlockHTML)
register.filter('testResultColour', testResultColour)
register.filter('sumAttributes', sumAttributes)
register.filter('insertCommas', insertCommas)
register.filter('prettyName', prettyName)
register.filter('prettyDevName', prettyDevName)
register.filter('testIdToPrettyName', testIdToPrettyName)
register.filter('testIdToTimeControl', testIdToTimeControl)
register.filter('cpuflagsBlock', cpuflagsBlock)
register.filter('compilerBlock', compilerBlock)
register.filter('removePrefix', removePrefix)
register.filter('machine_name', machine_name)

def book_download_link(workload):
    if (book := OpenBench.models.Book.objects.filter(name=workload.book_name).first()):
        return book.source

def network_download_link(workload, branch):

    assert branch in [ 'dev', 'base' ]

    sha    = workload.dev_network if branch == 'dev' else workload.base_network
    engine = workload.dev_engine  if branch == 'dev' else workload.base_engine

    # Network could have been deleted after this workload was finished
    if (network := OpenBench.models.Network.objects.filter(sha256=sha, engine=engine).first()):
        return '/networks/%s/download/%s/' % (engine, sha)

    return '/networks/%s/' % (engine)

def workload_url(workload):

    # Might be a workload id
    if type(workload) == int:
        workload = OpenBench.models.Test.objects.get(id=workload)

    # Differentiate between Tunes, Datagen, Gauntlet, and regular Tests
    mapping = { 'SPSA' : 'tune', 'BAYES' : 'tune', 'DATAGEN' : 'datagen', 'GAUNTLET' : 'gauntlet' }
    return '/%s/%d/' % (mapping.get(workload.test_mode, 'test'), workload.id)

def workload_pretty_name(workload):

    # Might be a workload id
    if type(workload) == int:
        workload = OpenBench.models.Test.objects.get(id=workload)

    # Convert commit sha's to just the first 16 characters
    if re.search('^[0-9a-fA-F]{40}$', workload.dev.name):
        return workload.dev.name[:16].lower()

    return workload.dev.name

def git_diff_text(workload, N=24):

    dev_name = workload.dev.name
    dev_name = dev_name[:N] + '...' if len(dev_name) > N else dev_name

    # Tunes have the same dev and base, so only show the one branch
    if workload.test_mode == 'SPSA' or (workload.test_mode == 'BAYES' and workload.dev_id == workload.base_id):
        return dev_name

    base_name = workload.base.name
    base_name = base_name[:N] + '...' if len(base_name) > N else base_name

    return '%s vs %s' % (dev_name, base_name)


def test_is_smp_odds(test):
    return False

def test_is_smp(test):
    return False

def test_is_time_odds(test):
    return test.dev_time_control != test.base_time_control

def test_is_fischer(test):
    return 'FRC' in test.book_name.upper() or '960' in test.book_name.upper()

register.filter('book_download_link', book_download_link)
register.filter('network_download_link', network_download_link)

register.filter('workload_url', workload_url)
register.filter('workload_pretty_name', workload_pretty_name)

register.filter('git_diff_text', git_diff_text)

register.filter('test_is_smp_odds'  , test_is_smp_odds  )
register.filter('test_is_smp'       , test_is_smp       )
register.filter('test_is_time_odds' , test_is_time_odds )
register.filter('test_is_fischer'   , test_is_fischer   )


@register.filter
def next(iterable, index):
    try: return iterable[int(index) + 1]
    except: return None

@register.filter
def previous(iterable, index):
    try: return iterable[int(index) - 1]
    except: return None
