import html
import math
import re

from django.contrib.auth.models import User
from django.test import Client as DjangoClient
from django.test import TestCase

import OpenBench.gauntlet.stats
import OpenBench.stats
from OpenBench.models import (
    Book,
    Engine,
    EngineConfig,
    GauntletEntry,
    GauntletRun,
    Profile,
    Test,
)
from OpenBench.templatetags.mytags import (
    shortStatBlock,
    shortStatBlockHTML,
)


def _strip_html(markup):
    return html.unescape(re.sub(r'<[^>]+>', '', str(markup)))


class StatBlockUITests(TestCase):

    def setUp(self):
        self.user = User.objects.create_user(username='tester', password='secret')
        self.profile = Profile.objects.create(
            user=self.user, approver=True, enabled=True, engine='Lc0'
        )
        self.engine_cfg, _ = EngineConfig.objects.get_or_create(
            name='Lc0',
            defaults={
                'private': False,
                'nps': 10000,
                'source': 'https://github.com/LeelaChessZero/lc0',
                'enabled': True,
                'build_path': 'src',
                'build_compilers': 'g++',
                'build_cpuflags': 'POPCNT',
                'build_systems': 'Linux',
            },
        )
        self.book, _ = Book.objects.get_or_create(
            name='UHO_Lichess_4852_v1.epd',
            defaults={
                'source': 'https://raw.githubusercontent.com/AndyGrant/OpenBench/master/Books/UHO_Lichess_4852_v1.epd',
                'sha': '0' * 64,
                'enabled': True,
            },
        )
        self.eng_dev = Engine.objects.create(
            name='dev-branch',
            source='https://api.github.com/repos/LeelaChessZero/lc0/commits/11111111',
            sha='1' * 40,
            bench=1,
        )
        self.eng_base = Engine.objects.create(
            name='master',
            source='https://api.github.com/repos/LeelaChessZero/lc0/commits/22222222',
            sha='2' * 40,
            bench=1,
        )
        self.client = DjangoClient()
        self.client.login(username='tester', password='secret')

    def _create_test(self, test_mode='SPRT', **overrides):
        defaults = dict(
            author='tester',
            book_name='UHO_Lichess_4852_v1.epd',
            upload_pgns='FALSE',
            dev=self.eng_dev,
            base=self.eng_base,
            dev_repo='https://github.com/LeelaChessZero/lc0',
            base_repo='https://github.com/LeelaChessZero/lc0',
            dev_engine='Lc0',
            base_engine='Lc0',
            dev_options='Threads=1 Hash=16',
            base_options='Threads=1 Hash=16',
            dev_network='',
            base_network='',
            dev_netname='',
            base_netname='',
            dev_time_control='10.0+0.1',
            base_time_control='10.0+0.1',
            workload_size=8,
            priority=0,
            throughput=1000,
            syzygy_wdl='OPTIONAL',
            syzygy_adj='OPTIONAL',
            win_adj='movecount=3 score=400',
            draw_adj='movenumber=40 movecount=8 score=10',
            test_mode=test_mode,
            elolower=0.0,
            eloupper=5.0,
            alpha=0.05,
            beta=0.05,
            lowerllr=-2.94,
            currentllr=0.0,
            upperllr=2.94,
            use_penta=True,
            approved=True,
        )
        defaults.update(overrides)
        return Test.objects.create(**defaults)

    def test_sprt_short_statblock_includes_elo_penta(self):
        test = self._create_test(
            test_mode='SPRT',
            use_penta=True,
            currentllr=1.23,
            games=320,
            wins=125,
            losses=85,
            draws=110,
            LL=10,
            LD=30,
            DD=60,
            DW=45,
            WW=15,
        )
        block = shortStatBlock(test)
        lines = block.split('\n')
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith('LLR: 1.23 (-2.94, 2.94) [0.00, 5.00]'))

        lower, elo, upper = OpenBench.stats.Elo(test.results())
        self.assertTrue(math.isfinite(elo))
        self.assertTrue(math.isfinite(upper - elo))
        expected_elo = 'Elo: %0.2f +- %0.2f (95%%)' % (elo, max(upper - elo, elo - lower))
        self.assertEqual(lines[1], expected_elo)
        self.assertEqual(lines[2], 'Games: 320 W: 125 L: 85 D: 110')
        self.assertEqual(lines[3], 'Ptnml(0-2): 10, 30, 60, 45, 15')
        self.assertEqual(shortStatBlockHTML(test), block)

    def test_sprt_short_statblock_trinomial_and_zero_games(self):
        test_zero = self._create_test(test_mode='SPRT', use_penta=False, use_tri=True)
        lines_zero = shortStatBlock(test_zero).split('\n')
        self.assertEqual(len(lines_zero), 3)
        self.assertEqual(lines_zero[1], 'Elo: 0.00 +- 0.00 (95%)')

        test_tri = self._create_test(
            test_mode='SPRT',
            use_penta=False,
            use_tri=True,
            games=100,
            wins=40,
            losses=25,
            draws=35,
            currentllr=0.55,
        )
        lines_tri = shortStatBlock(test_tri).split('\n')
        self.assertEqual(len(lines_tri), 3)
        lower, elo, upper = OpenBench.stats.Elo(test_tri.results())
        self.assertEqual(
            lines_tri[1],
            'Elo: %0.2f +- %0.2f (95%%)' % (elo, max(upper - elo, elo - lower)),
        )

    def test_gauntlet_sprt_statblocks_multi_arm(self):
        test = self._create_test(test_mode='GAUNTLET', games=560)
        run = GauntletRun.objects.create(
            test=test,
            stopping_mode=GauntletRun.StoppingMode.SPRT,
            elo0=0.0,
            elo1=5.0,
            alpha=0.05,
            beta=0.05,
            max_pairs=1000,
        )

        # Baseline entry (must NOT appear as a candidate arm line)
        GauntletEntry.objects.create(
            gauntlet_run=run,
            index=0,
            name='Baseline-Ref',
            is_baseline=True,
            engine=self.eng_base,
            engine_name='Lc0',
            repo=test.dev_repo,
            time_control='10.0+0.1',
        )

        joint_alpha = [[0] * 5 for _ in range(5)]
        joint_alpha[3][2] = 22
        joint_alpha[2][2] = 10
        joint_alpha[2][3] = 8  # 40 pairs, positive delta

        joint_beta = [[0] * 5 for _ in range(5)]
        joint_beta[4][2] = 25
        joint_beta[3][2] = 25
        joint_beta[2][2] = 10  # 60 pairs, strong positive delta

        joint_gamma = [[0] * 5 for _ in range(5)]
        joint_gamma[1][2] = 20
        joint_gamma[2][3] = 20
        joint_gamma[2][2] = 10  # 50 pairs, negative delta

        long_name = 'Cand-Beta-LongNameBeyond16Chars'
        e1 = GauntletEntry.objects.create(
            gauntlet_run=run, index=1, name='Cand-Alpha', is_baseline=False,
            engine=self.eng_dev, engine_name='Lc0', repo=test.dev_repo,
            time_control='10.0+0.1', status=GauntletEntry.Status.ACTIVE,
            joint_counts=joint_alpha, llr=0.42,
        )
        e2 = GauntletEntry.objects.create(
            gauntlet_run=run, index=2, name=long_name, is_baseline=False,
            engine=self.eng_dev, engine_name='Lc0', repo=test.dev_repo,
            time_control='10.0+0.1', status=GauntletEntry.Status.PASSED,
            joint_counts=joint_beta, llr=2.95,
        )
        e3 = GauntletEntry.objects.create(
            gauntlet_run=run, index=3, name='Cand-Gamma', is_baseline=False,
            engine=self.eng_dev, engine_name='Lc0', repo=test.dev_repo,
            time_control='10.0+0.1', status=GauntletEntry.Status.FAILED,
            joint_counts=joint_gamma, llr=-2.98,
        )
        GauntletEntry.objects.create(
            gauntlet_run=run, index=4, name='Cand-Zero', is_baseline=False,
            engine=self.eng_dev, engine_name='Lc0', repo=test.dev_repo,
            time_control='10.0+0.1', status=GauntletEntry.Status.ACTIVE,
            joint_counts=[[0] * 5 for _ in range(5)], llr=0.0,
        )

        plain = shortStatBlock(test)
        lines = plain.split('\n')
        self.assertEqual(len(lines), 5)
        self.assertEqual(lines[0], 'Gauntlet: 4 cands | SPRT [0.00, 5.00] | 560 Games')
        self.assertNotIn('Baseline-Ref', plain)

        # Verify each arm's stats, LLR, pairs, truncation, and status tag
        st1 = OpenBench.gauntlet.stats.paired_diff_elo_stats(e1.joint_counts)
        self.assertIn('Cand-Alpha', lines[1])
        self.assertIn('%+.2f +- %.2f' % (st1['delta_elo'], st1['delta_ci95']), lines[1])
        self.assertIn('LLR: +0.42', lines[1])
        self.assertIn('(40p)', lines[1])
        self.assertNotIn('[PASS]', lines[1])
        self.assertNotIn('[FAIL]', lines[1])

        st2 = OpenBench.gauntlet.stats.paired_diff_elo_stats(e2.joint_counts)
        self.assertIn(long_name[:16], lines[2])
        self.assertNotIn(long_name, lines[2])
        self.assertIn('%+.2f +- %.2f' % (st2['delta_elo'], st2['delta_ci95']), lines[2])
        self.assertIn('LLR: +2.95', lines[2])
        self.assertIn('(60p)', lines[2])
        self.assertIn('[PASS]', lines[2])

        st3 = OpenBench.gauntlet.stats.paired_diff_elo_stats(e3.joint_counts)
        self.assertIn('Cand-Gamma', lines[3])
        self.assertIn('%+.2f +- %.2f' % (st3['delta_elo'], st3['delta_ci95']), lines[3])
        self.assertIn('LLR: -2.98', lines[3])
        self.assertIn('(50p)', lines[3])
        self.assertIn('[FAIL]', lines[3])

        self.assertIn('Cand-Zero', lines[4])
        self.assertIn('—', lines[4])
        self.assertIn('LLR: +0.00', lines[4])
        self.assertIn('(0p)', lines[4])

        # Verify HTML statblock uses theme classes and matches plain text when stripped
        markup = str(shortStatBlockHTML(test))
        self.assertIn('sb-label', markup)
        self.assertIn('sb-value', markup)
        self.assertIn('sb-dim', markup)
        self.assertEqual(_strip_html(markup), plain)

    def test_gauntlet_fixed_statblocks(self):
        test = self._create_test(test_mode='GAUNTLET', games=320)
        run = GauntletRun.objects.create(
            test=test,
            stopping_mode=GauntletRun.StoppingMode.FIXED,
            max_pairs=500,
        )
        GauntletEntry.objects.create(
            gauntlet_run=run, index=0, name='Base', is_baseline=True,
            engine=self.eng_base, engine_name='Lc0', repo=test.dev_repo,
            time_control='10.0+0.1',
        )
        joint = [[0] * 5 for _ in range(5)]
        joint[3][2] = 15
        joint[2][2] = 25
        GauntletEntry.objects.create(
            gauntlet_run=run, index=1, name='Arm-One', is_baseline=False,
            engine=self.eng_dev, engine_name='Lc0', repo=test.dev_repo,
            time_control='10.0+0.1', status=GauntletEntry.Status.ACTIVE,
            joint_counts=joint,
        )
        GauntletEntry.objects.create(
            gauntlet_run=run, index=2, name='Arm-Two', is_baseline=False,
            engine=self.eng_dev, engine_name='Lc0', repo=test.dev_repo,
            time_control='10.0+0.1', status=GauntletEntry.Status.FINISHED,
            joint_counts=joint,
        )

        plain = shortStatBlock(test)
        lines = plain.split('\n')
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0], 'Gauntlet: 2 cands | Fixed 500p | 320 Games')
        self.assertNotIn('LLR:', plain)
        self.assertIn('Arm-One', lines[1])
        self.assertIn('(40p)', lines[1])
        self.assertIn('Arm-Two', lines[2])
        self.assertIn('(40p)', lines[2])
        self.assertIn('[DONE]', lines[2])

        markup = str(shortStatBlockHTML(test))
        self.assertEqual(_strip_html(markup), plain)

    def test_index_page_renders_sprt_elo_and_gauntlet_arms(self):
        self._create_test(
            test_mode='SPRT',
            use_penta=True,
            games=200,
            wins=80,
            losses=50,
            draws=70,
            LL=5,
            LD=20,
            DD=40,
            DW=25,
            WW=10,
            currentllr=0.88,
        )
        g_test = self._create_test(test_mode='GAUNTLET', games=160)
        run = GauntletRun.objects.create(
            test=g_test,
            stopping_mode=GauntletRun.StoppingMode.SPRT,
            elo0=0.0,
            elo1=5.0,
        )
        GauntletEntry.objects.create(
            gauntlet_run=run, index=0, name='Base', is_baseline=True,
            engine=self.eng_base, engine_name='Lc0', repo=g_test.dev_repo,
            time_control='10.0+0.1',
        )
        joint = [[0] * 5 for _ in range(5)]
        joint[3][2] = 10
        joint[2][2] = 10
        GauntletEntry.objects.create(
            gauntlet_run=run, index=1, name='Index-Arm-1', is_baseline=False,
            engine=self.eng_dev, engine_name='Lc0', repo=g_test.dev_repo,
            time_control='10.0+0.1', status=GauntletEntry.Status.ACTIVE,
            joint_counts=joint, llr=0.31,
        )

        resp = self.client.get('/index/')
        self.assertEqual(resp.status_code, 200)
        body = resp.content.decode('utf-8')
        self.assertIn('Elo:', body)
        self.assertIn('LLR: 0.88', body)
        self.assertIn('Index-Arm-1', body)
        self.assertIn('LLR: +0.31', body)
        self.assertIn('(20p)', body)
