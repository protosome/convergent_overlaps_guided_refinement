"""Presentation contracts, runnable without checkpoints or model dependencies."""
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code/design/guided'))
from overlap_runtime.terminal_display import LiveDisplay, TuiState, cells, resolve_display_mode, run_completion


class Terminal(io.StringIO):
    def isatty(self):
        return True


class DisplayTests(unittest.TestCase):
    def state(self):
        state = TuiState(311, 1, ['Combined', 'SS_avg', 'ESM_avg'])
        state.handle_line('=== Optimization attempt 1/6 ===')
        state.handle_line('Entering window 2/13')
        state.handle_line("Summary so far: {'Combined': 61.2, 'SS_avg': 72.0}")
        state.handle_line("Summary so far: {'Combined': 62.4, 'SS_avg': 73.0}")
        return state

    @patch.dict(os.environ, {'TERM': 'xterm-256color'})
    def test_mode_selection(self):
        for size, expected in [((80, 24), 'radar'), ((60, 16), 'tui'), ((59, 16), 'plain')]:
            self.assertEqual(resolve_display_mode('auto', Terminal(), size), expected)
        for mode in ('auto', 'tui', 'radar', 'plain'):
            self.assertEqual(resolve_display_mode(mode, io.StringIO(), (100, 30)), 'plain')
        self.assertEqual(resolve_display_mode('plain', Terminal(), (100, 30)), 'plain')
        with patch.dict(os.environ, {'TERM': 'dumb'}):
            self.assertEqual(resolve_display_mode('radar', Terminal(), (100, 30)), 'plain')

    def test_layout_and_resize(self):
        state = self.state()
        state.handle_line('warning ' + '長いパス' * 100)
        for mode in ('auto', 'tui', 'radar'):
            state.display_mode = mode
            for size in ((60, 16), (80, 24), (100, 30), (140, 40)):
                lines = state.frame(size, color=False)
                self.assertLess(len(lines), size[1])
                self.assertTrue(all(cells(line) < size[0] for line in lines))
                self.assertIn('Combined', '\n'.join(lines))
        lines = state.frame((80, 24), color=False)
        for name in ('Forward', 'Reverse'):
            track = next(line for line in lines if line.strip('│ ').startswith(name))
            self.assertEqual(cells(track), 79)
            self.assertTrue(track.startswith('│ '))
            self.assertTrue(track.endswith(' │'))
        divider = next(i for i, line in enumerate(lines) if 'ACTIVITY' in line)
        self.assertTrue(lines[0].startswith('╭─'))
        self.assertTrue(lines[0].endswith('─╮'))
        self.assertTrue(lines[divider].startswith('╰─'))
        self.assertTrue(lines[divider].endswith('╯'))
        for line in lines[1:divider]:
            self.assertTrue(line.startswith('│ '))
            self.assertTrue(line.endswith(' │'))
        state.display_style = 'plain'
        unboxed = '\n'.join(state.frame((80, 24), color=False))
        self.assertNotIn('│', unboxed)
        self.assertNotIn('╭', unboxed)

    def test_metrics_and_empty_state(self):
        state = self.state()
        rendered = '\n'.join(state.frame((80, 24), color=False))
        self.assertIn('+1.20', rendered)
        self.assertIn('62.40', rendered)
        self.assertNotIn('nan', rendered)
        self.assertEqual(state.best_metrics['Combined'], 62.4)
        empty = TuiState(310, 1, ['Combined'])
        self.assertIn('awaiting data', '\n'.join(empty.frame((80, 24), color=False)))
        self.assertIn('Final Combined —', empty.final_summary_box(None))

    def test_both_sequence_scores_are_always_visible(self):
        state = self.state()
        state.handle_line("Summary so far: {'SS_score1': 71.23, 'SS_score2': 82.34, 'ESM1': 53.45, 'ESM2': 64.56, 'Align1': 35.67, 'Align2': 46.78}")
        # The sequence table must survive even when optional trends cannot fit.
        state.plot_metrics = ['Combined', 'ESM_avg', 'ESM1', 'ESM2', 'SS_avg', 'Align1', 'Align2', 'Sub1', 'Sub2']
        expected = {'Sequence 1': ('71.23', '53.45', '35.67'),
                    'Sequence 2': ('82.34', '64.56', '46.78')}
        outputs = [state.final_summary_box(None)]
        for mode in ('auto', 'tui', 'radar'):
            state.display_mode = mode
            for size in ((60, 16), (80, 24), (100, 30), (140, 40)):
                outputs.append('\n'.join(state.frame(size, color=False)))
        for output in outputs:
            self.assertIn('SS (%)', output)
            self.assertIn('ESM (%)', output)
            self.assertIn('ALIGN (%)', output)
            for label, values in expected.items():
                row = next(line for line in output.splitlines() if line.strip('│ ').startswith(label))
                for value in values:
                    self.assertIn(value, row)
        empty = TuiState(310, 1, ['Combined'])
        for line in empty.frame((60, 16), color=False):
            if line.strip('│ ').startswith(('Sequence 1', 'Sequence 2')):
                self.assertEqual(line.count('—'), 3)

    def test_color_ascii_and_control_characters(self):
        state = self.state()
        state.handle_line('warning \x1b[2Jhidden\x07')
        with patch.dict(os.environ, {'NO_COLOR': ''}):
            frame = '\n'.join(state.frame((80, 24)))
            self.assertNotIn('\x1b', frame)
        '\n'.join(state.frame((80, 24), unicode=False)).encode('ascii')
        self.assertNotIn('\x07', state.final_summary_box('file\x07.csv'))

    def test_activity_grows_with_terminal_and_wraps_messages(self):
        state = self.state()
        for i in range(40):
            state.handle_line(f'Progress event {i:02}')
        for size, minimum in [((60, 16), 6), ((80, 24), 10), ((100, 30), 16), ((140, 40), 26)]:
            lines = state.frame(size, color=False)
            divider = next(i for i, line in enumerate(lines) if 'ACTIVITY' in line)
            activity = lines[divider + 1:]
            self.assertGreaterEqual(len(activity), minimum)
            self.assertIn('Progress event 39', activity[-1])
        # Each part of a long message remains readable on its continuation rows.
        state.recent_events.clear()
        message = 'A candidate is being evaluated against both protein targets. ' * 3
        state.handle_line(message)
        lines = state.frame((80, 24), color=False)
        divider = next(i for i, line in enumerate(lines) if 'ACTIVITY' in line)
        activity = lines[divider + 1:]
        reconstructed = ' '.join(line[7:].strip() for line in activity)
        self.assertEqual(reconstructed, message.strip())

    def test_secondary_structure_progress_updates_one_activity_line(self):
        state = self.state()
        before = len(state.recent_events)
        for percent in (0, 10, 50, 100):
            state.handle_stderr_line(f'Predicting SS: {percent}% | {percent}/100')
        self.assertEqual(len(state.recent_events), before + 1)
        self.assertIn('Predicting SS: 100%', state.recent_events[-1][1])
        state.handle_line('ESM scoring started')
        self.assertIn('ESM scoring started', state.recent_events[-1][1])

    def test_default_trends_reflow_and_respect_manual_selection(self):
        state = TuiState(311, 7, batch_position=2, batch_total=12)
        wide = state.frame((100, 24), color=False)
        narrow = state.frame((99, 24), color=False)
        self.assertIn("Row 07", wide[1])
        self.assertIn("Batch 2/12", wide[1])
        self.assertTrue(any("SEQUENCE" in line and "METRIC" in line for line in wide))
        self.assertFalse(any("SEQUENCE" in line and "METRIC" in line for line in narrow))
        for lines in (wide, narrow):
            for name in ("Combined", "SS_avg", "ESM_avg"):
                self.assertIn(name, "\n".join(lines))
        state.plot_metrics = ["Align1"]
        manual = "\n".join(state.frame((100, 24), color=False))
        self.assertIn("Align1", manual)
        self.assertNotIn("SS_avg", manual)

    def test_row_estimate_ignores_warmup_and_expires_during_quiet_period(self):
        state = TuiState(311, 1, run_start_ts=0)
        state.handle_line("=== Optimization attempt 1/2 ===", now=0)
        for window, now in enumerate((90, 94, 98), 1):
            state.handle_line(f"Entering window {window}/10", now=now - 3)
            state.handle_line("Summary so far: {'Combined': 60}", now=now)
            if window < 3:
                self.assertNotIn("ETA ~", state.frame((80, 24), now=now)[2])
        state.handle_line("Entering window 4/10", now=98)
        state.handle_line("Predicting SS: 30%", now=99)
        state.handle_line("Predicting SS: 65%", now=100)
        frame = "\n".join(state.frame((80, 24), color=False, now=101))
        self.assertIn("ETA ~01:05", frame)
        self.assertIn("0.25 win/s", frame)
        self.assertIn("Predicting SS · 00:02", frame)
        self.assertIn("Last update 1s ago", frame)
        quiet = "\n".join(state.frame((80, 24), color=False, now=120))
        self.assertIn("Last update 20s ago", quiet)
        self.assertIn("ETA —", quiet)

    def test_repeats_are_reversible_and_history_stays_put(self):
        state = TuiState(311, 1, controls=True)
        for i in range(30):
            state.handle_line(f"Event {i}")
        for _ in range(3):
            state.handle_line("First message")
            state.handle_line("Second message")
        for _ in range(4):
            state.handle_line("Repeated")
        state.handle_line("[WARN] Check output")
        def frame():
            return "\n".join(state.frame((112, 24), color=False))
        folded = frame()
        self.assertIn("First message  ×3", folded)
        self.assertIn("Second message  ×3", folded)
        self.assertIn("Repeated  ×4", folded)
        self.assertIn("[WARN] Check output", folded)
        state.key("l")
        self.assertEqual(frame().count("Repeated"), 4)
        state.key("up")
        state.handle_line("New event")
        self.assertNotIn("New event", frame())
        state.key("end")
        self.assertIn("New event", frame())
        state.key("l")
        self.assertIn("Forward", frame())
        state.key("v")
        self.assertNotIn("Forward", frame())

    def test_completion_wraps_paths_and_limits_profile(self):
        report = {f'stage_{i}': {'calls': i + 1, 'seconds': i + .123456789} for i in range(12)}
        output = run_completion('/tmp/' + 'long_directory/' * 12, 2, 74,
                                archive='/tmp/' + 'long_archive_' * 12 + '.zip',
                                report=report, diagnostics=['profile.json'], width=60)
        self.assertTrue(all(cells(line) <= 60 for line in output.splitlines()))
        self.assertIn('2 workbooks written', output)
        self.assertIn('01:14', output)
        self.assertIn('stage 11', output)
        self.assertNotIn('stage 0 ', output)
        self.assertIn('6 more stages in profile.json', output)
        self.assertNotIn('0.123456789', output)
        self.assertNotIn('[PROFILE]', output)
        state = self.state()
        summary = state.final_summary_box('/tmp/' + 'long_name/' * 12 + 'result.xlsx', width=60)
        self.assertTrue(all(cells(line) <= 60 for line in summary.splitlines()))
        self.assertIn('result.xlsx', summary)

    def test_completion_cards_keep_borders_with_color_and_ascii(self):
        state = self.state()
        state.status = 'COMPLETE'
        for width in (40, 60, 88):
            with patch.dict(os.environ, {}, clear=True):
                result = state.final_summary_box('/tmp/result.xlsx', width=width, color=True)
                self.assertIn('\x1b[32m', result)
                self.assertIn('\x1b[38;5;110m', result)
                self.assertIn('\x1b[38;5;173m', result)
                for line in result.splitlines():
                    if line:
                        self.assertEqual(cells(line), width)
            ascii_result = state.final_summary_box(None, width=width, color=False, unicode=False)
            ascii_result.encode('ascii')
            self.assertNotIn('\x1b', ascii_result)
            with patch.dict(os.environ, {'NO_COLOR': ''}):
                self.assertNotIn('\x1b', state.final_summary_box(None, width=width, color=True))

    def test_session_restores_streams_and_cursor_on_all_exits(self):
        for failure, status in [(None, 'COMPLETE'), (RuntimeError, 'FAILED'), (KeyboardInterrupt, 'INTERRUPTED')]:
            output = Terminal()
            original_error = sys.stderr
            with patch('sys.stdout', output):
                state = self.state()
                try:
                    with LiveDisplay(state):
                        print('a direct optimizer message')
                        sys.stderr.write('warning from predictor\r')
                        if failure:
                            raise failure()
                except (RuntimeError, KeyboardInterrupt):
                    pass
                self.assertIs(sys.stdout, output)
                self.assertIs(sys.stderr, original_error)
                self.assertEqual(state.status, status)
            self.assertIn('\x1b[?25h\x1b[?1049l', output.getvalue())
            self.assertTrue(any('direct optimizer' in text for _, text in state.recent_events))
            self.assertTrue(any('warning from predictor' in text for _, text in state.recent_events))


if __name__ == '__main__':
    unittest.main()
