"""Exercise CLI completion and exported diagnostics with a synthetic runtime."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code/design/guided'))
import run_overlap_cli_modular as cli


class CompletionIntegrationTests(unittest.TestCase):
    def test_profile_is_saved_and_archived_without_json_dump(self):
        for profiled, live in ((False, False), (True, False), (True, True)):
            with self.subTest(profiled=profiled, live=live), tempfile.TemporaryDirectory() as directory:
                report = {'overlap_model_forward': {'calls': 1334.0, 'seconds': 42.123456789}}
                runtime = {
                    '_runtime_state': SimpleNamespace(model_checkpoints={}),
                    'device': 'cpu', 'REPAIR_INTERNAL_STOPS': False,
                    'CONSTRAINED_DECODE_STATS': {'calls': 2},
                    'reset_profile_stats': lambda: None,
                    'profile_report': lambda: report,
                    'load_pairs_table': lambda _: cli.pd.DataFrame([{'aa_seq_1': 'MAAA', 'aa_seq_2': 'MCCC'}]),
                }
                def optimize(*args, **kwargs):
                    path = Path(runtime['CURRENT_OUTPUT_DIR']) / 'result.xlsx'
                    print("Summary so far: {'Combined': 75.95, 'SS_score1': 87.25, 'SS_score2': 89.69, 'ESM1': 83.11, 'ESM2': 86.25, 'Align1': 36.12, 'Align2': 39.45}")
                    path.write_bytes(b'synthetic workbook')
                    return str(path)
                runtime['optimize_pair_and_save'] = optimize
                argv = ['cli', '--working-dir', directory, '--excel-path',
                        str(Path(__file__).resolve().parents[1] / 'examples/pairs.csv'),
                        '--no-require-esm', '--no-auto-setup', '--display-mode', 'auto' if live else 'plain']
                if profiled:
                    argv.append('--profile')
                class Terminal(io.StringIO):
                    def isatty(self):
                        return True
                output = Terminal() if live else io.StringIO()
                with contextlib.ExitStack() as stack:
                    stack.enter_context(patch.object(sys, 'argv', argv))
                    stack.enter_context(patch.dict(os.environ, {'TERM': 'xterm-256color'}))
                    stack.enter_context(contextlib.redirect_stdout(output))
                    for name, value in [('_check_dependencies', ([], [])), ('_missing_weight_files', []),
                                        ('create_runtime', runtime), ('_remap_model_paths', None),
                                        ('_validate_s4pred_runtime', None), ('_configure_and_validate_esm', None)]:
                        stack.enter_context(patch.object(cli, name, return_value=value))
                    self.assertEqual(cli.main(), 0)
                result = next(Path(directory).glob('convergent_overlap_run_*'))
                archive = next(Path(directory).glob('*.zip'))
                self.assertEqual((result / 'profile.json').exists(), profiled)
                if profiled:
                    self.assertEqual(json.loads((result / 'profile.json').read_text()), report)
                    with zipfile.ZipFile(archive) as contents:
                        self.assertIn('profile.json', contents.namelist())
                text = output.getvalue()
                self.assertIn('RUN FINISHED', text)
                self.assertIn('1 workbook written', text)
                self.assertIn('ZIP archive', text)
                self.assertNotIn('[PROFILE]', text)
                self.assertNotIn('42.123456789', text)
                self.assertEqual('Timing highlights' in text, profiled)
                self.assertEqual('Checking dependencies and files' in text, live)
                self.assertEqual('Input ready' in text, live)
                if live:
                    self.assertNotIn('[OK] Wrote:', text)
                    self.assertIn('Sequence 1', text)
                    self.assertIn('89.69', text)
                    self.assertIn('39.45', text)
                    self.assertIn('Workbook', text)
                    self.assertIn('len_310/result.xlsx', text)


if __name__ == '__main__':
    unittest.main()
