"""Check exported previews against terminal cell positions, including whitespace."""
from pathlib import Path
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from preview_cli import TuiState, event, write_svg
from overlap_runtime.terminal_display import cells, run_completion


class PreviewSvgTests(unittest.TestCase):
    def test_svg_preserves_terminal_columns_and_color_boundaries(self):
        state = TuiState(311, 1, run_start_ts=0)
        state.handle_line('=== Optimization attempt 1/6 ===', now=0)
        for window in range(1, 4):
            event(state, window, window * 4)
        state.status = 'COMPLETE'
        frames = [state.frame((112, 24), color=False, now=20),
                  state.final_summary_box('/tmp/result.xlsx', width=88, color=False).splitlines(),
                  run_completion('/tmp/results', 1, 74, width=88, color=False).splitlines()]
        frames.append(['\x1b[32mLeft\x1b[0m' + ' ' * 24 + '\x1b[33mRight\x1b[0m', 'A   漢 e\u0301  Z'])
        for frame in frames:
            with self.subTest(first_line=frame[0]), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'preview.svg'
                write_svg(path, frame, 112)
                root = ET.parse(path).getroot()
                nodes = root.findall('.//{http://www.w3.org/2000/svg}text')
                self.assertTrue(all(node.text and not re.search(r'\s', node.text) for node in nodes))
                for row, source in enumerate(frame):
                    plain = re.sub(r'\x1b\[[0-9;]*m', '', source)
                    y = 24 + 17 + row * 24
                    exported = {}
                    for node in nodes:
                        if int(node.attrib['y']) != y:
                            continue
                        positions = list(map(int, node.attrib['x'].split()))
                        self.assertEqual(len(positions), len(node.text))
                        for x, char in zip(positions, node.text):
                            exported.setdefault(x, '')
                            exported[x] += char
                    group = root.find(f'.//{{http://www.w3.org/2000/svg}}g[@data-row="{row}"]')
                    self.assertEqual(group.attrib['clip-path'], f'url(#row-{row})')
                    for block in group.findall('{http://www.w3.org/2000/svg}rect'):
                        exported[int(block.attrib['x'])] = block.attrib['data-char']
                        top = float(block.attrib['y'])
                        bottom = top + float(block.attrib['height'])
                        self.assertGreaterEqual(top, 24 + row * 24 + 2)
                        self.assertLessEqual(bottom, 24 + row * 24 + 22)
                    self.assertFalse(any(char in "█░▁▂▃▄▅▆▇" for node in nodes for char in node.text))
                    # Compare every nonblank terminal cell to the exporter,
                    # including borders, table padding, and ANSI boundaries.
                    expected = {}
                    prefix = ''
                    previous = 0
                    for char in plain:
                        span = cells(char)
                        column = cells(prefix) if span else previous
                        if not char.isspace():
                            x = 24 + column * 10
                            expected[x] = expected.get(x, '') + char
                        if span:
                            previous = column
                        prefix += char
                    self.assertEqual(exported, expected)
                self.assertEqual(int(root.attrib['height']), len(frame) * 24 + 48)


if __name__ == '__main__':
    unittest.main()
