#!/usr/bin/env python3
"""Preview the real dashboard with synthetic scores and no model inference."""
import argparse
from html import escape
from pathlib import Path
import re
import sys
import time
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code/design/guided'))
from overlap_runtime.terminal_display import (
    LiveDisplay, TuiState, cells, completion_width, resolve_display_mode, run_completion,
)


def event(state, window, start=None):
    def emit(message, offset):
        state.handle_line(message, now=None if start is None else start + offset)

    emit(f'Entering window {window}/13', 0)
    for _ in range(4):
        emit('Processing batch', 1)
    emit('Predicting SS: 100% | 208/208', 3)
    emit('Summary so far: ' + repr({
        'Combined': 49 + window * 1.21, 'SS_avg': 65 + window * .55,
        'ESM_avg': 40 + window * 1.37,
        'SS_score1': 63 + window * .5, 'SS_score2': 67 + window * .6,
        'ESM1': 38 + window * 1.32, 'ESM2': 42 + window * 1.42,
        'Align1': 34 + window * .25, 'Align2': 36 + window * .3}), 4)


def write_svg(path, frame, columns):
    """Place visible glyphs on a terminal grid, independent of SVG whitespace."""
    elements = []
    definitions = []
    shades = set()
    cell_width, line_height, margin = 10, 24, 24
    blocks = "█░▁▂▃▄▅▆▇"
    ansi = re.compile(r'\x1b\[([0-9;]*)m')
    colors = {'38;5;110': '#87afd7', '38;5;173': '#d7875f', '90': '#96a1af', '1': '#edf2f7', '0': '#dce3eb',
              '32': '#86c8a7', '33': '#f7be69', '31': '#ff8d88'}
    for row, line in enumerate(frame):
        top = margin + row * line_height
        definitions.append(f'<clipPath id="row-{row}"><rect x="{margin}" y="{top}" width="{columns * cell_width}" height="{line_height}"/></clipPath>')
        elements.append(f'<g data-row="{row}" clip-path="url(#row-{row})">')
        color = '#dce3eb'
        column = 0
        parts = ansi.split(line)
        for i, part in enumerate(parts):
            if i % 2:
                color = colors.get(part, '#dce3eb')
            elif part:
                # Whitespace advances the grid without depending on xml:space,
                # CSS inheritance, or the viewer's font metrics.
                for match in re.finditer(r'\s+|[█░▁▂▃▄▅▆▇]+|[^\s█░▁▂▃▄▅▆▇]+', part):
                    text = match.group()
                    if text[0] in blocks:
                        for offset, char in enumerate(text):
                            x = margin + (column + offset) * cell_width
                            # Block glyphs often come from a fallback font with
                            # oversized ascent. Draw their ink inside the cell.
                            height = 20 if char in "█░" else ("▁▂▃▄▅▆▇".index(char) + 1) * 2.5
                            fill = color
                            if char == "░":
                                pattern = "shade-" + color.lstrip("#")
                                if pattern not in shades:
                                    definitions.append(f'<pattern id="{pattern}" width="4" height="4" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".6" fill="{color}"/></pattern>')
                                    shades.add(pattern)
                                fill = f"url(#{pattern})"
                            elements.append(f'<rect data-char="{char}" data-column="{column + offset}" x="{x}" y="{top + 22 - height}" width="{cell_width}" height="{height}" fill="{fill}"/>')
                    elif not text.isspace():
                        positions = []
                        cursor = column
                        previous = column
                        for char in text:
                            origin = previous if unicodedata.combining(char) else cursor
                            positions.append(str(margin + origin * cell_width))
                            if cells(char):
                                previous = cursor
                            cursor += cells(char)
                        elements.append(f'<text x="{" ".join(positions)}" y="{margin + 17 + row * line_height}" fill="{color}">{escape(text)}</text>')
                    column += cells(text)
        elements.append('</g>')
    width = columns * cell_width + margin * 2
    height = len(frame) * line_height + margin * 2
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="Guided refinement terminal preview with synthetic values" data-columns="{columns}" data-rows="{len(frame)}"><defs>' + ''.join(definitions) + f'</defs><rect width="{width}" height="{height}" rx="14" fill="#141c26"/><g font-family="DejaVu Sans Mono,monospace" font-size="16" style="font-variant-ligatures:none;white-space:pre">' + ''.join(elements) + '</g></svg>\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--finished', action='store_true', help='Print a synthetic completion summary')
    parser.add_argument('--plain', action='store_true', help='Print a static 80-column preview')
    parser.add_argument('--wide', action='store_true', help='Show a static 112-column preview')
    parser.add_argument('--columns', type=int, help='Terminal columns for a static preview (at least 60)')
    parser.add_argument('--rows', type=int, default=24, help='Terminal rows for a static dashboard (default: 24)')
    parser.add_argument('--svg', type=Path, help='Save the static preview as SVG')
    args = parser.parse_args()
    if args.columns is not None and args.columns < 60:
        parser.error('--columns must be at least 60')
    if args.rows < 16:
        parser.error('--rows must be at least 16')
    state = TuiState(311, 1)
    state.handle_line('=== Optimization attempt 1/6 ===', now=state.run_start_ts)
    if args.finished:
        state.run_start_ts = time.monotonic() - 71
        for window in range(1, 14):
            event(state, window)
        state.status = 'COMPLETE'
        columns = args.columns or (112 if args.wide else 80)
        color = True if args.svg else None
        row = state.final_summary_box(Path.cwd() / 'results/preview/len_311/result.xlsx',
                                     relative_to=Path.cwd() / 'results/preview',
                                     color=color, width=columns - 1)
        report = {'overlap_model_forward': {'calls': 1334, 'seconds': 42.12},
                  'esm_inference': {'calls': 602, 'seconds': 13.13},
                  'candidate_validation': {'calls': 3472, 'seconds': .24}}
        run = run_completion(Path.cwd() / 'results/preview', 1, 74,
                             archive=Path.cwd() / 'results/preview.zip',
                             report=report, diagnostics=['profile.json', 'constrained_decode_stats.json'],
                             color=color, width=columns - 1)
        frame = ['Synthetic completion preview · no inference'] + (row + '\n' + run).splitlines()
        if args.svg:
            write_svg(args.svg, frame, completion_width(columns - 1))
        else:
            print('\n'.join(frame))
        return
    if args.plain or args.wide or args.columns or args.svg or resolve_display_mode('auto') == 'plain':
        state.batch_total = 12
        state.controls = bool(args.svg)
        start = state.run_start_ts
        for window in range(1, 9):
            event(state, window, start + 4 * (window - 1))
        state.handle_line('Entering window 9/13', now=start + 32)
        state.handle_line('Synthetic preview · no model inference', now=start + 33)
        columns = args.columns or (112 if args.wide else 80)
        frame = state.frame((columns, args.rows), color=bool(args.svg), now=start + 35)
        if args.svg:
            write_svg(args.svg, frame, columns)
        else:
            print('\n'.join(frame))
        return
    with LiveDisplay(state):
        for window in range(1, 14):
            event(state, window)
            time.sleep(.35)
    print(state.final_summary_box(None))


if __name__ == '__main__':
    main()
