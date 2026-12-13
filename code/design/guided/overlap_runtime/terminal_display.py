"""Responsive terminal presentation. No model or predictor imports are required."""
from __future__ import annotations

import ast
import contextlib
from collections import deque
from dataclasses import dataclass, field
from itertools import zip_longest
import math
import os
import re
import shutil
import sys
import textwrap
from pathlib import Path
import threading
import time
import unicodedata

ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
SUMMARY_RE = re.compile(r"Summary so far:\s*(\{.*\})")
WINDOW_RE = re.compile(r"Entering window\s+(\d+)/(\d+)")
ATTEMPT_RE = re.compile(r"=== Optimization attempt\s+(\d+)/(\d+)\s+===")
PALETTE = {"blue": "38;5;110", "copper": "38;5;173", "muted": "90",
           "success": "32", "warning": "33", "error": "31", "title": "1"}
DEFAULT_PLOT_METRICS = ("Combined", "SS_avg", "ESM_avg")
ASCII = str.maketrans({"—": "-", "─": "-", "━": "=", "▶": ">", "◀": "<", "●": "*",
                       "░": ".", "█": "#", "✓": "+", "╭": "+", "╮": "+", "╰": "+",
                       "╯": "+", "│": "|", "·": "/", "×": "x"})


def live_capable(stream=None):
    stream = sys.stdout if stream is None else stream
    return bool(stream.isatty() and os.environ.get("TERM", "") not in ("", "dumb"))


def resolve_display_mode(requested, stream=None, size=None):
    if requested == "plain" or not live_capable(stream):
        return "plain"
    width, height = size or shutil.get_terminal_size()
    if width < 60 or height < 16:
        return "plain"
    if requested == "auto":
        return "radar" if width >= 80 and height >= 24 else "tui"
    return requested


def clean(text):
    # Model messages, paths, and user input must not inject terminal commands.
    text = ANSI_RE.sub("", str(text))
    return "".join(c for c in text if not unicodedata.category(c).startswith("C"))


def cells(text):
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in ("W", "F") else 1
               for c in ANSI_RE.sub("", text))


def fit(text, width):
    text = clean(text)
    out, used = [], 0
    for c in text:
        count = cells(c)
        if used + count > width:
            break
        out.append(c)
        used += count
    return "".join(out) + " " * max(0, width - used)


def safe_output(text, stream=None):
    stream = sys.stdout if stream is None else stream
    return text.encode(stream.encoding or "ascii", errors="replace").decode(stream.encoding or "ascii")


def number(value, digits=2):
    try:
        return f"{float(value):.{digits}f}" if math.isfinite(float(value)) else "—"
    except (TypeError, ValueError):
        return "—"


def sequence_score_lines(metrics):
    lines = [f"{'SEQUENCE':<14}{'SS (%)':>10}{'ESM (%)':>10}{'ALIGN (%)':>10}"]
    for slot in (1, 2):
        lines.append(f"{'Sequence ' + str(slot):<14}"
                     f"{number(metrics.get('SS_score' + str(slot))):>10}"
                     f"{number(metrics.get('ESM' + str(slot))):>10}"
                     f"{number(metrics.get('Align' + str(slot))):>10}")
    return lines


def duration(seconds):
    seconds = int(max(0, seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}" if hours else f"{minutes:02}:{seconds:02}"


def _activity_groups(events):
    """Yield newest groups first. A repeating pair is common in verbose logs."""
    end = len(events)
    while end:
        paired = (end >= 4 and events[end-1][1] != events[end-2][1]
                  and events[end-1][1] == events[end-3][1]
                  and events[end-2][1] == events[end-4][1])
        length = 2 if paired else 1
        start = end - length
        block = events[start:end]
        while start >= length and all(
            events[start-length+i][1] == item[1] for i, item in enumerate(block)
        ):
            start -= length
        count = (end - start) // length
        for timestamp, message in reversed(block):
            yield timestamp, message + (f"  ×{count}" if count > 1 else "")
        end = start


def _activity_lines(events, width, room, *, expanded=False):
    """Wrap only the portion of history needed to fill the current viewport."""
    lines = []
    source = reversed(events) if expanded else _activity_groups(list(events))
    for timestamp, message in source:
        lower = message.lower()
        if any(s in lower for s in ("error", "failed", "exception")):
            role = "error"
        elif any(s in lower for s in ("warn", "stall", "escape")):
            role = "warning"
        elif lower.startswith("window ") and " complete" in lower:
            role = "success"
        else:
            role = None
        prefix = f"{timestamp}  "
        available = max(1, width - len(prefix))
        wrapped = []
        while message:
            # Inspect a bounded chunk even if a program prints a huge record.
            part = fit(message[:available + 1], available).rstrip() or message[0]
            if len(part) < len(message) and not message[len(part)].isspace():
                boundary = part.rfind(" ")
                if boundary > len(part) // 2:
                    part = part[:boundary]
            wrapped.append((prefix + part, role))
            message = message[len(part):].lstrip()
            prefix = " " * len(prefix)
        lines.extend(reversed(wrapped))
        if len(lines) >= room:
            break
    return lines


def completion_width(width=None):
    return max(40, min(88, width or shutil.get_terminal_size().columns - 1))


class _CompletionCard:
    """A compact, persistent result using the live dashboard's palette."""
    def __init__(self, title, badge="", width=None, color=None, unicode=None, role="blue"):
        self.width = completion_width(width)
        self.inner = self.width - 4
        self.color = ("NO_COLOR" not in os.environ and
                      (sys.stdout.isatty() if color is None else color))
        if unicode is None:
            try:
                "╭─│█".encode(sys.stdout.encoding or "ascii")
                unicode = True
            except (UnicodeEncodeError, LookupError):
                unicode = False
        self.unicode = unicode
        self.lines = [""]
        title = " " + title + " "
        badge = f" {badge} " if badge else ""
        fill = max(0, self.width - cells(title + badge) - 2)
        self.lines.append(self.paint("╭" + title + "─" * fill + badge + "╮", role))

    def paint(self, text, role=None):
        if not self.unicode:
            text = text.translate(ASCII).translate(str.maketrans({"├": "+", "┤": "+"}))
            text = text.encode("ascii", "replace").decode()
        if self.color and role:
            return f"\x1b[{PALETTE[role]}m{text}\x1b[0m"
        return text

    def add(self, text="", role=None):
        # Wrap by terminal cells so wide characters cannot break the border.
        text = clean(text)
        while True:
            part = fit(text, self.inner).rstrip()
            if cells(text) > self.inner:
                boundary = part.rfind(" ")
                if boundary > len(part) // 2:
                    part = part[:boundary]
            self.lines.append(self.paint("│ ", "muted")
                              + self.paint(fit(part, self.inner), role)
                              + self.paint(" │", "muted"))
            text = text[len(part):].lstrip()
            if not text:
                break

    def section(self, title):
        label = f"─ {title} "
        self.lines.append(self.paint("├" + label
                          + "─" * max(0, self.width - cells(label) - 2) + "┤", "muted"))

    def path(self, label, path, relative_to=None):
        self.section(label)
        for line in path_lines("", path, self.inner, relative_to)[1:]:
            self.add(line.strip(), "blue")

    def render(self):
        return "\n".join([*self.lines, self.paint("╰" + "─" * (self.width - 2) + "╯", "muted")])


def path_lines(label, path, width, relative_to=None):
    path = Path(path)
    base = Path.cwd() if relative_to is None else Path(relative_to)
    try:
        display = path.resolve().relative_to(base.resolve())
    except ValueError:
        display = path
    return [label, *textwrap.wrap(clean(display), width=width,
                                initial_indent="  ", subsequent_indent="  ",
                                break_long_words=True, break_on_hyphens=False)]


def profile_lines(report, width=None, limit=6):
    width = completion_width(width)
    lines = ["Timing highlights", *textwrap.wrap("Nested stages overlap. Times are not additive.", width)]
    bar_width = 8 if width >= 70 else 0
    stage_width = min(32, width - 23 - bar_width - (2 if bar_width else 0))
    lines.append(f"{'Stage':<{stage_width}}{'Calls':>10}{'Seconds':>13}")
    stages = sorted(report.items(), key=lambda item: float(item[1].get("seconds", 0)), reverse=True)
    slowest = max((float(stats.get("seconds", 0)) for _, stats in stages), default=0)
    for stage, stats in stages[:limit]:
        label = clean(stage).replace("_", " ")
        if cells(label) > stage_width:
            label = fit(label, stage_width - 3).rstrip() + "..."
        seconds = float(stats.get("seconds", 0))
        bar = ""
        if bar_width and slowest > 0:
            fill = max(0, min(bar_width, round(bar_width * seconds / slowest)))
            bar = "  " + "█" * fill + "░" * (bar_width - fill)
        lines.append(f"{label:<{stage_width}}{int(stats.get('calls', 0)):>10,}{seconds:>13.2f}{bar}")
    if len(stages) > limit:
        lines.append(f"{len(stages) - limit} more stages in profile.json")
    return lines


def run_completion(output_dir, workbook_count, elapsed, archive=None, report=None,
                   diagnostics=(), width=None, color=None, unicode=None):
    card = _CompletionCard("RUN FINISHED", width=width, color=color, unicode=unicode,
                           role="success" if workbook_count else "warning")
    noun = "workbook" if workbook_count == 1 else "workbooks"
    card.add(f"{workbook_count} {noun} written · elapsed {duration(elapsed)}", "title")
    card.path("Results directory", output_dir)
    if archive:
        card.path("ZIP archive", archive)
    if diagnostics:
        card.section("Diagnostics in results directory")
        for name in diagnostics:
            card.add(name, "muted")
    if report is not None:
        card.section("Timing highlights")
        profile = profile_lines(report, card.inner)
        start = next(i for i, line in enumerate(profile) if line.startswith("Stage"))
        for index, line in enumerate(profile[start:]):
            card.add(line, "muted" if index == 0 else None)
        card.add("Nested stage times overlap.", "muted")
    return card.render()


@dataclass
class TuiState:
    overlap_length: int
    row_display_num: int
    plot_metrics: list[str] = field(default_factory=lambda: list(DEFAULT_PLOT_METRICS))
    display_mode: str = "auto"
    display_style: str = "boxed"
    batch_position: int = 1
    batch_total: int = 1
    attempt: int = 0
    total_attempts: int = 0
    window: int = 0
    total_windows: int = 0
    summaries: list[dict] = field(default_factory=list)
    prev_metrics: dict = field(default_factory=dict)
    best_metrics: dict = field(default_factory=dict)
    best_window: int = 0
    recent_events: deque = field(default_factory=lambda: deque(maxlen=200))
    window_attempt_marks: dict = field(default_factory=dict)
    run_start_ts: float = field(default_factory=time.monotonic)
    last_update: float = field(init=False)
    stage_started: float = field(init=False)
    stage: str = "Starting row"
    completion_times: deque = field(default_factory=lambda: deque(maxlen=7))
    completed: int = 0
    status: str = "RUNNING"
    controls: bool = False
    expanded: bool = False
    history: list | None = None
    offset: int = 0

    def __post_init__(self):
        self.last_update = self.stage_started = self.run_start_ts

    def handle_line(self, line, out=None, *, now=None):
        text = clean(line).strip()
        if not text:
            return
        now = time.monotonic() if now is None else now
        self.last_update = now
        stage = self.stage
        match = ATTEMPT_RE.search(text)
        if match:
            self.attempt, self.total_attempts = map(int, match.groups())
            self.window = 0
            stage = f"Starting attempt {self.attempt}"
        match = WINDOW_RE.search(text)
        if match:
            self.window, self.total_windows = map(int, match.groups())
            stage = f"Processing window {self.window}"
        if text.startswith("Predicting SS:"):
            stage = "Predicting SS"
            if "100%" in text:
                stage = f"Processing window {self.window}" if self.window else "Processing row"
        elif text.startswith("Final metrics this attempt"):
            stage = "Finishing attempt"
        elif text.startswith(("Saving ", "Writing ")):
            stage = "Writing results"
        match = SUMMARY_RE.search(text)
        if match:
            try:
                summary = ast.literal_eval(match.group(1))
                if isinstance(summary, dict):
                    self.prev_metrics = self.summaries[-1] if self.summaries else {}
                    self.summaries.append(summary)
                    if float(summary.get("Combined", -math.inf)) > float(self.best_metrics.get("Combined", -math.inf)):
                        self.best_metrics = summary.copy()
                        self.best_window = self.window
                    self.window_attempt_marks[self.window] = self.attempt
                    position = (max(1, self.attempt) - 1) * self.total_windows + self.window
                    if position > self.completed:
                        self.completion_times.append((position, now))
                        self.completed = position
                    total = self.total_attempts * self.total_windows
                    stage = "Finishing row" if total and self.completed == total else "Between windows"
                    text = f"Window {self.window} complete"
            except (ValueError, TypeError, SyntaxError):
                pass
        if stage != self.stage:
            self.stage, self.stage_started = stage, now
        event = (duration(now - self.run_start_ts), text)
        if text.startswith("Predicting SS:") and self.recent_events and self.recent_events[-1][1].startswith("Predicting SS:"):
            self.recent_events[-1] = event
        else:
            self.recent_events.append(event)
        if out:
            out("\n".join(self.frame()) + "\n")

    def handle_stderr_line(self, line, out=None):
        self.handle_line(line, out)

    def key(self, key):
        if key == "v":
            self.display_mode = "radar" if self.display_mode == "tui" else "tui"
            self.expanded = False
        elif key == "l":
            self.expanded = not self.expanded
        elif key == "up":
            self.expanded = True
            if self.history is None:
                self.history = list(self.recent_events)
            self.offset += 1
            return
        elif key == "down" and self.offset > 1:
            self.offset -= 1
            return
        self.history = None
        self.offset = 0

    def _timing(self, now, total):
        # Exclude startup and the first window. A quiet window should never
        # produce a countdown to zero while work is still outstanding.
        if not total or len(self.completion_times) < 3:
            return "—", "—"
        first, start = self.completion_times[0]
        last, finish = self.completion_times[-1]
        if finish <= start:
            return "—", "—"
        seconds = (finish - start) / (last - first)
        remaining = max(0, total - last)
        age = max(0, now - finish)
        eta = "00:00" if not remaining else "—"
        if remaining and age <= 3 * seconds:
            eta = "~" + duration(max(1, round(remaining * seconds - min(age, seconds))))
        return eta, f"{1 / seconds:.2f}"

    def frame(self, size=None, color=True, unicode=True, *, now=None):
        columns, rows = size or shutil.get_terminal_size()
        width = max(1, columns - 1)  # Avoid terminal auto-wrap in the final column.
        now = time.monotonic() if now is None else now
        elapsed = now - self.run_start_ts
        mode = self.display_mode
        if mode == "auto":
            mode = "radar" if columns >= 80 and rows >= 24 else "tui"
        lines = []
        boxed = self.display_style == "boxed"
        content_width = max(1, width - 4) if boxed else width
        use_color = color and "NO_COLOR" not in os.environ

        def paint(text, role=None):
            if not unicode:
                text = text.translate(ASCII).encode("ascii", "replace").decode()
            if use_color and role:
                return f"\x1b[{PALETTE[role]}m{text}\x1b[0m"
            return text

        def add(text, role=None, right=None):
            if right is None:
                body = paint(fit(text, content_width), role)
            else:
                separator = " │ " if boxed else "   "
                body = (paint(fit(text, 44), role) + paint(separator, "muted")
                        + paint(fit(right[0], content_width - 47), right[1]))
            if boxed:
                body = paint("│ ", "muted") + body + paint(" │", "muted")
            lines.append(body)

        def rule(left, right, top=False):
            start, end = ("╭─", "─╮") if top else ("╰─", "─╯")
            if not boxed:
                start = end = ""
            capacity = max(1, width - cells(start + end + right) - 4)
            left = fit(left, capacity).rstrip()
            padding = width - cells(start + end + left + right) - 4
            middle = "─" * max(0, padding) if boxed else " " * max(0, padding)
            text = f"{start} {left} {middle} {right} {end}"
            lines.append(paint(fit(text, width), "title" if top else "muted"))

        heading = "GUIDED REFINEMENT"
        if self.best_metrics:
            heading += f" · best Combined {number(self.best_metrics.get('Combined'))}"
        rule(heading, f"● {self.status}", top=True)
        row = f"Row {self.row_display_num:02} · {self.overlap_length} nt"
        attempt = f"{self.attempt or '—'}/{self.total_attempts or '—'}"
        window = f"{self.window or '—'}/{self.total_windows or '—'}"
        batch = f" · Batch {self.batch_position}/{self.batch_total}" if self.batch_total > 1 else ""
        position = f"{row} · Attempt {attempt} · Window {window}{batch}"
        if cells(position) > content_width:
            position = f"{row}  Try {attempt}  Win {window}{batch}"
        if self.controls:
            hint = "[L] Back   Up/Down   [End] Live" if self.expanded else "[V] View   [L] Log"
            if self.expanded:
                position = "History" if self.history is not None else "Live log"
            elif columns < 80 or rows < 24:
                hint = "[L] Log"
            if len(position) + len(hint) + 2 <= content_width:
                position = position.ljust(content_width - len(hint)) + hint
            elif len(position) + 4 <= content_width:
                position = position.ljust(content_width - 3) + "[L]"
        add(position)
        total = self.total_attempts * self.total_windows
        ratio = min(1, self.completed / total) if total else None
        percent = f"{ratio:6.1%}" if ratio is not None else "     —"
        eta, rate = self._timing(now, total)
        timing = f" {percent}  Elapsed {duration(elapsed)}  ETA {eta:<6}  {rate:>4} win/s"
        if len(timing) > content_width - 6:
            timing = f" {percent}  {duration(elapsed)}  ETA {eta}  {rate} w/s"
        bar_width = max(1, content_width - len(timing))
        fill = int(bar_width * (ratio or 0))
        add("█" * fill + "░" * (bar_width - fill) + timing, "blue")
        if not self.expanded and mode == "radar" and columns >= 80 and rows >= 24:
            track_width = max(8, content_width - 10)
            for reverse, name, role in [(False, "Forward", "blue"), (True, "Reverse", "copper")]:
                track = ["─"] * track_width
                for window in self.window_attempt_marks:
                    start = int(max(0, window - 1) * 8 / 105 * track_width)
                    end = min(track_width, max(start + 1, int((max(0, window - 1) * 8 + 10) / 105 * track_width)))
                    track[start:end] = ["━"] * (end - start)
                if self.window:
                    start = min(track_width - 1, int((self.window - 1) * 8 / 105 * track_width))
                    end = min(track_width, max(start + 1, int(((self.window - 1) * 8 + 10) / 105 * track_width)))
                    track[start:end] = ["◀" if reverse else "▶"] * (end - start)
                if reverse:
                    track.reverse()
                add(f"{name:<10}" + "".join(track), role)
        if not self.expanded:
            self._tables(add, columns, rows - 1 - len(lines), rows, content_width, unicode)

        frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏" if unicode else "|/-\\"
        spinner = frames[int(elapsed * 5) % len(frames)]
        stage = f"ACTIVITY  {spinner} {self.stage} · {duration(now - self.stage_started)}"
        age = int(max(0, now - self.last_update))
        update = f"Last update {age}s ago" if content_width >= 70 else f"{age}s ago"
        rule(stage, update)
        room = max(0, rows - 1 - len(lines))
        if not self.recent_events and room:
            lines.append(paint(fit("Waiting for the first update", width), "muted"))
        events = self.history if self.history is not None else self.recent_events
        activity = _activity_lines(events, width, room + self.offset, expanded=self.expanded)
        self.offset = min(self.offset, max(0, len(activity) - room))
        for message, role in reversed(activity[self.offset:self.offset + room]):
            lines.append(paint(fit(message, width), role))
        return lines[:max(1, rows - 1)]

    def _tables(self, add, columns, available, rows, content_width, unicode):
        latest = self.summaries[-1] if self.summaries else {}
        scores = list(zip(sequence_score_lines(latest), ("muted", "blue", "copper")))
        side_by_side = columns >= 100
        table_width = content_width - 47 if side_by_side else content_width
        trend_width = max(1, table_width - 37)
        # The activity divider also carries the current stage, at no extra row cost.
        activity_rows = max(6, int((rows - 1) * .45))
        fixed_rows = 2 + (0 if side_by_side else len(scores))
        budget = max(1, available - fixed_rows - activity_rows)
        metrics = self.plot_metrics[:budget]
        hidden = len(self.plot_metrics) - len(metrics)
        note = f" (+{hidden})" if hidden else ""
        trends = [(f"{'METRIC':<14}{'CURRENT':>10}{'CHANGE':>10}   HISTORY{note}", "muted")]
        for metric in metrics:
            current = latest.get(metric)
            old = self.prev_metrics.get(metric)
            delta = "—"
            try:
                if current is not None and old is not None and math.isfinite(float(current) - float(old)):
                    delta = f"{float(current) - float(old):+.2f}"
            except (TypeError, ValueError):
                pass
            values = []
            for summary in reversed(self.summaries):
                try:
                    v = float(summary[metric])
                    if math.isfinite(v):
                        values.append(v)
                        if len(values) == trend_width:
                            break
                except (KeyError, ValueError, TypeError):
                    pass
            values.reverse()
            trend = "awaiting data"
            if values:
                lo, hi = min(values), max(values)
                bins = "▁▂▃▄▅▆▇█" if unicode else "._-=+*#@"
                trend = "".join(bins[3 if hi == lo else min(7, int(7 * (v - lo) / (hi - lo)))] for v in values)
            trends.append((f"{metric:<14}{number(current):>10}{delta:>10}   {trend}",
                           "copper" if metric.startswith("SS") else "blue"))
        if side_by_side:
            for left, right in zip_longest(scores, trends, fillvalue=("", None)):
                add(*left, right=right)
        else:
            for text, role in scores + trends:
                add(text, role)

    def final_summary_box(self, out_path, relative_to=None, width=None, color=None, unicode=None):
        latest = self.summaries[-1] if self.summaries else {}
        role = "success" if self.status == "COMPLETE" and out_path else "warning"
        if self.status == "FAILED":
            role = "error"
        card = _CompletionCard("DESIGN RESULT", self.status, width, color, unicode, role)
        card.add(f"Row {self.row_display_num:02} · {self.overlap_length} nt · Elapsed {duration(time.monotonic() - self.run_start_ts)}", "muted")
        card.add(f"Final Combined {number(latest.get('Combined'))}  ·  Best {number(self.best_metrics.get('Combined'))}", "title")
        card.section("Sequence scores")
        for line, role in zip(sequence_score_lines(latest), ("muted", "blue", "copper")):
            card.add(line, role)
        if out_path:
            card.path("Workbook", out_path, relative_to)
        else:
            card.add("No workbook produced", "warning")
        return card.render()


class _EventStream:
    def __init__(self, session, original):
        self.session, self.original, self.buffer = session, original, ""

    def write(self, text):
        with self.session.lock:
            self.buffer += text
            while "\n" in self.buffer or "\r" in self.buffer:
                parts = re.split(r"[\r\n]", self.buffer, maxsplit=1)
                self.buffer = parts[1]
                self.session.state.handle_line(parts[0])
        return len(text)

    def flush(self):
        with self.session.lock:
            if self.buffer:
                self.session.state.handle_line(self.buffer)
                self.buffer = ""

    def isatty(self):
        return self.original.isatty()

    @property
    def encoding(self):
        return self.original.encoding


class LiveDisplay:
    """Refresh at five frames per second and restore terminal state on every exit."""
    def __init__(self, state):
        self.state = state
        self.output = sys.stdout
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.previous = []
        self.keyboard = None
        self.pending_keys = b""

    def _enable_keys(self):
        # Only read the foreground terminal showing this dashboard. Leave pipes
        # and redirected stdin alone. Keep signal processing (including Ctrl+C).
        try:
            import termios
        except ImportError:
            return
        try:
            if not sys.stdin.isatty() or not self.output.isatty():
                return
            fd = sys.stdin.fileno()
            if os.ttyname(fd) != os.ttyname(self.output.fileno()) or os.tcgetpgrp(fd) != os.getpgrp():
                return
            saved = termios.tcgetattr(fd)
            attrs = termios.tcgetattr(fd)
            attrs[3] &= ~(termios.ICANON | termios.ECHO)
            attrs[6][termios.VMIN] = attrs[6][termios.VTIME] = 0
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
        except (AttributeError, OSError, ValueError, termios.error):
            return
        self.stack.callback(termios.tcsetattr, fd, termios.TCSANOW, saved)
        self.keyboard = fd
        self.state.controls = True

    def _read_keys(self):
        if self.keyboard is None:
            return
        # VMIN and VTIME are both zero, so polling never blocks a refresh.
        try:
            self.pending_keys += os.read(self.keyboard, 128)
        except OSError:
            self.keyboard = None
            self.state.controls = False
            return
        keys = {b"v": "v", b"V": "v", b"l": "l", b"L": "l", b"\x1b[A": "up", b"\x1b[B": "down",
                b"\x1b[F": "end", b"\x1bOF": "end", b"\x1b[4~": "end"}
        while self.pending_keys:
            for sequence, key in keys.items():
                if self.pending_keys.startswith(sequence):
                    self.state.key(key)
                    self.pending_keys = self.pending_keys[len(sequence):]
                    break
            else:
                if any(seq.startswith(self.pending_keys) for seq in keys):
                    return
                self.pending_keys = self.pending_keys[1:]

    def draw(self):
        with self.lock:
            self._read_keys()
            size = shutil.get_terminal_size()
            try:
                "╭━▁▶⠋×".encode(self.output.encoding or "ascii")
                unicode = True
            except (UnicodeEncodeError, LookupError):
                unicode = False
            lines = self.state.frame(size=size, unicode=unicode)
            # Alternate screen isolates the dashboard from startup logs and preserves scrollback.
            pieces = []
            for i in range(min(size.lines - 1, max(len(lines), len(self.previous)))):
                line = lines[i] if i < len(lines) else ""
                if i >= len(self.previous) or self.previous[i] != line:
                    pieces.append(f"\x1b[{i + 1};1H\x1b[2K{line}")
            self.output.write("".join(pieces))
            self.output.flush()
            self.previous = lines

    def refresh(self):
        while not self.stop.wait(0.2):
            self.draw()

    def __enter__(self):
        self.stack = contextlib.ExitStack()
        try:
            self.stack.callback(self._restore_screen)
            self.output.write("\x1b[?1049h\x1b[?25l")
            self.output.flush()
            self._enable_keys()
            self.draw()
            self.stdout = _EventStream(self, sys.stdout)
            self.stderr = _EventStream(self, sys.stderr)
            self.stack.enter_context(contextlib.redirect_stdout(self.stdout))
            self.stack.enter_context(contextlib.redirect_stderr(self.stderr))
            self.thread = threading.Thread(target=self.refresh, daemon=True)
            self.thread.start()
        except BaseException:
            self.stop.set()
            self.stack.close()
            raise
        return self

    def _restore_screen(self):
        self.state.controls = False
        self.output.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        self.output.flush()

    def __exit__(self, exc_type, exc, tb):
        try:
            self.stop.set()
            self.thread.join()
            self.stdout.flush()
            self.stderr.flush()
            self.state.status = "INTERRUPTED" if exc_type and issubclass(exc_type, KeyboardInterrupt) else "FAILED" if exc_type else "COMPLETE"
        finally:
            self.stack.close()
        if exc_type:
            self.output.write(safe_output(self.state.final_summary_box(None) + "\n", self.output))
            self.output.flush()
        return False
