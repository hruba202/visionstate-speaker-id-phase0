"""Match complete audio pauses to complete firmware events conservatively."""
from dataclasses import dataclass
from datetime import datetime
import re

EVENT = re.compile(r"\bms=(\d+) (\w+)\b")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
MAX_OFFSET = 1.0
DURATION_TOLERANCE = 0.12
OFFSET_TOLERANCE = 0.25
RATE = 16000


@dataclass(frozen=True)
class LoggedPause:
    start: float
    end: float
    duration: float
    complete: bool


def epoch(text):
    stamp = datetime.fromisoformat(text)
    if stamp.utcoffset() is None:
        raise ValueError("A local timestamp lacks a timezone.")
    return stamp.timestamp()


def logged_pauses(lines):
    pauses = []
    pending = None
    prior = None
    reply = invalid = muted = False
    for line in lines:
        clean = ANSI.sub("", line)
        event = EVENT.search(clean)
        if not event:
            continue
        try:
            wall = epoch(clean.split(maxsplit=1)[0])
        except ValueError:
            continue
        uptime, name = int(event[1]), event[2]
        if prior and (uptime < prior[0] or wall < prior[1]):
            if pending:
                pauses.append(LoggedPause(pending[0], prior[1], 0, False))
            pending, muted = None, False
        prior = uptime, wall
        if name == "mute_on":
            muted = True
        elif name == "mute_off":
            muted = False
        if name == "stream_paused":
            repeated = pending is not None
            if repeated:
                pauses.append(LoggedPause(pending[0], wall, 0, False))
            pending = wall, uptime
            reply, invalid = False, muted or repeated
        elif pending and name == "reply_finished":
            reply = True
        elif pending and name in ("mute_on", "on_error", "turn_timeout"):
            invalid = True
        elif pending and name == "stream_released":
            start, first_uptime = pending
            duration = (uptime - first_uptime) / 1000
            pauses.append(LoggedPause(start, wall, duration, reply and not invalid and duration > 0))
            pending = None
    if pending:
        pauses.append(LoggedPause(pending[0], prior[1], 0, False))
    return pauses


def match_segments(segments, log_groups):
    """Match across all segments sharing a log; require uniqueness on both sides."""
    from collections import Counter

    matches, statuses = {}, {}
    for key, turns in log_groups.items():
        edges = {}
        for segment, (log_key, start, samples, candidates) in segments.items():
            if key != log_key:
                continue
            end = start + samples / RATE
            for number, (a, b, duration, complete) in candidates.items():
                if not complete:
                    continue
                audio_a, audio_b = start + a / RATE, start + b / RATE
                options = []
                possibly_incomplete = False
                for index, turn in enumerate(turns):
                    start_offset, end_offset = audio_a - turn.start, audio_b - turn.end
                    if abs(start_offset) > MAX_OFFSET or not start <= turn.start <= end:
                        continue
                    if not turn.complete:
                        possibly_incomplete = True
                        continue
                    # A reconnect must not claim log events outside its time interval.
                    if not start <= turn.end <= end:
                        continue
                    if (abs(end_offset) <= MAX_OFFSET
                            and abs(start_offset - end_offset) <= OFFSET_TOLERANCE
                            and abs(duration - turn.duration) <= DURATION_TOLERANCE):
                        options.append(index)
                item = segment, number
                if possibly_incomplete:
                    statuses[item] = "possible incomplete firmware turn; review manually"
                edges[item] = options
        popularity = Counter(turn for options in edges.values() for turn in options)
        for item, options in edges.items():
            if len(options) == 1 and popularity[options[0]] == 1 and item not in statuses:
                segment, number = item
                matches.setdefault(segment, set()).add(number)
                statuses[item] = "unique completed firmware match"
            elif options:
                statuses.setdefault(item, "ambiguous firmware match; review manually")
            else:
                statuses.setdefault(item, "no complete firmware match; review manually")
    return matches, statuses
