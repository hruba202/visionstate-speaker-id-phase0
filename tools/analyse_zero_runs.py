"""Inspect exact-zero runs in 16 kHz, mono, signed 16-bit PCM WAV files."""
import argparse
import array
from datetime import datetime, timedelta
import json
import itertools
import math
from pathlib import Path
import re
import sys
import wave
from dataclasses import dataclass

RATE = 16_000
BLOCK = 1_600


@dataclass(frozen=True)
class Run:
    start: int
    end: int

    @property
    def samples(self):
        return self.end - self.start


def threshold_samples(ms):
    if not math.isfinite(ms) or ms <= 0:
        raise ValueError("The zero threshold must be positive and finite.")
    return math.ceil(ms * RATE / 1000)


def validate_wav(source):
    if (source.getframerate(), source.getnchannels(), source.getsampwidth(),
            source.getcomptype()) != (RATE, 1, 2, "NONE"):
        raise ValueError("Expected 16 kHz, mono, signed 16-bit PCM WAV.")


class ZeroRuns:
    def __init__(self, threshold, on_start=None, on_end=None):
        self.threshold = threshold
        self.on_start = on_start
        self.on_end = on_end
        self.position = 0
        self.start = None
        self.longest = Run(0, 0)
        self.runs = []

    def feed(self, pcm):
        values = array.array("h", pcm)
        if sys.byteorder != "little":
            values.byteswap()
        for zero, group in itertools.groupby(values, key=lambda value: value == 0):
            count = sum(1 for _ in group)
            if zero:
                if self.start is None:
                    self.start = self.position
                old_length = self.position - self.start
                if old_length < self.threshold <= old_length + count and self.on_start:
                    self.on_start(self.start)
            else:
                self.finish()
            self.position += count

    def finish(self):
        if self.start is None:
            return
        run = Run(self.start, self.position)
        self.start = None
        if run.samples > self.longest.samples:
            self.longest = run
        if run.samples >= self.threshold:
            self.runs.append(run)
            if self.on_end:
                self.on_end(run)


def estimate_offsets(path, log_path, detector):
    metadata = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
    start = datetime.fromisoformat(metadata["start_wall_iso"])
    marks = {"stream_paused": [], "stream_released": []}
    with open(log_path, encoding="utf-8") as log:
        for line in log:
            line = re.sub(r"\x1b\[[0-9;]*m", "", line)
            match = re.search(r"\bms=\d+ (stream_paused|stream_released)\s*$", line)
            if match:
                marks[match[1]].append(datetime.fromisoformat(line.split(maxsplit=1)[0]))
    runs = detector.runs
    if (not runs or any(run.start == 0 or run.end == detector.position for run in runs)
            or any(len(times) != len(runs) for times in marks.values())
            or any(a >= b for a, b in zip(marks["stream_paused"], marks["stream_released"]))):
        print("No unambiguous offset: need complete, matching pause/release pairs.")
        return
    print("Estimated sample time minus log receive time (buffering and network delay included):")
    for index, (run, pause, release) in enumerate(
            zip(runs, marks["stream_paused"], marks["stream_released"]), 1):
        first_zero = start + timedelta(seconds=run.start / RATE)
        first_after = start + timedelta(seconds=run.end / RATE)
        print(f"  Pause {index}: onset {(first_zero - pause).total_seconds() * 1000:+.1f} ms, "
              f"release {(first_after - release).total_seconds() * 1000:+.1f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="+")
    parser.add_argument("--zero-ms", type=float, default=100)
    parser.add_argument("--device-log", help="Estimate offsets for one WAV with its JSON sidecar")
    args = parser.parse_args()
    if args.device_log and len(args.wav) != 1:
        parser.error("--device-log requires one WAV segment.")
    threshold = threshold_samples(args.zero_ms)
    for path in args.wav:
        detector = ZeroRuns(threshold)
        with wave.open(path, "rb") as source:
            validate_wav(source)
            while pcm := source.readframes(BLOCK):
                detector.feed(pcm[:len(pcm) // 2 * 2])
        detector.finish()
        print(f"{path}: {detector.position / RATE:.3f} s, "
              f"longest zero run {detector.longest.samples / RATE * 1000:.3f} ms")
        for run in detector.runs:
            tail = " (reaches EOF)" if run.end == detector.position else ""
            print(f"  {run.start / RATE:.4f} to {run.end / RATE:.4f} s: "
                  f"{run.samples} exact zeros{tail}")
        if args.device_log:
            estimate_offsets(path, args.device_log, detector)


if __name__ == "__main__":
    main()
