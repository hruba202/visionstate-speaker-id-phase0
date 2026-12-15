"""Benchmark WeSpeaker and correlate firmware, WAV and Assist pipeline timings."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
from time import perf_counter

import numpy as np

from eval_speakers import read_audio, read_csv, speech_mask, write_csv
from wespeaker_reference import RATE, WeSpeaker

FIELDS = (
    "file", "run_id", "ww_mode", "wake_to_pause_ms", "pause_to_command_ms",
    "vad_end_to_stt_end_ms", "reply_to_release_ms", "pause_audio_minus_log_ms",
    "release_audio_minus_log_ms", "wake_end_to_pause_ms",
    "last_audible_activity_to_pause_ms", "command_begins_before_pause",
    "assist_wake_to_stt_ms", "assist_stt_to_end_ms", "assist_stt_end_to_intent_ms",
    "embedding_ms", "publish_ms", "name_ready_minus_intent_ms", "follow_up", "notes",
)


def cpu_model():
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def benchmark(model_path, wav_path):
    model = WeSpeaker(model_path)
    audio = read_audio(wav_path)
    if len(audio) < 3 * RATE:
        raise ValueError("The benchmark WAV needs at least 3 seconds of PCM.")
    result = {"cpu": cpu_model(), "model": model.metadata(), "threads": 1, "runs": 100, "durations": {}}
    for length in (1, 2, 3):
        pcm = audio[:length * RATE]
        model.embed(model.features(pcm))
        first_times, second_times, totals = [], [], []
        for _ in range(100):
            start = perf_counter()
            feats = model.features(pcm)
            midpoint = perf_counter()
            model.embed(feats)
            end = perf_counter()
            first_times.append((midpoint - start) * 1000)
            second_times.append((end - midpoint) * 1000)
            totals.append((end - start) * 1000)
        result["durations"][str(length)] = {
            "features_ms": median(first_times), "onnx_ms": median(second_times), "total_ms": median(totals)
        }
    return result


def timestamp(text):
    value = datetime.fromisoformat(text)
    if value.tzinfo is None:
        raise ValueError("Expected an ISO timestamp with timezone.")
    return value


def load_turns(path):
    if not path:
        return []
    turns = []
    timeline = {}
    pause = None
    pattern = re.compile(r"\bms=(\d+) (\w+)")
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            mark = pattern.search(line)
            if not mark:
                continue
            uptime, event = int(mark[1]), mark[2]
            received = timestamp(line.split(maxsplit=1)[0])
            event = "wake" if event in ("wake_word_detected", "ha_wake_word_detected") else event
            if event == "stream_paused":
                pause = uptime
            timeline[event] = (uptime, received)
            if event == "stream_released" and pause is not None:
                turns.append(timeline)
                timeline = {}
                pause = None
    return turns


def elapsed(turn, first, second):
    if first in turn and second in turn and turn[second][0] >= turn[first][0]:
        return turn[second][0] - turn[first][0]
    return None


def number(row, field):
    return float(row[field]) if row.get(field) else None


def assist_delta(row, start, end):
    return ((timestamp(row[end]) - timestamp(row[start])).total_seconds() * 1000
            if row.get(start) and row.get(end) else None)


def measure(path):
    output = []
    recordings = {}
    for row in read_csv(path):
        wav = (path.parent / row["file"]).resolve()
        run_id = int(row["run_id"])
        if wav not in recordings:
            zeros = read_csv(wav.with_suffix(".zeros.csv"))
            audio = read_audio(wav)
            log = (path.parent / row["device_log"]).resolve() if row.get("device_log") else None
            recordings[wav] = (audio, zeros, load_turns(log), log)
        audio, zeros, turns, expected_log = recordings[wav]
        log = (path.parent / row["device_log"]).resolve() if row.get("device_log") else None
        if log != expected_log:
            raise ValueError("Use the same device log for all rows of a recording.")
        if not 1 <= run_id <= len(zeros) or int(zeros[run_id - 1]["run_id"]) != run_id:
            raise ValueError("Unknown or unordered zero run ID.")
        zero = zeros[run_id - 1]
        complete_runs = all(int(run["start_sample"]) > 0 and int(run["end_sample"]) < len(audio) for run in zeros)
        turn = turns[run_id - 1] if complete_runs and len(turns) == len(zeros) else {}
        pause_sample = int(zero["start_sample"])
        recent = audio[max(0, pause_sample - 2 * RATE):pause_sample]
        active = np.flatnonzero(speech_mask(recent))
        # Energy activity may include noise or the beginning of a command.
        tail_ms = (len(recent) - (active[-1] + 1) * (RATE // 50)) / RATE * 1000 if len(active) else None
        wake_end = number(row, "wake_end_s")
        command = number(row, "command_start_s")
        embedding, publish = number(row, "embedding_ms"), number(row, "publish_ms")
        follow_up = row.get("follow_up", "").lower() in ("yes", "true", "1")
        pause_wall = timestamp(zero["wall_start_iso"])
        end_wall = timestamp(zero["wall_end_iso"])
        onset_offset = (pause_wall - turn["stream_paused"][1]).total_seconds() * 1000 if turn else None
        release_offset = (end_wall - turn["stream_released"][1]).total_seconds() * 1000 if turn else None
        ready = None
        if row.get("intent_start_iso") and embedding is not None and publish is not None and not follow_up:
            ready = (pause_wall - timestamp(row["intent_start_iso"])).total_seconds() * 1000 + embedding + publish
        output.append({
            "file": row["file"], "run_id": run_id, "ww_mode": row["ww_mode"],
            "wake_to_pause_ms": elapsed(turn, "wake", "stream_paused") if not follow_up else None,
            "pause_to_command_ms": (command - pause_sample / RATE) * 1000 if command is not None
                                    else elapsed(turn, "stream_paused", "on_stt_vad_start"),
            "vad_end_to_stt_end_ms": elapsed(turn, "on_stt_vad_end", "on_stt_end"),
            "reply_to_release_ms": elapsed(turn, "reply_finished", "stream_released"),
            "pause_audio_minus_log_ms": onset_offset, "release_audio_minus_log_ms": release_offset,
            "wake_end_to_pause_ms": (pause_sample / RATE - wake_end) * 1000 if wake_end is not None and not follow_up else None,
            "last_audible_activity_to_pause_ms": tail_ms,
            "command_begins_before_pause": command < pause_sample / RATE if command is not None else None,
            "assist_wake_to_stt_ms": assist_delta(row, "wake_word_iso", "stt_start_iso"),
            "assist_stt_to_end_ms": assist_delta(row, "stt_start_iso", "stt_end_iso"),
            "assist_stt_end_to_intent_ms": assist_delta(row, "stt_end_iso", "intent_start_iso"),
            "embedding_ms": embedding, "publish_ms": publish, "name_ready_minus_intent_ms": ready,
            "follow_up": follow_up, "notes": row["notes"],
        })
    return output


def summarize(rows):
    result = {}
    for mode in sorted({row["ww_mode"] for row in rows}):
        fields = {}
        for field in (field for field in FIELDS if field.endswith("_ms")):
            values = [row[field] for row in rows if row["ww_mode"] == mode and row[field] is not None]
            if values:
                fields[field] = {"n": len(values), "median": median(values), "min": min(values), "max": max(values)}
        result[mode] = fields
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pipeline", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--benchmark-wav", type=Path)
    args = parser.parse_args()
    if bool(args.model) != bool(args.benchmark_wav) or not (args.model or args.pipeline):
        parser.error("Provide --pipeline and/or both --model and --benchmark-wav.")
    result = {}
    rows = measure(args.pipeline) if args.pipeline else None
    if args.model:
        result["benchmark"] = benchmark(args.model, args.benchmark_wav)
    if rows is not None:
        result["pipeline"] = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    if rows is not None:
        write_csv(args.out / "timing.csv", FIELDS, rows)
    (args.out / "timing.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
