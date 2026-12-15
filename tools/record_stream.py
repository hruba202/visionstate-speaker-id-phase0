"""Capture the VisionState PCM stream into separate local WAV segments."""
import argparse
import asyncio
import base64
import csv
from datetime import datetime, timedelta
import getpass
import http.client
import json
import math
import os
from pathlib import Path
import re
import threading
import time
import uuid
import wave

from analyse_zero_runs import BLOCK, RATE, ZeroRuns, threshold_samples, validate_wav

VERSION = "0.1.0"


def now():
    return datetime.now().astimezone()


def credentials(args):
    secrets = {}
    if args.secrets:
        import yaml
        try:
            secrets = yaml.safe_load(args.secrets.read_text(encoding="utf-8-sig"))
        except yaml.YAMLError:
            raise ValueError("Invalid ESPHome YAML.") from None
        if not isinstance(secrets, dict):
            raise ValueError("Expected a mapping in the ESPHome secrets file.")
    user = args.user or secrets.get("vs_stream_username") or "visionstate"
    password = os.environ.get("VS_STREAM_PASSWORD") or secrets.get("vs_stream_password")
    api_key = os.environ.get("VS_API_KEY") or secrets.get("esp_encryption_key")
    for value in (user, password, api_key):
        if value is not None and not isinstance(value, str):
            raise ValueError("Username, password and API key must be quoted strings.")
    if args.secrets and not password:
        raise ValueError("The ESPHome stream password is missing.")
    return user, password or getpass.getpass("VisionState stream password: "), api_key


class DeviceLog:
    def __init__(self, host, api_key, path):
        from aioesphomeapi import APIClient, LogLevel
        self.client_type = APIClient
        self.log_level = LogLevel.LOG_LEVEL_INFO
        self.host = host
        self.api_key = api_key
        self.path = path
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=lambda: asyncio.run(self.collect()), daemon=True)

    async def collect(self):
        client = self.client_type(self.host, 6053, None, noise_psk=self.api_key)
        try:
            with self.path.open("x", encoding="utf-8", buffering=1) as log:
                await asyncio.wait_for(client.connect(login=True), 8)
                def receive(message):
                    line = message.message.decode("utf-8", errors="replace")
                    if re.search(r"\[(?:va|heap):\d+\]:\s+ms=\d+ ", line):
                        log.write(f"{now().isoformat()} {line.rstrip()}\n")
                client.subscribe_logs(receive, log_level=self.log_level)
                self.ready.set()
                while not self.stop.is_set():
                    await asyncio.sleep(0.1)
        except Exception as error:
            print(f"Device log unavailable ({type(error).__name__}).", flush=True)
        finally:
            self.ready.set()
            await client.disconnect()

    def __enter__(self):
        self.thread.start()
        self.ready.wait(timeout=9)
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=9)


def sample_wall(start, sample):
    return (start + timedelta(seconds=sample / RATE)).isoformat()


def sidecars(stem, start, detector, args, threshold, ending):
    with stem.with_suffix(".zeros.csv").open("x", newline="", encoding="utf-8") as file:
        rows = csv.writer(file)
        rows.writerow(("run_id", "start_sample", "end_sample", "start_s", "end_s",
                       "duration_ms", "wall_start_iso", "wall_end_iso"))
        for index, run in enumerate(detector.runs, 1):
            rows.writerow((index, run.start, run.end, run.start / RATE, run.end / RATE,
                           run.samples / RATE * 1000, sample_wall(start, run.start),
                           sample_wall(start, run.end)))
    metadata = {
        "start_wall_iso": start.isoformat(), "host": args.host, "port": args.port,
        "sample_rate": RATE, "label": args.label, "version": VERSION,
        "firmware": args.firmware, "zero_ms": threshold, "notes": args.notes,
        "samples": detector.position, "longest_zero_ms": detector.longest.samples / RATE * 1000,
        "ending": ending, "device_log": args.log_name,
        "wall_time_basis": "First PCM block received on host plus sample offset.",
    }
    with stem.with_suffix(".json").open("x", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")


def capture(response, stem, args, threshold, deadline):
    detector = ZeroRuns(
        threshold_samples(threshold),
        lambda sample: print(f"Pause starts at sample {sample} ({sample / RATE:.3f} s)", flush=True),
        lambda run: print(f"Pause ends at sample {run.end} ({run.samples / RATE:.3f} s long)", flush=True),
    )
    source = wave.open(response, "rb")
    with source:
        validate_wav(source)
        first = source.readframes(BLOCK)
        start = now()
        if len(first) < 2:
            raise OSError("No complete PCM sample received.")
        ending = "interrupted"
        name = stem.with_suffix(".wav")
        with name.open("xb") as file:
            try:
                with wave.open(file, "wb") as target:
                    target.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                    pcm = first
                    while pcm:
                        # TCP drops can leave an incomplete final 16-bit sample.
                        pcm = pcm[:len(pcm) // 2 * 2]
                        target.writeframes(pcm)
                        detector.feed(pcm)
                        if time.monotonic() >= deadline:
                            ending = "duration"
                            break
                        try:
                            pcm = source.readframes(BLOCK)
                        except (OSError, http.client.HTTPException):
                            ending = "connection_lost"
                            break
                    else:
                        ending = "eof"
            finally:
                detector.finish()
                sidecars(stem, start, detector, args, threshold, ending)
        print(f"Saved {name.name}: {detector.position / RATE:.3f} s ({ending})", flush=True)
    return ending, detector.longest.samples, detector.position


def record(args, user, password, prefix):
    auth = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
    threshold = 20 if args.quiet_test else args.zero_ms
    duration = args.quiet_test * 60 if args.quiet_test else args.duration
    deadline = time.monotonic() + duration if duration else math.inf
    index = longest = samples = 0
    complete = True
    while time.monotonic() < deadline:
        conn = http.client.HTTPConnection(args.host, args.port, timeout=5)
        try:
            conn.request("GET", "/audio.wav", headers={"Authorization": f"Basic {auth}"})
            with conn.getresponse() as response:
                if response.status == 409:
                    print("HTTP 409: stream busy. Pause the VisionState sound sensor first.")
                    return 1
                if response.status != 200:
                    print(f"HTTP {response.status}: unable to open the VisionState stream.")
                    return 1
                index += 1
                ending, segment_longest, count = capture(
                    response, args.out / f"{prefix}_seg{index:03d}", args, threshold, deadline
                )
                longest = max(longest, segment_longest)
                samples += count
        except (OSError, http.client.HTTPException) as error:
            if not index:
                print(f"Unable to start the stream ({type(error).__name__}).")
                return 1
            ending = "connection_lost"
        finally:
            conn.close()
        if ending == "duration":
            break
        complete = False
        print("Stream dropped. Reconnecting into a new segment.", flush=True)
        if index and time.monotonic() + 1 < deadline:
            time.sleep(1)
        else:
            break
    if args.quiet_test:
        failed = longest >= threshold_samples(20)
        complete = complete and samples >= (duration - BLOCK / RATE) * RATE
        result = "FAIL" if failed else "PASS" if complete else "INCOMPLETE"
        print(f"Quiet test {result}: longest zero run {longest / RATE * 1000:.3f} ms.")
        return int(result != "PASS")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--user")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--zero-ms", type=float, default=100)
    parser.add_argument("--notes", default="")
    parser.add_argument("--firmware")
    parser.add_argument("--secrets", type=Path, help="Reuse ESPHome secrets by filename")
    parser.add_argument("--device-log", action="store_true")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--duration", type=float, metavar="SECONDS")
    duration.add_argument("--quiet-test", type=float, metavar="MINUTES")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", args.label):
        parser.error("--label requires 1–120 ASCII letters, digits, hyphens or underscores.")
    if not re.fullmatch(r"[A-Za-z0-9.:-]+", args.host) or not 1 <= args.port <= 65535:
        parser.error("Provide a hostname or IP address and a valid port.")
    try:
        threshold_samples(args.zero_ms)
        for value in (args.duration, args.quiet_test):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("Durations must be positive and finite.")
        user, password, api_key = credentials(args)
    except ImportError:
        parser.error("--secrets requires PyYAML.")
    except (OSError, ValueError):
        parser.error("Check the threshold, duration and ESPHome secrets file.")
    stamp = now().strftime("%Y%m%d-%H%M%S")
    prefix = f"{args.label}_{stamp}_{uuid.uuid4().hex[:8]}"
    args.log_name = f"{prefix}.devlog" if args.device_log else None
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        if args.device_log:
            if not api_key:
                parser.error("--device-log needs VS_API_KEY or esp_encryption_key from --secrets.")
            with DeviceLog(args.host, api_key, args.out / args.log_name):
                return record(args, user, password, prefix)
        return record(args, user, password, prefix)
    except ImportError:
        parser.error("--device-log requires aioesphomeapi.")
    except ValueError as error:
        parser.error(str(error))
    except wave.Error:
        parser.error("The device did not return a readable WAV header.")
    except KeyboardInterrupt:
        print("Stopped. Completed segments remain in the output directory.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
