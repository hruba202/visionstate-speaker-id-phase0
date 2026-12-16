"""Offline-first launcher for the VisionState two-day speaker pilot."""
import argparse
import csv
from datetime import datetime
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import urllib.request
from uuid import uuid4

from pause_matching import epoch, logged_pauses, match_segments

KIT = Path(__file__).resolve().parents[1]
TOOLS = KIT / "tools"
LOCAL = KIT / "local"
MODEL_NAME = "voxceleb_resnet34_LM.onnx"
REVISION = "f0c48c298fd835726c27956a5d617bad7115627e"
SHA256 = "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068"
MODEL_URL = f"https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/{REVISION}/{MODEL_NAME}"
SERIES = {"1": ("d1", "enrol"), "2": ("d1", "dev"), "3": ("d2", "test"), "4": ("d3", "test")}
MODES = {"dev": "On device", "ha": "In Home Assistant"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def confirm(prompt):
    return input(prompt + " [y/N] ").strip().lower() in ("y", "yes")


def python_in_venv():
    return KIT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def usable_python():
    probe = (
        "import numpy, torch, torchaudio, onnxruntime, yaml, aioesphomeapi; "
        "from torchaudio.compliance import kaldi; "
        "assert torch.__version__.split('+')[0] == torchaudio.__version__.split('+')[0]; "
        "assert 'CPUExecutionProvider' in onnxruntime.get_available_providers()"
    )
    for python in dict.fromkeys((python_in_venv(), Path(sys.executable))):
        if python.is_file() and subprocess.run([str(python), "-B", "-c", probe],
                                               capture_output=True).returncode == 0:
            return python
    return None


def verified_model():
    for path in (LOCAL / MODEL_NAME, KIT / MODEL_NAME):
        if path.is_file():
            with path.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() == SHA256:
                    return path
    return None


def torch_release(version):
    if version in ((3, 11), (3, 12)):
        return "2.6.0"
    if version in ((3, 13), (3, 14)):
        return "2.11.0"
    return None


def install_commands(python, system, machine, version):
    release = torch_release(version)
    if release is None:
        return None
    pair = [f"torch=={release}", f"torchaudio=={release}"]
    if system in ("Windows", "Linux") and machine.lower() in ("amd64", "x86_64"):
        pair += ["--index-url", "https://download.pytorch.org/whl/cpu"]
    elif system != "Darwin" or machine.lower() != "arm64":
        return None
    pip = [str(python), "-m", "pip", "install"]
    return [pip + pair, pip + ["numpy<3", "onnxruntime", "PyYAML", "aioesphomeapi"]]


def setup():
    python = usable_python()
    if not python:
        target = python_in_venv()
        version = sys.version_info[:2]
        if target.is_file():
            probe = subprocess.run([str(target), "-c", "import sys; print(sys.version_info.major, sys.version_info.minor)"],
                                   capture_output=True, text=True)
            if probe.returncode:
                print("The existing .venv could not start. Use a fresh kit folder or repair that environment.")
                return
            version = tuple(map(int, probe.stdout.split()))
        commands = install_commands(target, platform.system(), platform.machine(), version)
        if not commands:
            print("Automatic setup needs Python 3.11 through 3.14 and supported CPU wheels. "
                  "Use a compatible environment with matching torch and torchaudio and launch again.")
            return
        print(f"Setup uses .venv and downloads CPU PyTorch/TorchAudio {torch_release(version)}, "
              "NumPy, ONNX Runtime, PyYAML and aioesphomeapi.")
        if not confirm("Install these dependencies?"):
            return
        if not target.is_file() and subprocess.run([sys.executable, "-m", "venv", str(KIT / ".venv")]).returncode:
            print("Could not create the environment. Check Python's venv support.")
            return
        if any(subprocess.run(command).returncode for command in commands):
            print("A dependency could not be installed. Check CPU wheel availability for your Python and platform.")
            return
        if not usable_python():
            print("The installed Python environment could not load the inference dependencies.")
            return
    if not verified_model():
        print(f"Setup downloads official WeSpeaker ONNX (26.5 MB), revision {REVISION}.")
        if not confirm("Download and verify the model?"):
            return
        LOCAL.mkdir(parents=True, exist_ok=True)
        temporary = LOCAL / (MODEL_NAME + ".part")
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=30) as source, temporary.open("wb") as target:
                import shutil
                shutil.copyfileobj(source, target)
            with temporary.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
                    raise ValueError("Model checksum failed. Try setup again.")
            temporary.replace(LOCAL / MODEL_NAME)
        finally:
            temporary.unlink(missing_ok=True)
    print("Setup verified. You can record or evaluate.")


def number(text, minimum, maximum):
    value = float(text)
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"Enter a number between {minimum} and {maximum}.")
    return value


def configure():
    host = input("Stream host or IP: ").strip()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]{0,252}", host):
        raise ValueError("Enter a hostname or IPv4 address without a URL or port.")
    port = int(input("Port [8081]: ").strip() or "8081")
    if not 1 <= port <= 65535:
        raise ValueError("Enter a port between 1 and 65535.")
    label = input("Local device label [satellite1]: ").strip() or "satellite1"
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}", label):
        raise ValueError("Use up to 40 letters, digits, hyphens or underscores for the device label.")
    secrets = input("Existing ESPHome secrets file (blank to use a masked password prompt): ").strip().strip('"')
    if secrets and not Path(secrets).expanduser().is_file():
        raise ValueError("That secrets file could not be opened.")
    user = "" if secrets else (input("Stream username [visionstate]: ").strip() or "visionstate")
    distance = number(input("Distance in metres [2]: ").strip() or "2", 0.1, 50)
    noise = input("Noise [quiet/tv/music, default quiet]: ").strip().lower() or "quiet"
    if noise not in ("quiet", "tv", "music"):
        raise ValueError("Choose quiet, tv or music.")
    gain = input("Stream gain (number, blank if unknown): ").strip()
    gain = number(gain, 0, 1000) if gain else None
    return dict(host=host, port=port, device=label, username=user,
                secrets=str(Path(secrets).expanduser().resolve()) if secrets else "",
                distance=distance, noise=noise, gain=gain)


def validated_session(mode, choice):
    if mode not in MODES or choice not in SERIES:
        raise ValueError("Choose dev or ha and a numbered session from the menu.")
    return SERIES[choice]


def candidate_pauses(wav):
    metadata = read_json(wav.with_suffix(".json"))
    rows = read_csv(wav.with_suffix(".zeros.csv"))
    log_name = metadata.get("device_log")
    has_log = bool(log_name and Path(log_name).name == log_name and
                   (wav.parent / log_name).is_file() and (wav.parent / log_name).stat().st_size)
    samples = int(metadata["samples"])
    pauses = {}
    for row in rows:
        number = int(row["run_id"])
        start, end = int(row["start_sample"]), int(row["end_sample"])
        if number in pauses or not 0 <= start < end <= samples:
            raise ValueError("The recorder pause sidecar is inconsistent. Record this segment again.")
        pauses[number] = (start, end, (end - start) / 16000, start > 0 and end < samples)
    return pauses, has_log


def match_recordings(wavs):
    segments, logs = {}, {}
    for wav in wavs:
        if not all(wav.with_suffix(suffix).is_file() for suffix in (".json", ".zeros.csv")):
            continue
        pauses, has_log = candidate_pauses(wav)
        if has_log:
            meta = read_json(wav.with_suffix(".json"))
            log = wav.parent / meta["device_log"]
            if log not in logs:
                logs[log] = logged_pauses(log.read_text(encoding="utf-8-sig").splitlines())
            segments[wav] = (log, epoch(meta["start_wall_iso"]), int(meta["samples"]), pauses)
    return match_segments(segments, logs)


def confirm_pauses(wav, matched=(), statuses=None):
    pauses, has_log = candidate_pauses(wav)
    print(f"{len(pauses)} candidate pauses.")
    if not pauses:
        print("B1 needs a compatible VisionState pause feature enabled during Assist.")
        return []
    statuses = statuses or {}
    if not matched:
        print("No unique firmware match was found. Confirm only turns you observed complete.")
    if not has_log:
        print("Firmware timing unverified. No usable device log was found.")
    for i, (start, _, duration, complete) in pauses.items():
        note = statuses.get((wav, i), "unverified")
        if not complete:
            note = "touches a capture boundary and cannot be selected"
        print(f"  {i}: {start / 16000:.2f} s, duration {duration:.2f} s ({note})")
    eligible = {i for i, value in pauses.items() if value[3]}
    entry = input("Confirm by number (e.g. 1,3), 'all' for all complete candidates, "
                  "'matched' for the unique log matches, or blank for none: ").strip().lower()
    if entry == "matched":
        selected = set(matched) & eligible
    elif entry == "all":
        selected = eligible
    else:
        selected = parse_numbers(entry, eligible)
    if selected:
        exclusions = parse_numbers(input("Exclude any failed turns by number (blank for none): "), selected)
        selected -= exclusions
    return sorted(selected)


def parse_numbers(entry, allowed):
    try:
        selected = {int(part.strip()) for part in entry.split(",") if part.strip()}
    except ValueError:
        raise ValueError("Use comma-separated whole numbers from the list.") from None
    if not selected <= allowed:
        raise ValueError("One of those numbers is not a selectable candidate.")
    return selected


def secrets_environment(settings, python):
    env = {k: v for k, v in os.environ.items() if k not in ("VS_STREAM_PASSWORD", "VS_API_KEY")}
    if settings["secrets"]:
        # Report availability only. The recorder reads the existing file directly.
        code = ("import sys,yaml; from pathlib import Path; "
                "d=yaml.safe_load(Path(sys.argv[1]).read_text(encoding='utf-8-sig')); "
                "print('api' if isinstance(d,dict) and d.get('esp_encryption_key') else 'noapi')")
        probe = subprocess.run([str(python), "-B", "-c", code, settings["secrets"]], capture_output=True, text=True)
        if probe.returncode:
            raise ValueError("Could not read the ESPHome secrets file. Check its location and YAML format.")
        return env, probe.stdout.strip() == "api"
    if not sys.stdin.isatty():
        raise ValueError("Use an interactive terminal for masked password entry.")
    env["VS_STREAM_PASSWORD"] = getpass.getpass("Stream password: ")
    if not env["VS_STREAM_PASSWORD"]:
        raise ValueError("Enter a stream password or select an existing secrets file.")
    return env, False


def record(settings, python):
    mode = input("Wake mode (dev = On device, ha = In Home Assistant): ").strip().lower()
    print("1. Day 1 enrollment  2. Day 1 development  3. Day 2 test  4. Optional Day 3 test")
    day, role = validated_session(mode, input("Session: ").strip())
    duration = int(number(input("Recording duration in seconds [180]: ").strip() or "180", 10, 1800))
    print("Aim for 10–12 usable turns. Use your configured wake phrase and a short command in your language.")
    print("Enable the stream and assistant pause, check the selected wake mode, and free the listener slot.")
    if not confirm("Start recording with the consenting participant ready?"):
        return
    env, has_key = secrets_environment(settings, python)
    run_dir = LOCAL / "sessions" / uuid4().hex
    run_dir.mkdir(parents=True)
    meta = {k: settings[k] for k in ("device", "distance", "noise", "gain")}
    meta.update(person="P1", ww_mode=mode, day=day, role=role)
    save_json(run_dir / "session.json", meta)
    cmd = [str(python), "-B", str(TOOLS / "record_stream.py"),
           "--host", settings["host"], "--port", str(settings["port"]), "--out", str(run_dir),
           "--label", f"P1_{mode}_{day}_{role}", "--duration", str(duration)]
    if settings["secrets"]:
        cmd.extend(["--secrets", settings["secrets"]])
    if settings["username"]:
        cmd.extend(["--user", settings["username"]])
    if has_key:
        cmd.append("--device-log")
    try:
        subprocess.run(cmd, env=env)
    except KeyboardInterrupt:
        print("Capture stopped. Completed segment files can be reviewed below.")
    review(run_dir)


def review(run_dir):
    wavs = sorted(run_dir.glob("*.wav"))
    if not wavs:
        print("No WAV available. Check stream enablement, credentials and the listener slot, then record again.")
        return
    if len(wavs) > 1:
        print(f"{len(wavs)} WAV segments after reconnection. Shared log matches are checked across segments.")
    matches, statuses = match_recordings(wavs)
    for wav in wavs:
        if not all(wav.with_suffix(suffix).is_file() for suffix in (".json", ".zeros.csv")):
            print("A segment lacks recorder sidecars and cannot be included.")
            continue
        path = wav.with_suffix(".review.json")
        if path.exists() and not confirm("Replace this segment's previous manual confirmation?"):
            continue
        try:
            accepted = confirm_pauses(wav, matches.get(wav, ()), statuses)
        except ValueError as error:
            print(error)
            continue
        matched = sorted(set(accepted) & matches.get(wav, set()))
        save_json(path, {"accepted_run_ids": accepted, "log_matched_run_ids": matched,
                         "firmware_timing_verified": bool(accepted) and len(accepted) == len(matched)})


def csv_output(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def generate_inputs(base):
    manifests, annotations, starts = [], [], {}
    for wav in sorted((base / "sessions").glob("*/*.wav")):
        reviewed = wav.with_suffix(".review.json")
        if not reviewed.is_file():
            continue
        candidates, _ = candidate_pauses(wav)
        accepted = read_json(reviewed)["accepted_run_ids"]
        if len(set(accepted)) != len(accepted) or any(
                n not in candidates or not candidates[n][3] for n in accepted):
            raise ValueError("A manual confirmation no longer matches its WAV. Review the segment again.")
        if not accepted:
            continue
        s = read_json(wav.parent / "session.json")
        relative = wav.relative_to(base).as_posix()
        manifests.append(dict(file=relative, person=s["person"], role=s["role"], day=s["day"],
                              device=s["device"], distance_m=s["distance"], noise=s["noise"], voice="normal",
                              content="wake-cmd", ww_mode=s["ww_mode"], pause="on", mic_gain_note="",
                              stream_gain=s["gain"], notes="Manual confirmation"))
        for n in sorted(accepted):
            annotations.append(dict(file=relative, kind="b1", run_id=n, start_s="", end_s=""))
        time = datetime.fromisoformat(read_json(wav.with_suffix(".json"))["start_wall_iso"])
        if time.utcoffset() is None:
            raise ValueError("A recorder timestamp has no timezone. Record this series again.")
        starts.setdefault((s["ww_mode"], s["day"], s["role"]), []).append(time)
    for mode in MODES:
        baseline = starts.get((mode, "d1", "enrol"), []) + starts.get((mode, "d1", "dev"), [])
        test = starts.get((mode, "d2", "test"), [])
        third = starts.get((mode, "d3", "test"), [])
        if baseline and test and min(test).date() <= max(baseline).date():
            raise ValueError(f"{MODES[mode]}: day 2 must be a later calendar day. Check the session labels.")
        if test and third and min(third).date() <= max(test).date():
            raise ValueError(f"{MODES[mode]}: day 3 must be a later calendar day. Check the session labels.")
    base.mkdir(parents=True, exist_ok=True)
    # Reserved launcher outputs. Manual files are never opened for writing.
    fields = ("file", "person", "role", "day", "device", "distance_m", "noise", "voice", "content",
              "ww_mode", "pause", "mic_gain_note", "stream_gain", "notes")
    csv_output(base / "launcher-manifest.csv", fields, manifests)
    csv_output(base / "launcher-annotations.csv", ("file", "kind", "run_id", "start_s", "end_s"), annotations)
    return manifests, starts


def preflight(base, mode):
    from eval_speakers import read_audio, segments, speech_mask

    approved = {}
    for row in read_csv(base / "launcher-annotations.csv"):
        approved.setdefault(row["file"], []).append(row)
    counts = {}
    for row in read_csv(base / "launcher-manifest.csv"):
        if row["ww_mode"] != mode:
            continue
        wav = base / row["file"]
        audio = read_audio(wav)
        for _, length, start, end in segments(row, wav, audio, approved[row["file"]]):
            if length not in (1, 1.5) or start < 0:
                continue
            mask = speech_mask(audio[start:end])
            if mask.sum() >= 4 and mask.mean() >= .15:
                key = f'{row["day"]} {row["role"]} {length:g}s'
                counts[key] = counts.get(key, 0) + 1
    print(json.dumps(counts))


def missing_clips(counts):
    return [f"{series}, {length} window: {counts.get(key, 0)}/{minimum} usable. "
            f"Record or confirm {minimum - counts.get(key, 0)} more complete turn(s)."
            for series, minimum in (("d1 enrol", 8), ("d1 dev", 1), ("d2 test", 9))
            for length in ("1s", "1.5s") if counts.get(key := f"{series} {length}", 0) < minimum]


def pilot_error(stderr):
    text = stderr.lower()
    if "eligible reference clips" in text:
        return "Too few usable reference turns. Record or confirm at least 8 enrollment turns on day 1 and 9 test turns on day 2."
    if "no eligible d1 development" in text:
        return "Record a separate day 1 development series and confirm complete pauses."
    if "one participant and one device" in text:
        return "Use one speaker and one unchanged device label. Record a complete two-day set on that device."
    if "sha-256" in text:
        return "The model checksum failed. Run Setup to obtain the verified model."
    if "modulenotfounderror" in text or "dll load failed" in text:
        return "Python could not load an inference dependency. Run Setup and check the CPU runtime."
    if "paused" in text or "wav" in text or "annotation" in text:
        return "An input is unreadable or inconsistent. Review the WAV and its pause sidecars, or record that series again."
    return "Evaluation stopped. Check local setup and review the sessions, then try again."


def hardware_text(text, forbidden):
    text = text.strip()
    if not text:
        return ""
    if re.search(r"[/\\]", text) or re.search(
            r"\b[\w.-]+\.(?:wav|flac|mp3|ogg|csv|json|yaml|yml|log|devlog|txt|md|onnx|npy|npz|zip)\b",
            text, re.I):
        raise ValueError("Path rule: remove paths and filenames from the hardware description.")
    if re.search(r"(?<!\d)\d{1,3}(?:\.\d{1,3}){3}(?!\d)|(?:[0-9a-f]{0,4}:){2,}[0-9a-f:]*", text, re.I):
        raise ValueError("IP rule: remove IP addresses from the hardware description.")
    if re.search(r"\b(?:\d{4}[-_.]\d{1,2}|\d{1,2}[-_.]\d{1,2}[-_.]\d{2,4}|\d{8,}|\d{1,2}:\d{2})", text):
        raise ValueError("Date/time rule: remove dates and timestamps from the hardware description.")
    if any(value and re.search(r"(?<![\w-])" + re.escape(value) + r"(?![\w-])", text, re.I)
           for value in forbidden):
        raise ValueError("Known local value rule: remove local labels, hostnames and other saved identifiers.")
    if re.search(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}\b", text, re.I):
        raise ValueError("Hostname rule: remove domain names from the hardware description.")
    if len(text) > 100 or not re.fullmatch(r"[a-zA-Z0-9 .,()+_-]+", text):
        raise ValueError("Format rule: use up to 100 characters and common model punctuation.")
    return text


def elapsed_hours(starts, mode):
    day1 = starts.get((mode, "d1", "dev"), [])
    day2 = starts.get((mode, "d2", "test"), [])
    return round((min(day2) - min(day1)).total_seconds() / 3600) if day1 and day2 else None


def render_summary(results, profiles, hours, hardware="", verification=None):
    lines = ["# VisionState Phase 0 — single-speaker pilot", "",
             "One speaker. This pilot measures same-speaker repeatability. Identification accuracy and false accepts require other speakers.",
             "Pause candidates were reviewed by the tester. Only unique completed log pairs are treated as matched.", ""]
    if hardware:
        lines.extend([f"Hardware / microphone: {hardware}", ""])
    for mode in MODES:
        if mode not in results:
            continue
        payload = results[mode]
        distance, noise, gain = profiles[mode]
        condition = f"{distance:g} m, {noise}, normal voice"
        if gain is not None:
            condition += f", stream gain {gain:g}"
        lines.extend([f"## {MODES[mode]}", "", f"Conditions: {condition}."])
        if hours.get(mode) is not None:
            lines.append(f"Day 1 development to day 2 test: about {hours[mode]} hours.")
        matched, total = (verification or {}).get(mode, (0, 0))
        if total:
            lines.append(f"Confirmed pauses with unique firmware-log match: {matched}/{total}. "
                         "Host buffering and log delivery affect timestamp alignment.")
        lines.extend(["", "Each cell shows median cosine, interquartile range and sample count.",
                      "", "| Window | Comparison | Median | IQR | n |", "| --- | --- | ---: | ---: | ---: |"])
        labels = {
            "d1_to_d1": "Day 1 enrollment → day 1 development",
            "d2_leave_one_out": "Within day 2",
            "d1_to_d2": "Day 1 → day 2",
            "d2_to_d1": "Day 2 → day 1 development",
            "d1_to_d3": "Day 1 → day 3",
            "d2_to_d3": "Day 2 → day 3",
            "d1_d2_to_d3": "Days 1 and 2 → day 3",
        }
        for length in ("1", "1.5"):
            row = payload["windows_s"][length]
            for key, label in labels.items():
                if key in row:
                    s = row[key]
                    lines.append(f"| {float(length):g} s | {label} | {float(s['median']):.3f} | "
                                 f"{float(s['q3']) - float(s['q1']):.3f} | {int(s['n'])} |")
        lines.append("")
    lines.extend(["Share only this summary. Keep audio, sidecars and embeddings local.", "",
                  "Model: WeSpeaker VoxCeleb ResNet34-LM, CC BY 4.0.", "",
                  "🤖 Prepared with assistance from OpenAI Codex.", ""])
    return "\n".join(lines)


def evaluate(settings, python, model):
    rows, starts = generate_inputs(LOCAL)
    results, profiles, hours, verification = {}, {}, {}, {}
    for mode in MODES:
        mode_rows = [r for r in rows if r["ww_mode"] == mode]
        groups = {(r["day"], r["role"]) for r in mode_rows}
        missing = [f"{d} {r}" for d, r in list(SERIES.values())[:3] if (d, r) not in groups]
        if missing:
            print(f"{MODES[mode]}: record and confirm " + ", ".join(missing) + ".")
            continue
        conditions = {(r["distance_m"], r["noise"], r["stream_gain"]) for r in mode_rows}
        if len(conditions) != 1:
            print(f"{MODES[mode]}: record both days with one distance, noise condition and gain.")
            continue
        profiles[mode], = conditions
        hours[mode] = elapsed_hours(starts, mode)
        check = subprocess.run([str(python), "-B", __file__, "--preflight", mode],
                               capture_output=True, text=True)
        if check.returncode:
            print(f"{MODES[mode]}: " + pilot_error(check.stderr))
            continue
        missing = missing_clips(json.loads(check.stdout))
        if missing:
            print(f"{MODES[mode]}: " + "\n  ".join(missing))
            continue
        cmd = [str(python), "-B", str(TOOLS / "pilot_stability.py"),
               "--model", str(model), "--manifest", str(LOCAL / "launcher-manifest.csv"),
               "--annotations", str(LOCAL / "launcher-annotations.csv"), "--ww-mode", mode]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode:
            print(f"{MODES[mode]}: " + pilot_error(proc.stderr))
        else:
            results[mode] = json.loads(proc.stdout)
            reviews = [read_json((LOCAL / row["file"]).with_suffix(".review.json")) for row in mode_rows]
            verification[mode] = (sum(len(item.get("log_matched_run_ids", [])) for item in reviews),
                                  sum(len(item["accepted_run_ids"]) for item in reviews))
    if not results:
        print("No summary was exported. Complete at least one wake mode.")
        return
    forbidden = {settings.get("host"), settings.get("device"), settings.get("username"),
                 *(r["device"] for r in rows)}
    for row in rows:
        wav = LOCAL / row["file"]
        forbidden.update((wav.stem, wav.parent.name, read_json(wav.with_suffix(".json")).get("host")))
    if settings.get("secrets"):
        forbidden.add(Path(settings["secrets"]).stem)
    hardware = ""
    while True:
        try:
            hardware = hardware_text(input("Optional hardware / microphone description (blank to omit): "), forbidden)
        except ValueError as error:
            print(error)
            continue
        break
    while True:
        preview = render_summary(results, profiles, hours, hardware, verification)
        print("\n" + preview)
        options = "[e] export, [c] clear hardware and preview again, [q] cancel: "
        action = input(options).strip().lower()
        if action == "c":
            hardware = ""
        elif action == "e":
            path = LOCAL / "summary.md"
            if not path.exists() or confirm("Replace the previous summary?"):
                path.write_text(preview, encoding="utf-8")
                print("Exported local/summary.md. Share that file only.")
            return
        elif action == "q":
            return


def run_stream_probe():
    from types import SimpleNamespace
    from record_stream import credentials
    from stream_check import probe

    settings = read_json(LOCAL / "launcher-config.json")
    config = SimpleNamespace(user=settings["username"] or None,
                             secrets=Path(settings["secrets"]) if settings["secrets"] else None)
    try:
        user, password, _ = credentials(config)
        print(probe(settings["host"], settings["port"], user, password))
    except (OSError, ImportError, ValueError):
        print("Could not read stream credentials. Check the existing secrets file or repeat Connect.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", choices=MODES, help=argparse.SUPPRESS)
    parser.add_argument("--stream-probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stream_probe:
        run_stream_probe()
        return
    if args.preflight:
        preflight(LOCAL, args.preflight)
        return
    if sys.version_info < (3, 11):
        print("Python 3.11 or newer is required.")
        return
    config_path = LOCAL / "launcher-config.json"
    settings = read_json(config_path) if config_path.is_file() else {}
    while True:
        try:
            print("\nVisionState Phase 0")
            print("1. Setup   2. Connect and set conditions   3. Record a session")
            print("4. Review saved pauses   5. Evaluate and review export   6. Check stream (5 seconds)   0. Exit")
            choice = input("Choose: ").strip()
            if choice == "0":
                return
            if choice == "1":
                setup()
            elif choice == "2":
                settings = configure()
                save_json(config_path, settings)
            elif choice == "3":
                if not settings:
                    print("Set the stream connection and conditions first.")
                elif python := usable_python():
                    record(settings, python)
                else:
                    print("Run Setup first to prepare Python dependencies.")
            elif choice == "4":
                sessions = sorted((LOCAL / "sessions").glob("*/session.json"), key=lambda p: p.stat().st_mtime)
                if not sessions:
                    print("No sessions yet. Record a session first.")
                    continue
                for index, file in enumerate(sessions, 1):
                    s = read_json(file)
                    print(f"{index}. {s['day']} {s['role']} — {MODES[s['ww_mode']]}")
                raw = input("Session number (blank to return): ").strip()
                if raw:
                    index = int(raw)
                    if not 1 <= index <= len(sessions):
                        raise ValueError("Choose a listed session.")
                    review(sessions[index - 1].parent)
            elif choice == "6":
                if not settings:
                    print("Set the stream connection first.")
                elif python := usable_python():
                    print("Free the listener slot first. Speak briefly to check that the stream carries audio.")
                    env, _ = secrets_environment(settings, python)
                    subprocess.run([str(python), "-B", __file__, "--stream-probe"], env=env)
                else:
                    print("Run Setup first to prepare Python dependencies.")
            elif choice == "5":
                python, model = usable_python(), verified_model()
                if not python or not model:
                    print("Run Setup first to verify dependencies and the model.")
                else:
                    evaluate(settings, python, model)
        except (ValueError, KeyError) as error:
            print(f"Check the input or recording: {error}")
        except OSError:
            print("A local file or network resource is unavailable. Check access and try again.")
        except (KeyboardInterrupt, EOFError):
            return


if __name__ == "__main__":
    main()
