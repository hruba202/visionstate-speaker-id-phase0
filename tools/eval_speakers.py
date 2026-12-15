"""Evaluate locally recorded and labeled speaker segments."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import wave

import numpy as np

from analyse_zero_runs import validate_wav
from wespeaker_reference import RATE, WeSpeaker, compare_numpy

LENGTHS = (0.5, 1, 1.5, 2, 3)
CONDITION = ("device", "distance_m", "noise", "voice", "ww_mode", "content", "mode", "length_s")
SEGMENTS = ("segment", "file", "person", "role", "day", "device", "distance_m", "noise",
            "voice", "ww_mode", "content", "mode", "length_s", "start_sample", "end_sample",
            "speech_share", "status")
SCORES = ("segment", "file", "person", "role", "day", "mode", "length_s", "enrol_device",
          "candidate", "cosine", "top", "margin", "predicted_far1", "predicted_far2")
SUMMARY = (*CONDITION, "enrol_device", "n", "enrolled_n", "guest_n", "impostor_trials", "drop_n", "eer",
           "top1", "guest_named", "enrolled_unknown", "far1_target_tar", "far1_actual_far", "far2_target_tar",
           "far2_actual_far", "far2_threshold", "far2_margin", "far2_tar_ci_low", "far2_tar_ci_high",
           "far2_far_ci_low", "far2_far_ci_high", "files_n", "shortest_usable_s")


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_audio(path):
    with wave.open(str(path), "rb") as source:
        validate_wav(source)
        audio = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
        if audio.size != source.getnframes():
            raise ValueError(f"WAV header does not match available samples: {path.name}")
        return audio


def speech_mask(audio):
    """20 ms RMS gate, 8 dB above local noise with an absolute -47 dBFS floor."""
    size = RATE // 50
    frames = audio[:len(audio) // size * size].astype(np.float32).reshape(-1, size)
    if not len(frames):
        return np.empty(0, dtype=bool)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    noise = np.percentile(rms, 20)
    floor = max(32768 * 10 ** (-47 / 20), min(noise * 10 ** (8 / 20), rms.max() * 0.30))
    return rms >= floor


def bounded_seconds(value, samples):
    index = round(float(value) * RATE)
    if not 0 <= index <= samples:
        raise ValueError("Annotation falls outside its WAV.")
    return index


def segments(row, path, audio, annotations):
    if row["pause"] == "on" and row["content"] in ("wake", "wake-cmd"):
        zeros = read_csv(path.with_suffix(".zeros.csv"))
        approved = {int(a["run_id"]) for a in annotations if a.get("kind") == "b1"}
        for zero in zeros:
            if int(zero["run_id"]) not in approved:
                continue
            end = int(zero["start_sample"])
            if not 0 <= end < len(audio):
                raise ValueError("Pause start falls outside its WAV.")
            for length in LENGTHS:
                yield "b1", length, end - round(length * RATE), end
    if row["pause"] == "off":
        commands = sorted(
            (bounded_seconds(a["start_s"], len(audio)), bounded_seconds(a["end_s"], len(audio)))
            for a in annotations if a.get("kind") == "command"
        )
        previous_end = 0
        for start, end in commands:
            if start < previous_end or start >= end:
                raise ValueError("Command annotations must be ordered, positive and non-overlapping.")
            previous_end = end
            active = np.flatnonzero(speech_mask(audio[start:end]))
            if len(active):
                end = start + (int(active[-1]) + 1) * (RATE // 50)
                start += int(active[0]) * (RATE // 50)
            yield "command", "whole", start, end
            for length in (1, 2):
                yield "command", length, start, min(end, start + length * RATE)


def normalized(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Cannot normalize a zero or nonfinite embedding.")
    return vector / norm


def enrol(rows, device, mode, count, length):
    groups = defaultdict(list)
    for row in rows:
        if (row["status"] == "ok" and row["role"] == "enrol" and row["device"] == device
                and row["mode"] == mode and row["length_s"] == length):
            groups[row["person"]].append(row)
    prototypes = {}
    selected = []
    for person, candidates in sorted(groups.items()):
        # Rank on speech content, then deterministic source order.
        candidates.sort(key=lambda row: (-row["speech_share"], row["file"], row["start_sample"]))
        if len(candidates) < 5:
            raise ValueError(f"Need at least five eligible enrollment clips for {person}.")
        chosen = candidates[:count]
        selected.extend(row["segment"] for row in chosen)
        prototypes[person] = normalized(np.mean([row["embedding"] for row in chosen], axis=0))
    if len(prototypes) < 2:
        raise ValueError("Need at least two enrolled household speakers for margin scoring.")
    return prototypes, selected


def make_trials(rows, prototypes):
    for row in rows:
        if row["status"] != "ok" or row["role"] == "enrol":
            continue
        scores = sorted(((person, float(row["embedding"] @ vector)) for person, vector in prototypes.items()),
                        key=lambda item: (-item[1], item[0]))
        top, score = scores[0]
        if not row["person"].startswith("G") and row["person"] not in prototypes:
            raise ValueError(f"Household speaker {row['person']} has no enrollment in this configuration.")
        yield {**row, "scores": dict(scores), "top": top, "score": score,
               "margin": score - scores[1][1]}


def pair_scores(rows):
    genuine, impostor = [], []
    for row in rows:
        for person, score in row["scores"].items():
            (genuine if person == row["person"] else impostor).append(score)
    return np.asarray(genuine), np.asarray(impostor)


def equal_error_rate(genuine, impostor):
    if not len(genuine) or not len(impostor):
        return None
    thresholds = np.r_[np.unique(np.r_[genuine, impostor]), np.inf]
    far = 1 - np.searchsorted(np.sort(impostor), thresholds, side="left") / len(impostor)
    frr = np.searchsorted(np.sort(genuine), thresholds, side="left") / len(genuine)
    return float(np.interp(0, (frr - far), (far + frr) / 2))


def trial_arrays(rows):
    return (
        np.asarray([row["score"] for row in rows]),
        np.asarray([row["margin"] for row in rows]),
        np.asarray([row["person"] in row["scores"] for row in rows], dtype=bool),
        np.asarray([row["top"] == row["person"] for row in rows], dtype=bool),
        sum(len(row["scores"]) - int(row["person"] in row["scores"]) for row in rows),
    )


def fit(rows, limit):
    scores, margins, enrolled, correct, impostors = trial_arrays(rows)
    if not enrolled.any() or not (~enrolled).any() or not impostors:
        return None
    best = (-1, float("-inf"), float("-inf"), float("-inf"))
    # Sweep every observed margin. For each, the highest allowed false-score rank
    # gives the lowest usable threshold and hence the greatest possible true accepts.
    allowed = int(limit * impostors)
    for margin in np.unique(np.r_[0, margins]):
        eligible = margins >= margin
        false_scores = np.sort(scores[eligible & ~correct])[::-1]
        threshold = float(np.nextafter(false_scores[allowed], np.inf)) if len(false_scores) > allowed else -1.0
        accepts = eligible & (scores >= threshold)
        candidate = (int((accepts & correct).sum()), -int((accepts & ~correct).sum()), threshold, float(margin))
        best = max(best, candidate)
    return best[2:]


def decisions(rows, params):
    if params is None:
        return [""] * len(rows)
    return [row["top"] if row["score"] >= params[0] and row["margin"] >= params[1]
            else "unknown" for row in rows]


def rates(rows, params):
    if params is None:
        return None, None, None, None
    predicted = decisions(rows, params)
    pairs = list(zip(rows, predicted))
    household = [(r, p) for r, p in pairs if r["person"] in r["scores"]]
    guests = len(rows) - len(household)
    impostors = sum(len(r["scores"]) - int(r["person"] in r["scores"]) for r in rows)
    return (
        sum(p == r["person"] for r, p in household) / len(household) if household else None,
        sum(p not in ("unknown", r["person"]) for r, p in pairs) / impostors if impostors else None,
        sum(p != "unknown" for r, p in pairs if r["person"] not in r["scores"]) / guests if guests else None,
        sum(p == "unknown" for _, p in household) / len(household) if household else None,
    )


def bootstrap(rows, params, count, seed):
    if params is None or count <= 0:
        return [None] * 4
    files = defaultdict(list)
    for row in rows:
        files[row["file"]].append(row)
    if len(files) < 2:
        return [None] * 4
    clusters = list(files.values())
    rng = np.random.default_rng(seed)
    values = [[], []]
    for _ in range(count):
        result = rates([row for i in rng.integers(len(clusters), size=len(clusters)) for row in clusters[i]], params)
        for column, value in zip(values, result[:2]):
            if value is not None:
                column.append(value)
    return [bound for column in values for bound in
            (np.quantile(column, (0.025, 0.975)).tolist() if column else [None, None])]


def split(row):
    return "dev" if row["day"] == "d1" else "test"


def perform(args):
    manifest = read_csv(args.manifest)
    if not manifest or len({row["file"] for row in manifest}) != len(manifest):
        raise ValueError("Use one manifest row per recording, with a unique file path.")
    seen_paths = set()
    annotation_map = defaultdict(list)
    for row in read_csv(args.annotations):
        annotation_map[row["file"]].append(row)
    if set(annotation_map) - {row["file"] for row in manifest}:
        raise ValueError("Annotations reference files missing from the manifest.")
    model = WeSpeaker(args.model)
    all_rows = []
    for row in manifest:
        person, role, day = row["person"], row["role"], row["day"]
        if (not re.fullmatch(r"[PG][1-9]\d*", person) or (person.startswith("G") != (role == "guest"))
                or role not in ("enrol", "dev", "test", "guest") or day not in ("d1", "d2")
                or (role in ("enrol", "dev") and day != "d1") or (role == "test" and day != "d2")):
            raise ValueError("Use P/G pseudonyms and the specified day/role split.")
        if args.sanity and not (row.get("source_url") and row.get("license")):
            raise ValueError("Each public sanity WAV needs source_url and license.")
        source = (args.manifest.parent / row["file"]).resolve()
        if source in seen_paths:
            raise ValueError("A recording cannot appear in multiple splits.")
        seen_paths.add(source)
        audio = read_audio(source)
        chunks = list(segments(row, source, audio, annotation_map[row["file"]]))
        if not chunks:
            raise ValueError(f"No approved speech/pause annotations for {source.name}.")
        for mode, length, start, end in chunks:
            item = {**row, "segment": len(all_rows) + 1, "mode": mode, "length_s": length,
                    "start_sample": start, "end_sample": end, "speech_share": 0.0, "status": "short"}
            all_rows.append(item)
            if start < 0 or end - start < 400 or (mode == "command" and length != "whole" and end - start < length * RATE):
                continue
            samples = audio[start:end]
            speech = speech_mask(samples)
            item["speech_share"] = float(speech.mean()) if len(speech) else 0
            if speech.sum() * 0.020 < 0.080 or item["speech_share"] < 0.15:
                item["status"] = "insufficient_speech"
            else:
                item["status"] = "ok"
                item["embedding"] = normalized(model.embed(model.features(samples)))

    prototypes, selected = enrol(all_rows, args.enrol_device, args.enrol_mode, args.enrol_count,
                                 "whole" if args.enrol_mode == "command" else args.enrol_length)
    trials = list(make_trials(all_rows, prototypes))
    development = defaultdict(list)
    cells = defaultdict(list)
    drops = defaultdict(int)
    for row in trials:
        if split(row) == "dev":
            development[row["mode"], row["length_s"]].append(row)
        else:
            cells[tuple(row[field] for field in CONDITION)].append(row)
    for row in all_rows:
        if row["day"] == "d2" and row["status"] != "ok":
            key = tuple(row[field] for field in CONDITION)
            cells.setdefault(key, [])
            drops[key] += 1
    parameters = {key: (fit(rows, 0.01), fit(rows, 0.02)) for key, rows in development.items()}

    score_rows = []
    for row in trials:
        p1, p2 = parameters.get((row["mode"], row["length_s"]), (None, None))
        score_rows.extend({**row, "enrol_device": args.enrol_device, "candidate": person, "cosine": score,
                           "predicted_far1": decisions([row], p1)[0], "predicted_far2": decisions([row], p2)[0]}
                          for person, score in row["scores"].items())

    summary = []
    for key, rows in cells.items():
        p1, p2 = parameters.get(key[-2:], (None, None))
        tar1, far1, _, _ = rates(rows, p1)
        tar2, far2, guest_named, unknown = rates(rows, p2)
        enrolled = [row for row in rows if row["person"] in prototypes]
        genuine, impostor = pair_scores(rows)
        ci = bootstrap(rows, p2, args.bootstrap, args.seed)
        summary.append({
            **dict(zip(CONDITION, key)), "enrol_device": args.enrol_device,
            "n": len(rows), "enrolled_n": len(enrolled), "guest_n": len(rows) - len(enrolled),
            "impostor_trials": len(impostor), "drop_n": drops[key], "eer": equal_error_rate(genuine, impostor),
            "top1": sum(row["top"] == row["person"] for row in enrolled) / len(enrolled) if enrolled else None,
            "guest_named": guest_named, "enrolled_unknown": unknown, "far1_target_tar": tar1,
            "far1_actual_far": far1, "far2_target_tar": tar2, "far2_actual_far": far2,
            "far2_threshold": p2[0] if p2 else None, "far2_margin": p2[1] if p2 else None,
            **dict(zip(("far2_tar_ci_low", "far2_tar_ci_high", "far2_far_ci_low", "far2_far_ci_high"), ci)), "files_n": len({row["file"] for row in rows}),
        })

    shortest = {}
    for row in summary:
        if (row["far2_target_tar"] is not None and row["far2_target_tar"] >= 0.90
                and row["far2_actual_far"] is not None and row["far2_actual_far"] <= 0.02
                and row["guest_n"] and isinstance(row["length_s"], (float, int))):
            key = tuple(row[field] for field in CONDITION[:-1])
            shortest[key] = min(shortest.get(key, row["length_s"]), row["length_s"])
    for row in summary:
        row["shortest_usable_s"] = shortest.get(tuple(row[field] for field in CONDITION[:-1]))

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "segments.csv", SEGMENTS, all_rows)
    write_csv(args.out / "scores.csv", SCORES, score_rows)
    write_csv(args.out / "summary.csv", SUMMARY, summary)
    details = {"model": model.metadata(), "enrollment_segments": selected, "bootstrap_seed": args.seed,
               "dev_thresholds": {f"{m}:{length}": p for (m, length), p in parameters.items()}}
    if args.sanity:
        same, different = pair_scores([row for row in trials if split(row) == "test"])
        passed = (
            len({row["person"] for row in manifest}) >= 3 and len(same) >= 3 and len(different) >= 3
            and np.median(same) > np.median(different)
            and equal_error_rate(same, different) <= 0.20
        )
        details["sanity"] = {"pass": bool(passed), "same_n": len(same), "different_n": len(different),
                             "same_median": float(np.median(same)) if len(same) else None,
                             "different_median": float(np.median(different)) if len(different) else None,
                             "eer": equal_error_rate(same, different),
                             "sources": [{k: row[k] for k in ("file", "source_url", "license")} for row in manifest]}
    (args.out / "evaluation.json").write_text(json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report = ["# Phase 0 evaluation", "", "## Setup", "",
              f"- Enrollment device and source: {args.enrol_device}, {args.enrol_mode}.",
              f"- Selected enrollment segments: {len(selected)}.",
              f"- Held-out condition cells: {len(summary)}.",
              f"- Model: {details['model']['repository']}, revision {details['model']['revision']}, CC BY 4.0.",
              f"- ONNX SHA-256: {details['model']['sha256']}.", "",
              "## Accuracy", "",
              "See summary.csv for cell-level metrics and evaluation.json for the locked day-1 operating points.",
              "The proposed 90% TAR / 2% FAR criterion is reflected in shortest_usable_s.",
              "Check sample counts, guest outcomes and uncertainty before interpreting that field.", "",
              "## Timing and verdict", "",
              "Add timing, quiet-room results and a verdict using the Phase 0 report template."]
    if args.sanity:
        report.extend(["", "## Public speech sanity check", "",
                       f"Outcome: {'PASS' if details['sanity']['pass'] else 'FAIL'}.",
                       "See evaluation.json for counts, scores and source licenses."])
    (args.out / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote {len(all_rows)} segments and {len(summary)} held-out condition cells.")
    return 0 if not args.sanity or details["sanity"]["pass"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--enrol-device")
    parser.add_argument("--enrol-mode", choices=("b1", "command"), default="b1")
    parser.add_argument("--enrol-length", type=float, choices=LENGTHS, default=2)
    parser.add_argument("--enrol-count", type=int, choices=range(5, 11), default=8)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--sanity", action="store_true")
    parser.add_argument("--parity-wav", type=Path)
    parser.add_argument("--numpy-module", help="Importable module exposing fbank(samples, rate)")
    args = parser.parse_args()
    if args.parity_wav:
        if not args.numpy_module:
            parser.error("--parity-wav requires --numpy-module")
        from importlib import import_module
        print(json.dumps(compare_numpy(WeSpeaker(args.model), read_audio(args.parity_wav),
                                       import_module(args.numpy_module).fbank), indent=2))
        return 0
    if not all((args.manifest, args.annotations, args.out, args.enrol_device)) or args.bootstrap < 0:
        parser.error("Evaluation needs --manifest, --annotations, --out and --enrol-device.")
    return perform(args)


if __name__ == "__main__":
    raise SystemExit(main())
