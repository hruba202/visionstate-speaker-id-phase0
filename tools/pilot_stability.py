"""Report same-speaker B1 score stability for one wake-word mode."""
import argparse
import json
from pathlib import Path

import numpy as np

from eval_speakers import normalized, read_audio, read_csv, segments, speech_mask
from wespeaker_reference import WeSpeaker


def reference(clips, count, exclude=None):
    ranked = sorted((clip for clip in clips if clip[0] != exclude),
                    key=lambda clip: (-clip[1], clip[0]))
    if len(ranked) < count:
        raise ValueError(f"Need {count} eligible reference clips after exclusions.")
    return normalized(np.mean([clip[2] for clip in ranked[:count]], axis=0))


def summary(scores):
    quantiles = np.quantile(scores, [0, .25, .5, .75, 1])
    return {"n": len(scores), **dict(zip(("min", "q1", "median", "q3", "max"), map(float, quantiles)))}


def run(model, manifest, annotations, mode, count):
    from collections import defaultdict
    groups = defaultdict(list)
    approved = defaultdict(list)
    for row in read_csv(annotations):
        approved[row["file"]].append(row)
    persons, devices, paths = set(), set(), set()
    for row in read_csv(manifest):
        if row["ww_mode"] != mode or row["pause"] != "on":
            continue
        key = (row["day"], row["role"])
        if key not in (("d1", "enrol"), ("d1", "dev"), ("d2", "test"), ("d3", "test")):
            raise ValueError("Use d1 enrol, d1 dev, d2 test and optional d3 test.")
        path = (manifest.parent / row["file"]).resolve()
        if path in paths:
            raise ValueError("A WAV cannot occur in more than one group.")
        paths.add(path)
        persons.add(row["person"])
        devices.add(row["device"])
        audio = read_audio(path)
        for _, length, start, end in segments(row, path, audio, approved[row["file"]]):
            if length not in (1, 1.5) or start < 0:
                continue
            pcm = audio[start:end]
            speech = speech_mask(pcm)
            if speech.sum() >= 4 and speech.mean() >= .15:
                groups[(*key, length)].append(((str(path), start), float(speech.mean()),
                    normalized(model.embed(model.features(pcm)))))
    if len(persons) != 1 or len(devices) != 1:
        raise ValueError("Provide one participant and one device in this pilot.")
    results = {}
    for length in (1, 1.5):
        d1 = groups["d1", "enrol", length]
        dev = groups["d1", "dev", length]
        d2 = groups["d2", "test", length]
        d3 = groups["d3", "test", length]
        if not dev:
            raise ValueError(f"No eligible d1 development clips at {length} s.")
        r1, r2 = reference(d1, count), reference(d2, count)
        metrics = {
            "d1_to_d1": summary([float(v @ r1) for _, _, v in dev]),
            "d1_to_d2": summary([float(v @ r1) for _, _, v in d2]),
            "d2_to_d1": summary([float(v @ r2) for _, _, v in dev]),
            "d2_leave_one_out": summary([float(v @ reference(d2, count, i)) for i, _, v in d2]),
        }
        if d3:
            # Keep the reference size fixed and represent both days equally.
            r12 = normalized(reference(d1, count // 2) + reference(d2, count // 2))
            metrics.update({
                "d1_to_d3": summary([float(v @ r1) for _, _, v in d3]),
                "d2_to_d3": summary([float(v @ r2) for _, _, v in d3]),
                "d1_d2_to_d3": summary([float(v @ r12) for _, _, v in d3]),
            })
        results[str(length)] = metrics
    return {"mode": mode, "reference_clips": count, "model": model.metadata(), "windows_s": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--ww-mode", required=True, choices=("dev", "ha"))
    parser.add_argument("--reference-clips", type=int, choices=(6, 8, 10), default=8)
    args = parser.parse_args()
    result = run(WeSpeaker(args.model), args.manifest, args.annotations, args.ww_mode, args.reference_clips)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
