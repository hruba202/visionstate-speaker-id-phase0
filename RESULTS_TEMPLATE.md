# VisionState Phase 0 results

Share this summary without recordings, voice embeddings or credentials.

## Setup

- Hardware / microphone (optional free-text description without identifiers):
- ESPHome version and VisionState firmware commit:
- Approximate whole hours between day 1 and day 2:
- Wake phrase and language:
- Distance, noise, codec gain and stream gain:
- Participants and recording days (counts only):
- Model revision and runtime:
- Deviations from the guide:

## Capture and timing

| Check | On device | Home Assistant |
| --- | --- | --- |
| Valid turns and excluded turns | | |
| Wake detection to firmware pause, median and range | | |
| Reply finished to stream release, median and range | | |
| Exact-zero pause and return of microphone audio | | |

For the HA mode, specify whether detection time means the device received
the detection event or the timestamp came from HA Assist debug. If available,
report the estimated audio/log offset and the name-ready time relative to
intent start, including measured publish delay. A display of digital silence
in a player does not establish exact-zero PCM. Use the zero-run analysis.

- Quiet-room control: actual WAV duration, longest exact-zero run, result.
- Other checks: mute, playback echo, interrupted runs or follow-up behavior.

## One-speaker pilot

Enter cosine median, interquartile range and sample count for each cell.
A single-speaker result describes repeatability on the tested hardware.

| Mode | Window | d1 → d1 dev | d2 within-day (leave one out) | d1 → d2 | d2 → d1 dev | d1 → d3 | d2 → d3 | d1+d2 → d3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| On device | 1 s | | | | | | | |
| On device | 1.5 s | | | | | | | |
| Home Assistant | 1 s | | | | | | | |
| Home Assistant | 1.5 s | | | | | | | |

## Multi-speaker extension, if run

- Enrolled speakers, held-out speakers, eligible clips and dropped clips:
- EER and closed-set top-1:
- TAR and observed FAR at locked day-one 1% and 2% operating points:
- Guest naming and known-speaker unknown rate:
- Counts and confidence intervals per condition:
- Shortest qualifying B1 window and command-audio comparison:

## Findings

- What worked:
- What changed across days or modes:
- What remains uncertain:
- Reproducible issue, if any:

Model attribution: WeSpeaker VoxCeleb ResNet34-LM, CC BY 4.0,
[official model card](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM).

🤖 Prepared with assistance from OpenAI Codex.
