# VisionState Phase 0 — outside tester kit

## Quick start

1. Use an existing VisionState microphone stream with assistant pause support, one consenting speaker, Python 3.11+ and a computer on the same LAN. Leave the firmware as it is.
2. On Windows run `run-test.cmd`. On macOS or Linux run `sh /path/to/kit/run-test.sh`. Quote the path if it contains spaces.
3. Choose **Setup**, review the download prompts, then choose **Connect and set conditions**. Supply an existing ESPHome secrets file or use the masked password prompt when recording. Choose **Check stream (5 seconds)** and speak briefly to check the signal.
4. Choose **Record a session**. Keep the same panel, position, phrase, noise and gain across days. Start with the wake mode you already use.
5. On **day 1**, record separate enrollment and development series. On **day 2**, record an independent test series. Aim for 10–12 usable turns in each. An optional **day 3** tests enrollment from multiple days. Repeat for the other wake mode if available.
6. Review candidate pauses. Type `matched` to confirm the proposed unique log matches, or select pauses manually. Exclude failed turns.
7. Choose **Evaluate and review export**. Read the full preview, optionally clear the hardware field and preview again, then export. Share only `local/summary.md`.

## Optional / advanced

Enable the microphone stream and assistant pause feature, leave mute off,
and free the listener slot if another client is using it. Use your configured
wake phrase and a short command in your own language. Start a few seconds
before speaking. Wait for the reply to finish and leave a brief gap before
each new attempt. Files remain in the kit's ignored `local/` directory.
The launcher generates its own manifest and annotations. It can regenerate
them from structured session metadata and saved confirmations. Manual CSVs
are separate.

The five-second stream check is read-only. It reports HTTP errors, silence,
and approximate RMS and peak. The WAV header can declare a supported format.
For declared raw audio the check assumes 16 kHz, mono, signed 16-bit
little-endian PCM. Its format remains unverified. Pilot recording still
requires a compatible WAV stream.

When a device log includes timestamped pause, reply-finished and release
marks, the launcher proposes matches only when both time and duration agree
and each audio pause and logged turn has one possible partner. Shared logs
are checked across reconnect segments. Missing, incomplete and ambiguous
events require manual review. Capture-boundary pauses cannot be selected.
Short network and buffering delays are allowed, so a valid turn with
a large clock offset or unsupported log format may need manual confirmation.
The summary reports how many confirmed pauses had unique firmware matches.

Setup offers CPU dependencies for Python 3.11 through 3.14 on Windows and
Linux x86-64 and Apple Silicon macOS. It selects PyTorch/TorchAudio 2.6.0
for Python 3.11 to 3.12 and 2.11.0 for Python 3.13 to 3.14. Other setups can use a compatible
environment with NumPy, ONNX Runtime, PyYAML, aioesphomeapi and matching
CPU builds of PyTorch and TorchAudio. Start the launcher using that Python.
The pinned WeSpeaker revision and hash are checked in both Setup and the
evaluation path. See [model attribution](MODEL_ATTRIBUTION.md).

### Manual evaluation inputs

Use `protocol/manifest.template.csv` and `protocol/annotations.template.csv`
for advanced use outside the launcher. Each manifest row refers to one local
WAV path relative to the manifest. Use `P1` for the one-speaker test.
The pilot accepts `d1/enrol`, `d1/dev`, `d2/test`, and optional `d3/test`.
Use `dev` or `ha` for wake mode, `on` for B1 pause, and `wake` or `wake-cmd`
for B1 content. Use a single device label and consistent condition values.
For every confirmed B1 pause use an annotation with kind `b1` and its actual
`run_id` from the zeros sidecar. Leave the annotation's start/end fields empty.

Synthetic example only:

```csv
file,person,role,day,device,distance_m,noise,voice,content,ww_mode,pause,mic_gain_note,stream_gain,notes,source_url,license
synthetic.wav,P1,enrol,d1,satellite1,2,quiet,normal,wake-cmd,dev,on,,1,Synthetic example,,
```

Outside the launcher the quiet-room recorder uses minutes:
`--quiet-test 1` records a one-minute control. Do not speak or wake Assist.
Report the longest exact-zero interval and actual recorded duration.
Optional multi-speaker evaluation, the public-speech sanity run and HA
Assist timing are available as separate tools. See
[the extended protocol](protocol/SESSIONS.md) and [the results template](RESULTS_TEMPLATE.md).

The bundled Waveshare YAML is an optional hardware-specific example.
The pilot uses your current firmware. The kit's code is released under the MIT license (see [LICENSE](LICENSE)). The WeSpeaker model license applies to the
separately downloaded weights.

🤖 Prepared with assistance from OpenAI Codex.
