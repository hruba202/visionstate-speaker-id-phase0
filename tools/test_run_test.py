import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import run_test as app


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.session = self.base / "sessions" / "session"
        self.session.mkdir(parents=True)
        app.save_json(self.session / "session.json", dict(device="private-device", distance=2, noise="quiet",
                      gain=1, person="P1", ww_mode="dev", day="d1", role="enrol"))

    def fixture(self, name, runs, log=False):
        path = self.session / (name + ".wav")
        path.touch()
        app.save_json(path.with_suffix(".json"), {"samples": 40000, "device_log": "session.devlog" if log else None,
                      "start_wall_iso": "2026-12-10T08:30:00+01:00"})
        app.csv_output(path.with_suffix(".zeros.csv"), ("run_id", "start_sample", "end_sample"),
                       [dict(run_id=i, start_sample=a, end_sample=b) for i,a,b in runs])
        if log:
            (self.session / "session.devlog").write_text("Ambiguous shared log\n")
        return path

    def choose(self, path, *answers):
        with patch("builtins.input", side_effect=answers), contextlib.redirect_stdout(io.StringIO()):
            return app.confirm_pauses(path)

    def test_setup_selects_cpu_pair_for_python_version(self):
        for version, release in (((3, 11), "2.6.0"), ((3, 12), "2.6.0"),
                                 ((3, 13), "2.11.0"), ((3, 14), "2.11.0")):
            with self.subTest(version=version):
                pair, _ = app.install_commands("python", "Windows", "AMD64", version)
                self.assertIn(f"torch=={release}", pair)
                self.assertIn(f"torchaudio=={release}", pair)
                self.assertIn("https://download.pytorch.org/whl/cpu", pair)
        self.assertIsNone(app.install_commands("python", "Windows", "ARM64", (3, 14)))
        self.assertIsNone(app.install_commands("python", "Linux", "x86_64", (3, 15)))

    def test_valid_series(self):
        self.assertEqual(app.validated_session("ha", "4"), ("d3", "test"))
        for mode, series in (("other","1"), ("dev","5")):
            with self.assertRaises(ValueError):
                app.validated_session(mode, series)

    def test_zero_and_no_log(self):
        empty = self.fixture("empty", [])
        self.assertEqual(self.choose(empty), [])
        path = self.fixture("test", [(1, 2000, 4000)])
        self.assertFalse(app.candidate_pauses(path)[1])
        self.assertEqual(self.choose(path, ""), [])
        self.assertEqual(self.choose(path, "1", ""), [1])

    def test_incomplete_ambiguous_reconnect_and_exclusions(self):
        first = self.fixture("first", [(1, 2000, 4000), (2, 6000, 8000), (3, 38000, 40000)], True)
        second = self.fixture("second", [(1, 0, 4000), (2, 6000, 8000)], True)
        self.assertEqual(self.choose(first, ""), [])
        self.assertEqual(self.choose(first, "all", "2"), [1])
        self.assertEqual(self.choose(second, "all", ""), [2])
        with self.assertRaises(ValueError):
            self.choose(second, "1")

    def test_inputs_idempotent_and_manual_files_untouched(self):
        p = self.fixture("first", [(2, 2000, 4000)])
        app.save_json(p.with_suffix(".review.json"), {"accepted_run_ids": [2]})
        manual = self.base / "manifest.csv"
        manual.write_text("manual")
        app.generate_inputs(self.base)
        first = (self.base / "launcher-annotations.csv").read_bytes()
        app.generate_inputs(self.base)
        self.assertEqual((self.base / "launcher-annotations.csv").read_bytes(), first)
        self.assertEqual(manual.read_text(), "manual")
        row, = app.read_csv(self.base / "launcher-annotations.csv")
        self.assertEqual(row["run_id"], "2")
        self.assertTrue(row["file"].startswith("sessions/"))

    def test_privacy_and_hours(self):
        from datetime import datetime
        a = datetime.fromisoformat("2026-12-10T08:30:00+01:00")
        b = datetime.fromisoformat("2026-12-11T09:10:00+01:00")
        hours = app.elapsed_hours({("dev","d1","dev"): [a], ("dev","d2","test"): [b]}, "dev")
        self.assertEqual(hours, 25)
        forbidden = {"private-device", "satellite.local", "secret-user"}
        for value in ("private-device", "satellite.local", "192.0.2.1", "take.wav",
                      "2026-12-11", "20261211-091000", "C:/recordings", "secret-user"):
            with self.assertRaises(ValueError, msg=value):
                app.hardware_text(value, forbidden)
        hardware = app.hardware_text("Waveshare 3.5 inch ES8311", forbidden)
        metric = {"median":.81,"q1":.76,"q3":.86,"n":11,"host":"leaky.local", "file":"private.wav"}
        result = {"dev": {"windows_s": {k: {"d1_to_d2": metric} for k in ("1","1.5")}}}
        text = app.render_summary(result, {"dev": (2,"quiet",1)}, {"dev": hours}, hardware)
        for value in ("leaky.local","private.wav","2026", "private-device"):
            self.assertNotIn(value,text)
        self.assertIn("25 hours",text)
        self.assertIn(hardware,text)
        self.assertNotIn(hardware,app.render_summary(result, {"dev": (2,"quiet",1)}, {"dev": hours}))

    def test_hardware_abbreviations_and_rule_specific_errors(self):
        for text in ("Waveshare rev. 2, ext. mic.", "Waveshare 3.5 in.", "Mic e.g. ES8311."):
            self.assertEqual(app.hardware_text(text, set()), text)
        for text, rule in (
            ("C:/recordings", "Path rule"), ("recording.wav", "Path rule"),
            ("192.0.2.1", "IP rule"), ("2001:db8::1", "IP rule"),
            ("2026-12-11", "Date/time rule"), ("17:32", "Date/time rule"),
            ("private-device.", "Known local value rule"),
            ("satellite.example.", "Known local value rule"),
        ):
            with self.assertRaisesRegex(ValueError, rule):
                app.hardware_text(text, {"private-device", "satellite.example"})

    def test_export_previews_full_summary_and_can_clear_hardware(self):
        rows = [dict(ww_mode="dev", day=d, role=r, device="test-node",
                     file=f"{d}-{r}.wav", distance_m=2, noise="quiet", stream_gain=None)
                for d, r in (("d1","enrol"), ("d1","dev"), ("d2","test"))]
        counts = {f"{d} {r} {length}": 10 for d, r in (("d1","enrol"), ("d1","dev"), ("d2","test"))
                  for length in ("1s","1.5s")}
        stat = dict(median=.8, q1=.7, q3=.9, n=10)
        result = dict(windows_s={length: {"d1_to_d2": stat} for length in ("1","1.5")})
        child = [SimpleNamespace(returncode=0, stdout=json.dumps(item)) for item in (counts, result)]
        settings = {"host": "sensor.example", "device": "test-node"}
        for row in rows:
            app.save_json((self.base / row["file"]).with_suffix(".json"), {"host": "sensor.example"})
            app.save_json((self.base / row["file"]).with_suffix(".review.json"), {"accepted_run_ids": [1], "log_matched_run_ids": [1]})
        output = io.StringIO()
        with (patch.object(app, "LOCAL", self.base),
              patch.object(app, "generate_inputs", return_value=(rows, {})),
              patch.object(app.subprocess, "run", side_effect=child),
              patch("builtins.input", side_effect=["Sample board", "c", "e"]),
              contextlib.redirect_stdout(output)):
            app.evaluate(settings, Path("python"), Path("model.onnx"))
        exported = (self.base / "summary.md").read_text(encoding="utf-8")
        self.assertIn("Sample board", output.getvalue())
        self.assertEqual(output.getvalue().count("# VisionState Phase 0"), 2)
        self.assertNotIn("Sample board",exported)
        self.assertNotIn("test-node",exported)
        self.assertIn("0.800", exported)
        self.assertNotIn("\u00e2\u20ac", exported)
        self.assertNotIn("\u0111\u017a", exported)
        self.assertIn("Phase 0 \u2014 single-speaker pilot", exported)
        self.assertIn("Day 1 \u2192 day 2", exported)
        self.assertIn("\U0001f916 Prepared with assistance from OpenAI Codex.", exported)

    def test_friendly_recovery(self):
        self.assertIn("9 test turns",app.pilot_error("ValueError: Need 8 eligible reference clips after exclusions."))
        self.assertTrue(any("d2 test" in line for line in app.missing_clips({"d2 test 1s": 8})))


if __name__ == "__main__":
    unittest.main()
