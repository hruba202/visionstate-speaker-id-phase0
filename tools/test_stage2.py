import contextlib
from datetime import datetime, timedelta, timezone
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import pause_matching as match
import run_test as app
import stream_check as stream


BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)
START = BASE.timestamp()


def event(seconds, uptime, name):
    wall = (BASE + timedelta(seconds=seconds)).isoformat()
    return f"{wall} \x1b[0;33m[W][va:1]: ms={uptime} {name}\x1b[0m"


def turn(seconds):
    return [event(seconds, round(seconds * 1000), "stream_paused"),
            event(seconds + .9, round(seconds * 1000) + 900, "reply_finished"),
            event(seconds + 1, round(seconds * 1000) + 1000, "stream_released")]


def candidate(seconds, duration=1):
    return (round(seconds * 16000), round((seconds + duration) * 16000), duration, True)


class MatchingTests(unittest.TestCase):
    def test_selects_unique_turn_by_time_and_duration_not_order(self):
        logs = match.logged_pauses(turn(2) + turn(6))
        segments = {"wav": ("log", START, 160000, {5: candidate(6.15), 9: candidate(2.15), 11: candidate(4.0)})}
        matched, statuses = match.match_segments(segments, {"log": logs})
        self.assertEqual(matched, {"wav": {5, 9}})
        self.assertIn("no complete", statuses["wav", 11])

    def test_ambiguity_across_reconnected_segments(self):
        logs = match.logged_pauses(turn(2))
        segments = {"first": ("log", START, 80000, {1: candidate(2.1)}),
                    "second": ("log", START + 1, 80000, {1: candidate(1.2)})}
        matched, statuses = match.match_segments(segments, {"log": logs})
        self.assertEqual(matched, {})
        self.assertTrue(all("ambiguous" in text for text in statuses.values()))

    def test_unique_matches_on_distinct_reconnects(self):
        logs = match.logged_pauses(turn(2) + turn(12))
        segments = {"first": ("log", START, 80000, {1: candidate(2.1)}),
                    "second": ("log", START + 10, 80000, {1: candidate(2.1)})}
        self.assertEqual(match.match_segments(segments, {"log": logs})[0], {"first": {1}, "second": {1}})

    def test_boundary_incomplete_error_and_wrong_duration_stay_unmatched(self):
        complete = turn(2)
        failed = [turn(5)[0], event(5.5, 5500, "on_error"), *turn(5)[1:]]
        partial = [turn(8)[0]]
        logs = match.logged_pauses(complete + failed + partial)
        segments = {"wav": ("log", START, 160000, {1: candidate(2.1, 1.4),
                 2: candidate(5.1), 3: candidate(8.1), 4: (0,16000,1,False)})}
        matched, statuses = match.match_segments(segments, {"log": logs})
        self.assertFalse(matched)
        self.assertIn("incomplete", statuses["wav", 2])
        self.assertIn("incomplete", statuses["wav", 3])
        self.assertNotIn(("wav", 4), statuses)
        crossing = {"new": ("log", START + 2.1, 64000, {1: candidate(.1)})}
        self.assertFalse(match.match_segments(crossing, {"log": logs})[0])

    def test_review_persists_only_confirmed_log_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            wav = directory / "segment.wav"
            wav.touch()
            app.save_json(wav.with_suffix(".json"), {"start_wall_iso": BASE.isoformat(), "samples": 80000,
                          "device_log": "session.devlog"})
            app.csv_output(wav.with_suffix(".zeros.csv"), ("run_id", "start_sample", "end_sample"),
                           [{"run_id": 7, "start_sample": 33600, "end_sample": 49600}])
            (directory / "session.devlog").write_text("\n".join(turn(2)), encoding="utf-8")
            with patch("builtins.input", side_effect=["matched", ""]), contextlib.redirect_stdout(io.StringIO()):
                app.review(directory)
            self.assertEqual(app.read_json(wav.with_suffix(".review.json")),
                             {"accepted_run_ids": [7], "log_matched_run_ids": [7], "firmware_timing_verified": True})


class FakeResponse(io.BytesIO):
    def __init__(self, body, status, content_type):
        super().__init__(body)
        self.status, self.content_type = status, content_type

    def getheader(self, name, default=None):
        return self.content_type


class StreamTests(unittest.TestCase):
    def check(self, body=b"", status=200, content_type="audio/wav"):
        from unittest.mock import Mock
        conn = Mock()
        conn.getresponse.return_value = FakeResponse(body, status, content_type)
        with patch.object(stream.http.client, "HTTPConnection", return_value=conn) as factory:
            message = stream.probe("example.invalid", 8081, "tester", "not-a-real-password")
        factory.assert_called_once_with("example.invalid", 8081, timeout=5)
        conn.request.assert_called_once()
        conn.close.assert_called_once()
        self.assertNotIn("not-a-real-password", message)
        return message

    def wav(self, rate=16000):
        output = io.BytesIO()
        with wave.open(output, "wb") as file:
            file.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            file.writeframes(b"\x00\x10" * 80000)
        return output.getvalue()

    def test_wav_verified_and_five_seconds(self):
        result = self.check(self.wav())
        self.assertIn("5.00 s", result)
        self.assertIn("WAV header verified", result)
        self.assertIn("RMS", result)

    def test_raw_assumed_only_and_silent(self):
        result = self.check(b"\0" * 160000, content_type="application/octet-stream")
        self.assertIn("Format unverified", result)
        self.assertIn("digital silence", result)

    def test_hints_for_statuses_formats_and_empty_response(self):
        for status, hint in ((409, "busy"), (401, "Authentication"), (404, "endpoint unavailable")):
            self.assertIn(hint, self.check(status=status))
        self.assertIn("no audio", self.check())
        self.assertIn("format differs", self.check(self.wav(8000)))
        self.assertIn("neither", self.check(b"<html>not an audio stream</html>", content_type="text/html"))

    def test_timeout_hint_without_network(self):
        with patch.object(stream.http.client, "HTTPConnection") as factory:
            factory.return_value.request.side_effect = TimeoutError
            result = stream.probe("example.invalid", 8081, "tester", "stub")
        self.assertIn("timed out", result)


if __name__ == "__main__":
    unittest.main()
