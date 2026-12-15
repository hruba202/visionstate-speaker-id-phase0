from array import array
import sys
import unittest

from analyse_zero_runs import Run, ZeroRuns


def pcm(*samples):
    data = array("h", samples)
    if sys.byteorder != "little":
        data.byteswap()
    return data.tobytes()


class ZeroRunsTests(unittest.TestCase):
    def test_exact_threshold_and_below(self):
        detector = ZeroRuns(3)
        detector.feed(pcm(5, 0, 0, -1, 0, 0, 0, 1))
        detector.finish()
        self.assertEqual(detector.runs, [Run(4, 7)])

    def test_run_across_chunks_reports_once(self):
        starts, ends = [], []
        detector = ZeroRuns(3, starts.append, ends.append)
        detector.feed(pcm(1, 0, 0))
        self.assertEqual(starts, [])
        detector.feed(pcm(0, 0))
        detector.feed(pcm(0, 1))
        self.assertEqual(starts, [1])
        self.assertEqual(ends, [Run(1, 6)])

    def test_start_and_end_of_file(self):
        detector = ZeroRuns(2)
        detector.feed(pcm(0, 0, 2, 0, 0, 0))
        detector.finish()
        detector.finish()
        self.assertEqual(detector.runs, [Run(0, 2), Run(3, 6)])
        self.assertEqual(detector.longest, Run(3, 6))

    def test_longest_below_threshold(self):
        detector = ZeroRuns(4)
        detector.feed(pcm(0, 0))
        detector.finish()
        self.assertEqual(detector.runs, [])
        self.assertEqual(detector.longest, Run(0, 2))


if __name__ == "__main__":
    unittest.main()
