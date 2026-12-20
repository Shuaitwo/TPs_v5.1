"""不依赖研究数据的 V5 边界测试。"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import batch_screening_v5 as batch
import blank_assessment_v5 as blank
import structural_annotation_v5 as annotation
from report import select_peaks


class WorkflowTests(unittest.TestCase):
    def test_precursor_window(self):
        peaks = pd.DataFrame({"peak_id": [1], "rt_start": [4], "rt_end": [6]})
        ms1 = pd.DataFrame({"peak_id": [1], "n_10ppm": [1]})
        scans = [
            dict(precursor_mz=m, isolation_target=m, rt_min=5, scan_id=str(m),
                 isolation_lower=0.5, isolation_upper=0.5, collision_energy=35,
                 parent_scan=None, mz=np.array([50.]), intensity=np.array([5.]))
            for m in [999.99, 1000.01, 1000.011]
        ]
        _, valid, _ = batch.retrieve_ms2(1000., peaks, ms1, scans)
        self.assertEqual(valid.precursor_mz.tolist(), [999.99, 1000.01])

    def test_blank_threshold_and_conflict(self):
        table = pd.DataFrame(dict(
            sample_blank_ratio=[10., 9., 8.], matched_area_ratio=[10., 9., 12.],
            peak_match_status="matched_blank_peak", matched_sample_area=100.,
            blank_corrected_area=10., sample_corrected_area=100.,
        ))
        self.assertEqual(blank.classify_blank(table).blank_decision.tolist(),
                         ["retained", "provisional_exclusion", "review_required"])

    def test_fragment_assignment(self):
        mz = np.array([80., 80.00001])
        _, n = annotation.spectral_cosine(
            mz, np.ones(2), np.array([80.]), np.ones(1), 200., 20
        )
        self.assertEqual(n, 1)
        self.assertFalse(annotation._s9_full_match([80.], [80., 80.00001]))
        self.assertTrue(annotation._s9_full_match([80., 90.], [80., 90.]))

    def test_peak_selection(self):
        candidates = pd.DataFrame(dict(
            sample_id="A", feature_id=list("aabbcc"),
            all_ms2_median_score=[3, 1, 2, 2, 4, 4],
            all_ms2_median_intensity=[5, 90, 10, 30, 40, 40],
            InChIKey=list("ABCDEF"),
        ))
        selected, tied = select_peaks(candidates)
        self.assertEqual(selected.InChIKey.tolist(), ["A", "D"])
        self.assertEqual(tied.InChIKey.tolist(), ["E", "F"])


if __name__ == "__main__":
    unittest.main()
