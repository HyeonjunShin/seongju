import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python/module_detection'))
from runtime_detector import Detector


class PipelineDetectorTest(unittest.TestCase):
    def test_pipeline_outputs_are_used_in_original_coordinates(self):
        class Session:
            def run(self, names, inputs):
                assert inputs['rgb'].shape == (1, 530, 848, 3)
                masks = np.zeros((2, 530, 848), dtype=bool)
                masks[0, 10, 20] = True
                return [np.array([[20, 10, 40, 30], [0, 0, 1, 1]], np.float32),
                        np.array([0.95, 0.05]), np.array([1, 1]),
                        np.array([0.9, 0.1]), np.array([True, False]), masks]
        detector = Detector.__new__(Detector)
        detector.pipeline_input = True
        detector.session = Session()
        detector.conf_threshold = 0.1
        objects = detector.detect(np.zeros((530, 848, 3), np.uint8))
        self.assertEqual(len(objects), 1)
        np.testing.assert_array_equal(objects[0].bbox, [20, 10, 40, 30])
        self.assertTrue(objects[0].mask[10, 20])
        self.assertTrue(objects[0].occluded)
        self.assertAlmostEqual(objects[0].occlusion_score, 0.9)


if __name__ == '__main__':
    unittest.main()
