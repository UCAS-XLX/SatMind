import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location(
    "satmind_tracking_test", Path(__file__).resolve().parents[1] / "satmind" / "tracking.py"
)
tracking = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tracking
spec.loader.exec_module(tracking)


class TestTracking(unittest.TestCase):
    def test_bbox_mask_round_trip(self):
        bbox = (10, 20, 5, 6)
        mask = tracking.bbox_to_mask((100, 100), bbox)
        self.assertEqual(tracking.mask_to_bbox(mask), bbox)

    def test_trajectory_prompt(self):
        prompt = tracking.format_trajectory_prompt([(0, 0, 10, 10), (10, 20, 10, 10)], [0, 2], 100, 100)
        self.assertIn("f0:(0.050,0.050,0.100,0.100)", prompt)
        self.assertIn("(+0.100, +0.200)", prompt)

    def test_tube_shape(self):
        frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(4)]
        masks = [tracking.bbox_to_mask((32, 32), (i + 4, 4, 5, 5)) for i in range(4)]
        image, mask = tracking.build_track_tube(frames, masks, tile_size=16, layout="motion")
        self.assertEqual(image.shape[:2], mask.shape)
        self.assertGreater(mask.sum(), 0)
