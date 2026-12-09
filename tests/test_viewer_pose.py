from types import SimpleNamespace
import unittest

import numpy as np

from pump_pose.viewer import Viewer
from pump_pose.viewer_geometry import fill_pose, interpolate_pose, project_triad, slerp


class ViewerPoseTest(unittest.TestCase):
    def test_project_anchor_and_axis_endpoints(self):
        k = np.array([[200, 0, 320], [0, 300, 240], [0, 0, 1]])
        pose = np.array([[0, -1, 0, 0.2], [1, 0, 0, -0.1],
                         [0, 0, 1, 1.0], [0, 0, 0, 1.0]])
        pixels, depths = project_triad(k, pose, np.array([0.1, 0.0, 0.0]), 0.04)
        np.testing.assert_allclose(pixels, [[360, 240], [360, 252], [352, 240],
                                            [320 + 40 / 1.04, 240]])
        np.testing.assert_allclose(depths, [1, 1, 1, 1.04])

    def test_interpolation_has_exact_endpoints_and_rigid_midpoint(self):
        first = np.eye(4)
        last = np.array([[-1, 0, 0, 0.4], [0, -1, 0, -0.2],
                         [0, 0, 1, 0.6], [0, 0, 0, 1.0]])
        expected = np.array([[0, -1, 0, 0.2], [1, 0, 0, -0.1],
                             [0, 0, 1, 0.3], [0, 0, 0, 1.0]])
        np.testing.assert_array_equal(interpolate_pose(first, last, 0), first)
        np.testing.assert_array_equal(interpolate_pose(first, last, 1), last)
        np.testing.assert_allclose(interpolate_pose(first, last, 0.5), expected, atol=1e-12)

    def test_slerp_normalizes_general_and_nearly_identical_quaternions(self):
        first = np.array([1., 0, 0, 0])
        for angle in (np.pi / 2, 1e-5):
            last = np.array([np.cos(angle), 0, 0, np.sin(angle)])
            for fraction in np.linspace(0, 1, 9):
                self.assertAlmostEqual(np.linalg.norm(slerp(first, last, fraction)), 1.0)
            np.testing.assert_allclose(slerp(first, last, 0.5), slerp(first, -last, 0.5))

    def test_fill_uses_nearest_actual_frames_and_holds_one_sided_gap(self):
        first, last = np.eye(4), np.eye(4)
        last[0, 3] = 4
        observed = {0: np.eye(4), 1: first, 5: last}
        result, label = fill_pose([0, 1, 2, 5, 7], 2, observed.get, lambda: False)
        self.assertEqual(label, "interpolated")
        self.assertEqual(result[0, 3], 1)
        result, label = fill_pose([0, 1, 2, 5, 7], 4, observed.get, lambda: False)
        self.assertEqual(label, "held")
        np.testing.assert_array_equal(result, last)
        self.assertIsNone(fill_pose([1, 2, 3], 1, {}.get, lambda: False))

    def test_disabling_fill_keeps_raw_pose_and_failed_status(self):
        viewer = Viewer.__new__(Viewer)
        viewer.sequence = SimpleNamespace(ids=[2])
        viewer.index = 0
        viewer.mode = None
        viewer.entries = {2: ({"status": "weak_fit", "pose": None}, None)}
        replacement = np.eye(4)
        viewer.pose_fills = {2: (replacement, "held")}
        displayed_status = []
        viewer.info = SimpleNamespace(set=displayed_status.append)
        viewer.fill_missing = SimpleNamespace(get=lambda: True)
        pose, _ = viewer.frame_pose()
        self.assertIsNone(pose)
        self.assertIs(viewer.display_pose(pose)[0], replacement)
        viewer.show_status(2)
        viewer.fill_missing = SimpleNamespace(get=lambda: False)
        self.assertEqual(viewer.display_pose(pose), (None, None))
        self.assertIs(viewer.display_pose(replacement)[0], replacement)
        viewer.show_status(2)
        self.assertEqual(displayed_status, ["000002  •  weak_fit", "000002  •  weak_fit"])
