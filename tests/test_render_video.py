from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pump_pose.__main__ import main
from pump_pose.data import write_image
from pump_pose.render_video import RGBFrames


def frame_count(path):
    video = cv2.VideoCapture(str(path))
    try:
        count = 0
        while video.read()[0]:
            count += 1
        return count
    finally:
        video.release()


class RenderVideoTest(unittest.TestCase):
    def test_render_three_synthetic_frames_as_h264(self):
        ffmpeg = shutil.which(os.environ.get("PNP_TEST_FFMPEG", "ffmpeg"))
        if ffmpeg is None:
            self.skipTest("Requires FFmpeg with libx264 on PATH or in PNP_TEST_FFMPEG")
        with TemporaryDirectory() as folder:
            root = Path(folder)
            rgb = root / "rgb"
            depth = root / "depth"
            rgb.mkdir()
            depth.mkdir()
            for index in range(3):
                write_image(rgb / f"{index:06d}.png", np.full((101, 161, 3), 40 + index * 15, np.uint8))
                write_image(depth / f"{index:06d}.png", np.full((101, 161), 1000, np.uint16))
            intrinsics = root / "cam_K.txt"
            np.savetxt(intrinsics, [[130, 0, 80], [0, 130, 50], [0, 0, 1]])
            pose = np.eye(4)
            pose[2, 3] = 1
            valid = {"pose": pose.tolist(), "status": "ok"}
            missing = {"pose": None, "status": "weak_fit"}
            arguments = [
                "render-video", "--checkpoint", str(root / "model.pt"), "--intrinsics", str(intrinsics),
                "--anchor", "0", "0", "0", "--no-mesh", "--ffmpeg", ffmpeg, "--device", "cpu",
            ]
            output = root / "preview.mp4"
            result_log, progress_log = StringIO(), StringIO()
            argv = ["pump_pose", *arguments, "--frames", str(rgb), "--out", str(output)]
            with patch("pump_pose.model.load_model", return_value=(None, {})), \
                 patch("pump_pose.model.predict_frame", side_effect=[(valid, None), (missing, None), (valid, None)]) as inference, \
                 patch("sys.argv", argv), \
                 redirect_stdout(result_log), redirect_stderr(progress_log):
                status = main()
            self.assertEqual(status, 0, progress_log.getvalue())
            self.assertEqual(inference.call_count, 3)
            self.assertTrue(output.is_file())
            self.assertEqual(frame_count(output), 3)
            self.assertEqual([index for index, _ in RGBFrames(output, 1, 2)], [1, 2])
            log = output.with_suffix(".log").read_text(encoding="utf-8")
            self.assertIn("weak_fit | displayed interpolated", log)
            self.assertIn("Finished: 3 frames", log)
            self.assertIn("3/3", progress_log.getvalue())
            metadata = subprocess.run(
                [ffmpeg, "-hide_banner", "-i", str(output), "-f", "null", "-"],
                text=True, capture_output=True, check=True,
            ).stderr
            source_stream = next(line for line in metadata.splitlines() if "Video: h264" in line)
            self.assertIn("yuv420p", source_stream)
            self.assertIn("162x102", source_stream)
