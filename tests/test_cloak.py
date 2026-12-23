from contextlib import ExitStack
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from invisibility_cloak import cloak as app

WALL_PHOTO = Path(__file__).resolve().parents[1] / "ref" / "IMG_20261220_204125474.jpg"


def hsv_frame(hsv, shape=(100, 100)):
    return cv2.cvtColor(np.full((*shape, 3), hsv, np.uint8), cv2.COLOR_HSV2BGR)


class CloakTests(unittest.TestCase):
    def test_yellow_cloth_kept_and_room_rejected(self):
        # Colours measured live on the laptop webcam.
        examples = [((20, 130, 112), True),    # cloth
                    ((19, 80, 145), True),     # cloth washed out by the room light
                    ((19, 103, 134), True),    # cloth, lower part
                    ((30, 7, 163), False),     # white wall
                    ((100, 16, 90), False),    # plastic chair cover
                    ((24, 13, 95), False),     # grey cloth ends
                    ((6, 23, 83), False),      # skin
                    ((95, 45, 67), False),     # dark jacket
                    ((60, 200, 200), False),   # green
                    ((22, 200, 40), False)]    # too dark
        for hsv, expected in examples:
            with self.subTest(hsv=hsv):
                self.assertEqual(bool(app.cloth_alpha(hsv_frame(hsv))[50, 50]), expected)

    def test_paper_preset(self):
        # Colours measured on the webcam: paper reads faintly blue, the wall warm.
        paper = app.PRESETS["paper"]
        examples = [((110, 32, 157), True),    # A4 paper
                    ((106, 20, 140), True),    # paper in shade
                    ((28, 12, 166), False),    # white wall
                    ((24, 212, 169), False),   # yellow wall
                    ((10, 33, 96), False),     # skin
                    ((110, 200, 150), False),  # vivid blue clothing
                    ((110, 30, 60), False)]    # dark blue-grey
        for hsv, expected in examples:
            with self.subTest(hsv=hsv):
                self.assertEqual(bool(app.cloth_alpha(hsv_frame(hsv), paper)[50, 50]), expected)

    def test_herringbone_weave_is_filled(self):
        # Alternating yellow and white stripes, like the cloth's weave.
        frame = hsv_frame((22, 170, 200), (120, 120))
        frame[:, ::4] = (235, 240, 245)
        alpha = app.cloth_alpha(frame)
        self.assertEqual(alpha[20:100, 20:100].min(), 1)

    @unittest.skipUnless(WALL_PHOTO.exists(), "reference wall photo not present")
    def test_cream_wall_is_never_keyed(self):
        # Upper part of the photo: plain cream wall and the top of the monitor. The
        # wooden desk below is left out: at the default yellow cut-off it is keyed,
        # which is why the README says to use --sat-min 90 in that room.
        img = cv2.resize(cv2.imread(str(WALL_PHOTO)), (1200, 675))[:280]
        for name, key in app.PRESETS.items():
            with self.subTest(preset=name):
                self.assertLess(app.cloth_alpha(img, key).mean(), 0.005)

    def test_red_preset_wraps_hue(self):
        hsv = np.full((80, 80, 3), (179, 230, 160), np.uint8)
        hsv[:, 40:, 0] = 1
        alpha = app.cloth_alpha(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), app.PRESETS["red"])
        self.assertEqual(alpha.min(), 1)

    def test_cleanup_removes_speckle_and_feathers_edges(self):
        frame = np.zeros((80, 80, 3), np.uint8)
        frame[20:60, 20:60] = hsv_frame((22, 150, 200), (40, 40))
        frame[5, 5] = frame[40, 40]
        alpha = app.cloth_alpha(frame)
        self.assertEqual(alpha[5, 5], 0)
        self.assertEqual(alpha[40, 40], 1)
        self.assertTrue(np.any((alpha > 0) & (alpha < 1)))

    def test_composite_blend_and_shape_validation(self):
        frame = np.zeros((4, 4, 3), np.uint8)
        background = np.full_like(frame, 200)
        output = app.composite(frame, background, np.full((4, 4), 0.25))
        np.testing.assert_array_equal(output, np.full_like(frame, 50))
        with self.assertRaises(ValueError):
            app.composite(frame, background[:2], np.zeros((4, 4)))

    def test_countdown_median_and_recapture(self):
        capture = app.BackgroundCapture(countdown=2, samples=3)
        frame = np.full((4, 4, 3), 40, np.uint8)
        capture.start(10)
        self.assertFalse(capture.update(frame, 11.9))
        self.assertFalse(capture.update(frame, 12))
        self.assertFalse(capture.update(np.full_like(frame, 255), 12.1))
        self.assertTrue(capture.update(frame, 12.2))
        np.testing.assert_array_equal(capture.background, frame)
        self.assertFalse(capture.active)


class AppTests(unittest.TestCase):
    def setup_app(self, stack):
        stack.enter_context(patch.object(app.sys, "platform", "linux"))
        camera = stack.enter_context(patch.object(cv2, "VideoCapture")).return_value
        camera.isOpened.return_value = True
        frame = np.full((120, 160, 3), (100, 40, 20), np.uint8)
        frame[:, :80] = (30, 20, 10)
        camera.read.return_value = (True, frame)
        for name in ("namedWindow", "resizeWindow", "destroyWindow", "createTrackbar"):
            stack.enter_context(patch.object(cv2, name))
        stack.enter_context(patch.object(app, "chip"))
        show = stack.enter_context(patch.object(cv2, "imshow"))
        destroy = stack.enter_context(patch.object(cv2, "destroyAllWindows"))
        keys = stack.enter_context(patch.object(cv2, "waitKey", return_value=ord("q")))
        stack.enter_context(patch.object(cv2, "getWindowProperty", return_value=1))
        return camera, frame, show, destroy, keys

    def test_self_test_never_opens_camera(self):
        with patch.object(cv2, "VideoCapture") as camera:
            self.assertEqual(app.run(["--self-test"]), 0)
            camera.assert_not_called()

    def test_cloth_replaced_by_captured_background(self):
        with ExitStack() as stack:
            camera, background, show, destroy, keys = self.setup_app(stack)
            cloth = hsv_frame((22, 150, 200), (120, 160))
            camera.read.side_effect = [(True, background), (True, cloth)]
            keys.side_effect = [-1, ord("q")]
            blend = stack.enter_context(patch.object(app, "composite", wraps=app.composite))
            self.assertEqual(app.run(["--countdown", "0", "--samples", "1"]), 0)
            np.testing.assert_array_equal(blend.call_args.args[1], cv2.flip(background, 1))
            self.assertEqual(blend.call_args.args[2].min(), 1)
            camera.release.assert_called_once()
            destroy.assert_called_once()

    def test_mask_sliders_change_the_key(self):
        with ExitStack() as stack:
            camera, frame, show, destroy, keys = self.setup_app(stack)
            keys.side_effect = [ord("m"), -1, ord("q")]
            values = {"Hue low": 1, "Hue high": 2, "Sat min": 3, "Sat max": 5, "Val min": 4}
            stack.enter_context(patch.object(cv2, "getTrackbarPos",
                                             side_effect=lambda name, _: values[name]))
            alpha = stack.enter_context(patch.object(app, "cloth_alpha", wraps=app.cloth_alpha))
            self.assertEqual(app.run(["--countdown", "0", "--samples", "1"]), 0)
            self.assertEqual(alpha.call_args.args[1], app.ColorKey(1, 2, 3, 4, s_max=5))

    def test_camera_errors_release_resources(self):
        for failure in ("open", "read"):
            with self.subTest(failure=failure), ExitStack() as stack:
                camera, frame, show, destroy, keys = self.setup_app(stack)
                if failure == "open":
                    camera.isOpened.return_value = False
                else:
                    camera.read.return_value = (False, None)
                self.assertEqual(app.run([]), 1)
                camera.release.assert_called()

    def test_invalid_settings(self):
        for args in (["--samples", "0"], ["--hue", "10", "200"], ["--sat-min", "300"]):
            with self.subTest(args=args), patch.object(cv2, "VideoCapture") as camera:
                with self.assertRaises(SystemExit) as error:
                    app.run(args)
                self.assertEqual(error.exception.code, 2)
                camera.assert_not_called()


if __name__ == "__main__":
    unittest.main()
