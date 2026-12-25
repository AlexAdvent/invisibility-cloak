import argparse
from contextlib import ExitStack
from pathlib import Path
import tempfile
import threading
import time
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


class ImprovementTests(unittest.TestCase):
    def test_small_spots_dropped_but_cloth_kept(self):
        frame = np.zeros((200, 200, 3), np.uint8)
        yellow = hsv_frame((22, 150, 200), (1, 1))[0, 0]
        frame[20:100, 20:100] = yellow    # The cloth: 16% of the picture.
        frame[160:172, 160:172] = yellow  # A skin-coloured spot: under 1% after cleanup.
        self.assertEqual(app.cloth_alpha(frame)[166, 166], 1)
        kept = app.cloth_alpha(frame, min_spot=0.02)
        self.assertEqual(kept[166, 166], 0)
        self.assertEqual(kept[60, 60], 1)

    def test_lighting_match_ignores_someone_walking_past(self):
        rng = np.random.default_rng(1)
        room = rng.integers(40, 200, (120, 160, 3)).astype(np.uint8)
        live = np.clip(room * np.float32([0.8, 0.9, 1.15]), 0, 255).astype(np.uint8)
        live[:, :50] = rng.integers(0, 255, (120, 50, 3))  # A person: 31% of the picture.
        alpha = np.zeros((120, 160), np.float32)
        alpha[40:80, 100:140] = 1
        live[40:80, 100:140] = (0, 200, 255)  # The cloth.
        np.testing.assert_allclose(app.match_lighting(live, room, alpha, step=1),
                                   [0.8, 0.9, 1.15], atol=0.03)

    def test_motion_check_ignores_people_but_notices_a_moved_camera(self):
        rng = np.random.default_rng(2)
        room = np.full((320, 180, 3), 120, np.uint8)
        for _ in range(40):
            x, y = rng.integers(0, 170), rng.integers(0, 310)
            room[y:y + rng.integers(5, 60), x:x + rng.integers(5, 60)] = rng.integers(0, 255, 3)
        check = app.MotionCheck(every=0.5, limit=4, confirm=3)
        check.reset(room)
        for step in range(10):
            person = room.copy()
            person[100:250, 20 + 8 * step:90 + 8 * step] = (40, 60, 90)  # Walking across.
            check.update(person, step * 0.5)
        self.assertFalse(check.moved)
        for step in range(6):  # Someone close to the camera fills most of the picture.
            close = room.copy()
            close[60:320, 10:180] = rng.integers(0, 255, (260, 170, 3))
            check.update(close, 5 + step * 0.5)
        self.assertFalse(check.moved)
        turned = cv2.warpAffine(room, np.float32([[1, 0, 30], [0, 1, 0]]), (180, 320),
                                borderMode=cv2.BORDER_REPLICATE)
        self.assertEqual([check.update(turned, 10 + step * 0.5) for step in range(3)],
                         [False, False, True])
        check.reset(room)
        self.assertFalse(check.moved)

    def test_calibrated_key_fits_the_cloth_and_rejects_the_room(self):
        rng = np.random.default_rng(3)
        n = 4000
        cloth = np.stack([rng.integers(17, 23, n), rng.integers(70, 150, n),
                          rng.integers(90, 170, n)], axis=1).astype(np.uint8)
        key = app.calibrate_key(cloth)
        examples = [((20, 130, 112), True), ((19, 80, 145), True),
                    ((30, 7, 163), False),   # white wall
                    ((6, 23, 83), False),    # skin
                    ((100, 16, 90), False),  # plastic chair cover
                    ((60, 200, 200), False)]
        for hsv, expected in examples:
            with self.subTest(hsv=hsv):
                self.assertEqual(bool(app.cloth_alpha(hsv_frame(hsv), key)[50, 50]), expected)
        wall = np.stack([rng.integers(20, 40, n), rng.integers(0, 30, n),
                         rng.integers(140, 180, n)], axis=1).astype(np.uint8)
        self.assertIsNone(app.calibrate_key(wall))
        self.assertIsNone(app.calibrate_key(np.concatenate([cloth[:1500], wall[:2500]])))

    def test_calibrated_red_key_wraps_around_the_hue_wheel(self):
        rng = np.random.default_rng(4)
        n = 4000
        red = np.stack([rng.integers(-4, 5, n) % 180, rng.integers(150, 250, n),
                        rng.integers(80, 200, n)], axis=1).astype(np.uint8)
        key = app.calibrate_key(red)
        self.assertGreater(key.h_lo, key.h_hi)
        for hue in (177, 2):
            with self.subTest(hue=hue):
                self.assertEqual(app.cloth_alpha(hsv_frame((hue, 200, 150)), key)[50, 50], 1)

    def test_calibration_counts_down_then_measures_the_box(self):
        calibration = app.Calibration(countdown=1, samples=2)
        frame = hsv_frame((100, 180, 160), (200, 200))  # A blue cloth filling the view.
        calibration.start(0)
        self.assertEqual(calibration.message(0.2), "HOLD CLOTH IN BOX  /  1")
        self.assertIsNone(calibration.update(frame, 0.5))
        self.assertIsNone(calibration.update(frame, 1.0))  # First of two samples.
        key = calibration.update(frame, 1.1)
        self.assertTrue(key.h_lo <= 100 <= key.h_hi)
        self.assertFalse(calibration.active)
        self.assertEqual(calibration.message(1.2), "")  # The colour waits for K instead.
        calibration.start(2)
        self.assertIsNone(calibration.update(np.full_like(frame, 128), 3))  # Plain grey.
        self.assertIsNone(calibration.update(np.full_like(frame, 128), 3.1))
        self.assertEqual(calibration.message(3.2), "NO CLOTH IN BOX / PRESS C")
        self.assertEqual(calibration.message(7), "")


class StreamTests(unittest.TestCase):
    def test_camera_source_accepts_numbers_and_stream_urls(self):
        examples = {"0": 0, " 2 ": 2,
                    "http://10.0.0.5:8080/video": "http://10.0.0.5:8080/video",
                    "http://10.0.0.5:8080": "http://10.0.0.5:8080/video",
                    "https://10.0.0.5:8080/": "https://10.0.0.5:8080/video",
                    "http://10.0.0.5:8080/shot.mjpg?x=1": "http://10.0.0.5:8080/shot.mjpg?x=1",
                    "rtsp://10.0.0.5:8080/h264.sdp": "rtsp://10.0.0.5:8080/h264.sdp"}
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(app.camera_source(text), expected)
        for text in ("phone", "-1", "10.0.0.5:8080", "file:///C:/video.mp4"):
            with self.subTest(text=text), self.assertRaises(argparse.ArgumentTypeError):
                app.camera_source(text)

    def test_latest_frame_drops_frames_the_effect_was_too_slow_for(self):
        class Stream:
            def __init__(self):
                self.frames = [np.full((2, 2, 3), n, np.uint8) for n in range(1, 6)]
                self.finished = threading.Event()
                self.released = False

            def read(self):
                if self.frames:
                    return True, self.frames.pop(0)
                self.finished.set()
                return False, None

            def isOpened(self):
                return True

            def release(self):
                self.released = True

        stream = Stream()
        reader = app.LatestFrame(stream, timeout=1)
        self.assertTrue(stream.finished.wait(1))
        ok, frame = reader.read()
        self.assertTrue(ok)
        self.assertEqual(frame[0, 0, 0], 5)  # Frames 1-4 were never handed out.
        self.assertEqual(reader.read(), (False, None))  # No repeat once the stream ends.
        reader.release()
        self.assertTrue(stream.released)


class FakeWriter:
    """Stands in for cv2.VideoWriter and keeps what was written."""

    def __init__(self):
        self.frames, self.released = [], False

    def write(self, frame):
        self.frames.append(frame.copy())

    def release(self):
        self.released = True


class RecorderTests(unittest.TestCase):
    def test_video_keeps_real_speed_and_an_even_size(self):
        writer = FakeWriter()
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(app, "open_writer", return_value=writer) as opened:
            recorder = app.Recorder(fps=10)
            recorder.start(Path(tmp) / "clip.mp4", (641, 361), now=0)
            self.assertEqual(opened.call_args.args[1:], ((360, 640), 10))  # H.264: even sides.
            first = np.zeros((641, 361, 3), np.uint8)
            later = np.full_like(first, 9)
            recorder.write(first, 0.0)
            recorder.write(first, 0.05)  # Camera faster than the video: left out.
            recorder.write(later, 0.31)  # Camera slower: repeated to fill 0.1-0.3 s.
            self.assertAlmostEqual(recorder.seconds(0.31), 0.31)
            path, seconds = recorder.stop()
        self.assertEqual((path.name, seconds), ("clip.mp4", 0.4))
        self.assertTrue(writer.released)
        self.assertFalse(recorder.active)
        self.assertIsNone(recorder.stop())
        self.assertEqual([frame.shape for frame in writer.frames], [(640, 360, 3)] * 4)
        self.assertEqual([int(frame.max()) for frame in writer.frames], [0, 9, 9, 9])


class SavedSettingsTests(unittest.TestCase):
    def test_load_saved_reads_back_and_ignores_broken_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "phone"
            self.assertEqual(app.load_saved(folder), (None, None))
            key = app.ColorKey(92, 108, 60, 48)
            room = np.full((64, 36, 3), (10, 200, 30), np.uint8)
            app.save_key(folder, key)
            app.save_room(folder, room)
            loaded_key, loaded_room = app.load_saved(folder)
            self.assertEqual(loaded_key, key)
            np.testing.assert_array_equal(loaded_room, room)  # PNG keeps it exact.
            for broken in ("not json", '{"key": {"h_lo": 1}}',
                           '{"key": {"h_lo": 1, "h_hi": 2, "s_min": 3, "v_min": 4, "s_max": 900}}'):
                with self.subTest(broken=broken):
                    (folder / "settings.json").write_text(broken)
                    self.assertIsNone(app.load_saved(folder)[0])

    def test_prepare_scales_turns_and_mirrors(self):
        phone = np.zeros((1080, 1920, 3), np.uint8)
        phone[:, -300:] = 255  # The floor, on the right of a sideways phone picture.
        frame = app.prepare(phone, 90, 640, 480, mirror=False)
        self.assertEqual(frame.shape, (640, 360, 3))
        self.assertEqual(frame[-30:].min(), 255)
        mirrored = app.prepare(phone, 0, 640, 480, mirror=True)
        self.assertEqual(mirrored.shape, (360, 640, 3))
        self.assertEqual(mirrored[:, :50].min(), 255)


class AppTests(unittest.TestCase):
    def setup_app(self, stack, saved_dir=None):
        stack.enter_context(patch.object(app.sys, "platform", "linux"))
        # Keep the tests away from the real saved room picture and colour.
        saved_dir = saved_dir or stack.enter_context(tempfile.TemporaryDirectory())
        real_folder = app.saved_folder
        stack.enter_context(patch.object(app, "saved_folder",
                                         lambda _, source: real_folder(saved_dir, source)))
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
        keys = stack.enter_context(patch.object(cv2, "pollKey", return_value=ord("q")))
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
            camera.read.side_effect = [(True, background), (True, cloth), (True, cloth)]
            keys.side_effect = [-1, ord("k"), ord("q")]  # Check the room picture, then K.
            blend = stack.enter_context(patch.object(app, "composite", wraps=app.composite))
            self.assertEqual(app.run(["--countdown", "0", "--samples", "1"]), 0)
            blend.assert_called_once()  # Not before K.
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

    def test_phone_stream_read_with_ffmpeg_scaled_to_fit_and_not_mirrored(self):
        url = "http://10.0.0.5:8080/video"
        for extra, marker_side in (([], "left"), (["--mirror"], "right")):
            with self.subTest(extra=extra), ExitStack() as stack:
                camera, _, show, destroy, keys = self.setup_app(stack)
                phone = np.zeros((1080, 1920, 3), np.uint8)
                phone[:, :200] = 255  # Something on the left of the room.

                def read():
                    time.sleep(0.002)
                    return True, phone

                camera.read.side_effect = read
                keys.side_effect = [-1, ord("q")]
                self.assertEqual(app.run(["--camera", url, "--countdown", "0",
                                          "--samples", "1", *extra]), 0)
                self.assertEqual(cv2.VideoCapture.call_args.args[:2], (url, cv2.CAP_FFMPEG))
                output = show.call_args.args[1]
                self.assertEqual(output.shape, (360, 640, 3))
                left, right = output[:, :50].min(), output[:, -50:].min()
                self.assertEqual((left, right) if marker_side == "left" else (right, left),
                                 (255, 0))
                camera.set.assert_not_called()
                camera.release.assert_called_once()

    def test_r_records_the_effect_at_full_phone_size_without_labels(self):
        url = "http://10.0.0.5:8080/video"
        ramp = np.tile(np.linspace(30, 220, 1920).astype(np.uint8), (1080, 1))
        room = cv2.merge([ramp, ramp, ramp])  # Grey, so nothing in the room is keyed.
        cloth = room.copy()
        cloth[400:700, 800:1200] = hsv_frame((22, 150, 200), (300, 400))
        scene = {"frame": room}
        writer = FakeWriter()
        real_chip = app.chip
        with tempfile.TemporaryDirectory() as videos, ExitStack() as stack:
            camera, _, show, destroy, keys = self.setup_app(stack)

            def read():
                time.sleep(0.002)
                return True, scene["frame"]

            camera.read.side_effect = read
            script = iter([-1, ord("k"), -1, ord("r"), -1, ord("r"), ord("q")])

            def press():
                pressed = next(script)
                if pressed == ord("k"):
                    scene["frame"] = cloth  # Room accepted: come back with the cloth.
                return pressed

            keys.side_effect = press
            chips = stack.enter_context(patch.object(app, "chip", wraps=real_chip))
            opened = stack.enter_context(patch.object(app, "open_writer", return_value=writer))
            self.assertEqual(app.run(["--camera", url, "--rotate", "90", "--countdown", "0",
                                      "--samples", "1", "--record-dir", videos]), 0)
        path, size, fps = opened.call_args.args
        self.assertEqual((Path(path).parent, size, fps), (Path(videos), (1080, 1920), 30))
        self.assertRegex(Path(path).name, r"^cloak-\d{8}-\d{6}\.mp4$")
        self.assertTrue(writer.released)
        self.assertEqual(show.call_args.args[1].shape, (640, 360, 3))  # The window stays small.
        video = writer.frames[-1]
        expected = cv2.rotate(room, cv2.ROTATE_90_CLOCKWISE)
        self.assertEqual(video.shape, (1920, 1080, 3))
        where = np.zeros((1080, 1920), np.uint8)
        where[400:700, 800:1200] = 1
        inside = cv2.erode(cv2.rotate(where, cv2.ROTATE_90_CLOCKWISE),
                           np.ones((61, 61), np.uint8)) > 0
        self.assertLessEqual(np.abs(video[inside].astype(int) - expected[inside]).max(), 3)
        np.testing.assert_array_equal(video[:200, :600], expected[:200, :600])  # No labels.
        texts = [call.args[1] for call in chips.call_args_list]
        self.assertIn("REC 0:00", texts)
        self.assertIn("INVISIBILITY CLOAK", texts)  # The window keeps its labels.

    def test_room_picture_waits_for_k_and_warns_about_the_cloth(self):
        with ExitStack() as stack:
            camera, room, show, destroy, keys = self.setup_app(stack)
            cloth = hsv_frame((22, 150, 200), (120, 160))
            # Recorded with the cloth still in view; B records again; K accepts.
            camera.read.side_effect = [(True, cloth)] + [(True, room)] * 3
            keys.side_effect = [-1, ord("b"), ord("k"), ord("q")]
            chips = stack.enter_context(patch.object(app, "chip"))
            blend = stack.enter_context(patch.object(app, "composite", wraps=app.composite))
            self.assertEqual(app.run(["--countdown", "0", "--samples", "1"]), 0)
            texts = [call.args[1] for call in chips.call_args_list]
            self.assertEqual(texts.count("CLOTH IN PICTURE? / PRESS B"), 2)
            self.assertEqual(texts.count("ROOM RECORDED / CHECK IT"), 3)
            self.assertEqual(texts.count("READY / HOLD UP CLOTH"), 1)
            blend.assert_called_once()
            b, g, r = show.call_args_list[0].args[1][60, 80]  # The cloth is tinted pink.
            self.assertTrue(b > 150 and r > 150 and g < 120)

    def test_accepted_room_and_colour_are_used_again_next_time(self):
        blue = hsv_frame((100, 180, 160), (120, 160))
        real = app.Calibration
        with tempfile.TemporaryDirectory() as saved:
            with ExitStack() as stack:  # First run: record the room, measure, keep both.
                camera, _, show, destroy, keys = self.setup_app(stack, saved)
                camera.read.return_value = (True, blue)
                keys.side_effect = [ord("k"), ord("c"), ord("k"), ord("q")]
                stack.enter_context(patch.object(app, "Calibration",
                                                 lambda: real(countdown=0, samples=1)))
                self.assertEqual(app.run(["--countdown", "0", "--samples", "1"]), 0)
            folder = Path(saved) / "webcam0"
            self.assertTrue((folder / "room.png").is_file())
            measured = app.load_saved(folder)[0]
            self.assertTrue(measured.h_lo <= 100 <= measured.h_hi)
            for extra, expected in (([], measured), (["--color", "yellow"], app.PRESETS["yellow"])):
                with self.subTest(extra=extra), ExitStack() as stack:  # Next run.
                    camera, _, show, destroy, keys = self.setup_app(stack, saved)
                    camera.read.return_value = (True, blue)
                    keys.side_effect = [ord("k"), ord("q")]
                    chips = stack.enter_context(patch.object(app, "chip"))
                    alpha = stack.enter_context(
                        patch.object(app, "cloth_alpha", wraps=app.cloth_alpha))
                    blend = stack.enter_context(
                        patch.object(app, "composite", wraps=app.composite))
                    self.assertEqual(app.run(extra), 0)  # Default 7 s countdown, never used.
                    texts = [call.args[1] for call in chips.call_args_list]
                    self.assertIn("SAVED ROOM / CHECK IT", texts)
                    self.assertFalse(any(text.startswith("STEP OUT") for text in texts))
                    self.assertEqual(alpha.call_args.args[1], expected)
                    blend.assert_called_once()

    def test_saved_room_of_another_size_is_recorded_again(self):
        with tempfile.TemporaryDirectory() as saved, ExitStack() as stack:
            app.save_room(Path(saved) / "webcam0", np.zeros((50, 50, 3), np.uint8))
            camera, _, show, destroy, keys = self.setup_app(stack, saved)
            chips = stack.enter_context(patch.object(app, "chip"))
            self.assertEqual(app.run([]), 0)
            texts = [call.args[1] for call in chips.call_args_list]
            self.assertIn("STEP OUT WITH CLOTH  /  7", texts)

    def test_c_key_measures_a_colour_that_k_keeps_and_x_cancels(self):
        for confirm, kept in ((ord("k"), True), (ord("x"), False)):
            with self.subTest(confirm=chr(confirm)), ExitStack() as stack:
                camera, _, show, destroy, keys = self.setup_app(stack)
                camera.read.return_value = (True, hsv_frame((100, 180, 160), (120, 160)))
                keys.side_effect = [ord("k"), ord("c"), confirm, ord("q")]
                real = app.Calibration
                stack.enter_context(patch.object(app, "Calibration",
                                                 lambda: real(countdown=0, samples=1)))
                alpha = stack.enter_context(
                    patch.object(app, "cloth_alpha", wraps=app.cloth_alpha))
                self.assertEqual(app.run(["--countdown", "0", "--samples", "1"]), 0)
                key = alpha.call_args.args[1]
                if kept:
                    self.assertTrue(key.h_lo <= 100 <= key.h_hi)
                else:
                    self.assertEqual(key, app.PRESETS["yellow"])
                self.assertEqual(alpha.call_args.args[2], 0.02)  # --min-spot 2 by default.

    def test_rotate_turns_a_sideways_phone_picture_upright(self):
        with ExitStack() as stack:
            camera, _, show, destroy, keys = self.setup_app(stack)
            # An upright phone sends its picture on its side, with the floor on the right.
            phone = np.zeros((1080, 1920, 3), np.uint8)
            phone[:, -200:] = 255

            def read():
                time.sleep(0.002)
                return True, phone

            camera.read.side_effect = read
            keys.side_effect = [-1, ord("q")]
            resize = stack.enter_context(patch.object(cv2, "resizeWindow"))
            self.assertEqual(app.run(["--camera", "http://10.0.0.5:8080/video", "--rotate", "90",
                                      "--countdown", "0", "--samples", "1"]), 0)
            output = show.call_args.args[1]
            self.assertEqual(output.shape, (640, 360, 3))  # Portrait, not shrunk to 270x480.
            self.assertEqual(output[-20:].min(), 255)  # The floor is now at the bottom.
            self.assertEqual(output[:500].max(), 0)
            resize.assert_called_with(app.WINDOW, 360, 640)

    def test_camera_errors_release_resources(self):
        for failure in ("open", "read"):
            for args in ([], ["--camera", "http://10.0.0.5:8080/video"]):
                with self.subTest(failure=failure, args=args), ExitStack() as stack:
                    camera, frame, show, destroy, keys = self.setup_app(stack)
                    if failure == "open":
                        camera.isOpened.return_value = False
                    else:
                        camera.read.return_value = (False, None)
                    self.assertEqual(app.run(args), 1)
                    camera.release.assert_called()

    def test_invalid_settings(self):
        for args in (["--samples", "0"], ["--hue", "10", "200"], ["--sat-min", "300"],
                     ["--camera", "phone"], ["--rotate", "45"], ["--min-spot", "-1"]):
            with self.subTest(args=args), patch.object(cv2, "VideoCapture") as camera:
                with self.assertRaises(SystemExit) as error:
                    app.run(args)
                self.assertEqual(error.exception.code, 2)
                camera.assert_not_called()


if __name__ == "__main__":
    unittest.main()
