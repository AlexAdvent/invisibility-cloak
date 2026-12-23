"""Live invisibility cloak: a clean background plate plus an HSV colour key.

Adapted from chrisoh-zip/invisibility-cloak (red felt) and tuned for a yellow
herringbone cloth: the frame is blurred before keying so the white threads of the
weave average out, and the saturation floor keeps pale wood and skin out of the key.
"""
import argparse
from collections import deque
from dataclasses import dataclass, replace
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

WINDOW = "Invisibility Cloak"
MASK = "Cloth mask"
MINT = (185, 255, 65)
WHITE = (245, 247, 250)
DARK = (25, 20, 18)


@dataclass(frozen=True)
class ColorKey:
    """OpenCV HSV key: hue 0-179 (wraps if h_lo > h_hi), saturation and value 0-255."""
    h_lo: int
    h_hi: int
    s_min: int
    v_min: int
    s_max: int = 255


PRESETS = {
    # Measured live on the laptop webcam: the cloth is hue 18-21, saturation 100-150,
    # but where the room light washes it out it drops to 72-96. The white wall, grey
    # cloth ends, skin and a plastic chair cover all stay under saturation 40. Light
    # wood (hue ~20, saturation 60-100) can be picked up too: harmless while it stays
    # still, because it is replaced by the background picture of itself.
    "yellow": ColorKey(15, 35, 60, 60),
    # The original video's red felt settings.
    "red": ColorKey(175, 3, 200, 25),
    # White A4 paper, measured on this webcam: under the room light the paper reads
    # faintly blue (hue ~110, saturation 18-41) while the white wall reads warm
    # (hue 20-40). The saturation cap keeps vivid blue clothes out of the key.
    "paper": ColorKey(95, 125, 15, 110, s_max=70),
}
TRACKBARS = (("Hue low", "h_lo", 179), ("Hue high", "h_hi", 179),
             ("Sat min", "s_min", 255), ("Sat max", "s_max", 255),
             ("Val min", "v_min", 255))


def cloth_alpha(frame, key=PRESETS["yellow"]):
    """Detect the cloth colour, clean the mask, and soften its edges for blending."""
    # Blur first so the cloth's white weave threads blend into its main colour.
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (9, 9), 0), cv2.COLOR_BGR2HSV)
    if key.h_lo <= key.h_hi:
        mask = cv2.inRange(hsv, (key.h_lo, key.s_min, key.v_min), (key.h_hi, key.s_max, 255))
    else:  # Hue range that wraps past 179, e.g. red.
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, (key.h_lo, key.s_min, key.v_min), (179, key.s_max, 255)),
            cv2.inRange(hsv, (0, key.s_min, key.v_min), (key.h_hi, key.s_max, 255)))
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, large)
    mask = cv2.dilate(mask, small)  # Cover the cloth's frayed edge as well.
    alpha = mask.astype(np.float32) / 255
    return cv2.GaussianBlur(alpha, (7, 7), 0)


def composite(frame, background, alpha):
    if background.shape != frame.shape or alpha.shape != frame.shape[:2]:
        raise ValueError("Background and mask must match the current camera frame.")
    a = alpha[..., None]
    return np.clip(frame * (1 - a) + background * a, 0, 255).astype(np.uint8)


class BackgroundCapture:
    """Bounded capture, driven by frame timestamps without blocking the camera."""

    def __init__(self, countdown=7.0, samples=20):
        self.countdown = countdown
        self.samples = samples
        self.deadline = None
        self.frames = deque(maxlen=samples)
        self.background = None

    @property
    def active(self):
        return self.deadline is not None

    def start(self, now):
        self.deadline = now + self.countdown
        self.frames.clear()

    def update(self, frame, now):
        if not self.active or now < self.deadline:
            return False
        if self.frames and self.frames[0].shape != frame.shape:
            self.frames.clear()
        self.frames.append(frame.copy())
        if len(self.frames) < self.samples:
            return False
        self.background = np.median(np.stack(self.frames), axis=0).astype(np.uint8)
        self.deadline = None
        self.frames.clear()
        return True

    def message(self, now):
        if not self.active:
            return ""
        remaining = self.deadline - now
        if remaining > 0:
            return f"STEP OUT WITH CLOTH  /  {math.ceil(remaining)}"
        return f"KEEP ROOM EMPTY  /  {len(self.frames)}/{self.samples}"


def chip(frame, text, x, y, scale=0.5, color=MINT):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    w, h = tw + 24, th + baseline + 20
    x, y = max(0, int(x)), max(0, int(y))
    roi = frame[y:min(y + h, frame.shape[0]), x:min(x + w, frame.shape[1])]
    if not roi.size:
        return
    cv2.addWeighted(roi, 0.18, np.full_like(roi, DARK), 0.82, 0, dst=roi)
    cv2.line(frame, (x, y), (x, y + roi.shape[0] - 1), color, 3)
    cv2.putText(frame, text, (x + 12, y + th + 9), cv2.FONT_HERSHEY_SIMPLEX,
                scale, WHITE, 1, cv2.LINE_AA)


def visible(window):
    try:
        return cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def open_mask_window(key):
    cv2.namedWindow(MASK, cv2.WINDOW_NORMAL)
    for label, field, maximum in TRACKBARS:
        cv2.createTrackbar(label, MASK, getattr(key, field), maximum, lambda _: None)


def read_trackbars(key):
    try:
        return replace(key, **{field: cv2.getTrackbarPos(label, MASK)
                               for label, field, _ in TRACKBARS})
    except cv2.error:
        return key


def open_camera(index):
    # DirectShow opens quickly on Windows; fall back to OpenCV's default backend.
    if sys.platform == "win32":
        backends = (cv2.CAP_DSHOW, cv2.CAP_ANY)
    elif sys.platform == "darwin":
        backends = (cv2.CAP_AVFOUNDATION,)
    else:
        backends = (cv2.CAP_ANY,)
    camera = None
    for backend in backends:
        if camera is not None:
            camera.release()
        camera = cv2.VideoCapture(index, backend)
        if camera.isOpened():
            break
    return camera


def save_snapshot(folder, number, frame, alpha, output, key):
    """Save camera | mask | result side by side, half size, for checking the key."""
    mask = cv2.cvtColor((alpha * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    sheet = np.hstack([frame, mask, output])
    sheet = cv2.resize(sheet, (sheet.shape[1] // 2, sheet.shape[0] // 2))
    cv2.imwrite(str(Path(folder) / f"snap_{number:03d}.jpg"), sheet)
    print(f"snapshot {number}: cloth covers {alpha.mean():.1%} of frame | key "
          f"--hue {key.h_lo} {key.h_hi} --sat-min {key.s_min} --sat-max {key.s_max} --val-min {key.v_min}",
          flush=True)


def camera_help(index):
    return (f"Cannot read camera {index}. Close other camera apps (Teams, Zoom, the "
            "Camera app) or try --camera 1.\nOn Windows, allow desktop apps under "
            "Settings > Privacy > Camera.")


def self_test():
    frame = np.full((120, 160, 3), (35, 25, 20), dtype=np.uint8)
    frame[30:90, 40:120] = cv2.cvtColor(np.uint8([[[22, 150, 200]]]), cv2.COLOR_HSV2BGR)[0, 0]
    background = np.full_like(frame, (140, 70, 30))
    result = composite(frame, background, cloth_alpha(frame))
    if not (np.array_equal(result[60, 80], background[60, 80]) and
            np.array_equal(result[5, 5], frame[5, 5])):
        raise RuntimeError("Synthetic cloak check failed.")
    print("PASS: yellow detection and background compositing; no camera opened.")


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=640, help="requested camera width")
    parser.add_argument("--height", type=int, default=480, help="requested camera height")
    parser.add_argument("--countdown", type=float, default=7, help="seconds to leave the frame")
    parser.add_argument("--samples", type=int, default=20, help="background frames to combine")
    parser.add_argument("--color", choices=sorted(PRESETS), default="yellow",
                        help="cloth colour preset (default: yellow)")
    parser.add_argument("--hue", type=int, nargs=2, metavar=("LOW", "HIGH"),
                        help="override hue range, 0-179")
    parser.add_argument("--sat-min", type=int, help="override minimum saturation, 0-255")
    parser.add_argument("--sat-max", type=int, help="override maximum saturation, 0-255")
    parser.add_argument("--val-min", type=int, help="override minimum brightness, 0-255")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--snapshot-dir", metavar="DIR",
                        help="after READY, save camera | mask | result images here")
    parser.add_argument("--snapshot-every", type=float, default=3, metavar="SECONDS")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.width < 160 or args.height < 120:
        parser.error("camera dimensions must be at least 160 x 120")
    if not math.isfinite(args.countdown) or not 0 <= args.countdown <= 60:
        parser.error("countdown must be between 0 and 60 seconds")
    if not 1 <= args.samples <= 60:
        parser.error("samples must be between 1 and 60")
    key = PRESETS[args.color]
    if args.hue:
        if not all(0 <= h <= 179 for h in args.hue):
            parser.error("hue values must be between 0 and 179")
        key = replace(key, h_lo=args.hue[0], h_hi=args.hue[1])
    for field, value in (("s_min", args.sat_min), ("s_max", args.sat_max),
                         ("v_min", args.val_min)):
        if value is not None:
            if not 0 <= value <= 255:
                parser.error("saturation and brightness must be between 0 and 255")
            key = replace(key, **{field: value})
    camera = None
    try:
        if args.self_test:
            self_test()
            return 0
        camera = open_camera(args.camera)
        if not camera.isOpened():
            raise RuntimeError(camera_help(args.camera))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        camera.set(cv2.CAP_PROP_FPS, 30)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, args.width, args.height)
        capture = BackgroundCapture(args.countdown, args.samples)
        show_mask = False
        first_frame = True
        previous, fps = time.perf_counter(), 0.0
        last_snapshot, snapshots = 0.0, 0
        if args.snapshot_dir:
            Path(args.snapshot_dir).mkdir(parents=True, exist_ok=True)
        print("Automatic setup: step out with the cloth until READY appears. "
              "Then return and hold it up.")
        print("B: recapture background | M: mask + colour sliders | Q/Esc: quit")
        while True:
            ok, original = camera.read()
            if not ok or original is None:
                raise RuntimeError(camera_help(args.camera))
            # Bound processing and background memory even if a camera returns 4K.
            ratio = min(1.0, 1280 / original.shape[1], 720 / original.shape[0])
            if ratio < 1:
                original = cv2.resize(original, (max(1, round(original.shape[1] * ratio)),
                                                max(1, round(original.shape[0] * ratio))))
            frame = original if args.no_mirror else cv2.flip(original, 1)
            now = time.perf_counter()
            if first_frame:
                capture.start(now)
                first_frame = False
            if capture.background is not None and capture.background.shape != frame.shape:
                capture.background = None
                capture.start(now)
            capture.update(frame, now)
            if show_mask:
                if visible(MASK):
                    key = read_trackbars(key)
                else:
                    show_mask = False
            alpha = cloth_alpha(frame, key)
            output = frame.copy()
            if capture.background is not None and not capture.active:
                output = composite(frame, capture.background, alpha)
            current = 1 / max(now - previous, 1e-6)
            fps = current if not fps else 0.9 * fps + 0.1 * current
            previous = now
            h, w = frame.shape[:2]
            chip(output, "INVISIBILITY CLOAK", 20, 20)
            chip(output, f"{fps:04.1f} FPS", max(20, w - 145), 20)
            chip(output, "B RECAPTURE   /   M MASK   /   Q EXIT", 20, h - 48, scale=0.42)
            if capture.active:
                chip(output, capture.message(now), 20, h // 2)
            else:
                chip(output, "READY / HOLD UP CLOTH", 20, 66)
            if show_mask:
                cv2.imshow(MASK, (alpha * 255).astype(np.uint8))
            if (args.snapshot_dir and capture.background is not None and not capture.active
                    and now - last_snapshot >= args.snapshot_every and snapshots < 100):
                last_snapshot, snapshots = now, snapshots + 1
                save_snapshot(args.snapshot_dir, snapshots, frame, alpha, output, key)
            cv2.imshow(WINDOW, output)
            pressed = cv2.waitKey(1) & 0xFF
            if pressed in (ord("q"), ord("Q"), 27) or not visible(WINDOW):
                break
            if pressed in (ord("b"), ord("B")):
                capture.start(time.perf_counter())
            elif pressed in (ord("m"), ord("M")):
                show_mask = not show_mask
                if show_mask:
                    open_mask_window(key)
                    cv2.imshow(MASK, (alpha * 255).astype(np.uint8))
                else:
                    print(f"Colour key: --hue {key.h_lo} {key.h_hi} "
                          f"--sat-min {key.s_min} --sat-max {key.s_max} --val-min {key.v_min}")
                    if visible(MASK):
                        cv2.destroyWindow(MASK)
        return 0
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, ValueError, OSError, cv2.error) as exc:
        print(f"Invisibility cloak: {exc}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
            cv2.destroyAllWindows()


def main():
    raise SystemExit(run())


if __name__ == "__main__":
    main()
