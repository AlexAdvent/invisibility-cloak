"""Live invisibility cloak: a clean background plate plus an HSV colour key.

Adapted from chrisoh-zip/invisibility-cloak (red felt) and tuned for a yellow
herringbone cloth: the frame is blurred before keying so the white threads of the
weave average out, and the saturation floor keeps pale wood and skin out of the key.
"""
import argparse
from collections import deque
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import queue
import sys
import threading
import time
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np

WINDOW = "Invisibility Cloak"
# Videos are recorded at the camera's own resolution, up to this size: 1080x1920 is
# what Instagram Reels and other vertical video use.
RECORD_MAX = (1920, 1080)
RECORD_FPS = 30
MASK = "Cloth mask"
MINT = (185, 255, 65)
WARN = (70, 90, 255)
PINK = (255, 0, 255)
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
ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
             270: cv2.ROTATE_90_COUNTERCLOCKWISE}
TRACKBARS = (("Hue low", "h_lo", 179), ("Hue high", "h_hi", 179),
             ("Sat min", "s_min", 255), ("Sat max", "s_max", 255),
             ("Val min", "v_min", 255))
# Key hints, each short enough for a 360-pixel-wide portrait picture.
HINTS = "B ROOM / C COLOUR / R REC / Q EXIT"
ROOM_HINTS = "K OK / B RECORD AGAIN / Q EXIT"
COLOUR_HINTS = "K KEEP / C AGAIN / X CANCEL"
CLOTH_IN_ROOM = 0.04  # A keyed area this big in the room picture is probably the cloth.


def key_options(key):
    """The command-line options that reproduce a colour key."""
    return (f"--hue {key.h_lo} {key.h_hi} --sat-min {key.s_min} "
            f"--sat-max {key.s_max} --val-min {key.v_min}")


def drop_small_spots(mask, min_spot):
    """Clear keyed spots smaller than min_spot, a fraction of the frame.

    Skin and wood that happen to match the cloth colour show up as small spots (median
    0.6% of the picture on the phone), while the cloth is one large shape (5.5% or more).
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_spot * mask.size
    keep[0] = False  # Label 0 is everything that isn't keyed.
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def cloth_alpha(frame, key=PRESETS["yellow"], min_spot=0.0):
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
    if min_spot > 0:
        mask = drop_small_spots(mask, min_spot)
    alpha = mask.astype(np.float32) / 255
    return cv2.GaussianBlur(alpha, (7, 7), 0)


def highlight(image, alpha):
    """Tint pink whatever the colour key would make vanish, so it can be checked."""
    tinted = image.copy()
    keyed = alpha > 0.3
    tinted[keyed] = (0.45 * image[keyed] + 0.55 * np.array(PINK)).astype(np.uint8)
    return tinted


def largest_spot(alpha):
    """The largest keyed area, as a fraction of the picture."""
    count, _, stats, _ = cv2.connectedComponentsWithStats((alpha > 0.5).astype(np.uint8))
    return stats[1:, cv2.CC_STAT_AREA].max() / alpha.size if count > 1 else 0.0


def match_lighting(frame, background, alpha, step=4):
    """Per-channel gain that makes the room picture match the live picture's light.

    A phone's auto exposure and white balance shift when the cloth comes in, which
    leaves the see-through patch lighter or darker than its edges. The gain is the
    median live/room ratio outside the cloth, so people moving about don't skew it.
    """
    live = frame[::step, ::step].reshape(-1, 3).astype(np.float32)
    room = background[::step, ::step].reshape(-1, 3).astype(np.float32)
    usable = ((alpha[::step, ::step].reshape(-1) < 0.01) & (room.min(axis=1) > 20)
              & (room.max(axis=1) < 245) & (live.max(axis=1) < 250))
    if usable.sum() < 100:
        return np.ones(3, np.float32)
    gains = np.median(live[usable] / room[usable], axis=0)
    return np.clip(gains, 0.5, 2.0).astype(np.float32)


def calibrate_key(hsv):
    """Fit a colour key to HSV pixels sampled from the cloth, or None if they aren't
    mostly one clear colour."""
    px = hsv.reshape(-1, 3).astype(np.int32)
    colourful = px[px[:, 1] >= 40]
    if len(colourful) < 0.5 * len(px):
        return None
    histogram = np.bincount(colourful[:, 0], minlength=180)[:180]
    smooth = sum(np.roll(histogram, shift) for shift in range(-3, 4))  # Hue wraps.
    peak = int(np.argmax(smooth))
    offset = (colourful[:, 0] - peak + 90) % 180 - 90  # Signed distance around the wheel.
    near = np.abs(offset) <= 20
    if near.sum() < 0.5 * len(px):
        return None
    cloth, offset = colourful[near], offset[near]
    low, high = np.percentile(offset, [2, 98])
    # The box sees the cloth's best-lit middle; its folds and shaded edge are paler and
    # darker. On the phone, 65% / 60% of the box's low end kept 91% of the cloth while
    # wood and skin fell to 0.2% of the picture once small spots were dropped.
    return ColorKey(h_lo=int((peak + math.floor(low) - 3) % 180),
                    h_hi=int((peak + math.ceil(high) + 3) % 180),
                    s_min=int(max(40, 0.65 * np.percentile(cloth[:, 1], 5))),
                    v_min=int(max(30, 0.6 * np.percentile(cloth[:, 2], 5))))


class Calibration:
    """C key: count down, then measure the cloth held in a box at the centre."""

    def __init__(self, countdown=5.0, samples=10):
        self.countdown = countdown
        self.samples = samples
        self.deadline = None
        self.pixels = []
        self.notice, self.notice_color, self.notice_until = "", MINT, 0.0

    @property
    def active(self):
        return self.deadline is not None

    @staticmethod
    def box(shape):
        height, width = shape[:2]
        side = max(20, round(0.25 * min(height, width)))
        return (width - side) // 2, (height - side) // 2, side

    def start(self, now):
        self.deadline = now + self.countdown
        self.pixels = []

    def update(self, frame, now):
        """Return the new ColorKey when measuring finishes, otherwise None."""
        if not self.active or now < self.deadline:
            return None
        x, y, side = self.box(frame.shape)
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (9, 9), 0), cv2.COLOR_BGR2HSV)
        self.pixels.append(hsv[y:y + side, x:x + side].reshape(-1, 3))
        if len(self.pixels) < self.samples:
            return None
        key = calibrate_key(np.concatenate(self.pixels))
        self.deadline, self.pixels = None, []
        if not key:
            self.announce("NO CLOTH IN BOX / PRESS C", now, WARN)
        return key

    def announce(self, text, now, color=MINT):
        """Show a short notice for 3 seconds."""
        self.notice, self.notice_color, self.notice_until = text, color, now + 3

    def message(self, now):
        if self.active:
            remaining = self.deadline - now
            return f"HOLD CLOTH IN BOX  /  {math.ceil(remaining)}" if remaining > 0 else "MEASURING"
        return self.notice if now < self.notice_until else ""


class MotionCheck:
    """Notice when the camera has moved since the room was recorded.

    Phase correlation measures how far the whole picture has shifted. With the phone
    still, people moving about shifted it under 2 px in 160; a nudged phone shifted it
    10 px or more. A few checks in a row over 4 px therefore mean the camera moved.

    When someone close to the camera fills much of the picture, the measured shift is
    noise (41-66 px with the phone still) and the match score drops to 0.2 or less;
    real shifts, moved or not, scored 0.5 or more. Low-scoring checks are skipped.
    """
    WIDTH = 160

    def __init__(self, every=0.5, limit=4.0, confirm=3, min_score=0.3):
        self.every, self.limit, self.confirm = every, limit, confirm
        self.min_score = min_score
        self.reset()

    @property
    def moved(self):
        return self.strikes >= self.confirm

    def _small(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height = max(16, round(self.WIDTH * gray.shape[0] / gray.shape[1]))
        return cv2.resize(gray, (self.WIDTH, height),
                          interpolation=cv2.INTER_AREA).astype(np.float32)

    def reset(self, background=None):
        self.reference = window = None
        if background is not None:
            self.reference = self._small(background)
            window = cv2.createHanningWindow(self.reference.shape[::-1], cv2.CV_32F)
        self.window = window
        self.strikes = 0
        self.next_check = 0.0

    def update(self, frame, now):
        if self.reference is None or now < self.next_check:
            return self.moved
        self.next_check = now + self.every
        live = self._small(frame)
        if live.shape == self.reference.shape:
            (dx, dy), score = cv2.phaseCorrelate(self.reference, live, self.window)
            if score >= self.min_score:  # Otherwise too little of the room is in view.
                self.strikes = self.strikes + 1 if math.hypot(dx, dy) > self.limit else 0
        return self.moved


def composite(frame, background, alpha):
    """Blend the room picture in where alpha is 1. OpenCV's blend takes 0.4 ms on a
    360x640 frame, against 8 ms for the same sum in NumPy floats."""
    if background.shape != frame.shape or alpha.shape != frame.shape[:2]:
        raise ValueError("Background and mask must match the current camera frame.")
    alpha = alpha.astype(np.float32, copy=False)
    return cv2.blendLinear(frame, background.astype(frame.dtype, copy=False), 1 - alpha, alpha)


def adjust_lighting(background, gains):
    """Scale each colour channel of the room picture by its gain, staying in 0-255."""
    return cv2.transform(background, np.diag(gains).astype(np.float32))


def fitted_shape(shape, rotate, max_w, max_h):
    """(height, width) of a camera frame once prepare() has scaled and turned it.

    The limit fits either way round, so a portrait picture isn't shrunk to fit a
    landscape box.
    """
    h, w = shape[:2]
    ratio = min(1.0, max(max_w, max_h) / max(h, w), min(max_w, max_h) / min(h, w))
    if ratio < 1:
        h, w = max(1, round(h * ratio)), max(1, round(w * ratio))
    return (w, h) if rotate in (90, 270) else (h, w)


def shrink(image, shape):
    """Scale an image to (height, width) = shape; the same image if it already fits."""
    if image.shape[:2] == tuple(shape):
        return image
    return cv2.resize(image, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def prepare(original, rotate, max_w, max_h, mirror):
    """Scale a camera frame to fit the size limit, turn it and mirror it as asked.

    Scaling first means a 1080p phone frame is shrunk before it is turned, which takes
    0.7 ms instead of 3.3 ms.
    """
    h, w = fitted_shape(original.shape, 0, max_w, max_h)
    original = shrink(original, (h, w))
    if rotate:
        original = cv2.rotate(original, ROTATIONS[rotate])
    return cv2.flip(original, 1) if mirror else original


def saved_folder(save_dir, source):
    """Where this camera's room picture and cloth colour are kept between runs."""
    return Path(save_dir) / ("phone" if isinstance(source, str) else f"webcam{source}")


def load_saved(folder):
    """Return the (colour key, room picture) saved by an earlier run; None when missing."""
    key = room = None
    try:
        values = json.loads((folder / "settings.json").read_text(encoding="utf-8"))["key"]
        candidate = ColorKey(**{field: int(values[field])
                                for field in ("h_lo", "h_hi", "s_min", "v_min", "s_max")})
        if (all(0 <= h <= 179 for h in (candidate.h_lo, candidate.h_hi))
                and all(0 <= v <= 255 for v in (candidate.s_min, candidate.v_min,
                                                candidate.s_max))):
            key = candidate
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if (folder / "room.png").is_file():
        room = cv2.imread(str(folder / "room.png"), cv2.IMREAD_COLOR)
    return key, room


def save_key(folder, key):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(json.dumps({"key": asdict(key)}, indent=2) + "\n",
                                          encoding="utf-8")


def save_room(folder, room):
    folder.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(folder / "room.png"), room):
        raise OSError(f"could not save the room picture in {folder}")


def open_writer(path, size, fps):
    """An MP4 writer: H.264 through Windows Media Foundation when there is one (5 ms
    a 1080x1920 frame, and what Instagram expects), else MPEG-4 through FFmpeg."""
    attempts = [(cv2.CAP_MSMF, "H264")] if sys.platform == "win32" else []
    attempts += [(cv2.CAP_FFMPEG, "avc1"), (cv2.CAP_FFMPEG, "mp4v")]
    for api, codec in attempts:
        writer = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise OSError(f"no video encoder could write {path}")


class Recorder:
    """Write the clean picture, with no labels, to an MP4 at a steady frame rate.

    Frames are written by the clock: when the camera runs faster than the video, some
    are left out, and when it runs slower, the last one is repeated, so the video plays
    at real speed. Encoding runs on its own thread so it doesn't slow the picture.
    """

    def __init__(self, fps=RECORD_FPS):
        self.fps = fps
        self.writer = self.path = None

    @property
    def active(self):
        return self.writer is not None

    def start(self, path, shape, now):
        """Record frames of (height, width) = shape; H.264 needs both sides even."""
        self.size = (max(2, shape[1] // 2 * 2), max(2, shape[0] // 2 * 2))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.writer = open_writer(path, self.size, self.fps)
        self.path, self.started, self.written = Path(path), now, 0
        self.queue = queue.Queue(maxsize=30)
        self.thread = threading.Thread(target=self._encode, args=(self.writer, self.queue),
                                       daemon=True)
        self.thread.start()

    @staticmethod
    def _encode(writer, frames):
        while (frame := frames.get()) is not None:
            writer.write(frame)

    def seconds(self, now):
        return now - self.started if self.active else 0.0

    def write(self, frame, now):
        if not self.active:
            return
        if frame.shape[1::-1] != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        due = int((now - self.started) * self.fps) + 1
        while self.written < due:
            self.queue.put(frame)
            self.written += 1

    def stop(self):
        """Finish the file; returns (path, seconds of video), or None if not recording."""
        if not self.active:
            return None
        self.queue.put(None)
        self.thread.join()
        self.writer.release()
        self.writer = None
        return self.path, self.written / self.fps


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


def set_trackbars(key):
    try:
        for label, field, _ in TRACKBARS:
            cv2.setTrackbarPos(label, MASK, getattr(key, field))
    except cv2.error:
        pass


def read_trackbars(key):
    try:
        return replace(key, **{field: cv2.getTrackbarPos(label, MASK)
                               for label, field, _ in TRACKBARS})
    except cv2.error:
        return key


def camera_source(value):
    """--camera: a webcam number (0, 1, ...) or a stream URL, such as a phone's."""
    value = value.strip()
    if value.isdigit():
        return int(value)
    if not value.lower().startswith(("http://", "https://", "rtsp://")):
        raise argparse.ArgumentTypeError(
            f"{value!r} is neither a camera number nor an http://, https:// or rtsp:// URL")
    parts = urlsplit(value)
    if parts.scheme.lower() in ("http", "https") and parts.path in ("", "/"):
        # Phone apps such as IP Webcam show the bare address; the stream is at /video.
        value = urlunsplit(parts._replace(path="/video"))
    return value


class LatestFrame:
    """Read a network stream on its own thread and keep only the newest frame.

    OpenCV hands out a stream's frames in order. When the effect runs slower than the
    phone sends them, unread frames pile up and the picture falls further and further
    behind. Dropping all but the newest keeps the delay to about one frame.
    """

    def __init__(self, capture, timeout=5.0):
        self.capture = capture
        self.timeout = timeout
        self._frame = None
        self._received = 0
        self._handed_out = 0
        self._reading = True
        self._changed = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read_until_stopped, daemon=True)
        self._thread.start()

    def _read_until_stopped(self):
        while not self._stop.is_set():
            ok, frame = self.capture.read()
            alive = ok and frame is not None
            with self._changed:
                if alive:
                    self._frame = frame
                    self._received += 1
                else:
                    self._reading = False
                self._changed.notify_all()
            if not alive:
                return

    def isOpened(self):
        return self.capture.isOpened()

    def read(self):
        """Wait for a frame newer than the last one returned; (False, None) if none comes."""
        with self._changed:
            self._changed.wait_for(
                lambda: self._received > self._handed_out or not self._reading, self.timeout)
            if self._received == self._handed_out:
                return False, None
            self._handed_out = self._received
            return True, self._frame

    def release(self):
        self._stop.set()
        self._thread.join(self.timeout)
        # Releasing while the thread is still inside read() can crash OpenCV. A thread
        # stuck on a dead connection is a daemon, so it ends with the program.
        if not self._thread.is_alive():
            self.capture.release()


def open_camera(index):
    if isinstance(index, str):
        # A phone or IP camera stream, read by FFmpeg. Give up after 5 s, not 30.
        stream = cv2.VideoCapture(index, cv2.CAP_FFMPEG,
                                  [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                   cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
        return LatestFrame(stream) if stream.isOpened() else stream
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
    print(f"snapshot {number}: cloth covers {alpha.mean():.1%} of frame | key {key_options(key)}",
          flush=True)


def camera_help(index):
    if isinstance(index, str):
        return (f"Cannot read the stream at {index}.\nCheck that the phone app's server is "
                "running (IP Webcam: Start server), that the laptop is on the same Wi-Fi as "
                "the phone or on its hotspot, and that the address matches the one the app "
                "shows.")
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
    parser.add_argument("--camera", type=camera_source, default=0, metavar="NUMBER|URL",
                        help="webcam number, or a stream URL such as "
                             "http://PHONE-IP:8080/video from the IP Webcam app")
    parser.add_argument("--width", type=int, default=640,
                        help="requested camera width; a stream is scaled down to fit")
    parser.add_argument("--height", type=int, default=480,
                        help="requested camera height; a stream is scaled down to fit")
    parser.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0,
                        metavar="DEGREES",
                        help="turn the picture clockwise: 90 or 270 for an upright "
                             "(portrait) phone, 180 for an upside-down one")
    parser.add_argument("--countdown", type=float, default=7, help="seconds to leave the frame")
    parser.add_argument("--samples", type=int, default=20, help="background frames to combine")
    parser.add_argument("--color", choices=sorted(PRESETS),
                        help="cloth colour preset (default: the saved colour, else yellow)")
    parser.add_argument("--hue", type=int, nargs=2, metavar=("LOW", "HIGH"),
                        help="override hue range, 0-179")
    parser.add_argument("--sat-min", type=int, help="override minimum saturation, 0-255")
    parser.add_argument("--sat-max", type=int, help="override maximum saturation, 0-255")
    parser.add_argument("--val-min", type=int, help="override minimum brightness, 0-255")
    parser.add_argument("--min-spot", type=float, default=2, metavar="PERCENT",
                        help="ignore keyed spots smaller than this %% of the picture, such as "
                             "skin or wood (default: 2; 0 keeps every spot)")
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=None,
                        help="flip left-right like a mirror (default: on for a webcam, "
                             "off for a phone stream)")
    parser.add_argument("--save-dir", default="saved", metavar="DIR",
                        help="remember the accepted room picture and cloth colour here, "
                             "one folder per camera (default: saved)")
    parser.add_argument("--no-save", action="store_true",
                        help="don't load or save the room picture and cloth colour")
    parser.add_argument("--record-dir", default="recordings", metavar="DIR",
                        help="R saves videos of the effect here, without any labels "
                             "(default: recordings)")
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
    if not math.isfinite(args.min_spot) or not 0 <= args.min_spot <= 50:
        parser.error("min-spot must be between 0 and 50 percent")
    folder = None if args.no_save else saved_folder(args.save_dir, args.camera)
    saved_key, saved_room = load_saved(folder) if folder else (None, None)
    # A colour named on the command line wins; otherwise the colour kept last time.
    key = PRESETS[args.color] if args.color else saved_key or PRESETS["yellow"]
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
    camera = recorder = None
    try:
        if args.self_test:
            self_test()
            return 0
        stream = isinstance(args.camera, str)
        # A webcam faces you, so it is mirrored; a phone usually films the room as it is.
        mirror = (not stream) if args.mirror is None else args.mirror
        camera = open_camera(args.camera)
        if not camera.isOpened():
            raise RuntimeError(camera_help(args.camera))
        if stream:
            # A stream can't be asked for a size, so its frames are scaled to fit.
            max_w, max_h = args.width, args.height
        else:
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            camera.set(cv2.CAP_PROP_FPS, 30)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            # Bound processing and background memory even if a camera returns 4K.
            max_w, max_h = 1280, 720
        # The room picture and videos keep the camera's full resolution (a phone's
        # 1080x1920); the cloth is found on the smaller picture to keep it fast.
        full_w, full_h = RECORD_MAX if stream else (max_w, max_h)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, args.width, args.height)
        capture = BackgroundCapture(args.countdown, args.samples)
        calibration = Calibration()
        motion = MotionCheck()
        recorder = Recorder()
        room_source = room = None  # The room picture, and that picture at preview size.
        gains = None  # Lighting correction for the room picture, smoothed over frames.
        # Nothing recorded is used until the user has checked it and pressed K.
        room_pending = False  # The room picture is waiting for K.
        room_from_disk = False  # The room picture being checked was saved last time.
        pending_key = None  # A measured cloth colour waiting for K.
        min_spot = args.min_spot / 100
        show_mask = False
        first_frame = True
        previous, fps = time.perf_counter(), 0.0
        last_snapshot, snapshots = 0.0, 0
        if args.snapshot_dir:
            Path(args.snapshot_dir).mkdir(parents=True, exist_ok=True)
        if args.color is None and saved_key:
            print(f"Using the saved cloth colour: {key_options(saved_key)}")
        print("B: record the room again | C: measure the cloth colour | K: OK | "
              "X: cancel a measured colour | R: start/stop a video | "
              "M: mask + colour sliders | Q/Esc: quit")
        while True:
            ok, original = camera.read()
            if not ok or original is None:
                raise RuntimeError(camera_help(args.camera))
            now = time.perf_counter()
            full_shape = fitted_shape(original.shape, args.rotate, full_w, full_h)
            if first_frame:
                if stream or args.rotate:  # A phone or portrait picture isn't 4:3.
                    small_h, small_w = fitted_shape(original.shape, args.rotate, max_w, max_h)
                    cv2.resizeWindow(WINDOW, small_w, small_h)
                if saved_room is not None and saved_room.shape[:2] == full_shape:
                    # Start from last time's room, but only once the user has checked it.
                    capture.background = saved_room
                    room_pending = room_from_disk = True
                    motion.reset(saved_room)
                    print("Found the saved room picture: check it and press K to use it, "
                          "or B to record the room again.")
                else:
                    if saved_room is not None:
                        print("The saved room picture is a different size, so the room "
                              "is recorded again.")
                    print("Setup: step out of view with the cloth while the room is "
                          "recorded. Then check the picture and press K.")
                    capture.start(now)
                first_frame = False
            if capture.background is not None and capture.background.shape[:2] != full_shape:
                capture.background = None
                capture.start(now)
                room_pending = False
                motion.reset()
            # The full-size picture is only made when it is needed: it costs about 10 ms.
            if capture.active or recorder.active:
                full = prepare(original, args.rotate, full_w, full_h, mirror)
                frame = prepare(full, 0, max_w, max_h, False)
            else:
                full = None
                frame = prepare(original, args.rotate, max_w, max_h, mirror)
            if capture.update(full, now):
                room_pending, room_from_disk = True, False
                gains = None
                motion.reset(capture.background)
                print("Room recorded. Check that nobody and no cloth is in the picture, then "
                      "press K to go on (B to record again).")
            if show_mask:
                if visible(MASK):
                    key = read_trackbars(key)
                else:
                    show_mask = False
            measured = calibration.update(frame, now)
            if measured:
                pending_key = measured
                print(f"Colour measured: {key_options(measured)}\nPink shows what will "
                      "vanish. K: keep it | C: measure again | X: cancel")
            if capture.background is not room_source:
                room_source = capture.background
                room = None if room_source is None else shrink(room_source, frame.shape[:2])
            alpha = cloth_alpha(frame, key, min_spot)
            effect_on = False
            recording = None  # What goes into the video: the picture with no labels.
            cloth_in_room = False
            # What to show, most urgent first: recording, the room picture to check,
            # measuring the cloth, the measured colour to check, then the effect itself.
            if capture.active or calibration.active:
                output = frame.copy()
            elif room_pending:
                room_alpha = cloth_alpha(room, key, min_spot)
                cloth_in_room = largest_spot(room_alpha) >= CLOTH_IN_ROOM
                output = highlight(room, room_alpha)
                if room_from_disk:  # Has the camera moved since that picture was taken?
                    motion.update(frame, now)
            elif pending_key:
                output = highlight(frame, cloth_alpha(frame, pending_key, min_spot))
            elif room is not None:
                latest = match_lighting(frame, room, alpha)
                gains = latest if gains is None else 0.8 * gains + 0.2 * latest
                output = composite(frame, adjust_lighting(room, gains), alpha)
                motion.update(frame, now)
                effect_on = True
                if recorder.active:  # The same effect at full size, for the video.
                    recording = composite(
                        full, adjust_lighting(room_source, gains),
                        cv2.resize(alpha, full.shape[1::-1], interpolation=cv2.INTER_LINEAR))
            else:
                output = frame.copy()
            if recorder.active:
                # While the room or the colour is being set, the video shows the plain
                # camera picture, never the pink check or any label.
                recorder.write(full if recording is None else recording, now)
            current = 1 / max(now - previous, 1e-6)
            fps = current if not fps else 0.9 * fps + 0.1 * current
            previous = now
            h, w = frame.shape[:2]
            chip(output, "INVISIBILITY CLOAK", 20, 20)
            chip(output, f"{fps:04.1f} FPS", max(20, w - 145), 20)
            hints = HINTS
            if capture.active:
                chip(output, capture.message(now), 20, h // 2)
            elif room_pending:
                chip(output, "SAVED ROOM / CHECK IT" if room_from_disk
                     else "ROOM RECORDED / CHECK IT", 20, 66)
                if cloth_in_room:
                    chip(output, "CLOTH IN PICTURE? / PRESS B", 20, 112, color=WARN)
                elif room_from_disk and motion.moved:
                    chip(output, "CAMERA MOVED? / PRESS B", 20, 112, color=WARN)
                hints = ROOM_HINTS
            elif pending_key and not calibration.active:
                chip(output, "PINK = WHAT WILL VANISH", 20, 66)
                hints = COLOUR_HINTS
            elif effect_on:
                chip(output, "READY / HOLD UP CLOTH", 20, 66)
                if motion.moved:
                    chip(output, "CAMERA MOVED / PRESS B", 20, 112, color=WARN)
            if recorder.active:  # Only in this window: the video itself has no labels.
                seconds = int(recorder.seconds(now))
                chip(output, f"REC {seconds // 60}:{seconds % 60:02d}", max(20, w - 110), 66,
                     color=WARN)
            chip(output, hints, 20, h - 48, scale=0.42)
            if calibration.active:
                x, y, side = calibration.box(frame.shape)
                cv2.rectangle(output, (x, y), (x + side, y + side), MINT, 2)
                chip(output, calibration.message(now), 20, max(158, y - 52))
            elif calibration.message(now):
                chip(output, calibration.message(now), 20, 158, color=calibration.notice_color)
            if show_mask:
                cv2.imshow(MASK, (alpha * 255).astype(np.uint8))
            if (args.snapshot_dir and effect_on
                    and now - last_snapshot >= args.snapshot_every and snapshots < 100):
                last_snapshot, snapshots = now, snapshots + 1
                save_snapshot(args.snapshot_dir, snapshots, frame, alpha, output, key)
            cv2.imshow(WINDOW, output)
            # pollKey doesn't wait: waitKey(1) slept about 11 ms a frame on Windows.
            pressed = cv2.pollKey() & 0xFF
            if pressed in (ord("q"), ord("Q"), 27) or not visible(WINDOW):
                break
            if pressed in (ord("b"), ord("B")):
                capture.start(time.perf_counter())
                room_pending, pending_key = False, None
                motion.reset()
            elif pressed in (ord("k"), ord("K")):
                if room_pending:
                    room_pending = False
                    motion.reset(capture.background)
                    print("Room picture accepted. Come back and hold up the cloth.")
                    if folder and not room_from_disk:
                        try:
                            save_room(folder, capture.background)
                            print(f"Saved the room picture for next time in {folder}")
                        except OSError as exc:
                            print(f"Couldn't save the room picture: {exc}", file=sys.stderr)
                elif pending_key:
                    key, pending_key = pending_key, None
                    calibration.announce("COLOUR SET", time.perf_counter())
                    print(f"Colour kept: {key_options(key)}")
                    if folder:
                        try:
                            save_key(folder, key)
                            print(f"Saved the cloth colour for next time in {folder}")
                        except OSError as exc:
                            print(f"Couldn't save the cloth colour: {exc}", file=sys.stderr)
                    if show_mask:
                        set_trackbars(key)
            elif pressed in (ord("c"), ord("C")) and not (capture.active or room_pending):
                pending_key = None
                calibration.start(time.perf_counter())
            elif pressed in (ord("x"), ord("X")) and pending_key:
                pending_key = None
                calibration.announce("KEPT THE OLD COLOUR", time.perf_counter())
                print(f"Measured colour cancelled. Still using: {key_options(key)}")
            elif pressed in (ord("r"), ord("R")):
                if recorder.active:
                    path, seconds = recorder.stop()
                    print(f"Video saved: {path} ({seconds:.1f} s)")
                else:
                    path = Path(args.record_dir) / time.strftime("cloak-%Y%m%d-%H%M%S.mp4")
                    try:
                        recorder.start(path, full_shape, time.perf_counter())
                        print(f"Recording {recorder.size[0]}x{recorder.size[1]} to {path}. "
                              "Press R again to stop.")
                    except OSError as exc:
                        print(f"Couldn't start the video: {exc}", file=sys.stderr)
            elif pressed in (ord("m"), ord("M")):
                show_mask = not show_mask
                if show_mask:
                    open_mask_window(key)
                    cv2.imshow(MASK, (alpha * 255).astype(np.uint8))
                else:
                    print(f"Colour key: {key_options(key)}")
                    if visible(MASK):
                        cv2.destroyWindow(MASK)
        return 0
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, ValueError, OSError, cv2.error) as exc:
        print(f"Invisibility cloak: {exc}", file=sys.stderr)
        return 1
    finally:
        if recorder is not None and recorder.active:
            path, seconds = recorder.stop()  # Finish the file so it plays.
            print(f"Video saved: {path} ({seconds:.1f} s)")
        if camera is not None:
            camera.release()
            cv2.destroyAllWindows()


def main():
    raise SystemExit(run())


if __name__ == "__main__":
    main()
