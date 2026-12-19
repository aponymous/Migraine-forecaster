"""Indoor hockey trainer: ball-tracking prototype.

Opens a webcam, tracks a coloured ball and runs a simple reaction drill on
screen (move the ball into the circle). On exit it prints a short report on
how well the camera and tracking performed.

    python main.py                    # default webcam
    python main.py --camera 1 --fps 60
    python main.py --video clip.mp4   # run on a recorded clip instead

Keys:  click = sample ball colour   d = drill on/off   m = show mask
       r = reset score              q / Esc = quit
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from tracker import BallColor, BallTracker

WINDOW = "Hockey trainer"
COLOR_FILE = Path(__file__).with_name("ball_color.json")


class ReactionDrill:
    """A target circle appears; get the ball inside it and hold briefly to score."""

    def __init__(self, width: int, height: int, hold_s: float = 0.25):
        self.width, self.height = width, height
        self.radius = int(min(width, height) * 0.08)
        self.hold_s = hold_s
        self.reset(0.0)

    def reset(self, t: float) -> None:
        self.score = 0
        self.times: list[float] = []
        self.target = (self.width // 2, self.height // 2)
        self.spawned_at = t
        self.inside_since: float | None = None

    def _new_target(self, t: float) -> None:
        margin = self.radius + 10
        old = self.target
        for _ in range(50):
            new = (
                random.randint(margin, self.width - margin),
                random.randint(margin, self.height - margin),
            )
            # Keep targets far enough apart that the ball has to travel.
            if np.hypot(new[0] - old[0], new[1] - old[1]) > min(self.width, self.height) * 0.35:
                break
        self.target = new
        self.spawned_at = t
        self.inside_since = None

    def update(self, det, t: float) -> None:
        inside = det is not None and (
            np.hypot(det.x - self.target[0], det.y - self.target[1]) < self.radius
        )
        if not inside:
            self.inside_since = None
            return
        if self.inside_since is None:
            self.inside_since = t
        if t - self.inside_since >= self.hold_s:
            self.score += 1
            self.times.append(t - self.spawned_at)
            self._new_target(t)

    def draw(self, frame) -> None:
        colour = (0, 255, 255) if self.inside_since is not None else (0, 255, 0)
        cv2.circle(frame, self.target, self.radius, colour, 3)
        text = f"Score {self.score}"
        if self.times:
            text += f"   last {self.times[-1]:.2f}s   best {min(self.times):.2f}s"
        cv2.putText(frame, text, (10, self.height - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


class PiCamera:
    """Raspberry Pi camera module (ribbon cable), wrapped to look like cv2.VideoCapture."""

    def __init__(self, width: int, height: int, fps: int, exposure_us: float | None):
        from picamera2 import Picamera2  # only available on a Raspberry Pi

        controls = {"FrameRate": fps}
        if exposure_us is not None:
            controls.update({"AeEnable": False, "ExposureTime": int(exposure_us)})
        self.cam = Picamera2()
        # picamera2's "RGB888" is laid out in memory as BGR, which is what OpenCV expects.
        self.cam.configure(self.cam.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"}, controls=controls))
        self.cam.start()

    def read(self):
        return True, self.cam.capture_array()

    def release(self) -> None:
        self.cam.stop()


def open_source(args):
    if args.picamera:
        return PiCamera(args.width, args.height, args.fps, args.exposure)
    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        cap = cv2.VideoCapture(args.camera)
        # MJPG lets most USB webcams reach their higher frame rates.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if args.exposure is not None:
            # Best effort: the values a camera accepts vary by driver.
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1 if sys.platform.startswith("linux") else 0.25)
            cap.set(cv2.CAP_PROP_EXPOSURE, args.exposure)
            cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    if not cap.isOpened():
        sys.exit("Could not open the camera or video file.")
    return cap


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    p.add_argument("--video", help="use a video file instead of the webcam")
    p.add_argument("--picamera", action="store_true",
                   help="use a Raspberry Pi camera module; --exposure is then in microseconds")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=60, help="frame rate to request from the webcam")
    p.add_argument("--exposure", type=float,
                   help="lock exposure to this driver-specific value (lower = shorter = less blur)")
    p.add_argument("--headless", action="store_true", help="no window; just print the report")
    p.add_argument("--no-drill", action="store_true", help="tracking only")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cap = open_source(args)

    ok, frame = cap.read()
    if not ok:
        sys.exit("The camera opened but returned no image.")
    height, width = frame.shape[:2]
    video_fps = cap.get(cv2.CAP_PROP_FPS) if args.video else 0

    color = BallColor.load(COLOR_FILE) if COLOR_FILE.exists() else BallColor()
    tracker = BallTracker(color)
    drill = None if args.no_drill else ReactionDrill(width, height)
    trail: deque[tuple[int, int]] = deque(maxlen=30)
    state = {"frame": frame, "show_mask": False, "drill_on": drill is not None}

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        hsv = cv2.cvtColor(state["frame"], cv2.COLOR_BGR2HSV)
        patch = hsv[max(y - 4, 0):y + 5, max(x - 4, 0):x + 5]
        tracker.color = BallColor.from_patch(patch)
        tracker.color.save(COLOR_FILE)
        tracker.reset()
        c = tracker.color
        print(f"Ball colour set to H={c.h} S={c.s} V={c.v} (saved to {COLOR_FILE.name})")

    if not args.headless:
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, on_mouse)
        if not COLOR_FILE.exists():
            print("Click on the ball in the window to set its colour.")

    frames = detections = 0
    frame_gaps: list[float] = []
    process_ms: list[float] = []
    start = last_t = time.perf_counter()

    while ok:
        now = time.perf_counter()
        # For a video file, use the clip's own timeline rather than playback speed.
        t = frames / video_fps if video_fps else now - start
        if frames:
            frame_gaps.append(now - last_t)
        last_t = now

        t0 = time.perf_counter()
        det = tracker.update(frame, t)
        process_ms.append((time.perf_counter() - t0) * 1000)
        frames += 1
        detections += det is not None

        if drill and state["drill_on"]:
            drill.update(det, t)

        if not args.headless:
            state["frame"] = frame
            view = frame.copy()
            if state["show_mask"]:
                mask = tracker.color.mask(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
                view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            if det:
                trail.append((int(det.x), int(det.y)))
                cv2.circle(view, (int(det.x), int(det.y)), int(det.radius), (255, 0, 255), 2)
            for a, b in zip(trail, list(trail)[1:]):
                cv2.line(view, a, b, (255, 0, 255), 2)
            if drill and state["drill_on"]:
                drill.draw(view)
            recent = frame_gaps[-30:]
            fps = len(recent) / sum(recent) if recent and sum(recent) > 0 else 0
            status = f"{fps:4.0f} fps  {process_ms[-1]:4.1f} ms  " + (
                f"speed {det.speed:5.0f} px/s" if det else "NO BALL")
            cv2.putText(view, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255) if det else (0, 0, 255), 2)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                state["show_mask"] = not state["show_mask"]
            if key == ord("d") and drill:
                state["drill_on"] = not state["drill_on"]
            if key == ord("r") and drill:
                drill.reset(t)

        ok, frame = cap.read()

    cap.release()
    if not args.headless:
        cv2.destroyAllWindows()
    report(args, width, height, frames, detections, frame_gaps, process_ms, drill)


def report(args, width, height, frames, detections, frame_gaps, process_ms, drill) -> None:
    if frames < 2:
        return
    print("\n--- Session report ---")
    print(f"Frame size:        {width} x {height}")
    if not args.video:
        fps = len(frame_gaps) / sum(frame_gaps)
        print(f"Camera frame rate: {fps:.1f} fps (requested {args.fps})")
        if fps < 45:
            print("  -> Below 45 fps. Fine for dribbling; fast passes may be missed.")
            print("     Try a lower resolution (--width 640 --height 480) or more light.")
    print(f"Tracking time:     {np.mean(process_ms):.1f} ms average, {np.max(process_ms):.1f} ms worst")
    print(f"Ball found in:     {100 * detections / frames:.0f}% of frames")
    if drill and drill.times:
        print(f"Drill:             {drill.score} targets, average {np.mean(drill.times):.2f}s, "
              f"best {min(drill.times):.2f}s")


if __name__ == "__main__":
    main()
