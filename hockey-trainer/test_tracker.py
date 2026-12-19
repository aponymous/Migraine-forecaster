"""Checks the tracker against synthetic footage where the true ball position is known.

    python test_tracker.py            # run the checks
    python test_tracker.py clip.avi   # also write the synthetic clip to a file
"""

import sys

import cv2
import numpy as np

from tracker import BallColor, BallTracker

W, H, FPS, RADIUS = 1280, 720, 60, 14
ORANGE_BGR = (0, 110, 255)


def synthetic_frames(n=300, seed=1):
    """A ball moving on a noisy grey floor, with distractors. Yields (frame, x, y)."""
    rng = np.random.default_rng(seed)
    for i in range(n):
        t = i / FPS
        frame = np.full((H, W, 3), 90, np.uint8)
        frame = cv2.add(frame, rng.integers(0, 25, (H, W, 3), dtype=np.uint8))
        # Distractors: a same-coloured line (stick tape) and a different-coloured ball.
        cv2.line(frame, (100, 650), (500, 680), ORANGE_BGR, 6)
        cv2.circle(frame, (1100, 120), 20, (200, 60, 40), -1)
        x = W / 2 + 480 * np.sin(1.7 * t)
        y = H / 2 + 250 * np.sin(2.9 * t + 0.5)
        cv2.circle(frame, (int(round(x)), int(round(y))), RADIUS, ORANGE_BGR, -1, cv2.LINE_AA)
        yield frame, x, y


def main():
    tracker = BallTracker(BallColor())
    writer = None
    if len(sys.argv) > 1:
        writer = cv2.VideoWriter(sys.argv[1], cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))

    errors, missed, total = [], 0, 0
    for i, (frame, x, y) in enumerate(synthetic_frames()):
        if writer:
            writer.write(frame)
        det = tracker.update(frame, i / FPS)
        total += 1
        if det is None:
            missed += 1
        else:
            errors.append(np.hypot(det.x - x, det.y - y))
    if writer:
        writer.release()

    print(f"frames {total}, missed {missed}, mean error {np.mean(errors):.2f} px, "
          f"max error {np.max(errors):.2f} px")
    assert missed == 0, "ball lost in some frames"
    assert np.max(errors) < 3.0, "position error too large"

    # Red sits at both ends of the hue scale; make sure the wrap-around works.
    red = np.zeros((40, 40, 3), np.uint8)
    cv2.circle(red, (20, 20), 12, (0, 0, 255), -1)
    hsv = cv2.cvtColor(red, cv2.COLOR_BGR2HSV)
    color = BallColor.from_patch(hsv[16:25, 16:25])
    assert color.h in (0, 179), color.h
    assert BallTracker(color).update(red, 0.0) is not None, "red ball not found"
    print("OK")


if __name__ == "__main__":
    main()
