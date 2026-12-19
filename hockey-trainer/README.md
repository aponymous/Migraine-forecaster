# Indoor hockey trainer: tracking prototype

Tracks a coloured ball with a webcam and runs a simple reaction drill on screen.
This is the first step towards the projector-based trainer: it proves the ball
tracking and shows whether the webcam is fast enough.

## Setup

Needs Python 3.9+ on a laptop, desktop or Raspberry Pi.

    pip install opencv-python numpy

## Run

    python main.py

1. Point the webcam at the floor and put the ball in view.
2. Click on the ball in the window. Its colour is saved for next time.
3. Move the ball into the green circle and hold it there briefly to score.
4. Press `q` to quit. A report prints the real frame rate and how often the ball was found.

Keys: `m` shows what the tracker sees (the ball should be the only white blob),
`d` turns the drill on or off, `r` resets the score.

Options:

    python main.py --camera 1             # a different webcam
    python main.py --width 640 --height 480 --fps 60
    python main.py --exposure 100         # lock exposure (value depends on the camera)
    python main.py --video clip.mp4       # run on a recorded clip

## Raspberry Pi camera module

On a Raspberry Pi with a ribbon-cable camera, use the system Python
(`sudo apt install python3-picamera2 python3-opencv`) and run:

    python main.py --picamera --width 640 --height 480 --fps 90 --exposure 4000

Here `--exposure` is in microseconds; 4000 (1/250 s) freezes a moving ball but
needs a well-lit room. A Pi 5 needs the narrower 22-pin camera cable.

## Tips

- Use a ball whose colour appears nowhere else in view (bright orange, pink or yellow).
- If the report shows a low frame rate, add light or lower the resolution.
  Webcams slow down in dim rooms to gather more light.
- If the ball smears when moving fast, lock a shorter exposure with `--exposure`.

## Check the tracker without a camera

    python test_tracker.py
