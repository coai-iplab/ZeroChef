"""Reading video frames with ffmpeg instead of OpenCV."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


def frames_ffmpeg(video_path: Path, frame_sample: int, ffmpeg_bin: str = "ffmpeg"):
    """Yield every ``frame_sample``-th frame (indices 0, fs, 2 fs, ...) as BGR ``(h, w, 3)`` uint8.

    Used for EPIC-Tents, whose GoPro videos contain corrupted packets: OpenCV stops reading at
    the first one, at a point that depends on the version of its decoder, whereas
    ``ffmpeg -err_detect ignore_err`` (ffmpeg >= 7) skips the packet and reads the whole video.
    The frames selected are the same as those of the OpenCV path.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not (w and h):
        return
    cmd = [ffmpeg_bin, "-v", "error", "-err_detect", "ignore_err", "-i", str(video_path),
           "-vf", f"select='not(mod(n\\,{frame_sample}))'", "-vsync", "0",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    nbytes = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.wait()
