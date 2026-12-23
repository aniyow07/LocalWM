"""Writing files that are either complete or not there, and videos through ffmpeg."""

import os
import subprocess
import time

import numpy as np

from .render import RESOLUTION

# Settings for ffmpeg.
LOSSLESS = ("-c:v", "libx264rgb", "-qp", "0", "-preset", "veryfast", "-g", "30", "-threads", "2")
TO_WATCH = ("-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart")


def finish(unfinished, path):
    """Gives a finished file its name. It tries for 10 seconds, because on Windows a virus scanner
    may hold a new file for a moment."""
    for tries in range(101):
        try:
            os.replace(unfinished, path)
            break
        except PermissionError:
            if tries == 100:
                raise
            time.sleep(0.1)
    if tries:
        print(f"{path}: was locked, renamed after {tries} more tries", flush=True)


def save_npz(path, **arrays):
    np.savez(path + ".tmp.npz", **arrays)
    finish(path + ".tmp.npz", path)


class Video:
    """Writes pictures one after another into a video file."""

    def __init__(self, path, size, fps, settings=TO_WATCH):
        """size: height, width"""
        name, ending = os.path.splitext(path)
        self.path, self.unfinished = path, f"{name}.tmp{ending}"
        height, width = size
        command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
        command += ["-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
        command += [*settings, self.unfinished]
        self.ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)

    def add(self, pictures):
        """One picture or several, uint8 [..., height, width, 3]"""
        self.ffmpeg.stdin.write(np.ascontiguousarray(pictures).tobytes())

    def close(self):
        self.ffmpeg.stdin.close()
        if self.ffmpeg.wait():
            raise RuntimeError(f"ffmpeg failed on {self.path}")
        finish(self.unfinished, self.path)


def save_video(path, columns, fps=15, scale=3):
    """Pictures side by side, enlarged. columns: [frames, height, width, 3], one for each"""
    pictures = np.concatenate(columns, 2)
    larger = ("-vf", f"scale=iw*{scale}:ih*{scale}:flags=neighbor")
    video = Video(path, pictures.shape[1:3], fps, (*larger, *TO_WATCH))
    video.add(pictures)
    video.close()


def read_video(path):
    """A recorded video. -> uint8 [frames, 144, 256, 3]"""
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    command = ["ffmpeg", "-loglevel", "error", "-i", path, *raw]
    pixels = subprocess.run(command, capture_output=True, check=True).stdout
    return np.frombuffer(pixels, np.uint8).reshape(-1, *RESOLUTION, 3)
