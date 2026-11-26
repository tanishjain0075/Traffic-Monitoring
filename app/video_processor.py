import cv2
import numpy as np
from pathlib import Path

class VideoProcessor:
    """Utility class to read video frames and provide them for processing."""

    def __init__(self, video_path: str, resize_width: int = 1280):
        self.video_path = Path(video_path)
        if not self.video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        self.cap = cv2.VideoCapture(str(self.video_path))
        self.resize_width = resize_width
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def __iter__(self):
        return self

    def __next__(self):
        ret, frame = self.cap.read()
        if not ret:
            self.cap.release()
            raise StopIteration
        # optional resize while keeping aspect ratio
        if self.resize_width:
            h, w = frame.shape[:2]
            scale = self.resize_width / w
            frame = cv2.resize(frame, (self.resize_width, int(h * scale)))
        return frame

    def release(self):
        self.cap.release()

