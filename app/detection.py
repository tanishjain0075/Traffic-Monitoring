try:
    import torch
    from ultralytics import YOLO
except Exception as e:
    # Fallback stub when dependencies are not available (e.g., in sandbox)
    torch = None
    YOLO = None
    _import_error = e

from pathlib import Path
import numpy as np
import cv2

class YOLODetector:
    """Wrapper around YOLO26n model for vehicle detection.
    Assumes the model weights are stored at ``models/yolo26n.pt``.
    """

    def __init__(self, weights_path: str = "models/yolo26n.pt", device: str = None):
        self.weights_path = Path(weights_path)
        if not self.weights_path.is_file():
            # In sandbox or fresh setup the weight file may be missing.
            # Fall back to a dummy detector that returns no detections.
            self.model = None
            # Use a simple print warning; avoid importing Streamlit here.
            print(f"[Warning] YOLO weights not found at {self.weights_path}. Detector will be inert.")
            return
        # Choose device: GPU if available, else CPU
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        # ultralytics YOLO loads the model with .load()
        self.model = YOLO(str(self.weights_path), device=self.device)
        # Set model to detect only vehicle‑related classes (e.g., car, bus, truck, motorcycle)
        self.vehicle_classes = {2, 3, 5, 7}  # COCO ids: car, motorcycle, bus, truck

    def detect(self, frame: np.ndarray):
        """Run inference on a single BGR frame.
        Returns a list of detections ``[(x1, y1, x2, y2, conf, class_id), ...]``.
        """
        # Convert BGR to RGB as required by ultralytics
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.model(rgb, agnostic_nms=True, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                cls = int(box.cls.item())
                if cls not in self.vehicle_classes:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = box.conf.item()
                detections.append((x1, y1, x2, y2, conf, cls))
        return detections

