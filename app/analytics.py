import pandas as pd
import numpy as np
from collections import defaultdict
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

class Analytics:
    """Compute traffic metrics and run a simple congestion predictor.

    The class accumulates per‑frame detection data and provides:
    * total vehicle count
    * per‑lane occupancy (placeholder, assumes lane assignment elsewhere)
    * directional count (north/south/east/west based on movement vectors)
    * short‑term congestion score via a lightweight XGBoost regressor.
    """

    def __init__(self):
        self.frame_counts = []          # vehicle count per frame
        self.tracks = defaultdict(list) # track_id -> list of (centroid_x, centroid_y, frame_idx)
        self.scaler = StandardScaler()
        # Simple XGBoost model – will be trained incrementally on gathered data
        self.model = XGBRegressor(n_estimators=50, max_depth=3, learning_rate=0.1)
        self._trained = False

    @staticmethod
    def _centroid(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def update(self, tracked_objects, frame_idx: int):
        """Add detections from a single frame.

        ``tracked_objects`` is a list of ``(track_id, x1, y1, x2, y2, conf, cls)``.
        """
        self.frame_counts.append(len(tracked_objects))
        for track_id, x1, y1, x2, y2, _, _ in tracked_objects:
            cx, cy = self._centroid((x1, y1, x2, y2))
            self.tracks[track_id].append((cx, cy, frame_idx))

    def _compute_direction_counts(self):
        """Very naive direction estimation based on the first and last centroid.
        Returns a dict ``{"north": n, "south": n, ...}``.
        """
        dirs = defaultdict(int)
        for points in self.tracks.values():
            if len(points) < 2:
                continue
            (x0, y0, _), (x1, y1, _) = points[0], points[-1]
            dx, dy = x1 - x0, y1 - y0
            if abs(dx) > abs(dy):
                if dx > 0:
                    dirs["east"] += 1
                else:
                    dirs["west"] += 1
            else:
                if dy > 0:
                    dirs["south"] += 1
                else:
                    dirs["north"] += 1
        return dict(dirs)

    def get_summary(self):
        """Return a dictionary with the current aggregated metrics."""
        total_vehicles = sum(self.frame_counts)
        avg_vehicles_per_frame = np.mean(self.frame_counts) if self.frame_counts else 0
        direction_counts = self._compute_direction_counts()
        # Placeholder lane occupancy – returns zero for now
        lane_occupancy = {"lane_1": 0, "lane_2": 0, "lane_3": 0}
        return {
            "total_vehicles": int(total_vehicles),
            "avg_vehicles_per_frame": float(avg_vehicles_per_frame),
            "direction_counts": direction_counts,
            "lane_occupancy": lane_occupancy,
        }

    def _prepare_training_data(self):
        """Create a simple feature set: [avg_count_last_5_frames, std_count_last_5_frames]."""
        if len(self.frame_counts) < 5:
            return None, None
        recent = self.frame_counts[-5:]
        features = [[np.mean(recent), np.std(recent)]]
        # Target: simple congestion label – 1 if avg > threshold else 0
        threshold = 30  # arbitrary, can be tuned
        target = [1 if np.mean(recent) > threshold else 0]
        return features, target

    def train_or_update_model(self):
        """Fit the XGBoost model on the most recent window.
        If the model is already trained, we call ``fit`` again which performs
        incremental learning (XGBoost re‑fits from scratch, but the window is tiny
        so it's acceptable for this prototype).
        """
        X, y = self._prepare_training_data()
        if X is None:
            return False
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self._trained = True
        return True

    def predict_congestion(self):
        """Return a congestion probability (0‑1). If model not trained, returns None."""
        if not self._trained:
            return None
        X, _ = self._prepare_training_data()
        if X is None:
            return None
        X_scaled = self.scaler.transform(X)
        prob = self.model.predict_proba(X_scaled)[:, 1][0] if hasattr(self.model, "predict_proba") else self.model.predict(X_scaled)[0]
        return float(prob)

