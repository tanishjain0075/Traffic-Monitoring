import streamlit as st
import torch
import cv2
import numpy as np
import tempfile
import os
from pathlib import Path

from app.video_processor import VideoProcessor
from app.detection import YOLODetector
from app.tracking import Tracker
from app.analytics import Analytics

st.set_page_config(page_title="AI Smart Traffic Monitoring", layout="wide")
st.title("AI Smart Traffic Monitoring Dashboard")

# Sidebar controls
with st.sidebar:
    st.header("Configuration")
    device = st.selectbox("Device", ["cuda", "cpu"], index=0 if torch.cuda.is_available() else 1)
    conf_thresh = st.slider("Detection confidence threshold", 0.0, 1.0, 0.3, 0.05)
    max_frames = st.number_input("Max frames to process (0 = all)", min_value=0, value=0, step=10)

uploaded_file = st.file_uploader("Upload traffic video (MP4, AVI)", type=["mp4", "avi", "mov"])

if uploaded_file:
    # Save to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
        tmp_file.write(uploaded_file.read())
        video_path = tmp_file.name
    st.success(f"Saved video to temporary path: {video_path}")

    # Initialize components
    detector = YOLODetector(device=device)
    tracker = Tracker()
    analytics = Analytics()

    vp = VideoProcessor(video_path)
    frame_idx = 0
    progress_bar = st.progress(0)
    frame_placeholder = st.empty()

    for frame in vp:
        if max_frames and frame_idx >= max_frames:
            break
        # Detection
        detections = detector.detect(frame)
        # Apply confidence threshold
        detections = [d for d in detections if d[4] >= conf_thresh]
        # Tracking
        tracked = tracker.update(detections)
        # Analytics update
        analytics.update(tracked, frame_idx)

        # Draw detections & tracks on a copy for display
        disp = frame.copy()
        for tid, x1, y1, x2, y2, conf, cls in tracked:
            color = (0, 255, 0)
            cv2.rectangle(disp, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(disp, f"ID:{tid}", (int(x1), int(y1)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        # Convert to RGB for Streamlit
        disp_rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(disp_rgb, channels="RGB", use_column_width=True)

        frame_idx += 1
        progress_bar.progress(frame_idx / (vp.frame_count or 1))

    vp.release()
    st.success("Processing complete!")

    # Show analytics summary
    summary = analytics.get_summary()
    st.subheader("Summary Metrics")
    col1, col2 = st.columns(2)
    col1.metric("Total Vehicles", summary["total_vehicles"])
    col1.metric("Avg Vehicles / Frame", f"{summary['avg_vehicles_per_frame']:.2f}")
    col2.json(summary["direction_counts"])
    col2.json(summary["lane_occupancy"])

    # Congestion prediction (optional)
    if analytics.train_or_update_model():
        prob = analytics.predict_congestion()
        if prob is not None:
            st.subheader("Congestion Prediction")
            st.progress(prob)
            st.caption(f"Congestion probability: {prob:.2%}")

