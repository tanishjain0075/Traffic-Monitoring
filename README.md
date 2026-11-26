# AI‑Smart Traffic Monitoring

A Python 3.11 project for automated traffic video analysis using **OpenCV**, **PyTorch**, **YOLO26n**, **ByteTrack**, and a **Streamlit** dashboard.

## Features
- Upload and process traffic videos
- Real‑time vehicle detection & classification (YOLO26n)
- Multi‑object tracking (ByteTrack)
- Counting, direction, lane‑occupancy, and density metrics
- Congestion detection & short‑term prediction (XGBoost)
- Interactive analytics dashboard (Plotly + Streamlit)
- SQLite storage for per‑run results

## Project Layout
```
AI‑Smart‑Traffic‑Monitoring/
│   README.md
│   requirements.txt
│   run_dashboard.bat
│   .gitignore
│
└───app
    │   __init__.py
    │   video_processor.py
    │   detection.py
    │   tracking.py
    │   analytics.py
    │   dashboard.py
│
└───data   # sample videos, CSV exports
└───models # YOLO weights, ByteTrack models
```

## Setup (Windows 11)
1. **Install Python 3.11** (https://www.python.org/downloads/).
2. Open a PowerShell terminal in the project root and run:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   - If you have an NVIDIA GPU, the `torch` wheel will automatically pick up CUDA 11.8 (compatible with RTX 3050).
3. Download the **YOLO26n** weights (e.g., `yolo26n.pt`) and place them in `models/`.
4. Run the dashboard:
   ```powershell
   .\venv\Scripts\Activate.ps1
   streamlit run app/dashboard.py
   ```
   The UI will open at `http://localhost:8501`.

## Development
- Add new video files to the `data/` folder.
- Extend `analytics.py` with custom ML models.
- Use Git for version control:
  ```powershell
  git init
  git add .
  git commit -m "Initial project scaffold"
  ```

Happy coding!
