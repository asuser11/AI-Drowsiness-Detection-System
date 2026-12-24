# AI Drowsiness Detection & Driver Safety System (`v3.0`)

![CI](https://github.com/asuser11/AI-Drowsiness-Detection-System/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Architecture](https://img.shields.io/badge/DMS-Multi--Modal%20v3.0-0ea5e9)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**B.Tech CSE (Artificial Intelligence & Machine Learning) — Final Year Project (Session 2025–26)**  
Axis Institute of Technology & Management, Kanpur *(Affiliated to Dr. A.P.J. Abdul Kalam Technical University, Lucknow)*

- **Team:** Aman Sharma (`2307191539001`), Ankit Katiyar (`2307191539002`), Ayush Shukla (`2207191530021`)
- **Project Guide:** Mr. Deepak Kumar (Assistant Professor, CSE)
- **Head of Department:** Dr. Shubha Jain (Prof. & Head, CSE)

---

## Overview (`v3.0` Driver Monitoring & Safety Upgrade)
An ultra-fast, multi-modal **Driver Monitoring & Safety System (DMS)** evolved from the verified OpenCV + 24×24 CNN prototype into a complete automotive-grade sensing, behavioral profiling, and graduated safety escalation pipeline:

```mermaid
flowchart TD
    Cam["RGB / 850nm IR Camera Frame"] --> Light["Bidirectional Lighting Analyzer\n(Gamma Lift + CLAHE Night / Highlight Compression Glare)"]
    Light --> Vis["Pluggable Vision Backend\n(MediaPipe 468 FaceMesh + solvePnP | Haar Cascade Fallback)"]
    Vis --> CNN["Single-Scale 24x24 Grayscale CNN\n(_model_has_rescaling_layer auto-detects Rescaling)"]
    Vis --> Geom["Pure-Python Metrics & Calibration\n(Adaptive Driver Baseline EAR · MAR · EMA Smoothing)"]
    CNN --> Fusion["Confidence-Weighted Multimodal Fusion\n(Appearance + Geometry + NHTSA PERCLOS P80 + 3D Head Pose)"]
    Geom --> Fusion
    Fusion --> Safe["SafetyRuleEngine & SensorWatchdog\n(Camera Occlusion Fail-Safe + DriverBehaviorProfiler + L0-L3 Tiers)"]
    Safe --> Act["Non-Blocking Async JSONL Telemetry / FastAPI Cockpit / Audio-Visual Alert"]
```

### Core Engineering Capabilities
- **Human-Nature Adaptive Calibration (`src/perclos.py`):** Learns each driver's resting baseline `EAR`, `MAR`, and resting head pitch/yaw (`BaselineCalibrator`), setting personalized eye-closure bounds (`0.16–0.25`) instead of one-size-fits-all thresholds.
- **NHTSA Standard PERCLOS (`P80`) & Blink Kinematics (`src/perclos.py`):** Tracks rolling-window `P80` eyelid closure ratio, blinks per minute (`BPM`), blink duration (`ms`), `>= 500ms` microsleep classification, and yawn-burst debouncing protected by `NaN`/`Inf`-safe `EMASmoother`.
- **Daylight Glare, Night Darkness & 850nm IR Adaptation (`src/vision_backend.py`):** Automatically classifies frames into `OPTIMAL`, `LOW_LIGHT`, `BRIGHT_GLARE`, `PITCH_DARK`, or `IR_NIGHT_ACTIVE`, applying cached gamma LUT + CLAHE equalization without per-frame allocation lag.
- **3D Head Pose & Distraction Detection (`src/head_pose.py`):** Supports both 6-DOF OpenCV `cv2.solvePnP` rotation (`yaw`, `pitch`, `roll`) and pure-Python geometric projection for headless tests.
- **Multi-Modal Fusion & Fail-Safe Watchdog (`src/fusion.py`, `src/safety_rules.py`):**
  - Re-weights appearance CNN vs geometric/temporal evidence automatically during night/glare degradation.
  - **`SensorWatchdog`** triggers explicit `CAMERA_OCCLUDED` / `NO_FACE_TIMEOUT` alerts rather than silently assuming `"Awake"`.
  - **`DriverBehaviorProfiler`** tracks a continuous `0–100` **Vigilance Index** (`NOMINAL_FOCUSED`, `FATIGUE_TRENDING`, `DISTRACTION_HABIT`, `MICROSLEEP_HAZARD`, `SENSOR_BLIND`) and enforces highway-speed (`>= 60 km/h`) and >2-hour trip (`>= 120 min`) escalations across **`L0_NOMINAL` → `L3_CRITICAL_INTERVENTION`**.
- **Low-Latency Runtime & Verification (`src/telemetry.py`, `src/server.py`):** Offloads disk JSONL telemetry to a daemon `AsyncTelemetryWriter`, uses cached LUTs + `model(tensor, training=False)`, provides **6 deterministic headless scenarios** (`--simulate`), optional **FastAPI REST API** (`--serve`), and an interactive **ADAS DMS Web Cockpit** (`web/index.html`).

---

## Project Structure
```text
AI-Drowsiness-Detection-System/
├── src/
│   ├── metrics.py                 # ITU-R BT.601 grayscale, EAR, MAR & legacy 0–10 scorer
│   ├── perclos.py                 # Adaptive baseline, NaN-safe EMA, NHTSA P80 PERCLOS & blinks
│   ├── head_pose.py               # 3D Head Pose (cv2.solvePnP + pure-Python 2D estimator)
│   ├── vision_backend.py          # MediaPipe 468 FaceMesh, day/night LUT/CLAHE & IR adapter
│   ├── fusion.py                  # Confidence-weighted multi-modal fusion engine
│   ├── safety_rules.py            # SensorWatchdog, DriverBehaviorProfiler & L0-L3 rule engine
│   ├── telemetry.py               # AsyncTelemetryWriter + 6-scenario headless simulator
│   ├── server.py                  # Optional FastAPI REST API + evaluation handlers
│   ├── drowsiness_detector.py     # Real-time v3 runtime (webcam, --simulate, --serve)
│   └── train_cnn.py               # 24×24 CNN training, augmentation, metrics JSON & TFLite export
├── web/
│   └── index.html                 # Interactive DMS v3 Cockpit (scrolling waveform + 6 scenarios)
├── tests/
│   ├── test_metrics.py            # Unit tests for BT.601, EAR, MAR & legacy scorer (6 tests)
│   ├── test_preprocessing.py      # Headless CNN Rescaling auto-detection & scaling tests (5 tests)
│   └── test_v3_engine.py          # v3 engine, safety, day/night, async IO & latency SLA tests
├── docs/
│   ├── Drowsiness_Detection_Report_Corrected.pdf
│   └── original_report_aaa_merged.pdf
├── .github/workflows/ci.yml       # Syntax, unittest suite & headless scenario smoke checks
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Run Unit Tests & Sub-Millisecond Latency Verification *(Zero GPU / Webcam Needed)*
```bash
python3 -m unittest discover -s tests -v
```

### 2. Run Deterministic Headless Safety Scenarios (`--simulate`)
```bash
python3 src/drowsiness_detector.py --simulate microsleep_episode --json
python3 src/drowsiness_detector.py --simulate bright_glare_sunlight --json
python3 src/drowsiness_detector.py --simulate low_light_degradation --telemetry-out runs/night.jsonl
```

### 3. Open the Interactive ADAS Cockpit (`web/index.html`) or Start FastAPI Server
```bash
# Option A: Open web/index.html directly in any modern browser
# Option B: Serve dashboard + REST evaluation endpoints (/api/v1/evaluate, /api/v1/simulate/*)
pip install -r requirements.txt
python3 src/drowsiness_detector.py --serve --port 8000
```

### 4. Train or Export Edge TFLite CNN *(Optional — requires `data/eyes/{Closed,Open}`)*
```bash
python3 src/train_cnn.py --data_dir data/eyes --augment --output models/drowsiness_cnn.keras \
  --export_tflite models/drowsiness_cnn_int8.tflite --metrics_out runs/train_metrics.json
```

### 5. Run Real-Time Camera Detector (`Auto MediaPipe -> Haar Fallback`)
```bash
python3 src/drowsiness_detector.py --model models/drowsiness_cnn.keras --ir-camera --speed-kmh 75 --telemetry-out runs/drive.jsonl
```

---

## Hardware & Engineering Scope
- **Physical Sensor Calibration:** Sub-millisecond fusion, cached photometric LUTs, and non-blocking async telemetry run without software stutter; actual physical camera FPS still depends on host webcam exposure time and OS hardware drivers.
- **Nighttime Visibility:** Adaptive gamma + CLAHE improves contrast down to dim cabin lighting, while active **850nm Infrared (`--ir-camera`)** hardware remains recommended for pitch-dark highway cabins (`luma < 12` triggers explicit `CAMERA_OCCLUDED` fail-safe warning rather than guessing).

---

## Key Corrections Preserved from Draft B.Tech Report
- Fixed draft typos (`cy2` → `cv2`, `numgy` → `numpy`, duplicate `VideoCapture(0)`), exact **ITU-R BT.601** luma weights (`0.299 / 0.587 / 0.114`), realistic ML classification reports (no fabricated `100% accuracy`), and commit `4a618e9` eliminating silent double `255.0` pixel normalization.

## License
Released under the [MIT License](LICENSE).
