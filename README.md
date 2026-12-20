# AI Drowsiness Detection System

![CI](https://github.com/asuser11/AI-Drowsiness-Detection-System/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**B.Tech CSE (Artificial Intelligence & Machine Learning) — Final Year Project (Session 2025–26)**  
Axis Institute of Technology & Management, Kanpur *(Affiliated to Dr. A.P.J. Abdul Kalam Technical University, Lucknow)*

- **Team:** Aman Sharma (`2307191539001`), Ankit Katiyar (`2307191539002`), Ayush Shukla (`2207191530021`)
- **Project Guide:** Mr. Deepak Kumar (Assistant Professor, CSE)
- **Head of Department:** Dr. Shubha Jain (Prof. & Head, CSE)

---

## Overview
A real-time, non-invasive **Driver Drowsiness Detection System** built using **OpenCV** and a **Convolutional Neural Network (CNN / Keras & TensorFlow)** to monitor eye state from a webcam stream and trigger an immediate visual/audio alert when prolonged eye closure indicates fatigue.

The repository also includes:
- A **corrected, verified Python desktop pipeline** (`src/drowsiness_detector.py` & `src/train_cnn.py`).
- A **shared metrics & alertness scoring module** (`src/metrics.py`) implementing ITU-R BT.601 grayscale conversion, Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), and a `0–10` alertness score.
- A **companion web dashboard UI** (`web/index.html`) matching the alertness monitor shown in the project report (`Awake` / `Drowsy` / `Distracted`), including interactive simulation sliders.
- The **corrected B.Tech Project Report PDF** (`docs/Drowsiness_Detection_Report_Corrected.pdf`) alongside the original reference submission (`docs/original_report_aaa_merged.pdf`).

---

## Key Corrections Made Over the Draft Report
| Area | Draft PDF Issue | Corrected Version |
| :--- | :--- | :--- |
| Table of Contents | Abstract (`iii`) & Acknowledgement (`iv`) swapped | Aligned to actual pages (`iii` Acknowledgement, `iv` Abstract) |
| Abstract | Missing `%` sign (`more than 30 of all accidents`) | Fixed to `more than 30% of all road accidents` |
| System Analysis (Ch. 3) | Claimed `"100% accuracy"` from CNN | Replaced with realistic ML evaluation (Accuracy, Precision, Recall, F1-score & Confusion Matrix) |
| Dataset & Formula (Ch. 4) | `haggle` typo; rounded grayscale weights `0.29/0.59/0.11` | Corrected to **Kaggle** and **ITU-R BT.601** (`0.299R + 0.587G + 0.114B`) |
| Diagrams & Copy | `DOC / BIRC`, `wakeupp aplication`, unspaced alert text | Replaced with clean vector SVG diagrams and spaced, professional alert copy |
| Code Listing (Ch. 5) | Typos (`cy2`, `numgy`), mismatched `r_eye`/`reye`, double `VideoCapture(0)` | Rewritten, cross-platform, CLI-configurable, and tested in `src/drowsiness_detector.py` |
| Code vs Output | Desktop Haar-cascade listing vs modern web UI output | Documented both clearly as **Core CNN Detector** (`src/`) and **Companion Web UI** (`web/`) |

---

## Project Structure
```text
AI-Drowsiness-Detection-System/
├── src/
│   ├── metrics.py                 # BT.601 grayscale, EAR, MAR & alertness scoring
│   ├── drowsiness_detector.py     # Real-time OpenCV + Keras CNN webcam detector
│   └── train_cnn.py               # 24x24 grayscale CNN training & evaluation script
├── web/
│   └── index.html                 # Companion alertness dashboard (webcam + simulator)
├── tests/
│   └── test_metrics.py            # Automated unit tests for core formulas & states
├── docs/
│   ├── Drowsiness_Detection_Report_Corrected.pdf
│   └── original_report_aaa_merged.pdf
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Unit Tests
```bash
python3 -m unittest discover -s tests -v
```

### 3. Train the Eye CNN Model *(Optional — requires dataset)*
Download a balanced **Open / Closed Eyes** dataset (e.g., from Kaggle or MRL Eye Dataset) structured as:
```text
data/eyes/
├── Closed/
└── Open/
```
Then run:
```bash
python src/train_cnn.py --data_dir data/eyes --output models/drowsiness_cnn.keras --epochs 15
```

### 4. Run the Real-Time Desktop Detector
```bash
python src/drowsiness_detector.py --model models/drowsiness_cnn.keras --camera 0 --threshold 10
```
Press `q` to exit.

### 5. Open the Companion Web Dashboard
Open `web/index.html` directly in any modern browser to preview the alertness dashboard (with live camera preview and interactive simulation sliders).

---

## Limitations & Future Work
- Single RGB webcam accuracy degrades in **low-light / night driving** conditions; infrared (IR) cameras are recommended for real vehicles.
- Eyeglasses, glare, and extreme head angles can affect Haar-cascade eye localization; **MediaPipe Face Mesh** or lightweight **YOLO/MobileNet** detectors are strong next upgrades.
- Future scope includes combining facial cues with **vehicle telemetry, steering entropy, weather data, and driver rest history**.

---

## License
Released under the [MIT License](LICENSE).
