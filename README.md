# SafeSight - Automated PPE, Worker Tracking, and Zone Monitoring

## WIET Hackverse 2.0

**Team ID:** WA13  
**Team Name:** Code Crusaders  
**Problem Statement ID:** HVAI-01

---

## Overview

SafeSight is an AI-powered industrial safety monitoring system built for real-time PPE compliance, worker tracking, and restricted-zone surveillance.

The application combines:

- YOLOv8-based PPE and worker detection
- DeepSORT-based worker ID tracking
- Automatic restricted-zone detection using safety cones and hazard signs
- Manual restricted-zone calibration using mouse clicks
- Voice and email alerts for zone intrusion
- CSV logging and evidence image capture
- Dashboard and graphs views for live monitoring and post-run analysis

SafeSight is designed for CCTV-style safety auditing in industrial and construction environments where operators need both live visibility and an audit trail.

---
## 🎥 Project Demo

[![SafeSight Demo](assets/images/image.png)](https://drive.google.com/file/d/1v40BgWEhHlvQZRsgUHy_iyvrp07v16wl/view)
---

## Key Features

- Detects missing hardhats, safety vests, and masks
- Tracks workers with persistent IDs across frames
- Supports `Upload video` and `Webcam` monitoring sources
- Supports restricted-zone modes: `Auto-Detect`, `Manual`, and `Off`
- Detects auto zones from safety cones and hazard/restricted signs
- Lets users define manual restricted zones by clicking polygon points on a frozen frame
- Triggers voice alerts for zone intrusion
- Sends cooldown-controlled email alerts for zone intrusion
- Logs worker-level violations to session CSV files
- Captures evidence images for logged violations
- Provides a `Graphs` view with time-series and worker-wise analytics

---

## Models Used

### Main Detection Model

Model: **YOLOv8 (Ultralytics)**  
Classes detected: **10**

| Class          |
| -------------- |
| Hardhat        |
| Mask           |
| NO-Hardhat     |
| NO-Mask        |
| NO-Safety Vest |
| Person         |
| Safety Cone    |
| Safety Vest    |
| Machinery      |
| Vehicle        |

### Restricted-Zone Sign Model

- `models/sign_best.pt`
- Used for auto restricted-zone detection from hazard or warning signs
- If this model is missing, cone-based auto detection still works, but sign-based auto-zone detection is unavailable

---

## Model Performance

| Metric          | Score                            |
| --------------- | -------------------------------- |
| Precision       | **0.891**                        |
| Recall          | **0.688**                        |
| mAP@50          | **0.783**                        |
| mAP@50-95       | **0.467**                        |
| Inference Speed | **4.6 ms per image (~63 FPS)** |

---

## Training Results

### Training Progress (mAP@50 vs Epoch)

![Training Curve](assets/images/demoimage.png)

### mAP@50 Per Class

![mAP per Class](assets/images/demoimage2.png)

### Precision Per Class

![Precision per Class](assets/images/demoimage3.png)

### Detection Example

![Detection Results](assets/images/test_results.png)

### Dashboard Example

![Dashboard Demo](assets/images/dashboard_demo.png)

---

## Project Structure

```text
SafeSight
├── app.py
├── alerts.py
├── detector.py
├── tracked_detector.py
├── violation_logger.py
├── zone_detector.py
├── requirements.txt
├── README.md
├── .gitignore
├── models
│   ├── best.pt
│   └── sign_best.pt
├── ui
│   ├── __init__.py
│   ├── assets.py
│   ├── components.py
│   ├── graphs.py
│   ├── live_monitor.py
│   ├── state.py
│   ├── styles.py
│   └── zone_editor.py
├── assets
│   └── images
└── colab
    └── SafeSight.ipynb
```

Runtime-generated directories:

- `data/` for per-session violation CSV files
- `evidence/` for saved evidence images
- `storage/voice_cache/` for generated voice alert audio

These runtime outputs are ignored by Git.

---

## Requirements

Make sure **Python 3.10.x** is installed on your system.

Current dependencies from `requirements.txt`:

```text
ultralytics==8.2.0
opencv-python==4.9.0.80
streamlit==1.35.0
numpy==1.26.4
Pillow==10.3.0
roboflow==1.1.36
torch==2.3.0
torchvision==0.18.0
deep-sort-realtime
gtts
pygame
python-dotenv
pandas
streamlit-drawable-canvas
altair
```

---

## Setup

### Create a Virtual Environment

```bash
python3.10 -m venv safesight_env
```

### Activate the Environment

Linux / macOS:

```bash
source safesight_env/bin/activate
```

Windows:

```bash
safesight_env\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Required Files

Before running the app, ensure these model files exist:

- `models/best.pt`
- `models/sign_best.pt`

`best.pt` is the main PPE/person/cone detector.  
`sign_best.pt` is used for sign-based restricted-zone auto detection.

---

## Environment Variables for Email Alerts

Create a `.env` file in the project root if you want email alerts enabled.

Required variables:

```env
SAFESIGHT_FROM_EMAIL=sender@example.com
SAFESIGHT_TO_EMAIL=recipient1@example.com,recipient2@example.com
SAFESIGHT_BREVO_API_KEY=xkeysib-...
SAFESIGHT_COOLDOWN_SEC=60
```

Notes:

- Email alerts are optional
- If these values are missing, the app still runs, but email alerts remain disabled

---

## Running the Application

Start the Streamlit interface:

```bash
streamlit run app.py
```

The app opens in your browser at:

```text
http://localhost:8501
```

---

## How To Use

### View Modes

- `Dashboard` for live monitoring
- `Graphs` for analytics from generated CSV logs

### Video Sources

- `Upload video`
- `Webcam`

### Zone Modes

- `Auto-Detect`
- `Manual`
- `Off`

### Typical Monitoring Flow

1. Select `Dashboard`
2. Choose a video source
3. Set detection confidence
4. Select a zone mode
5. Click `Start`
6. Watch live detections, alerts, and worker-level violations

---

## Restricted Zone Modes

### Auto-Detect

Auto mode infers a restricted zone from:

- safety cones detected by the main model
- hazard or warning signs detected by `sign_best.pt`

The app automatically updates the zone each frame and shows the active source in the UI.

### Manual

Manual mode lets the user define a polygonal restricted zone directly in the app.

Workflow:

1. Select `Manual`
2. Click `Configure Zone`
3. Left-click the restricted-area corners in order
4. After three or more points, the app previews a closed polygon
5. Click `Apply Zone`

Use `Clear Zone` to remove the saved manual polygon.

### Off

Disables restricted-zone enforcement and overlay drawing.

---

## Worker Tracking and Violation Logging

SafeSight tracks workers using DeepSORT and assigns persistent worker IDs such as `Worker 1`, `Worker 2`, and so on.

Logged violations include worker ID, timestamp, violation type, image path, and source type.

Per-session outputs:

- `data/violations_<session_epoch>.csv`
- `evidence/<session_epoch>/worker_<id>_<violation>_<timestamp>.jpg`

This allows the system to maintain an audit trail instead of only showing frame-by-frame detections.

---

## Alerts

### Voice Alerts

- Used for restricted-zone intrusion
- Triggered through generated speech audio
- Controlled from the sidebar
- Supports repeat interval configuration

### Email Alerts

- Triggered on restricted-zone intrusion
- Sent through Brevo
- Cooldown-controlled to avoid repeated spam
- Controlled from the sidebar

### Active Alerts Panel

The dashboard shows the latest alerts in reverse chronological order, with newest alerts at the top.

---

## Graphs View

The `Graphs` view reads generated session CSV logs and visualizes them using pandas-backed charts.

Current graphs:

- `Violations Over Time`
  - line graph for the latest 30 seconds of logged violations
- `Violations by Worker`
  - bar chart showing total violations per worker

This view is useful for post-run review and operator summaries.

---

## Training

Training was performed using:

```text
colab/SafeSight.ipynb
```

Dataset source:

- Construction Site Safety Dataset (Roboflow)

Training configuration:

- Model: YOLOv8n
- Image size: 640
- Epochs: 50
- GPU: Tesla T4

---

## Technologies Used

- Python
- YOLOv8 (Ultralytics)
- OpenCV
- Streamlit
- PyTorch
- DeepSORT
- pandas
- gTTS
- pygame
- Brevo Email API
- streamlit-drawable-canvas
- Roboflow

---

## Notes and Limitations

- Email alerts require valid `.env` configuration
- Voice alerts require audio support in the runtime environment
- Sign-based auto-zone detection requires `models/sign_best.pt`
- Manual zone intrusion logic depends on the configured polygon and worker position in the frame

---

## Use Cases

- Construction site monitoring
- PPE compliance checking
- Industrial safety auditing
- Smart CCTV analytics
- Restricted-zone intrusion monitoring
- Worker-level incident logging

---
## Individual Contributions

- **Utkarsh Binekar(Leader)** - project bootstrap, model integration, auto restricted-zone detection using cones/signs, email alerts, graphs support, documentation updates
- **Shubhranil Paul** - frontend dashboard design, modular Streamlit UI refactor, manual restricted-zone editor, DeepSORT/logging integration, analytics UI improvements
- **Raj Verma** - core YOLOv8 and OpenCV detection pipeline, PPE compliance logic, overlay pipeline improvements, voice alert feature
- **Balaji Mooppanar** - requirements setup, repository hygiene, project structure updates, documentation and formatting improvements

---

## Team Code Crusaders

Developed for **WIET Hackverse 2.0 AI/ML Hackathon**

Team ID: **WA13**
