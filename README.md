# SafeSight – Automated PPE and Zone Auditor

## WIET Hackverse 2.0

**Team ID:** WA13  
**Team Name:** Code Crusaders  
**Problem Statement ID:** HVAI-01

---

## 📌 Overview

SafeSight is an AI-powered **construction site safety monitoring system** that automatically detects workers, personal protective equipment (PPE), and safety violations using **YOLOv8 object detection**.

The system helps improve workplace safety by identifying:

- Workers **without hardhats**
- Workers **without safety vests**
- Workers **without masks**
- Unsafe zones or equipment

It enables **real-time monitoring through a simple Streamlit interface** and can be used for **CCTV safety auditing at construction sites**.

---

## 🧠 Model Details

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

---

## 📊 Model Performance

| Metric          | Score                            |
| --------------- | -------------------------------- |
| Precision       | **0.891**                        |
| Recall          | **0.688**                        |
| mAP@50          | **0.783**                        |
| mAP@50-95       | **0.467**                        |
| Inference Speed | **4.6 ms per image (~63 FPS)** |

---

## 📈 Training Results

### Training Progress (mAP@50 vs Epoch)

![Training Curve](assets/images/demoimage.png)

---

### mAP@50 Per Class

![mAP per Class](assets/images/demoimage2.png)

---

### Precision Per Class

![Precision per Class](assets/images/demoimage3.png)

---

### Detection Example

![Detection Results](assets/images/test_results.png)

---

### Dashboard showing detection

![Dashboard Demo](assets/images/dashboard_demo.png)

---

## 📂 Project Structure

```SafeSight
│
├── assets
│   └── images
│       ├── dashboard_demo.png
│       ├── demoimage.png
│       ├── demoimage2.png
│       ├── demoimage3.png
│       ├── demoimage4.png
│       ├── test_results.png
│       ├── page_icon.png
│       └── logo.svg
│
├── colab
│   └── SafeSight.ipynb
│
├── detection
│   ├── detector.py
│   └── tracked_detector.py
│
├── monitoring
│   ├── alerts.py
│   └── violation_logger.py
│
├── models
│   └── best.pt
│
├── ui
│   ├── __init__.py
│   ├── assets.py
│   ├── components.py
│   ├── graphs.py
│   ├── live_monitor.py
│   ├── state.py
│   └── styles.py
│
├── storage
│   └── voice_cache
│
├── safesight_env
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

### Requirements

```
ultralytics==8.2.0
opencv-python==4.9.0.80
streamlit==1.35.0
numpy==1.26.4
Pillow==10.3.0
roboflow==1.1.36
torch==2.3.0
torchvision==0.18.0
```

Make sure **Python 3.10.11** is installed on your system.

---

## 🧪 Setup Environment

### Create Virtual Environment

```bash
py -3.10 -m venv safesight_env
```

### Activate Environment

#### Windows (PowerShell / CMD)

```bash
safesight_env\Scripts\activate
```

#### Linux / macOS

```bash
source safesight_env/bin/activate
```

Confirm Python version:

```bash
python --version
```

---

## 📦 Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

Start the Streamlit interface:

```bash
streamlit run app.py
```

The app will open in your browser:

```
http://localhost:8501
```

Upload an image or video to detect PPE compliance and safety violations.

---

## Running Detection from Script

You can also run the detector directly:

```bash
python detector.py
```

This will load the trained **YOLOv8 model (`best.pt`)** and perform inference.

---

## Model Training

Training was performed using the notebook:

```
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

## 🛠 Technologies Used

- Python
- YOLOv8 (Ultralytics)
- OpenCV
- Streamlit
- PyTorch
- Roboflow

---

## Use Cases

- Construction site monitoring
- PPE compliance checking
- Industrial safety auditing
- Smart CCTV analytics

---

## Team Code Crusaders

Developed for **WIET Hackverse 2.0 AI/ML Hackathon**

Team ID: **WA13**
