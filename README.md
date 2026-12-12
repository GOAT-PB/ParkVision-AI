# 🚘 ParkVision AI

### Intelligent Parking Space Detection Using Computer Vision & Machine Learning

*See Every Slot. Count Every Space.*

![Python](https://img.shields.io/badge/Python-3.11-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange)
![SVM](https://img.shields.io/badge/Algorithm-SVM-red)

## 📌 Project Overview

ParkVision AI is a video-based parking occupancy monitoring system that identifies available and occupied parking spaces using computer vision and machine learning. It extracts predefined parking regions from video frames and classifies each slot using a trained Support Vector Machine (SVM). Color-coded bounding boxes and dynamic counters provide visual feedback.

## 🎯 Problem Statement

Manual parking monitoring and individual physical sensors can be costly or inefficient. ParkVision AI explores a camera-based alternative to help monitor parking availability and improve parking utilization.

## ✨ Key Features

- Empty and occupied parking space classification
- Dynamic available, occupied and total slot counters
- Green and red bounding boxes
- Custom SVM model training
- Mask-based parking region extraction
- Periodic frame classification
- Automatic mask resolution adjustment
- Video and frame error handling

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Programming language |
| OpenCV | Video processing and visualization |
| Scikit-learn | SVM model training and prediction |
| NumPy | Numerical computations |
| Scikit-image | Image preprocessing |
| Pickle | Model serialization |
| PyCharm | Development environment |

## 🧠 Machine Learning Model

The provided training approach uses an SVM classifier with an RBF kernel.

| Parameter | Configuration |
|---|---|
| Algorithm | SVC |
| Kernel | RBF |
| C | 10 |
| Gamma | scale |
| Input shape | 15 × 15 × 3 |
| Features | 675 |
| Training / testing split | 80% / 20% |
| Random state | 42 |
| Class 0 | Empty |
| Class 1 | Occupied |

## ⚙️ System Architecture

```mermaid
flowchart TD
    A[Parking video] --> B[OpenCV frame extraction]
    M[Parking mask] --> C[Connected component analysis]
    B --> D[Parking slot extraction]
    C --> D
    D --> E[Resize to 15 x 15 x 3]
    E --> F[Flatten to 675 features]
    F --> G[Trained SVM classifier]
    G --> H[Empty or occupied]
    H --> I[Bounding boxes and occupancy counters]
```

## 📂 Project Structure

```text
ParkVision-AI/
├── clf-data/
│   ├── empty/
│   └── not_empty/
├── samples/
│   └── parking_video.mp4
├── main.py
├── util.py
├── train.py
├── model.p
├── mask_1920_1080.png
├── requirements.txt
├── .gitignore
└── README.md
```

Dataset, video and trained model files may need to be supplied separately.

## 📊 Dataset

Training images are organized into `empty` and `not_empty` directories. Each image is resized to 15 × 15 pixels with three color channels and flattened into a feature vector. Use consistent BGR preprocessing during training and inference.

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ParkVision-AI.git
cd ParkVision-AI
```

Replace `YOUR_USERNAME` with the repository owner's GitHub username.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

On Windows, use `py -m venv .venv` if `python` is unavailable.

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

Suggested Python 3.11 dependency versions if the original requirements fail:

```text
numpy==1.26.4
opencv-python==4.8.1.78
scikit-learn==1.3.2
scikit-image==0.22.0
matplotlib
```

### 5. Train the model

Place the dataset in `clf-data/` and run:

```bash
python train.py
```

The classifier is saved as `model.p`. Use only trusted pickle files and compatible library versions.

### 6. Configure the video

Update the paths in `main.py`, for example:

```python
mask_path = "mask_1920_1080.png"
video_path = "samples/parking_video.mp4"
```

The mask must match the camera angle and parking layout of the selected footage. Resizing alone cannot correct a different parking layout.

### 7. Run the application

```bash
python main.py
```

Press **Q** to exit.

## 🖥️ Output

| Indicator | Meaning |
|---|---|
| 🟢 Green | Available parking space |
| 🔴 Red | Occupied parking space |
| 🟡 Yellow | Unclassified parking space |

The dashboard displays total parking capacity, available slots and occupied slots.

## 📈 Model Evaluation

The training script reports held-out test accuracy. Verified accuracy and performance on independent parking videos have not yet been documented. No specific accuracy claim is made.

## 🌍 Real-World Applications

- Shopping malls and commercial parking lots
- College and university campuses
- Airports and railway stations
- Corporate offices and residential parking
- Smart city infrastructure

## ⚠️ Current Limitations

- Requires a predefined parking mask for each camera view.
- Camera movement and changes in parking layout may require a new mask.
- Lighting, shadows and occlusion can affect classification.
- Generalization to unseen parking environments requires further evaluation.

## 🔮 Future Enhancements

- Streamlit interactive dashboard
- Live CCTV and IP camera integration
- Automatic parking slot detection using deep learning
- Individual parking slot IDs
- Occupancy analytics and database integration
- Multi-camera support and availability notifications

## 🎓 Learning Outcomes

Computer vision, supervised learning, binary classification, image preprocessing, feature extraction, SVM, model evaluation, serialization and video processing.

## 👨‍💻 Developer

**Praveen Balaji K**  
B.Tech – Artificial Intelligence and Data Science  
Sri Krishna College of Engineering and Technology  
Aspiring AI/ML Engineer

## 🙏 Acknowledgements

This project is adapted from the original [Parking Space Counter](https://github.com/computervisioneng/parking-space-counter) implementation by **ComputerVisionEng**. Credit goes to the original author for the foundational implementation. This version explores custom model training, improved frame handling, mask resolution adjustment and enhanced occupancy visualization.

Review and preserve applicable upstream license terms and dataset permissions before redistributing code, models or media.

---

⭐ If you find this project useful, consider starring the repository!
