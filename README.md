# AI-Powered Vehicle Detection System

A Computer Vision project that uses a custom-trained YOLOv8 model to detect vehicles in traffic video footage.

## Project Overview

This project focuses on vehicle detection using deep learning and computer vision techniques. It processes traffic videos, extracts frames, prepares an annotated dataset, trains a YOLOv8 object detection model, and performs vehicle detection on images and videos.

## Technologies Used

- Python
- YOLOv8 (Ultralytics)
- OpenCV
- PyTorch
- CVAT.AI
- Visual Studio Code
- Git and GitHub

## Vehicle Classes

The project dataset was configured with four classes:

- Car
- Bus
- Truck
- Motorcycle

**Dataset limitation:** The source traffic video did not contain motorcycle examples. Therefore, motorcycle detection was not trained or validated with representative motorcycle annotations. The tested detection scope is primarily car, bus and truck.

## Project Workflow

1. **Video Frame Extraction**
   - Extracted 180 frames from traffic video footage.
   - Organized frames for dataset preparation.

2. **Dataset Annotation**
   - Annotated 105 images using CVAT.AI.
   - Used bounding box annotations for vehicle objects.
   - Prepared labels in YOLO format.

3. **Dataset Preparation**
   - Training images: 84
   - Validation images: 21
   - Configured `data.yaml` for YOLO training.

4. **Model Training**
   - Used the YOLOv8n pretrained model.
   - Trained the model for 30 epochs.
   - Used CPU-based training.

5. **Model Evaluation**
   - Tested the trained model on 21 validation images.
   - Generated detection outputs and evaluation metrics.

6. **Video Inference**
   - Applied the trained model to the original traffic video.
   - Generated an annotated video with vehicle bounding boxes and class labels.

## Training Results

| Metric | Result |
|---|---:|
| Epochs | 30 |
| Precision | 56.07% |
| Recall | 42.93% |
| mAP50 | 59.96% |
| mAP50-95 | 44.88% |

*Results are from the recorded training run. Performance may vary on other traffic videos.*

## Project Structure

```text
AI_Vision_Internship_Project/
│
├── data/
│   ├── raw_videos/
│   ├── frames/
│   ├── annotated/
│   │   ├── images/
│   │   │   ├── train/
│   │   │   └── val/
│   │   ├── labels/
│   │   │   ├── train/
│   │   │   └── val/
│   │   └── data.yaml
│   └── processed/
│
├── models/
├── src/
├── reports/
├── notebooks/
├── app/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/simarekh/AI_Vision_Internship_Project.git
cd AI_Vision_Internship_Project
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Model Training

Run the following command:

```bash
yolo detect train model=yolov8n.pt data=data/annotated/data.yaml epochs=30 imgsz=416 batch=4 device=cpu
```

## Image Detection

```bash
yolo detect predict model=path/to/best.pt source=data/annotated/images/val imgsz=416 conf=0.25
```

## Video Detection

```bash
yolo detect predict model=path/to/best.pt source=data/raw_videos/traffic_video.mp4 imgsz=416 conf=0.25
```

The dashboard’s tracked custom-model path is
`runs/detect/models/vehicle_detector-4/weights/best.pt`.

## Streamlit Dashboard

From the project root:

```bash
streamlit run app/dashboard.py
```

The dashboard supports image detection, tracked video processing with ByteTrack,
frame skipping, configurable horizontal count-line direction, processed-video and
CSV downloads, and session analytics.

Standalone video prediction scripts can be run with:

```bash
python src/detect.py
python src/detect_video.py
```

The standalone scripts perform YOLO prediction. Tracking/counting and IN/OUT
analytics are dashboard features and should not be inferred from prediction-only
outputs.

## Future Improvements

- Add annotated motorcycle images to improve class coverage.
- Expand the training dataset with more traffic scenes.
- Improve detection performance through additional training and evaluation.
- Calibrate scene-specific IN/OUT semantics for a count-line and add separate
  IN/OUT counters.
- Persist completed runs and add longer-term analytics.
- Add automated tests for tracking and line-crossing behavior.

## Author

**Simarekha Subhadarshini**

B.Tech – Computer Science Engineering

Interested in Artificial Intelligence, Computer Vision and Full-Stack Development.

- GitHub: https://github.com/simarekh
- LinkedIn: https://linkedin.com/in/simarekhasubhadarshini-98314b283

---

*This project was developed as part of practical learning and internship-related Vision AI application development.*