# Traffic Violation Detection with YOLO‑Nano  
Lightweight, Resource-Constrained Deep Learning for the DRC Context

This repository implements the full pipeline described in the paper:

**Resource-Constrained Deep Learning for Road-Traffic Violation Detection with YOLO-Nano in the Democratic Republic of Congo.**

The system is designed for low-infrastructure environments and supports:

- Lightweight object detection (YOLO‑Nano)
- Multi-object tracking (DeepSORT)
- Rule-based violation detection (JSON rules)
- Mobile/edge deployment (ONNX / TorchScript)
- Citizen-centered reporting workflows

As stated in the paper:  
> The dataset focuses on traffic detection around the University of Kinshasa… videos recorded at Intendance Station and the Traffic Station… split into 2‑minute clips. 
> The pipeline begins with a continuous video stream… YOLO-Nano extracts spatial information… detections are passed to a tracking module… violation-detection logic evaluates predefined rules.


## Project Structure

```
traffic_violation_yolonan/
│
├── configs/
│   ├── data.yaml
│   ├── model_yolonan.yaml
│   └── rules.json
│
├── data/
│   ├── videos_local/
│   ├── videos_pexels/
│   ├── images/
│   └── labels/
│
├── src/
│   ├── dataset/
│   │   ├── extract_frames.py
│   │   └── split_train_val_test.py
│   │
│   ├── detection/
│   │   ├── train_yolonan_ultralytics.py
│   │   └── infer_yolonan_ultralytics.py
│   │
│   ├── tracking/
│   │   ├── tracker_deepsort.py
│   │   └── track_from_detections.py
│   │
│   ├── rules/
│   │   ├── rule_engine.py
│   │   └── violation_types.py
│   │
│   ├── pipeline/
│   │   └── run_pipeline_video.py
│   │
│   └── mobile/
│       ├── export_onnx.py
│       └── export_torchscript.py
│
└── main.py
```

## Installation

### 1. Clone the repository
```bash
git clone git@github.com:jmf-mas/traffic_violation.git
cd traffic_kongo
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

## Dataset preparation

### 1. Extract frames from raw videos
```bash
python main.py --mode extract \
    --video data/videos_local/clip1.mp4 \
    --out_dir data/images/raw \
    --step 10
```

### 2. Split into train/val/test
```bash
python main.py --mode split \
    --images_dir data/images/raw \
    --out_dir data
```

---

## Train YOLO‑Nano

```bash
python main.py --mode train
```

Uses:
- `configs/model_yolonan.yaml`
- `configs/data.yaml`

---

## Run inference

```bash
python main.py --mode infer \
    --weights runs/detect/train/weights/best.pt \
    --video sample.mp4
```

## Tracking (YOLO + DeepSORT)

```bash
python main.py --mode track \
    --weights best.pt \
    --video sample.mp4
```

## Full violation detection pipeline

This runs:
- YOLO‑Nano detection  
- DeepSORT tracking  
- Rule engine evaluation  
- Violation event generation  

```bash
python main.py --mode pipeline \
    --weights best.pt \
    --rules configs/rules.json \
    --video sample.mp4
```

---

## Export for mobile / edge

### ONNX
```bash
python src/mobile/export_onnx.py
```

### TorchScript
```bash
python src/mobile/export_torchscript.py
```

---

## Notes

- The system is optimized for low-resource environments (mobile phones, Jetson Nano).
- Rules are fully configurable via `configs/rules.json`.
- The pipeline is modular and can be extended with new violation types.
- The dataset includes local Unikin traffic videos and external Pexels traffic clips.

---

## Citation

If you use this implementation, please cite the original paper:

```
@article{tshangola2026traffic,
  title={Resource-Constrained Deep Learning for Road-Traffic Violation Detection with YOLO-Nano in the DRC},
  author={Tshangola, Gothy N. and Kafunda, Pierre K. and Masakuna, Jordan F.},
  year={2026}
}
```