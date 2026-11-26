# YOLOv12 PCB Defect Detection (Automated Optical Inspection)

Real-time detection of microscopic manufacturing defects on **bare PCBs** using **YOLOv12s**.

![demo](assets/demo.gif)

> Demo note: the conveyor video is a simulation. Each board is stitched from 4 held-out test tiles.
> All detections shown are real model output.

## Results

Validation set (460 images, 543 instances), Tesla T4:

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| **all** | 0.972 | 0.853 | 0.907 | 0.468 |
| missing_hole | 0.994 | 0.961 | 0.982 | 0.544 |
| mouse_bite | 0.942 | 0.880 | 0.928 | 0.473 |
| open_circuit | 0.980 | 0.856 | 0.892 | 0.451 |
| spur | 0.968 | 0.780 | 0.861 | 0.427 |
| spurious_copper | 0.973 | 0.790 | 0.872 | 0.444 |

- Inference: **8.4 ms/image** on a T4 GPU (about 100+ FPS)
- Model: YOLOv12s, 9.2M parameters, 19 MB weights

Add your confusion matrix and PR curve here:

![confusion matrix](assets/confusion_matrix.png)
![PR curve](assets/PR_curve.png)

## Defect classes

`missing_hole`, `mouse_bite`, `open_circuit`, `short`, `spur`, `spurious_copper`

## Dataset

- 693 bare PCB images, tiled 2x2 into 640x640 images
- Source: PCB Defect dataset on Roboflow (add link and license here)
- Dataset files are not included in this repo. Download them with your own Roboflow API key.

## Training setup

| Setting | Value |
|---|---|
| Model | YOLOv12s |
| Epochs | 150 |
| Image size | 640 |
| Optimizer | AdamW |
| LR schedule | Cosine |
| close_mosaic | 15 |
| Hardware | Google Colab, Tesla T4 (about 3.7 h) |

## Quick start

```bash
pip install -r requirements.txt
```

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
results = model.predict("your_pcb_image.jpg", conf=0.38, iou=0.45, imgsz=640)
results[0].show()
```

## Repo structure

```
.
├── notebooks/train.ipynb        # training notebook (API keys removed)
├── scripts/make_demo_video.py   # builds the AOI demo video
├── weights/best.pt
├── assets/                      # demo.gif, confusion matrix, PR curve
├── requirements.txt
└── README.md
```

## Limitations

- Recall is 0.85, so about 15% of defects are missed. spur and spurious_copper are the weakest classes.
- Trained on close-up photos of bare boards only. It will not work on populated boards or other camera setups without retraining.
- Possible next steps: higher resolution (imgsz 800-1024), more spur/spurious_copper data, a larger model.

## Author

Your Name | [LinkedIn](https://linkedin.com/in/your-profile)
