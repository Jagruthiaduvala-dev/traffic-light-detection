"""Fine-tune YOLOv8s on the combined LISA + BDD100K dataset.

This reproduces the recipe of the final run. The data yaml lists the LISA and
BDD YOLO-format folders; see configs/data_combined.example.yaml.

Stage 1 (started from COCO-pretrained yolov8s.pt, imgsz 1024, scale 0.9,
hsv_h 0, close_mosaic 3) ran ~9 epochs. Stage 2 (this script's defaults)
continued from the stage-1 best.pt for 3 hours.

Example:
    python scripts/train.py --data configs/data_combined.yaml --weights yolov8s.pt
"""

import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="yolov8s.pt", help="start point (COCO weights, or a stage-1 best.pt)")
    ap.add_argument("--hours", type=float, default=3.0, help="wall-clock budget; overrides epochs")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default="lisa_bdd_y8s_ft")
    args = ap.parse_args()

    model = YOLO(args.weights)
    model.train(
        data=args.data, time=args.hours, imgsz=args.imgsz, batch=args.batch, device=0, workers=4,
        optimizer="AdamW", lr0=0.0005, lrf=0.05, warmup_epochs=1,
        scale=0.9, hsv_h=0.0, hsv_s=0.7, hsv_v=0.5, close_mosaic=3,
        project=args.project, name=args.name, exist_ok=True, plots=True,
    )


if __name__ == "__main__":
    main()
