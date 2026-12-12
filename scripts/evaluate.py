"""Evaluate a weights file on a YOLO data yaml (e.g. LISA test, BDD val).

Example:
    python scripts/evaluate.py --weights best.pt --data configs/lisa_test.yaml --split test --imgsz 960
"""

import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=1024)
    args = ap.parse_args()

    m = YOLO(args.weights).val(data=args.data, split=args.split, imgsz=args.imgsz, plots=False)
    print(f"P {m.box.mp:.3f}  R {m.box.mr:.3f}  mAP50 {m.box.map50:.3f}  mAP50-95 {m.box.map:.3f}")
    for name, ap50 in zip(m.names.values(), m.box.ap50):
        print(f"  {name:7s} mAP50 {ap50:.3f}")


if __name__ == "__main__":
    main()
