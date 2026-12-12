# Traffic Light Detection (YOLOv8s)

Detects **red, green and yellow traffic lights** in driving video, for self-driving research. The model is YOLOv8s,
fine-tuned from COCO weights on LISA and BDD100K (with negative images), and checked on Waymo front-camera segments
and a free dash-cam clip it never saw in training.

> Research / learning project. Not safety-certified. Do not use it to control a vehicle.

![Pexels demo](assets/pexels_still_1.jpg)

[Watch the annotated demo video](assets/pexels_demo.mp4) (video by Jabriel on Pexels)

## Why the first version failed

The first model was trained on LISA alone and looked wrong on Waymo video:

* LISA only labels **lit** lamps and is all San Diego, so the model had a narrow view of the world.
* The data prep wrote only annotated frames, so the model **never saw an image without a traffic light**. On a
  rainy Waymo segment with no signals at all it put boxes on bus lamps, signs and dark objects.

Fix: keep the pipeline, retrain from COCO weights on **LISA + BDD100K**, with BDD images that contain no traffic light
used as explicit negatives and unlit BDD heads treated as background.

## Results

mAP@0.5 on the held-out sets (per-class in brackets: red / green / yellow):

| Model | LISA test | BDD100K val |
|---|---|---|
| v1: LISA only | 0.481 (0.559 / 0.554 / 0.330) | 0.045 (0.025 / 0.101 / 0.011) |
| v2: LISA + BDD, 9 epochs | 0.411 (0.590 / 0.501 / 0.141) | 0.526 (0.531 / 0.669 / 0.379) |
| **v3: final, +3 h fine-tune** | 0.394 (0.572 / 0.516 / 0.094) | **0.548** (0.549 / 0.686 / 0.410) |

The final model gives up some LISA score (mostly yellow) in exchange for working on a much wider range of scenes
(BDD val went from 0.045 to 0.548). The yellow drop on LISA is probably a label-convention and data-mix effect plus
limited training time; I have not verified that.

### Qualitative checks on unseen video

Video checks used `imgsz=1280`, `conf=0.40` and the persistence filter described below.

| Clip | Result |
|---|---|
| Waymo segment 1 (rain, no traffic lights) | no detections after filtering. The LISA-only model had 26 false boxes at conf 0.25 |
| Waymo segment 2 (clear, signals ahead) | steady green tracking from far and near; 416 green detections after the filter |
| Waymo segment 3 (clear, intersection) | green plus a correctly tracked lit **yellow** lamp |
| Pexels dash-cam clip (4K, 83 s, several signals) | red and green signals detected through the whole clip |

Waymo segments 2 and 3 contain no confirmed red light, so red is confirmed on the Pexels clip only.

## Inference recipe

```bash
pip install -r requirements.txt
python scripts/infer_video.py --weights best.pt --video clip.mp4 --out annotated.mp4
```

* `imgsz=1280`: signals are small, and the larger input noticeably helps.
* `conf=0.40`: the sweet spot between missed lamps and false boxes on the clips I tried.
* **Causal persistence filter** (`scripts/tracking_filter.py`): a detection is kept only if the previous processed frame
  had a same-class detection nearby. Matching uses box-centre distance rather than IoU, because IoU drops small
  fast-moving boxes. This removes one-frame glints such as tail lights.
* The model runs on every ~3rd frame (about 10 fps of a 30 fps video) and the output plays in real time.

## Training and data

1. **LISA**: converted to YOLO format with `go -> green`, `stop -> red`, `warning -> yellow`. See
   `notebooks/01_lisa_bdd_training.ipynb`.
2. **BDD100K**: `scripts/bdd_to_yolo.py` builds a subset of 11,500 train images (including 1,500 negatives) and
   1,650 val images (including 150 negatives). Boxes under 4 px are skipped and unlit heads are background.
3. **Training**: `scripts/train.py` is the final recipe: AdamW, lr0 0.0005, imgsz 1024, `scale=0.9`, `hsv_h=0`,
   `close_mosaic=3`. The 3 h stage continued from a 9-epoch stage that started at COCO-pretrained `yolov8s.pt`.
4. **Evaluation**: `scripts/evaluate.py`.

```bash
python scripts/bdd_to_yolo.py --labels-dir bdd100k/labels --images-dir bdd100k/images/100k --out bdd_yolo
python scripts/train.py --data configs/data_combined.yaml --weights yolov8s.pt
python scripts/evaluate.py --weights runs/lisa_bdd_y8s_ft/weights/best.pt --data configs/bdd_val.yaml
```

The data prep for LISA lives in the notebooks. Copy `configs/data_combined.example.yaml` to `configs/data_combined.yaml`
and `configs/bdd_val.example.yaml` to `configs/bdd_val.yaml`, then edit the paths.

## Limitations

* **Small evidence base.** The video checks are three Waymo segments and one Pexels clip, all in clear daylight or
  rain. They are qualitative; the numbers above come from the LISA and BDD100K sets.
* **Yellow is the weakest class** (0.410 on BDD val, 0.094 on LISA test) and has been seen on real footage only once.
* **Small or overexposed lamps** can flip between red and yellow at low confidence. The 0.40 threshold and the
  persistence filter remove most of these.
* **Unlit signal heads** can occasionally give a single-frame false positive.
* **Not tested**: night, heavy rain, glare, backlit scenes, and signal designs outside the US.
* **Weights are research-only** (see below).

## Licenses and attribution

* **Code**: AGPL-3.0 (`LICENSE`), because it builds on Ultralytics YOLOv8.
* **Datasets**: LISA is CC BY-NC-SA 4.0, BDD100K is free for research and non-profit use, and Waymo Open Dataset is
  non-commercial and used here for **inference only, never training**. Details and citations are in
  [`DATA_LICENSES.md`](DATA_LICENSES.md).
* **Weights**: trained on non-commercial data, so they are for non-commercial research use only.
* **Waymo**: the full Waymo videos are kept private. Only a few annotated stills are shown, credited to the Waymo
  Open Dataset. This project is not affiliated with or endorsed by Waymo.
* **Demo video**: "Video by Jabriel on Pexels" (Pexels License).
