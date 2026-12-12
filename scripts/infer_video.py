"""Run the traffic light detector on a video and write an annotated H.264 video.

Recipe used for the demos: imgsz=1280, conf=0.40, plus the causal persistence
filter in tracking_filter.py. The model runs on every `stride`-th frame so the
output plays at ~10 fps in real time.

Example:
    python scripts/infer_video.py --weights best.pt --video clip.mp4 --out out.mp4
"""

import argparse
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from tracking_filter import persist  # noqa: E402

COLORS = {"red": (0, 0, 255), "green": (0, 200, 0), "yellow": (0, 215, 255)}


def draw(img, dets):
    for name, conf, (x1, y1, x2, y2) in dets:
        col = COLORS.get(name, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
        cv2.putText(img, f"{name} {conf:.2f}", (x1, max(y1 - 8, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="out.mp4")
    ap.add_argument("--conf", type=float, default=0.40, help="confidence threshold (default 0.40)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--target-fps", type=float, default=10.0, help="processed frames per second of video")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--dur", type=float, default=None, help="seconds to process (default: to the end)")
    ap.add_argument("--max-width", type=int, default=1920, help="downscale wider frames before inference")
    ap.add_argument("--device", default=None, help="e.g. 0 or cpu (default: ultralytics picks)")
    ap.add_argument("--no-filter", action="store_true", help="disable the persistence filter")
    args = ap.parse_args()

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, round(fps / args.target_fps))
    out_fps = fps / stride
    cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    max_frames = None if args.dur is None else int(args.dur * fps)
    print(f"source fps {fps:.1f}, stride {stride}, output fps {out_fps:.1f}")

    raw_path = Path(args.out).with_suffix(".raw.mp4")
    writer, prev = None, []
    raw_counts, kept_counts = Counter(), Counter()
    i = n_proc = 0
    while True:
        ok, im = cap.read()
        if not ok or (max_frames is not None and i >= max_frames):
            break
        if i % stride == 0:
            if im.shape[1] > args.max_width:
                scale = args.max_width / im.shape[1]
                im = cv2.resize(im, (args.max_width, int(im.shape[0] * scale)))
            r = model.predict(im, imgsz=args.imgsz, conf=0.25, device=args.device, verbose=False)[0]
            all_dets = [(r.names[int(b.cls)], float(b.conf), tuple(map(int, b.xyxy[0].tolist())))
                        for b in r.boxes]
            cur = [d for d in all_dets if d[1] >= args.conf]
            kept = cur if args.no_filter else persist(cur, prev)
            prev = cur
            raw_counts.update(d[0] for d in cur)
            kept_counts.update(d[0] for d in kept)
            if writer is None:
                h, w = im.shape[:2]
                writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
            writer.write(draw(im, kept))
            n_proc += 1
        i += 1
    cap.release()
    if writer is None:
        sys.exit("no frames processed")
    writer.release()

    print(f"processed {n_proc} frames")
    print(f"detections at conf>={args.conf}: {dict(raw_counts)}")
    print(f"after persistence filter:      {dict(kept_counts)}")

    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_path), "-vf", "scale=1280:-2",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
                        args.out], check=True)
        raw_path.unlink()
        print("wrote", args.out)
    else:
        raw_path.rename(args.out)
        print("ffmpeg not found: wrote", args.out, "as mp4v (browsers may not play it)")


if __name__ == "__main__":
    main()
