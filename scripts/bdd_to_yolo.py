"""Convert BDD100K traffic-light labels to a YOLO-format subset (classes: red, green, yellow).

Rules (as used for the published model):
  * only category "traffic light" with trafficLightColor in {red, green, yellow};
    "none" (unlit) heads are treated as background
  * boxes with a side under MIN_SIDE px are skipped
  * images with no traffic light label at all are used as negatives (empty label file)
  * train subset: every image containing a yellow light + random red/green images up
    to --n-pos positives, plus --n-neg negatives
  * val subset: --n-pos-val positives (at most --max-yellow-val of them with yellow) + --n-neg-val negatives

BDD100K images are 1280x720. The label files are large (the train JSON is ~1.4 GB),
so they are streamed with ijson.

Example:
    python scripts/bdd_to_yolo.py --labels-dir bdd100k/labels --images-dir bdd100k/images/100k --out bdd_yolo
"""

import argparse
import random
import shutil
from pathlib import Path

import ijson

W, H = 1280, 720
MIN_SIDE = 4
CLS = {"red": 0, "green": 1, "yellow": 2}


def stream_images(json_path):
    """Yield (image_name, [yolo label lines], has_any_traffic_light, has_yellow)."""
    with open(json_path, "rb") as f:
        for item in ijson.items(f, "item"):
            lines, any_tl, has_yellow = [], False, False
            for lab in item.get("labels") or []:
                if lab.get("category") != "traffic light":
                    continue
                any_tl = True
                color = (lab.get("attributes") or {}).get("trafficLightColor", "none")
                box = lab.get("box2d")
                if color not in CLS or not box:
                    continue
                x1, y1, x2, y2 = (float(box[k]) for k in ("x1", "y1", "x2", "y2"))
                if min(x2 - x1, y2 - y1) < MIN_SIDE:
                    continue
                lines.append(f"{CLS[color]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                             f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                has_yellow |= color == "yellow"
            yield item["name"], lines, any_tl, has_yellow


def select(json_path, n_pos, n_neg, max_yellow, rng):
    pos, yellow, neg = [], [], []
    for name, lines, any_tl, has_yellow in stream_images(json_path):
        if lines:
            (yellow if has_yellow else pos).append((name, lines))
        elif not any_tl:
            neg.append((name, []))
    rng.shuffle(yellow)
    yellow = yellow[:max_yellow] if max_yellow is not None else yellow
    rng.shuffle(pos)
    chosen = yellow + pos[: max(0, n_pos - len(yellow))]
    rng.shuffle(neg)
    return chosen, neg[:n_neg]


def build(split, json_path, images_dir, out, n_pos, n_neg, max_yellow, rng, symlink):
    chosen, negs = select(json_path, n_pos, n_neg, max_yellow, rng)
    index = {p.name: p for p in (Path(images_dir) / split).rglob("*.jpg")}  # train has trainA/... subfolders
    img_out, lab_out = Path(out) / "images" / split, Path(out) / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lab_out.mkdir(parents=True, exist_ok=True)
    kept, missing = 0, 0
    for name, lines in chosen + negs:
        src = index.get(name)
        if src is None:
            missing += 1
            continue
        dst = img_out / name
        if not dst.exists():
            dst.symlink_to(src.resolve()) if symlink else shutil.copy2(src, dst)
        (lab_out / (Path(name).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        kept += 1
    print(f"{split}: wrote {kept} images ({len(negs)} negatives requested), {missing} not found on disk")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels-dir", required=True, help="folder with bdd100k_labels_images_{train,val}.json")
    ap.add_argument("--images-dir", required=True, help="folder containing train/ and val/ image folders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-pos", type=int, default=10000)
    ap.add_argument("--n-neg", type=int, default=1500)
    ap.add_argument("--n-pos-val", type=int, default=1500)
    ap.add_argument("--n-neg-val", type=int, default=150)
    ap.add_argument("--max-yellow-val", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--symlink", action="store_true", help="symlink images instead of copying")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    labels = Path(args.labels_dir)
    build("train", labels / "bdd100k_labels_images_train.json", args.images_dir, args.out,
          args.n_pos, args.n_neg, None, rng, args.symlink)
    build("val", labels / "bdd100k_labels_images_val.json", args.images_dir, args.out,
          args.n_pos_val, args.n_neg_val, args.max_yellow_val, rng, args.symlink)


if __name__ == "__main__":
    main()
