# Data and Licenses

This project is for non-commercial, educational use.

No datasets are included in this repository. The code is released under AGPL-3.0 (see `LICENSE`).

| Dataset | Used for | License | Source | Citation |
|---|---|---|---|---|
| Waymo Open Dataset (Perception v1.4.3) | Private inference and evaluation only. Never used for training. | Waymo Dataset License Agreement for Non-Commercial Use (https://waymo.com/open/terms) | https://waymo.com/open | See below |
| LISA Traffic Light | Training and test | CC BY-NC-SA 4.0 | (https://www.kaggle.com/datasets/mbornoe/lisa-traffic-light-dataset), uploaded by the dataset's original author | Jensen et al., 2016 |
| BDD100K | Training and validation | Free for educational, research and non-profit use; commercial use needs a license from UC Berkeley | https://bdd-data.berkeley.edu (downloaded via the Kaggle mirror `solesensei/solesensei_bdd100k`) | Yu et al., 2020 |
| Pexels clip 13588981 | Demo video (inference only) | Pexels License (free to use, no attribution required) | https://www.pexels.com | "Video by Jabriel on Pexels" |
| COCO (pretrained `yolov8s.pt`) | Initial weights | Provided via Ultralytics | https://docs.ultralytics.com | n/a |

## Consequences

* **Weights:** the trained weights were fit on LISA (CC BY-NC-SA) and BDD100K (non-commercial). Treat them as
  non-commercial research weights. They are not committed to this repository; if published, attach them to a
  GitHub Release with this note.
* **Code:** released under AGPL-3.0, because it builds on Ultralytics YOLOv8, which is AGPL-3.0.
* **Waymo:** the full Waymo videos stay private. Only a few annotated stills are shown, with the attribution below.

## Waymo attribution

This project was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use, available at waymo.com/open/terms, and your access and use of such work are governed by the terms and conditions therein.

Only a few annotated example stills are published. Raw Waymo frames, full Waymo videos and labels are not included in this repository.

This project is not for operating vehicles or for use in production systems.

This project is not affiliated with or endorsed by Waymo.

## Citations

```
@article{jensen2016vision,
  title   = {Vision for Looking at Traffic Lights: Issues, Survey, and Perspectives},
  author  = {Jensen, Morten B. and Philipsen, Mark P. and M{\o}gelmose, Andreas and Moeslund, Thomas B. and Trivedi, Mohan M.},
  journal = {IEEE Transactions on Intelligent Transportation Systems},
  year    = {2016}
}
@inproceedings{yu2020bdd100k,
  title     = {BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning},
  author    = {Yu, Fisher and Chen, Haofeng and Wang, Xin and Xian, Wenqi and Chen, Yingying and Liu, Fangchen and Madhavan, Vashisht and Darrell, Trevor},
  booktitle = {CVPR},
  year      = {2020}
}
@inproceedings{sun2020waymo,
  title     = {Scalability in Perception for Autonomous Driving: Waymo Open Dataset},
  author    = {Sun, Pei and others},
  booktitle = {CVPR},
  year      = {2020}
}
```
